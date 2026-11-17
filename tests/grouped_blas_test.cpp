#include "g4/grouped_blas.hpp"
#ifdef G4_GROUPED_BLAS_LT
#include "g4/gguf.hpp"
#endif
#ifdef G4_GROUPED_BLAS_WMMA_BASELINE
#include "g4/prefill_wmma.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using g4::gpu::Q4GroupedBlas;
using g4::gpu::Q4GroupedBlasConfig;
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
template<class F> void rejects(F f) {
    bool rejected = false;
    try { f(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "missing invalid_argument");
}
template<class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { check(hipMalloc(&p, n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& data, hipStream_t s) {
        require(data.size() <= n, "test upload overflow");
        check(hipMemcpyAsync(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice, s));
    }
    std::vector<T> get(hipStream_t s) const {
        std::vector<T> data(n);
        check(hipMemcpyAsync(data.data(), p, n * sizeof(T), hipMemcpyDeviceToHost, s));
        check(hipStreamSynchronize(s));
        return data;
    }
};
struct Stream {
    hipStream_t p = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&p, hipStreamNonBlocking)); }
    ~Stream() { if (p) (void)hipStreamDestroy(p); }
};
struct Event {
    hipEvent_t p = nullptr;
    Event() { check(hipEventCreate(&p)); }
    ~Event() { if (p) (void)hipEventDestroy(p); }
};
uint32_t status(Q4GroupedBlas& b, hipStream_t s) {
    uint32_t result = ~0u;
    check(hipMemcpyAsync(&result, b.status(), sizeof(result), hipMemcpyDeviceToHost, s));
    check(hipStreamSynchronize(s));
    return result;
}
float half_value(uint16_t bits) {
    const float sign = (bits & 0x8000) ? -1.f : 1.f;
    const int e = (bits >> 10) & 31, m = bits & 1023;
    if (e == 31) return m ? std::numeric_limits<float>::quiet_NaN()
                          : sign * std::numeric_limits<float>::infinity();
    return sign * (e ? std::ldexp(float(1024 + m), e - 25) : std::ldexp(float(m), -24));
}
std::vector<unsigned char> weights(int experts, int rows, int cols) {
    const size_t blocks = size_t(experts) * rows * cols / 32;
    std::vector<unsigned char> result(blocks * 18);
    for (size_t b = 0; b < blocks; ++b) {
        // Signed powers of two ensure all 16 decoded nibbles are exact FP16.
        const uint16_t scale = uint16_t((9 + b % 3) << 10) | (b % 2 ? 0x8000 : 0);
        result[b * 18] = scale & 255;
        result[b * 18 + 1] = scale >> 8;
        for (int j = 0; j < 16; ++j)
            result[b * 18 + 2 + j] = static_cast<unsigned char>(((j + b) & 15) | (((15 - j + b) & 15) << 4));
    }
    return result;
}
float weight_at(const std::vector<unsigned char>& w, size_t i) {
    const auto* b = w.data() + (i / 32) * 18;
    const int lane = int(i % 32), q = b[2 + lane % 16];
    return half_value(uint16_t(b[0]) | (uint16_t(b[1]) << 8)) *
           float((lane < 16 ? q & 15 : q >> 4) - 8);
}
std::vector<float> inputs(size_t count) {
    std::vector<float> x(count);
    for (size_t i = 0; i < count; ++i)
        x[i] = float(std::sin(double(i) * .173) * .9 + std::cos(double(i) * .037) * .1);
    return x;
}
void host_tests() {
    const size_t bytes = Q4GroupedBlas::workspace_bytes();
    require(bytes > 128ull * 1408 * 2816 * 2 && bytes < 1400ull * 1000 * 1000,
            "default admission outside proposed scratch budget");
    require(bytes % 256 == 0, "workspace alignment");
    require(Q4GroupedBlas::max_tasks(512, 128, 8, 32) == 255, "tile32 admission");
    require(Q4GroupedBlas::max_tasks(512, 128, 8, 64) == 191, "tile64 admission");
    require(Q4GroupedBlas::max_tasks(512, 1, 8, 32) == 128, "single expert must not truncate");
    require(Q4GroupedBlas::max_tasks(1, 128, 8, 32) == 8, "small routing admission");
    // Independently enumerate all attainable tile totals for small partitions.
    for (int tile : {32, 64}) {
        std::vector<int> best(129, -10000);
        best[0] = 0;
        for (int e = 1; e <= 8; ++e) {
            std::vector<int> next(129, -10000);
            for (int a = 0; a <= 128; ++a)
                for (int n = 0; n <= a; ++n)
                    next[a] = std::max(next[a], best[a - n] + (n + tile - 1) / tile);
            best = std::move(next);
            for (int n = 1; n <= 128; ++n)
                require(best[n] <= Q4GroupedBlas::max_tasks(n, e, 1, tile), "task bound overflow");
        }
    }
    auto c = Q4GroupedBlasConfig{};
    c.max_weight_values = std::numeric_limits<size_t>::max();
    rejects([&] { (void)Q4GroupedBlas::workspace_bytes(c); });
    c = {}; c.tile_tokens = 16;
    rejects([&] { (void)Q4GroupedBlas::workspace_bytes(c); });
    c = {}; c.max_cols = 31;
    rejects([&] { (void)Q4GroupedBlas::workspace_bytes(c); });
    rejects([] { (void)Q4GroupedBlas::max_tasks(0, 128, 8, 32); });
    rejects([] { (void)Q4GroupedBlas::max_tasks(513, 128, 8, 32); });
    std::cout << "host_contract=PASS default_workspace_bytes=" << bytes << '\n';
}

void compare(const std::vector<unsigned char>& w, const std::vector<float>& x,
             const std::vector<int32_t>& ids, const std::vector<float>& y,
             int rows, int cols, int top_k, bool routed, const std::string& label) {
    double max_error = 0;
    for (size_t a = 0; a < ids.size(); ++a) {
        for (int r = 0; r < rows; ++r) {
            double reference = 0;
            const size_t wi = (size_t(ids[a]) * rows + r) * cols;
            const size_t xi = (routed ? a : a / top_k) * cols;
            for (int k = 0; k < cols; ++k) reference += double(weight_at(w, wi + k)) * x[xi + k];
            const double error = std::abs(double(y[a * rows + r]) - reference);
            max_error = std::max(max_error, error);
            if (!std::isfinite(y[a * rows + r]) || error > 3e-5 + 3e-6 * std::abs(reference))
                throw std::runtime_error(label + " mismatch assignment=" + std::to_string(a) +
                    " row=" + std::to_string(r) + " actual=" + std::to_string(y[a * rows + r]) +
                    " reference=" + std::to_string(reference));
        }
    }
    std::cout << std::setprecision(9) << label << "=PASS max_abs_error=" << max_error << '\n';
}
void routing_case(int tokens, int experts, int top_k, int tile, int mode) {
    Stream stream;
    Q4GroupedBlasConfig config;
    config.max_tokens = tokens; config.experts = experts; config.top_k = top_k;
    config.tile_tokens = tile; config.max_rows = 65; config.max_cols = 96;
    config.max_weight_values = size_t(experts) * config.max_rows * config.max_cols;
    Q4GroupedBlas blas(config);
    std::vector<int32_t> ids(tokens * top_k);
    for (size_t a = 0; a < ids.size(); ++a)
        ids[a] = mode == 0 ? 0 : mode == 1 ? int(a % experts)
            : int((a * 17 + a / 7) % experts);
    Device<int32_t> dids(ids.size());
    dids.put(ids, stream.p);
    blas.clear_status(stream.p);
    blas.build_routes(dids.p, tokens, stream.p);
    for (bool routed : {false, true}) {
        const int rows = routed ? 65 : 33, cols = routed ? 64 : 96;
        auto w = weights(experts, rows, cols);
        auto x = inputs(size_t(tokens) * (routed ? top_k : 1) * cols);
        Device<unsigned char> dw(w.size() + 1);
        Device<float> dx(x.size()), dy(size_t(tokens) * top_k * rows);
        // Deliberately unaligned Q4 source address.
        check(hipMemcpyAsync(dw.p + 1, w.data(), w.size(), hipMemcpyHostToDevice, stream.p));
        dx.put(x, stream.p);
        blas.enqueue(dw.p + 1, dx.p, dy.p, rows, cols, routed, stream.p);
        const auto y = dy.get(stream.p);
        require(status(blas, stream.p) == 0, "valid case reported numerical/routing status");
        const std::string label = "route_N" + std::to_string(tokens) + "_E" +
            std::to_string(experts) + "_tile" + std::to_string(tile) + "_mode" +
            std::to_string(mode) + (routed ? "_routed" : "_shared");
        compare(w, x, ids, y, rows, cols, top_k, routed, label);
        rejects([&] { blas.enqueue(dw.p, dx.p, dx.p, rows, cols, routed, stream.p); });
        rejects([&] { blas.enqueue(dw.p, dx.p, dy.p, rows, 63, routed, stream.p); });
    }
    // Rebuild a shorter plan to expose stale trailing tasks after large/skewed use.
    ids.resize(top_k);
    for (int k = 0; k < top_k; ++k) ids[k] = experts - 1;
    dids.put(ids, stream.p);
    blas.build_routes(dids.p, 1, stream.p);
    auto w = weights(experts, 17, 32);
    auto x = inputs(32);
    Device<unsigned char> dw(w.size());
    Device<float> dx(x.size()), dy(size_t(top_k) * 17);
    dw.put(w, stream.p); dx.put(x, stream.p);
    blas.enqueue(dw.p, dx.p, dy.p, 17, 32, false, stream.p);
    compare(w, x, ids, dy.get(stream.p), 17, 32, top_k, false, "route_rebuild");
    require(status(blas, stream.p) == 0, "rebuild status");
}
void error_cases() {
    Stream stream;
    Q4GroupedBlasConfig c;
    c.max_tokens = 2; c.experts = 3; c.max_rows = 2; c.max_cols = 32;
    c.max_weight_values = 3 * 2 * 32;
    Q4GroupedBlas b(c);
    Device<int32_t> ids(16);
    Device<unsigned char> dw(3 * 2 * 18);
    Device<float> dx(2 * 8 * 32), dy(2 * 8 * 2);
    auto w = weights(3, 2, 32);
    auto x = inputs(2 * 8 * 32);
    dw.put(w, stream.p); dx.put(x, stream.p);
    rejects([&] { b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p); });
    rejects([&] { b.build_routes(ids.p, 3, stream.p); });
    std::vector<int32_t> routes(16, -1);
    routes[1] = 3;
    ids.put(routes, stream.p);
    b.clear_status(stream.p); b.build_routes(ids.p, 2, stream.p);
    b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p);
    require(status(b, stream.p) & g4::gpu::q4_grouped_blas_invalid_id, "invalid IDs unflagged");
    routes.assign(16, 0);
    ids.put(routes, stream.p); b.build_routes(ids.p, 2, stream.p);
    require(status(b, stream.p) & g4::gpu::q4_grouped_blas_invalid_id, "route status not sticky");
    b.clear_status(stream.p);
    b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p);
    require(status(b, stream.p) == 0, "explicit status reset failed");

    // An unselected expert must still fail exact-weight validation.
    const size_t last = w.size() - 18;
    w[last] = 0x55; w[last + 1] = 0x35; w[last + 2] = 0xff;
    dw.put(w, stream.p); b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p);
    require(status(b, stream.p) & g4::gpu::q4_grouped_blas_weight_reconstruction,
            "nonrepresentable weight unflagged");
    b.clear_status(stream.p);
    w[last] = 0; w[last + 1] = 0x7c;
    dw.put(w, stream.p); b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p);
    require(status(b, stream.p) & g4::gpu::q4_grouped_blas_nonfinite, "nonfinite scale unflagged");
    w = weights(3, 2, 32); dw.put(w, stream.p);
    for (float value : {70000.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        b.clear_status(stream.p);
        x[0] = value; dx.put(x, stream.p);
        b.enqueue(dw.p, dx.p, dy.p, 2, 32, false, stream.p);
        const uint32_t expected = std::isfinite(value) ? g4::gpu::q4_grouped_blas_half_overflow
                                                      : g4::gpu::q4_grouped_blas_nonfinite;
        require(status(b, stream.p) & expected, "invalid activation unflagged");
    }
    rejects([&] { b.clear_status(nullptr); });
    std::cout << "error_contracts=PASS\n";
}
template<class F> std::array<float, 5> time_five(F f, hipStream_t stream, int repeats) {
    for (int i = 0; i < 2; ++i) f();
    check(hipStreamSynchronize(stream));
    Event begin, end;
    std::array<float, 5> times{};
    for (auto& ms : times) {
        check(hipEventRecord(begin.p, stream));
        for (int j = 0; j < repeats; ++j) f();
        check(hipEventRecord(end.p, stream));
        check(hipEventSynchronize(end.p));
        check(hipEventElapsedTime(&ms, begin.p, end.p));
        ms /= repeats;
    }
    return times;
}
void print_times(const char* name, std::array<float, 5> times) {
    std::cout << std::setprecision(9) << name << "_ms=[";
    for (int i = 0; i < 5; ++i) std::cout << (i ? "," : "") << times[i];
    std::sort(times.begin(), times.end());
    std::cout << "] median_ms=" << times[2] << '\n';
}
void benchmark(int tokens, int tile, bool down, int pattern) {
    Stream stream;
    Q4GroupedBlasConfig c;
    c.tile_tokens = tile;
    Q4GroupedBlas b(c);
    const int rows = down ? 2816 : 1408, cols = down ? 704 : 2816;
    auto w = weights(128, rows, cols);
    auto x = inputs(size_t(tokens) * (down ? 8 : 1) * cols);
    std::vector<int32_t> routes(tokens * 8);
    for (size_t a = 0; a < routes.size(); ++a)
        routes[a] = pattern == 1 ? 0 : int((a * 17 + a / 7) % 128);
    Device<unsigned char> dw(w.size());
    Device<float> dx(x.size()), dy(size_t(tokens) * 8 * rows);
    Device<int32_t> ids(routes.size());
    dw.put(w, stream.p); dx.put(x, stream.p); ids.put(routes, stream.p);
    b.clear_status(stream.p); b.build_routes(ids.p, tokens, stream.p);
    b.enqueue(dw.p, dx.p, dy.p, rows, cols, down, stream.p);
    require(status(b, stream.p) == 0, "benchmark warm-up status");
    const auto actual = dy.get(stream.p);
    // Sample across original route order, using a double-precision CPU oracle.
    for (size_t a = 0; a < routes.size(); a += 97) {
        for (int r : {0, rows / 2, rows - 1}) {
            double expected = 0;
            for (int k = 0; k < cols; ++k)
                expected += double(weight_at(w, (size_t(routes[a]) * rows + r) * cols + k)) *
                            x[(down ? a : a / 8) * cols + k];
            require(std::isfinite(actual[a * rows + r]) &&
                    std::abs(actual[a * rows + r] - expected) <= 3e-4 + 1e-5 * std::abs(expected),
                    "benchmark numerical sample mismatch");
        }
    }
    std::cout << "synthetic_benchmark rows=" << rows << " cols=" << cols << " tokens=" << tokens
              << " tile=" << tile << " skew=" << pattern << " workspace_bytes=" << b.allocated_bytes()
              << " actual_weight_validation=PASS sample_oracle=PASS\n";
    const auto native = time_five([&] {
        b.build_routes(ids.p, tokens, stream.p);
        b.enqueue(dw.p, dx.p, dy.p, rows, cols, down, stream.p);
    }, stream.p, 3);
    print_times("native_full_route_dequant_gather_gemm_scatter", native);
    require(status(b, stream.p) == 0, "timed benchmark status");
#ifdef G4_GROUPED_BLAS_WMMA_BASELINE
    const g4::gpu::Q4WmmaRouteShape shape{tokens, 128, 8};
    Device<unsigned char> scratch(g4::gpu::q4_wmma_route_workspace_bytes(shape));
    g4::gpu::Q4WmmaOptions options;
    options.precision = g4::gpu::Q4WmmaPrecision::exact_weight_half;
    const auto baseline = time_five([&] {
        g4::gpu::q4_wmma_build_routes(ids.p, scratch.p, scratch.n, shape, stream.p);
        g4::gpu::q4_wmma_grouped(dw.p, dx.p, dy.p, rows, cols, down,
                                scratch.p, scratch.n, shape, options, stream.p);
    }, stream.p, 3);
    uint32_t flags = ~0u;
    check(hipMemcpyAsync(&flags, g4::gpu::q4_wmma_route_status(scratch.p), sizeof(flags),
                        hipMemcpyDeviceToHost, stream.p));
    check(hipStreamSynchronize(stream.p));
    require(flags == 0, "WMMA baseline status");
    print_times("wmma_full_route_grouped", baseline);
    auto n = native, old = baseline;
    std::sort(n.begin(), n.end()); std::sort(old.begin(), old.end());
    std::cout << "median_speedup=" << old[2] / n[2] << '\n';
#else
    std::cout << "WMMA_COMPARISON=NOT_RUN\n";
#endif
    std::cout << "REAL_MODEL_SPEED=NOT_RUN CAPACITY=NOT_RUN\n";
}
#ifdef G4_GROUPED_BLAS_LT
void lt_checkpoint(const char* path) {
    const auto start = std::chrono::steady_clock::now();
    Stream stream;
    Q4GroupedBlas b;
    const auto gate_algos = b.lt_algorithms(1408, 2816, 512);
    const auto down_algos = b.lt_algorithms(2816, 704, 512);
    std::cout << "lt_supported gate=" << gate_algos.size() << " down=" << down_algos.size()
              << " workspace_bytes=" << b.allocated_bytes() << std::endl;
    if (gate_algos.empty() || down_algos.empty()) {
        std::cout << "STOP=POINTER_ARRAY_UNSUPPORTED CHECKPOINT_NUMERICS=NOT_RUN TIMING=NOT_RUN\n";
        return;
    }
    g4::GgufReader checkpoint(path);
    std::vector<int32_t> routes(512 * 8);
    // Eight distinct experts per token; includes partial tiles and uneven counts.
    for (int t = 0; t < 512; ++t)
        for (int k = 0; k < 8; ++k) routes[t * 8 + k] = (t * 17 + t / 7 + k * 13) % 128;
    Device<int32_t> ids(routes.size());
    ids.put(routes, stream.p);
    double best_pair = 0;
    for (bool down : {false, true}) {
        const int rows = down ? 2816 : 1408, cols = down ? 704 : 2816;
        const std::string name = down ? "blk.0.ffn_down_exps.weight" : "blk.0.ffn_gate_up_exps.weight";
        const auto* info = checkpoint.find_tensor(name);
        require(info && info->dtype == 2 && info->dimensions ==
            std::vector<uint64_t>{uint64_t(cols), uint64_t(rows), 128}, "checkpoint tensor shape/type");
        const auto bytes = checkpoint.tensor_data(name);
        std::vector<unsigned char> w(bytes.size());
        std::memcpy(w.data(), bytes.data(), bytes.size());
        auto x = inputs(size_t(512) * (down ? 8 : 1) * cols);
        Device<unsigned char> dw(w.size());
        Device<float> dx(x.size()), dy(size_t(512) * 8 * rows);
        dw.put(w, stream.p); dx.put(x, stream.p);
        b.clear_status(stream.p);
        const auto run = [&] {
            b.build_routes(ids.p, 512, stream.p);
            b.enqueue(dw.p, dx.p, dy.p, rows, cols, down, stream.p);
        };
        float best = std::numeric_limits<float>::infinity();
        int best_index = -1;
        for (int index : (down ? down_algos : gate_algos)) {
            require(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < 45,
                    "bounded experiment wall budget exhausted");
            b.select_lt_algorithm(rows, cols, 512, index);
            run();
            const auto actual = dy.get(stream.p);
            require(status(b, stream.p) == 0, "checkpoint exact-weight/numerical flags");
            double max_error = 0;
            // Check every assignment in original route order at three separated rows.
            for (size_t a = 0; a < routes.size(); ++a) {
                for (int r : {0, rows / 2, rows - 1}) {
                    double expected = 0;
                    for (int k = 0; k < cols; ++k)
                        expected += double(weight_at(w, (size_t(routes[a]) * rows + r) * cols + k)) *
                            x[(down ? a : a / 8) * cols + k];
                    const double error = std::abs(double(actual[a * rows + r]) - expected);
                    max_error = std::max(max_error, error);
                    require(std::isfinite(actual[a * rows + r]) &&
                        error <= 3e-4 + 1e-5 * std::abs(expected), "checkpoint CPU oracle mismatch");
                }
            }
            std::cout << "checkpoint_tensor=" << name << " algorithm=" << index
                      << " sample_oracle=PASS max_abs_error=" << max_error
                      << " input=deterministic_fp32 routes=synthetic_distinct_top8\n";
            auto times = time_five(run, stream.p, 1);
            print_times("lt_full_route_dequant_gather_two_gemm_scatter", times);
            require(status(b, stream.p) == 0, "timed Lt status");
            std::sort(times.begin(), times.end());
            if (times[2] < best) { best = times[2]; best_index = index; }
        }
        std::cout << "lt_best rows=" << rows << " index=" << best_index << " full_ms=" << best << std::endl;
        best_pair += best;
#ifdef G4_GROUPED_BLAS_WMMA_BASELINE
        const g4::gpu::Q4WmmaRouteShape shape{512, 128, 8};
        Device<unsigned char> scratch(g4::gpu::q4_wmma_route_workspace_bytes(shape));
        g4::gpu::Q4WmmaOptions options;
        options.precision = g4::gpu::Q4WmmaPrecision::exact_weight_half;
        auto baseline = time_five([&] {
            g4::gpu::q4_wmma_build_routes(ids.p, scratch.p, scratch.n, shape, stream.p);
            g4::gpu::q4_wmma_grouped(dw.p, dx.p, dy.p, rows, cols, down,
                                    scratch.p, scratch.n, shape, options, stream.p);
        }, stream.p, 1);
        uint32_t flags = ~0u;
        check(hipMemcpyAsync(&flags, g4::gpu::q4_wmma_route_status(scratch.p), sizeof(flags),
                            hipMemcpyDeviceToHost, stream.p));
        check(hipStreamSynchronize(stream.p));
        require(flags == 0, "WMMA baseline status");
        print_times("wmma_checkpoint_full_route_grouped", baseline);
#endif
    }
    std::cout << "lt_best_pair_full_ms=" << best_pair
              << " decision=" << (best_pair >= 5 ? "STOP_INSUFFICIENT_BENEFIT" : "REVIEW_ONLY")
              << " REAL_MODEL_SPEED=NOT_RUN\n";
}
#endif
} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(9);
        std::cout.setf(std::ios::unitbuf);
        host_tests();
#ifdef G4_GROUPED_BLAS_LT
        if (argc == 3 && std::string(argv[1]) == "--lt-checkpoint") {
            lt_checkpoint(argv[2]);
            return 0;
        }
#endif
        if (argc == 1 || std::string(argv[1]) == "--host-only") {
            std::cout << "GPU_CORRECTNESS=NOT_RUN GPU_BENCHMARK=NOT_RUN\n";
            return 0;
        }
        const std::string mode = argv[1];
        require(mode == "--gpu" || mode == "--bench", "use --host-only, --gpu or --bench [N] [tile] [down] [skew]");
        if (mode == "--gpu") {
            for (int tile : {32, 64}) {
                routing_case(1, 3, 8, tile, 2);
                routing_case(33, 7, 8, tile, 2);
                routing_case(512, 128, 8, tile, 0);
                routing_case(512, 128, 8, tile, 1);
                routing_case(512, 128, 8, tile, 2);
                routing_case(17, 256, 1, tile, 2);
            }
            error_cases();
            std::cout << "GPU_CORRECTNESS=PASS REAL_MODEL=NOT_RUN\n";
        } else {
            const int n = argc > 2 ? std::stoi(argv[2]) : 512;
            const int tile = argc > 3 ? std::stoi(argv[3]) : 32;
            const bool down = argc > 4 && std::stoi(argv[4]);
            const int skew = argc > 5 ? std::stoi(argv[5]) : 0;
            (void)Q4GroupedBlas::max_tasks(n, 128, 8, tile);
            benchmark(n, tile, down, skew);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
