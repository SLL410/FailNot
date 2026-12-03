#include "g4/decode_gqa.hpp"
#include "g4/gpu_arch.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace g4::gpu;
void require(bool ok, const char* s) { if (!ok) throw std::runtime_error(s); }
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& x) { check(hipMemcpy(p, x.data(), x.size() * sizeof(T), hipMemcpyHostToDevice)); }
};
struct Stream {
    hipStream_t p = nullptr;
    Stream() { check(hipStreamCreateWithFlags(&p, hipStreamNonBlocking)); }
    ~Stream() { if (p) { (void)hipStreamSynchronize(p); (void)hipStreamDestroy(p); } }
};
struct Graph {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    template<class Fn> Graph(Fn fn, hipStream_t stream) {
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        fn();
        check(hipStreamEndCapture(stream, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    }
    ~Graph() { if (exec) (void)hipGraphExecDestroy(exec); if (graph) (void)hipGraphDestroy(graph); }
    void launch(hipStream_t stream) { check(hipGraphLaunch(exec, stream)); }
};
float sample(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
    return float(int(x & 65535) - 32768) / 32768.f;
}
void host_cases() {
    FastAttention a; a.key_dim = a.value_dim = 512; a.kv_heads = 2; a.capacity = 20000; a.splits = 32;
    const auto f = reinterpret_cast<float*>(uintptr_t(0x1000));
    const auto hp = reinterpret_cast<const __half*>(uintptr_t(0x2000));
    const auto pos = reinterpret_cast<const uint32_t*>(uintptr_t(0x3000));
    const size_t bytes = fast_attention_workspace_bytes(a);
    auto reject_packed = [&](const __half* key, size_t size, FastAttention shape) {
        bool caught = false;
        try { fast_attention_gqa_packed(f, key, hp, pos, f, f, size, shape); }
        catch (const std::invalid_argument&) { caught = true; }
        require(caught, "packed GQA invalid contract accepted");
    };
    bool caught = false;
    try { fast_attention_gqa_packed(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, a); }
    catch (const std::invalid_argument&) { caught = true; }
    require(caught, "packed GQA null buffers accepted");
    reject_packed(hp, bytes - 1, a);
    reject_packed(reinterpret_cast<const __half*>(uintptr_t(0x2002)), bytes, a);
    auto bad = a; bad.key_dim = 256; reject_packed(hp, bytes, bad);
    bad = a; bad.queries = 5; reject_packed(hp, bytes, bad);
    bad = a; bad.kv_heads = 4; reject_packed(hp, bytes, bad);
    bad = a; bad.splits = 1; reject_packed(hp, bytes, bad);
    bad = a; bad.window = 1024; reject_packed(hp, bytes, bad);
    bad = a; bad.ring = true; reject_packed(hp, bytes, bad);
    bad = a; bad.separate_caches = true; bad.queries = 2; bad.cache_row_offsets[1] = 1;
    reject_packed(hp, fast_attention_workspace_bytes(bad), bad);
    std::cout << "PASS GQA host validation\n";
}
void packed_case(int batch, uint32_t length, float qscale = 1.25f, bool independent = true, bool test_graph = false) {
    FastAttention a; a.key_dim = a.value_dim = 512; a.kv_heads = 2; a.queries = batch;
    a.capacity = length + 13; a.position_upper_bound = length; a.splits = 32;
    a.separate_caches = batch > 1 && independent;
    const size_t stride = size_t(a.capacity) * 1024 + 16, count = size_t(batch) * 8192;
    std::vector<__half> k(size_t(batch) * stride), v(k.size());
    std::vector<float> q(count); std::vector<uint32_t> positions(batch);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = __float2half_rn(.75f * sample(i + 31));
        v[i] = __float2half_rn(.5f * sample(i + 917));
    }
    for (size_t i = 0; i < count; ++i) q[i] = qscale * sample(i + 411);
    for (int r = 0; r < batch; ++r) {
        a.cache_row_offsets[r] = uint64_t(batch - 1 - r) * stride;
        positions[r] = length - 1 - std::min(length - 1, uint32_t(r * 37));
    }
    Device<__half> dk(k.size()), dv(v.size());
    Device<float> dq(count), reference(count), candidate(count + 32);
    Device<uint32_t> dp(batch);
    const size_t bytes = fast_attention_workspace_bytes(a), records = bytes / 4;
    Device<float> rs(records), cs(records + 32);
    Stream stream;
    dk.put(k); dv.put(v); dq.put(q); dp.put(positions);
    auto baseline = [&] { fast_attention(dq.p, dk.p, dv.p, dp.p, reference.p, rs.p, bytes, a, stream.p); };
    auto fused = [&] { fast_attention_gqa_packed(dq.p, dk.p, dv.p, dp.p, candidate.p + 16, cs.p + 16, bytes, a, stream.p); };
    const std::array<int, 6> dims{0, 1, 31, 127, 255, 511};
    std::vector<double> oracle(size_t(batch) * 16 * dims.size());
    for (int row = 0; row < batch; ++row) for (int head = 0; head < 16; ++head) {
        std::vector<double> logits(positions[row] + 1); double mx = -INFINITY, den = 0;
        const size_t offset = a.separate_caches ? a.cache_row_offsets[row] : 0;
        for (uint32_t pos = 0; pos <= positions[row]; ++pos) {
            double dot = 0; const size_t base = offset + (size_t(pos) * 2 + head / 8) * 512;
            for (int d = 0; d < 512; ++d) dot += double(q[size_t(row * 16 + head) * 512 + d]) * double(__half2float(k[base + d]));
            logits[pos] = dot; mx = std::max(mx, dot);
        }
        std::array<double, 6> acc{};
        for (uint32_t pos = 0; pos <= positions[row]; ++pos) {
            const double prob = std::exp(logits[pos] - mx); den += prob;
            const size_t base = offset + (size_t(pos) * 2 + head / 8) * 512;
            for (size_t j = 0; j < dims.size(); ++j) acc[j] += prob * double(__half2float(v[base + dims[j]]));
        }
        for (size_t j = 0; j < dims.size(); ++j) oracle[size_t(row * 16 + head) * dims.size() + j] = acc[j] / den;
    }
    auto exact = [&](const float* ref, const float* cand, size_t n) {
        std::vector<uint32_t> left(n), right(n);
        check(hipMemcpy(left.data(), ref, n * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(right.data(), cand, n * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i)
            if (left[i] != right[i]) {
                float lf, rf; std::memcpy(&lf, &left[i], 4); std::memcpy(&rf, &right[i], 4);
                throw std::runtime_error("packed GQA bitwise parity failed at i=" + std::to_string(i) +
                    " left=" + std::to_string(lf) + " right=" + std::to_string(rf) +
                    " (hex " + std::to_string(left[i]) + " vs " + std::to_string(right[i]) + ")");
            }
    };
    auto guards = [&](float* ptr, size_t n) {
        uint32_t guard[32];
        check(hipMemcpy(guard, ptr, 64, hipMemcpyDeviceToHost));
        check(hipMemcpy(guard + 16, ptr + 16 + n, 64, hipMemcpyDeviceToHost));
        for (auto x : guard) require(x == 0xcdcdcdcd, "packed GQA guard overwritten");
    };
    auto validate = [&](bool use_oracle) {
        check(hipMemsetAsync(candidate.p, 0xcd, (count + 32) * 4, stream.p));
        check(hipMemsetAsync(cs.p, 0xcd, (records + 32) * 4, stream.p));
        baseline(); fused(); check(hipStreamSynchronize(stream.p));
        std::vector<float> x(count), y(count);
        check(hipMemcpy(x.data(), reference.p, count * 4, hipMemcpyDeviceToHost));
        check(hipMemcpy(y.data(), candidate.p + 16, count * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < count; ++i) {
            if (positions[i / 8192] >= a.position_upper_bound || positions[i / 8192] >= a.capacity) {
                require(std::isnan(x[i]) && std::isnan(y[i]), "packed invalid position NaN"); continue;
            }
            require(std::isfinite(x[i]) && std::isfinite(y[i]), "packed nonfinite output");
            if (a.kv_begin >= positions[i / 8192] + 1) require(x[i] == 0 && y[i] == 0, "packed empty range");
        }
        exact(reference.p, candidate.p + 16, count);
        exact(rs.p, cs.p + 16, records);
        if (use_oracle) for (int head = 0; head < batch * 16; ++head) for (size_t j = 0; j < dims.size(); ++j) {
            const double want = oracle[size_t(head) * dims.size() + j];
            const float got = y[size_t(head) * 512 + dims[j]];
            require(std::abs(double(got) - want) <= 3e-5 + 2e-4 * std::abs(want), "packed FP64 oracle");
        }
        guards(candidate.p, count); guards(cs.p, records);
    };
    validate(true);
    if (test_graph) {
        Graph bg(baseline, stream.p), cg(fused, stream.p);
        const auto saved = positions; positions.back() = 0; dp.put(positions);
        bg.launch(stream.p); cg.launch(stream.p); check(hipStreamSynchronize(stream.p));
        exact(reference.p, candidate.p + 16, count);
        exact(rs.p, cs.p + 16, records);
        positions = saved; dp.put(positions);
    }
    const auto saved = positions; positions.back() = a.position_upper_bound; dp.put(positions);
    validate(false);
    positions = saved; dp.put(positions);
    a.kv_begin = length - 1; validate(false);
    a.kv_begin = length / 3; validate(false);
    a.kv_begin = 0; a.splits = 64;
    const size_t bytes64 = fast_attention_workspace_bytes(a), records64 = bytes64 / 4;
    Device<float> r64(records64), c64(records64);
    fast_attention(dq.p, dk.p, dv.p, dp.p, reference.p, r64.p, bytes64, a, stream.p);
    fast_attention_gqa_packed(dq.p, dk.p, dv.p, dp.p, candidate.p + 16, c64.p, bytes64, a, stream.p);
    check(hipStreamSynchronize(stream.p));
    exact(r64.p, c64.p, records64);
    exact(reference.p, candidate.p + 16, count);
    std::cout << "PASS packed GQA C=" << batch << " N=" << length << " qscale=" << qscale
              << " independent=" << independent << " graph=" << test_graph << '\n';
}
} // namespace
int main(int argc, char** argv) {
    try {
        bool gpu = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--run-gpu") gpu = true;
            else if (arg == "--host-only") gpu = false;
            else throw std::invalid_argument("usage: decode_gqa_test [--host-only | --run-gpu]");
        }
        host_cases();
        if (!gpu) { std::cout << "GPU=NOT_RUN; pass --run-gpu\n"; return 0; }
        hipDeviceProp_t props{}; check(hipGetDeviceProperties(&props, 0));
        require(props.warpSize == 32 && g4::gpu_arch::is_supported_wmma_arch(props.gcnArchName),
                "packed GQA requires RDNA3/RDNA4 wave32");
        for (int batch : {1, 2, 4}) for (uint32_t n : {65u, 2049u}) packed_case(batch, n, 1.25f, true, n == 2049u);
        for (float scale : {0.f, 32.f}) packed_case(2, 257, scale);
        for (int batch : {2, 4}) packed_case(batch, 129, 1.25f, false);
        for (uint32_t n : {1u, 17u, 63u}) packed_case(3, n);
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
