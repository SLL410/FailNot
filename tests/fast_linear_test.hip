// Standalone build dependencies are recorded in the sprint-fast-linear reports.
// --host-only performs no HIP runtime calls.
// Fixture helpers are also included by the same-build microbenchmark.
#include "g4/fast_linear.hpp"
#include "g4/batch_kernels.hpp"
#include "g4/decode_wmma.hpp"
#include "g4/fast_misc.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fast_test {
using g4::gpu::FastQ4Variant;
constexpr std::array<FastQ4Variant, 3> variants{
    FastQ4Variant::packed4, FastQ4Variant::rows2, FastQ4Variant::rows4};
void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void expect(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Buffer {
    void* p = nullptr;
    explicit Buffer(size_t bytes) { check(hipMalloc(&p, bytes)); }
    ~Buffer() { if (p) (void)hipFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    float* f() const { return static_cast<float*>(p); }
};
uint32_t next(uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
// Independent bit-level binary16 decoder, including signed subnormals.
float half_value(uint16_t bits) {
    const int exp = (bits >> 10) & 31, mantissa = bits & 1023;
    const float value = exp == 0 ? std::ldexp(float(mantissa), -24)
                                : std::ldexp(float(1024 + mantissa), exp - 25);
    return (bits & 32768) ? -value : value;
}
struct Fixture {
    int rows, cols, batch, experts, group;
    size_t stride;
    bool routed;
    std::vector<unsigned char> w;
    std::vector<float> x;
    std::vector<int32_t> ids;
    Fixture(int r, int c, int b, int e = 1, int g = 1, size_t s = 0,
            bool route = false, bool invalid_ids = false)
        : rows(r), cols(c), batch(b), experts(e), group(g), stride(s), routed(route),
          w(size_t(e) * r * (c / 32) * 18),
          x(size_t((b - 1) / g) * s + c), ids(b) {
        uint32_t seed = 0x45ab9317u;
        // Finite signed scales, signed zero, and positive/negative subnormals.
        constexpr uint16_t scales[]{0x2c01, 0xac17, 0x3403, 0xb155, 0x0001,
                                     0x83ff, 0x0000, 0x8000, 0x3801};
        for (size_t qb = 0; qb < w.size() / 18; ++qb) {
            const auto scale = scales[next(seed) % std::size(scales)];
            w[qb * 18] = scale & 255;
            w[qb * 18 + 1] = scale >> 8;
            for (int j = 0; j < 16; ++j) w[qb * 18 + 2 + j] = next(seed) & 255;
        }
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = float(int(next(seed) % 4001) - 2000) / 1009.f;
        for (int bidx = 0; bidx < b; ++bidx) ids[bidx] = int(next(seed) % e);
        if (invalid_ids) {
            ids[0] = -1;
            if (b > 1) ids[b - 1] = e;
        }
    }
    double reference(int b, int row) const {
        const int expert = routed ? ids[b] : 0;
        if (expert < 0 || expert >= experts) return std::numeric_limits<double>::quiet_NaN();
        double sum = 0;
        for (int col = 0; col < cols; ++col) {
            const size_t off = ((size_t(expert) * rows + row) * (cols / 32) + col / 32) * 18;
            const uint16_t scale = uint16_t(w[off]) | (uint16_t(w[off + 1]) << 8);
            const int packed = w[off + 2 + col % 16];
            const int q = ((col % 32 < 16 ? packed : packed >> 4) & 15) - 8;
            sum += double(half_value(scale)) * q * x[size_t(b / group) * stride + col];
        }
        return sum;
    }
    double verify(const std::vector<float>& out, bool subset = false) const {
        const std::array<int, 7> sample{0, 1, rows / 7, rows / 3, rows / 2, rows - 2, rows - 1};
        double max_abs = 0;
        for (int b = 0; b < batch; ++b) {
            const int count = subset ? int(sample.size()) : rows;
            for (int i = 0; i < count; ++i) {
                const int row = subset ? sample[i] : i;
                if (row < 0 || row >= rows) continue;
                const double ref = reference(b, row);
                const float got = out[size_t(b) * rows + row];
                if (std::isnan(ref)) { expect(std::isnan(got), "invalid ID must produce NaN"); continue; }
                const double error = std::abs(got - ref);
                max_abs = std::max(max_abs, error);
                if (!std::isfinite(got) || error > 1e-3) {
                    throw std::runtime_error("FP32 reference mismatch b=" + std::to_string(b) +
                        " row=" + std::to_string(row) + " actual=" + std::to_string(got) +
                        " reference=" + std::to_string(ref));
                }
            }
        }
        return max_abs;
    }
};

void make_half_exact(Fixture& f, bool subnormal_scales = true) {
    constexpr uint16_t scales[]{0x2c00, 0xac08, 0x3400, 0xb100,
                                 0x0001, 0x0080, 0x0000, 0x8000, 0x3800};
    for (size_t b = 0; b < f.w.size() / 18; ++b) {
        uint16_t bits = scales[b % std::size(scales)];
        if (!subnormal_scales && bits == 0x0001) bits = 0x2400;
        if (!subnormal_scales && bits == 0x0080) bits = 0xa800;
        f.w[b * 18] = bits & 255; f.w[b * 18 + 1] = bits >> 8;
    }
    expect(g4::gpu::fast_q4_weights_exact_half(f.w.data(), f.w.size()), "exact-half fixture proof");
}

void launch256_edge_test() {
    Fixture f(19, 96, 3, 5, 2, 99, true, true);
    f.x[1] = std::numeric_limits<float>::quiet_NaN();
    Buffer w(f.w.size()), x(f.x.size() * 4), ids(12), y((19 * 3 + 2) * 4);
    check(hipMemcpy(w.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(x.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(ids.p, f.ids.data(), 12, hipMemcpyHostToDevice));
    std::vector<float> a(59, -12345.25f), b(59);
    check(hipMemcpy(y.p, a.data(), a.size() * 4, hipMemcpyHostToDevice));
    g4::gpu::fast_q4_matvec_variant(w.p, x.f(), y.f() + 1, 19, 96, 3,
        static_cast<int32_t*>(ids.p), 5, 99, 2, FastQ4Variant::packed4);
    check(hipMemcpy(a.data(), y.p, a.size() * 4, hipMemcpyDeviceToHost));
    g4::gpu::fast_q4_matvec_256(w.p, x.f(), y.f() + 1, 19, 96, 3,
        static_cast<int32_t*>(ids.p), 5, 99, 2);
    check(hipMemcpy(b.data(), y.p, b.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < a.size(); ++i)
        expect(std::isnan(a[i]) ? std::isnan(b[i]) : std::memcmp(&a[i], &b[i], 4) == 0,
            "launch256 invalid-ID/partial/nonfinite mismatch");
    expect(b.front() == -12345.25f && b.back() == -12345.25f, "launch256 guards");
    std::cout << "launch256_edge=PASS partial_rows=19 batch=3 group=2 padded_stride=99 invalid_ids=PASS nan=PASS\n";
}

void pair_tests() {
    for (const auto shape : {std::pair{19,96},std::pair{2816,8192},std::pair{262144,2816}}) {
        Fixture f(shape.first,shape.second,2,1,1,shape.second+3);
        Buffer w(f.w.size()),x(f.x.size()*4),y(size_t(f.rows)*2*4);
        check(hipMemcpy(w.p,f.w.data(),f.w.size(),hipMemcpyHostToDevice));
        check(hipMemcpy(x.p,f.x.data(),f.x.size()*4,hipMemcpyHostToDevice));
        std::vector<float> expected(size_t(f.rows)*2),actual(expected.size());
        hipStream_t stream{};check(hipStreamCreate(&stream));
        auto launch=[&](bool pair){
            if(pair)g4::gpu::fast_q4_matvec(w.p,x.f(),y.f(),f.rows,f.cols,2,nullptr,1,f.stride,1,stream);
            else g4::gpu::fast_q4_matvec_variant(w.p,x.f(),y.f(),f.rows,f.cols,2,nullptr,1,f.stride,1,FastQ4Variant::packed4,stream);
        };
        launch(false);check(hipStreamSynchronize(stream));
        check(hipMemcpy(expected.data(),y.p,expected.size()*4,hipMemcpyDeviceToHost));
        launch(true);check(hipStreamSynchronize(stream));
        check(hipMemcpy(actual.data(),y.p,actual.size()*4,hipMemcpyDeviceToHost));
        expect(std::memcmp(expected.data(),actual.data(),actual.size()*4)==0,"paired projection changed FP32 bits");
        f.verify(actual,true);
        hipEvent_t start{},stop{};check(hipEventCreate(&start));check(hipEventCreate(&stop));
        for(int i=0;i<20;++i){launch(false);launch(true);}
        for(bool pair:{false,true}){
            std::array<float,5> samples{};
            for(auto& ms:samples){check(hipEventRecord(start,stream));
                for(int i=0;i<10;++i)launch(pair);
                check(hipEventRecord(stop,stream));check(hipEventSynchronize(stop));
                check(hipEventElapsedTime(&ms,start,stop));ms/=10;
            }
            std::sort(samples.begin(),samples.end());
            std::cout<<"pair_projection rows="<<f.rows<<" cols="<<f.cols<<" paired="<<pair
                     <<" median_ms="<<samples[2]<<" bitwise=PASS\n"<<std::flush;
        }
        check(hipEventDestroy(start));check(hipEventDestroy(stop));check(hipStreamDestroy(stream));
    }
}

void host_tests() {
    expect(half_value(0x3c00) == 1.f && half_value(0xc000) == -2.f &&
           half_value(1) == std::ldexp(1.f, -24), "host binary16 oracle");
    for (unsigned bits = 0; bits < 65536; ++bits) {
        if (((bits >> 10) & 31) == 31) continue;
        __half_raw raw;
        raw.x = uint16_t(bits);
        const __half h = raw;
        expect(half_value(bits) == __half2float(h), "binary16 oracle disagrees with HIP host conversion");
    }
    // All calls below must reject before hipGetLastError or any kernel launch.
    const auto* w = reinterpret_cast<const void*>(uintptr_t(4096));
    const auto* x = reinterpret_cast<const float*>(uintptr_t(8192));
    auto* y = reinterpret_cast<float*>(uintptr_t(16384));
    int rejected = 0;
    const auto reject = [&](auto invoke) {
        try { invoke(); } catch (const std::invalid_argument&) { ++rejected; return; }
        throw std::runtime_error("invalid host arguments accepted");
    };
    using g4::gpu::fast_q4_matvec;
    reject([&] { fast_q4_matvec(nullptr, x, y, 1, 32); });
    reject([&] { fast_q4_matvec(w, nullptr, y, 1, 32); });
    reject([&] { fast_q4_matvec(w, x, nullptr, 1, 32); });
    reject([&] { fast_q4_matvec(w, x, y, 0, 32); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 31); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 0); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 0); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 65536); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 2, nullptr, 1, 31); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 2, nullptr, 1, 32, 0); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 1, nullptr, 0); });
    reject([&] { fast_q4_matvec(w, x, y, 1, 32, 2, nullptr, 1, SIZE_MAX); });
    reject([&] { fast_q4_matvec(reinterpret_cast<const void*>(uintptr_t(4097)), x, y, 1, 32); });
    reject([&] { fast_q4_matvec(w, reinterpret_cast<const float*>(uintptr_t(8193)), y, 1, 32); });
    reject([&] { fast_q4_matvec(w, x, y, INT32_MAX, 2147483616, 1,
                    reinterpret_cast<const int32_t*>(uintptr_t(32768)), INT32_MAX); });
    reject([&] { g4::gpu::fast_q4_matvec_variant(w, x, y, 1, 32, 1, nullptr, 1,
                    0, 1, static_cast<FastQ4Variant>(99)); });
    std::cout << "host_validation=PASS cases=" << rejected
              << " finite_half_oracle_cases=63488\n";
    std::array<unsigned char, 18> block{};
    expect(g4::gpu::fast_q4_weights_exact_half(block.data(), block.size()), "zero scale proof");
    for (uint16_t bad : {uint16_t(0x3c01), uint16_t(0x7bff), uint16_t(0x7c00), uint16_t(0x7e01)}) {
        block[0] = bad & 255; block[1] = bad >> 8;
        expect(!g4::gpu::fast_q4_weights_exact_half(block.data(), block.size()), "bad scale proof accepted");
    }
    expect(!g4::gpu::fast_q4_weights_exact_half(nullptr, 18) &&
           !g4::gpu::fast_q4_weights_exact_half(block.data(), 17), "invalid proof span accepted");
    Fixture exact(3, 96, 2, 1, 1, 96);
    make_half_exact(exact);
    std::cout << "host_exact_weight_gate=PASS\n";
}

void device_fdot2_test(Fixture f, bool unsafe_x = false) {
    make_half_exact(f);
    if (unsafe_x) {
        f.x[0] = 100000.f; // finite input outside binary16 range
        if (f.x.size() > size_t(f.cols)) f.x[f.cols] = 0x1p-100f;
    }
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dy(size_t(f.batch) * f.rows * 4),
           di(f.ids.size() * 4), ws(g4::gpu::fast_q4_fdot2_workspace_bytes(f.cols, f.batch, f.stride, f.group));
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(di.p, f.ids.data(), f.ids.size() * 4, hipMemcpyHostToDevice));
    const auto* ids = f.routed ? static_cast<const int32_t*>(di.p) : nullptr;
    std::vector<float> got(size_t(f.batch) * f.rows), baseline(got.size());
    g4::gpu::fast_q4_matvec(dw.p, dx.f(), dy.f(), f.rows, f.cols, f.batch, ids,
        f.experts, f.stride, f.group);
    check(hipMemcpy(baseline.data(), dy.p, baseline.size() * 4, hipMemcpyDeviceToHost));
    double max_abs = 0;
    int fallback_count = -1;
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 0)
            g4::gpu::fast_q4_fdot2_matvec(dw.p, dx.f(), dy.f(), f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group, false, nullptr, 0);
        else if (mode == 1)
            g4::gpu::fast_q4_fdot2_matvec(dw.p, dx.f(), dy.f(), f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group, true, ws.p,
                g4::gpu::fast_q4_fdot2_workspace_bytes(f.cols, f.batch, f.stride, f.group));
        else
            g4::gpu::fast_q4_fdot2_prepared(dw.p, dx.f(), dy.f(), f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group, true, ws.p,
                g4::gpu::fast_q4_fdot2_workspace_bytes(f.cols, f.batch, f.stride, f.group));
        check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
        if (mode == 1) {
            const int groups = f.stride ? (f.batch - 1) / f.group + 1 : 1;
            std::vector<uint32_t> flags(groups);
            check(hipMemcpy(flags.data(), static_cast<unsigned char*>(ws.p) +
                size_t(groups) * f.cols * 4, groups * 4, hipMemcpyDeviceToHost));
            fallback_count = std::count_if(flags.begin(), flags.end(), [](uint32_t flag) {return flag != 0;});
            if (!unsafe_x) expect(fallback_count == 0, "fdot2 test did not exercise dot2");
        }
        if (unsafe_x || mode == 0) {
            // The exact fallback should match the existing FP32 implementation,
            // even where an extreme input makes its absolute CPU error larger.
            for (size_t i = 0; i < got.size(); ++i)
                expect((std::isnan(baseline[i]) && std::isnan(got[i])) ||
                       got[i] == baseline[i], "fdot2 fallback mismatch");
        } else max_abs = std::max(max_abs, f.verify(got));
    }
    std::cout << "fdot2_reference=PASS rows=" << f.rows << " cols=" << f.cols
        << " batch=" << f.batch << " group=" << f.group << " unsafe_x=" << unsafe_x
        << " fallback_groups=" << fallback_count << " max_abs_error=" << max_abs << '\n';
}

void device_test(const Fixture& f) {
    Buffer dw(f.w.size() + 2), dx(f.x.size() * 4 + 4),
           dy((size_t(f.batch) * f.rows + 2) * 4), di(f.ids.size() * 4);
    // Deliberately use two-byte-aligned weights and four-byte-aligned X.
    auto* wp = static_cast<unsigned char*>(dw.p) + 2;
    auto* xp = dx.f() + 1;
    check(hipMemcpy(wp, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(xp, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(di.p, f.ids.data(), f.ids.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> result(size_t(f.batch) * f.rows + 2);
    double max_abs = 0;
    for (size_t choice = 0; choice <= variants.size(); ++choice) {
        std::fill(result.begin(), result.end(), -12345.25f);
        check(hipMemcpy(dy.p, result.data(), result.size() * 4, hipMemcpyHostToDevice));
        const auto* ids = f.routed ? static_cast<const int32_t*>(di.p) : nullptr;
        if (choice == variants.size())
            g4::gpu::fast_q4_matvec(wp, xp, dy.f() + 1, f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group);
        else
            g4::gpu::fast_q4_matvec_variant(wp, xp, dy.f() + 1, f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group, variants[choice]);
        check(hipMemcpy(result.data(), dy.p, result.size() * 4, hipMemcpyDeviceToHost));
        expect(result.front() == -12345.25f && result.back() == -12345.25f, "output guard overwritten");
        max_abs = std::max(max_abs,
            f.verify(std::vector<float>(result.begin() + 1, result.end() - 1)));
    }
    std::cout << "gpu_reference=PASS rows=" << f.rows << " cols=" << f.cols
              << " batch=" << f.batch << " group=" << f.group
              << " stride=" << f.stride << " routed=" << f.routed
              << " variants=3 default_dispatch=PASS max_abs_error=" << max_abs << '\n';
}

void device_multi_test(std::array<int, 3> rows, int count, int cols, int batch, size_t stride) {
    const int total = rows[0] + rows[1] + (count == 3 ? rows[2] : 0);
    Fixture f(total, cols, batch, 1, 1, stride);
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dy((size_t(total) * batch + 2) * 4);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> baseline(size_t(total) * batch + 2, -12345.25f), got(baseline.size());
    check(hipMemcpy(dy.p, baseline.data(), baseline.size() * 4, hipMemcpyHostToDevice));
    std::array<g4::gpu::FastQ4Projection, 3> plan{};
    size_t byte_offset = 0, output_offset = 1;
    for (int p = 0; p < count; ++p) {
        plan[p] = {static_cast<unsigned char*>(dw.p) + byte_offset, dy.f() + output_offset, rows[p]};
        g4::gpu::fast_q4_matvec(plan[p].weights, dx.f(), plan[p].output,
            rows[p], cols, batch, nullptr, 1, stride);
        byte_offset += size_t(rows[p]) * (cols / 32) * 18;
        output_offset += size_t(rows[p]) * batch;
    }
    check(hipMemcpy(baseline.data(), dy.p, baseline.size() * 4, hipMemcpyDeviceToHost));
    g4::gpu::fast_q4_multi_project(plan.data(), count, dx.f(), cols, batch, stride);
    check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
    expect(got.front() == -12345.25f && got.back() == -12345.25f, "multi projection output guard");
    size_t base = 1; int source_row = 0; double max_abs = 0;
    for (int p = 0; p < count; ++p) {
        for (int b = 0; b < batch; ++b)
            for (int r = 0; r < rows[p]; ++r) {
                const size_t index = base + size_t(b) * rows[p] + r;
                expect(got[index] == baseline[index], "multi projection packed4 equality");
                const double error = std::abs(got[index] - f.reference(b, source_row + r));
                max_abs = std::max(max_abs, error);
                expect(std::isfinite(got[index]) && error <= 1e-3, "multi projection CPU reference");
            }
        base += size_t(rows[p]) * batch; source_row += rows[p];
    }
    std::cout << "multi_projection=PASS count=" << count << " rows=" << rows[0] << ',' << rows[1]
        << ',' << (count == 3 ? rows[2] : 0) << " cols=" << cols << " batch=" << batch
        << " stride=" << stride << " packed4_max_abs=0 cpu_max_abs=" << max_abs << '\n';
}

// Same equation as src/kernels.hip elt(op=3); independent dispatch/reference.
__global__ void reference_gelu_gate(const float* gate, const float* up, float* out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = gate[i];
        out[i] = 0.5f * a * (1 + tanhf(0.7978845608028654f *
            (a + 0.044715f * a * a * a))) * up[i];
    }
}
void device_gate_up_test(int rows, int cols, int batch, size_t stride) {
    Fixture f(rows * 2, cols, batch, 1, 1, stride);
    for (float& value : f.x) value *= 0.25f;
    const size_t n = size_t(rows) * batch, wb = size_t(rows) * (cols / 32) * 18;
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dg(n * 4), du(n * 4), dy((n + 2) * 4);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    const void* up = static_cast<unsigned char*>(dw.p) + wb;
    std::vector<float> got(n + 2, -12345.25f), baseline(n);
    check(hipMemcpy(dy.p, got.data(), got.size() * 4, hipMemcpyHostToDevice));
    g4::gpu::fast_q4_matvec(dw.p, dx.f(), dg.f(), rows, cols, batch, nullptr, 1, stride);
    g4::gpu::fast_q4_matvec(up, dx.f(), du.f(), rows, cols, batch, nullptr, 1, stride);
    reference_gelu_gate<<<(n + 255) / 256, 256>>>(dg.f(), du.f(), dy.f() + 1, n);
    check(hipGetLastError());
    check(hipMemcpy(baseline.data(), dy.f() + 1, n * 4, hipMemcpyDeviceToHost));
    g4::gpu::fast_q4_gate_up(dw.p, up, dx.f(), dy.f() + 1, rows, cols, batch, stride);
    check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
    expect(got.front() == -12345.25f && got.back() == -12345.25f, "gate_up output guard");
    double max_abs = 0, cpu_max = 0;
    for (int b = 0; b < batch; ++b)
        for (int r = 0; r < rows; ++r) {
            const size_t i = size_t(b) * rows + r;
            const float a = float(f.reference(b, r)), u = float(f.reference(b, r + rows));
            const float ref = 0.5f * a * (1 + std::tanh(0.7978845608028654f *
                (a + 0.044715f * a * a * a))) * u;
            const double error = std::abs(double(got[i + 1]) - baseline[i]);
            max_abs = std::max(max_abs, error);
            cpu_max = std::max(cpu_max, std::abs(double(got[i + 1]) - ref));
            expect(std::isfinite(got[i + 1]) && error <= 1e-3 &&
                std::abs(double(got[i + 1]) - ref) <= 1e-3, "gate_up numerical mismatch");
        }
    std::cout << "gate_up_fusion=PASS rows=" << rows << " cols=" << cols << " batch=" << batch
        << " stride=" << stride << " packed4_gelu_max_abs=" << max_abs << " cpu_max_abs=" << cpu_max << '\n';
}

void fusion_tests() {
    device_multi_test({5,19,7},3,96,2,99);
    device_multi_test({4096,2048,2048},3,2816,2,2816);
    device_multi_test({8192,1024,0},2,2816,2,2816);
    device_gate_up_test(19,96,2,99);
    device_gate_up_test(2112,2816,2,2816);
    device_multi_test({5, 19, 7}, 3, 96, 3, 99);
    device_multi_test({17, 3, 0}, 2, 704, 4, 0);
    device_multi_test({4096, 2048, 2048}, 3, 2816, 1, 2816);
    device_multi_test({8192, 1024, 0}, 2, 2816, 1, 2816);
    device_multi_test({2112, 2112, 0}, 2, 2816, 4, 2816);
    device_gate_up_test(17, 96, 3, 99);
    device_gate_up_test(19, 704, 3, 0);
    device_gate_up_test(2112, 2816, 1, 2816);
    device_gate_up_test(2112, 2816, 4, 2816);
}

void device_repack_test(const Fixture& f) {
    const size_t bytes = g4::gpu::fast_q4_repack_bytes(f.rows, f.cols, f.experts);
    Buffer dw(f.w.size()), dr(bytes), dx(f.x.size() * 4), dy(size_t(f.rows) * f.batch * 4),
           di(f.ids.size() * 4);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(di.p, f.ids.data(), f.ids.size() * 4, hipMemcpyHostToDevice));
    g4::gpu::fast_q4_repack(dw.p, dr.p, bytes, f.rows, f.cols, f.experts);
    std::vector<unsigned char> packed(bytes);
    check(hipMemcpy(packed.data(), dr.p, bytes, hipMemcpyDeviceToHost));
    const size_t tiles = (size_t(f.rows) + 15) / 16, nb = f.cols / 32;
    const size_t count = tiles * f.experts * nb * 16;
    const size_t scales = (count * 16 + 255) & ~size_t(255);
    // Reconstruct every original block, including arbitrary signed/zero/half
    // subnormal scales and all original nibble bits. Also check padded rows.
    for (int e = 0; e < f.experts; ++e)
        for (size_t row = 0; row < tiles * 16; ++row)
            for (size_t qb = 0; qb < nb; ++qb) {
                const size_t tile_block = ((size_t(e) * tiles + row / 16) * nb + qb);
                const size_t index = tile_block * 16 + row % 16;
                const size_t source = ((size_t(e) * f.rows + row) * nb + qb) * 18;
                for (int j = 0; j < 2; ++j)
                    expect(packed[scales + index * 2 + j] ==
                        (row < size_t(f.rows) ? f.w[source + j] : 0), "repack scale bit preservation");
                for (int j = 0; j < 16; ++j) {
                    const size_t dest = (tile_block * 64 + size_t(j / 4) * 16 + row % 16) * 4 + j % 4;
                    expect(packed[dest] == (row < size_t(f.rows) ? f.w[source + 2 + j] : 0),
                        "repack nibble bit preservation");
                }
            }
    const auto* ids = f.routed ? static_cast<const int32_t*>(di.p) : nullptr;
    std::vector<float> baseline(size_t(f.rows) * f.batch), got(baseline.size());
    g4::gpu::fast_q4_matvec(dw.p, dx.f(), dy.f(), f.rows, f.cols, f.batch, ids,
        f.experts, f.stride, f.group);
    check(hipMemcpy(baseline.data(), dy.p, baseline.size() * 4, hipMemcpyDeviceToHost));
    double max_cpu = 0, max_packed = 0;
    for (int candidate = 0; candidate < 4; ++candidate) {
        if (candidate == 3)
            g4::gpu::fast_q4_block32(dw.p, dx.f(), dy.f(), f.rows, f.cols, f.batch,
                ids, f.experts, f.stride, f.group);
        else
            g4::gpu::fast_q4_repacked_matvec(dr.p, bytes, dx.f(), dy.f(), f.rows, f.cols,
                f.batch, ids, f.experts, f.stride, f.group,
                static_cast<g4::gpu::FastQ4RepackVariant>(candidate));
        check(hipMemcpy(got.data(), dy.p, got.size() * 4, hipMemcpyDeviceToHost));
        max_cpu = std::max(max_cpu, f.verify(got));
        for (size_t i = 0; i < got.size(); ++i) {
            if (std::isnan(baseline[i])) { expect(std::isnan(got[i]), "repack invalid IDs"); continue; }
            const double error = std::abs(double(got[i]) - baseline[i]);
            max_packed = std::max(max_packed, error);
            expect(std::isfinite(got[i]) && error <= 1e-3, "repack packed4 comparison");
        }
    }
    std::cout << "repack=PASS rows=" << f.rows << " cols=" << f.cols << " batch=" << f.batch
        << " experts=" << f.experts << " group=" << f.group << " stride=" << f.stride
        << " byte_preservation=PASS repack_variants=3 block32=PASS cpu_max_abs=" << max_cpu
        << " packed4_max_abs=" << max_packed << '\n';
}
void repack_tests() {
    for (int cols : {32, 96, 704, 2816, 8192}) {
        device_repack_test(Fixture(19, cols, 17, 5, 8, cols + 3, true, true));
        device_repack_test(Fixture(17, cols, 3, 1, 1, 0));
    }
    device_repack_test(Fixture(4096, 2816, 1, 1, 1, 2816));
    device_repack_test(Fixture(2816, 8192, 1, 1, 1, 8192));
    device_repack_test(Fixture(1408, 2816, 8, 9, 8, 2816, true));
    device_repack_test(Fixture(2816, 704, 8, 9, 1, 704, true));
}

__global__ void reference_router_mv(const float* w, const float* x, float* y,
                                    int rows, int cols, size_t stride) {
    const int tid = threadIdx.x, row = blockIdx.x, b = blockIdx.y;
    float v = 0;
    for (int j = tid; j < cols; j += 256) v += x[size_t(b) * stride + j] * w[size_t(row) * cols + j];
    __shared__ float s[256];
    s[tid] = v; __syncthreads();
    for (int n = 128; n; n /= 2) {
        if (tid < n) s[tid] += s[tid + n];
        __syncthreads();
    }
    if (!tid) y[size_t(b) * rows + row] = s[0];
}
void device_down_router_test(int rows, int cols, int rr, int rc, int batch,
                              size_t ds, size_t rs, bool nonfinite = false,
                              bool timing = false) {
    Fixture f(rows, cols, batch, 1, 1, ds);
    std::vector<float> rw(size_t(rr) * rc), rx(size_t(batch - 1) * rs + rc);
    uint32_t seed = 0x9185ab31;
    for (float& v : rw) v = float(int(next(seed) % 1001) - 500) / 1024.f;
    for (float& v : rx) v = float(int(next(seed) % 2001) - 1000) / 1009.f;
    if (nonfinite) {
        f.x[0] = std::numeric_limits<float>::quiet_NaN();
        rw[0] = std::numeric_limits<float>::quiet_NaN();
        if (rr > 1) rw[size_t(rc)] = std::numeric_limits<float>::infinity();
        if (rr > 2) { rw[size_t(rc) * 2] = std::numeric_limits<float>::infinity();
            if (rc > 256) rw[size_t(rc) * 2 + 256] = -std::numeric_limits<float>::infinity(); }
    }
    Buffer dw(f.w.size()), dx(f.x.size() * 4), dy((size_t(rows) * batch + 2) * 4),
           drw(rw.size() * 4), drx(rx.size() * 4), dry((size_t(rr) * batch + 2) * 4);
    check(hipMemcpy(dw.p, f.w.data(), f.w.size(), hipMemcpyHostToDevice));
    check(hipMemcpy(dx.p, f.x.data(), f.x.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(drw.p, rw.data(), rw.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(drx.p, rx.data(), rx.size() * 4, hipMemcpyHostToDevice));
    std::vector<float> by(size_t(rows) * batch + 2, -12345.25f),
        br(size_t(rr) * batch + 2, -12345.25f), gy(by.size()), gr(br.size());
    check(hipMemcpy(dy.p, by.data(), by.size() * 4, hipMemcpyHostToDevice));
    check(hipMemcpy(dry.p, br.data(), br.size() * 4, hipMemcpyHostToDevice));
    g4::gpu::fast_q4_matvec_variant(dw.p, dx.f(), dy.f() + 1, rows, cols, batch,
        nullptr, 1, ds, 1, FastQ4Variant::packed4);
    reference_router_mv<<<dim3(rr, batch), 256>>>(drw.f(), drx.f(), dry.f() + 1, rr, rc, rs);
    check(hipGetLastError());
    check(hipMemcpy(by.data(), dy.p, by.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(br.data(), dry.p, br.size() * 4, hipMemcpyDeviceToHost));
    g4::gpu::fast_q4_down_router(dw.p, dx.f(), dy.f() + 1, rows, cols,
        drw.f(), drx.f(), dry.f() + 1, rr, rc, batch, ds, rs);
    check(hipMemcpy(gy.data(), dy.p, gy.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(gr.data(), dry.p, gr.size() * 4, hipMemcpyDeviceToHost));
    const auto equal = [](float a, float b) {
        return std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, sizeof(float)) == 0;
    };
    for (size_t i = 0; i < gy.size(); ++i) expect(equal(by[i], gy[i]), "mixed Q4 bitwise/reference classification");
    for (size_t i = 0; i < gr.size(); ++i) expect(equal(br[i], gr[i]), "mixed F32 bitwise/reference classification");
    g4::gpu::fast_q4_down_router_ordered(dw.p, dx.f(), dy.f() + 1, rows, cols,
        drw.f(), drx.f(), dry.f() + 1, rr, rc, batch, ds, rs);
    check(hipMemcpy(gy.data(), dy.p, gy.size() * 4, hipMemcpyDeviceToHost));
    check(hipMemcpy(gr.data(), dry.p, gr.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < gy.size(); ++i) expect(equal(by[i], gy[i]), "ordered mixed Q4 bitwise/reference classification");
    for (size_t i = 0; i < gr.size(); ++i) expect(equal(br[i], gr[i]), "ordered mixed F32 bitwise/reference classification");
    double dq_error = 0, fr_error = 0;
    if (!nonfinite) {
        dq_error = f.verify(std::vector<float>(gy.begin() + 1, gy.end() - 1));
        for (int b = 0; b < batch; ++b)
            for (int r = 0; r < rr; ++r) {
                double ref = 0;
                for (int j = 0; j < rc; ++j) ref += double(rx[size_t(b) * rs + j]) * rw[size_t(r) * rc + j];
                const double error = std::abs(gr[1 + size_t(b) * rr + r] - ref);
                fr_error = std::max(fr_error, error);
                expect(error <= 1e-3, "mixed F32 CPU reference");
            }
    }
    std::cout << "down_router=PASS down_rows=" << rows << " down_cols=" << cols
        << " router_rows=" << rr << " router_cols=" << rc << " batch=" << batch
        << " down_stride=" << ds << " router_stride=" << rs << " nonfinite=" << nonfinite
        << " baseline_max_abs=0 ordered_tree=PASS cpu_q4_max_abs=" << dq_error << " cpu_f32_max_abs=" << fr_error << '\n';
    if (!timing) return;
    expect(ds == size_t(cols) && rs == size_t(rc), "timed native baseline requires contiguous X");
    // Compare against the actual existing F32 batch entry point, not merely
    // the copied tree above, before capturing the timing graph.
    g4::gpu::f32_matvec_batch(drw.f(), drx.f(), dry.f() + 1, rr, rc, batch);
    check(hipMemcpy(gr.data(), dry.p, gr.size() * 4, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < gr.size(); ++i) expect(equal(br[i], gr[i]), "existing F32 mv bitwise comparison");
    hipStream_t stream{}; hipEvent_t start{}, stop{};
    std::array<hipGraph_t, 3> graphs{};
    std::array<hipGraphExec_t, 3> exec{};
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    const auto launch = [&](int fused) {
        if (fused == 2) g4::gpu::fast_q4_down_router_ordered(dw.p, dx.f(), dy.f() + 1,
            rows, cols, drw.f(), drx.f(), dry.f() + 1, rr, rc, batch, ds, rs, stream);
        else if (fused == 1) g4::gpu::fast_q4_down_router(dw.p, dx.f(), dy.f() + 1,
            rows, cols, drw.f(), drx.f(), dry.f() + 1, rr, rc, batch, ds, rs, stream);
        else {
            g4::gpu::fast_q4_matvec_variant(dw.p, dx.f(), dy.f() + 1, rows, cols,
                batch, nullptr, 1, ds, 1, FastQ4Variant::packed4, stream);
            g4::gpu::f32_matvec_batch(drw.f(), drx.f(), dry.f() + 1, rr, rc, batch, stream);
        }
    };
    for (int mode = 0; mode < 3; ++mode) {
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        launch(mode);
        check(hipStreamEndCapture(stream, &graphs[mode]));
        check(hipGraphInstantiate(&exec[mode], graphs[mode], nullptr, nullptr, 0));
    }
    float elapsed = 0; int warmed = 0;
    check(hipEventRecord(start, stream));
    do {
        for (int mode = 0; mode < 3; ++mode)
            for (int i = 0; i < 100; ++i) check(hipGraphLaunch(exec[mode], stream));
        warmed += 100;
        check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
        check(hipEventElapsedTime(&elapsed, start, stop));
    } while (warmed < 500 || elapsed < 100);
    std::array<std::array<double, 5>, 3> samples{};
    for (int trial = 0; trial < 5; ++trial)
        for (int order = 0; order < 3; ++order) {
            const int mode = (trial + order) % 3;
            check(hipEventRecord(start, stream));
            for (int i = 0; i < 30; ++i) check(hipGraphLaunch(exec[mode], stream));
            check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
            float ms = 0; check(hipEventElapsedTime(&ms, start, stop));
            expect(ms > 0 && std::isfinite(ms), "mixed event timing");
            samples[mode][trial] = double(ms) / 30;
        }
    auto base = samples[0]; std::sort(base.begin(), base.end());
    auto old_mixed = samples[1]; std::sort(old_mixed.begin(), old_mixed.end());
    for (int mode = 0; mode < 3; ++mode) {
        auto sorted = samples[mode]; std::sort(sorted.begin(), sorted.end());
        std::cout << "{\"kind\":\"synthetic_down_router\",\"backend\":\""
            << (mode == 2 ? "fused_ordered_wave" : mode == 1 ? "fused_original_tree" :
                "separate_packed4_native_f32_mv") << "\",\"batch\":" << batch
            << ",\"down_rows\":" << rows << ",\"down_cols\":" << cols << ",\"router_rows\":" << rr
            << ",\"router_cols\":" << rc << ",\"iterations\":30,\"trials\":5,\"warmup_iterations\":" << warmed
            << ",\"median_ms\":" << sorted[2] << ",\"speedup\":" << base[2] / sorted[2]
            << ",\"speedup_over_old_mixed\":" << old_mixed[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0]
            << ",\"bitwise_finite_reference\":\"PASS\",\"nonfinite_classification\":\"PASS\""
            << ",\"actual_native_f32_baseline\":\"PASS\",\"timing\":\"hip_gpu_events_graph\""
            << ",\"cache_policy\":\"same_weights_repeated\",\"model_speed_claim\":false,\"samples_ms\":[";
        for (int i = 0; i < 5; ++i) std::cout << (i ? "," : "") << samples[mode][i];
        std::cout << "]}\n" << std::flush;
    }
    for (auto e : exec) check(hipGraphExecDestroy(e));
    for (auto g : graphs) check(hipGraphDestroy(g));
    check(hipEventDestroy(start)); check(hipEventDestroy(stop)); check(hipStreamDestroy(stream));
}
void down_router_tests() {
    device_down_router_test(19, 96, 7, 259, 3, 99, 262);
    device_down_router_test(17, 704, 3, 2816, 4, 0, 0);
    device_down_router_test(2816, 2112, 128, 2816, 1, 2112, 2816, false, true);
    device_down_router_test(2816, 2112, 128, 2816, 4, 2112, 2816, false, true);
    device_down_router_test(19, 96, 7, 2816, 3, 99, 2819, true);
}

#ifndef G4_FAST_LINEAR_FIXTURE_ONLY
void dag_fusion_test(bool actual, bool nonfinite = false) {
    const int h = actual ? 2816 : 96, dense_h = actual ? 2112 : 96;
    const int down_rows = actual ? 2816 : 19, hidden = actual ? 704 : 17;
    const int experts = actual ? 128 : 9, selected = 8, rr = 128;
    Fixture gate(2 * dense_h, h, 1), down(down_rows, dense_h, 1);
    Fixture expert(2 * hidden, h, selected, experts, selected, 0, true, nonfinite);
    for (float& x : gate.x) x *= .025f;
    for (float& x : expert.x) x *= .025f;
    std::vector<float> rw(size_t(rr) * h), rx(h);
    uint32_t seed = 0xa31b9851;
    for (float& x : rw) x = float(int(next(seed) % 1001) - 500) / 2048.f;
    for (float& x : rx) x = float(int(next(seed) % 2001) - 1000) / 1009.f;
    if (nonfinite) {
        gate.x[0] = std::numeric_limits<float>::quiet_NaN();
        expert.x[1] = std::numeric_limits<float>::infinity();
        rw[0] = std::numeric_limits<float>::quiet_NaN();
        rw[h] = std::numeric_limits<float>::infinity();
    }
    Buffer wg(gate.w.size()), wd(down.w.size()), we(expert.w.size()),
        xg(h * 4), xe(h * 4), wr(rw.size() * 4), xr(h * 4), ids(selected * 4), route(selected * 4),
        yg((dense_h + 2) * 4), yr((rr + 2) * 4), yd((down_rows + 2) * 4), ye((selected * hidden + 2) * 4);
    const auto upload = [](void* dest, const void* src, size_t bytes) {
        check(hipMemcpy(dest, src, bytes, hipMemcpyHostToDevice));
    };
    upload(wg.p, gate.w.data(), gate.w.size()); upload(wd.p, down.w.data(), down.w.size());
    upload(we.p, expert.w.data(), expert.w.size()); upload(xg.p, gate.x.data(), h * 4);
    upload(xe.p, expert.x.data(), h * 4); upload(wr.p, rw.data(), rw.size() * 4);
    upload(xr.p, rx.data(), h * 4); upload(ids.p, expert.ids.data(), selected * 4);
    const void* up = static_cast<unsigned char*>(wg.p) + size_t(dense_h) * (h / 32) * 18;
    const int counts[]{dense_h, rr, down_rows, selected * hidden};
    Buffer* outs[]{&yg, &yr, &yd, &ye};
    std::array<std::vector<float>, 4> reference, got;
    for (int j = 0; j < 4; ++j) {
        reference[j].assign(counts[j] + 2, -12345.25f); got[j].resize(counts[j] + 2);
        upload(outs[j]->p, reference[j].data(), reference[j].size() * 4);
    }
    hipStream_t stream{}; check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    const auto launch = [&](bool fused, bool top8) {
        if (fused) {
            g4::gpu::fast_q4_gate_up_router(wg.p, up, xg.f(), yg.f() + 1, dense_h, h,
                wr.f(), xr.f(), yr.f() + 1, rr, h, stream);
        } else {
            g4::gpu::fast_q4_gate_up(wg.p, up, xg.f(), yg.f() + 1, dense_h, h, 1, 0, stream);
            g4::gpu::fast_q4_down_router_ordered(wd.p, yg.f() + 1, yd.f() + 1,
                down_rows, dense_h, wr.f(), xr.f(), yr.f() + 1, rr, h, 1, 0, 0, stream);
        }
        if (top8) g4::gpu::top8_batch_sort_candidate(yr.f() + 1, rr,
            static_cast<int32_t*>(ids.p), route.f(), 1, 1, stream);
        if (fused) g4::gpu::fast_q4_dense_down_expert_gate_up(wd.p, yg.f() + 1, yd.f() + 1,
            down_rows, dense_h, we.p, xe.f(), static_cast<int32_t*>(ids.p), ye.f() + 1,
            experts, selected, hidden, h, stream);
        else g4::gpu::decode_q4_expert_gate_up(we.p, xe.f(), static_cast<int32_t*>(ids.p),
            ye.f() + 1, experts, selected, hidden, h, stream);
    };
    const auto snapshot = [&](std::array<std::vector<float>, 4>& dest) {
        check(hipStreamSynchronize(stream));
        for (int j = 0; j < 4; ++j)
            check(hipMemcpy(dest[j].data(), outs[j]->p, dest[j].size() * 4, hipMemcpyDeviceToHost));
    };
    const auto compare = [&]() {
        for (int j = 0; j < 4; ++j)
            for (size_t i = 0; i < got[j].size(); ++i) {
                const float a = reference[j][i], b = got[j][i];
                if (!(std::isnan(a) ? std::isnan(b) : std::memcmp(&a, &b, 4) == 0))
                    throw std::runtime_error("DAG bitwise mismatch output=" + std::to_string(j) +
                        " index=" + std::to_string(i));
            }
    };
    // Independent production entry points validate every output, not sampled rows.
    g4::gpu::fast_q4_gate_up(wg.p, up, xg.f(), yg.f() + 1, dense_h, h, 1, 0, stream);
    g4::gpu::fast_q4_matvec_variant(wd.p, yg.f() + 1, yd.f() + 1, down_rows, dense_h,
        1, nullptr, 1, 0, 1, FastQ4Variant::packed4, stream);
    g4::gpu::f32_matvec_batch(wr.f(), xr.f(), yr.f() + 1, rr, h, 1, stream);
    g4::gpu::decode_q4_expert_gate_up(we.p, xe.f(), static_cast<int32_t*>(ids.p),
        ye.f() + 1, experts, selected, hidden, h, stream);
    snapshot(reference); launch(true, false); snapshot(got); compare();
    for (int j = 0; j < 4; ++j) expect(got[j].front() == -12345.25f &&
        got[j].back() == -12345.25f, "DAG output guard");
    std::cout << "dag_fusion=PASS actual_shapes=" << actual << " nonfinite_invalid_ids=" << nonfinite
        << " all_four_outputs_bitwise_finite=PASS nan_classification=PASS guards=PASS\n" << std::flush;
    if (!actual || nonfinite) { check(hipStreamDestroy(stream)); return; }
    std::array<int32_t, 8> before_ids{}, after_ids{};
    std::array<float, 8> before_routes{}, after_routes{};
    launch(false, true); snapshot(reference);
    check(hipMemcpy(before_ids.data(), ids.p, 32, hipMemcpyDeviceToHost));
    check(hipMemcpy(before_routes.data(), route.p, 32, hipMemcpyDeviceToHost));
    launch(true, true); snapshot(got); compare();
    check(hipMemcpy(after_ids.data(), ids.p, 32, hipMemcpyDeviceToHost));
    check(hipMemcpy(after_routes.data(), route.p, 32, hipMemcpyDeviceToHost));
    expect(std::memcmp(before_ids.data(), after_ids.data(), 32) == 0 &&
        std::memcmp(before_routes.data(), after_routes.data(), 32) == 0, "DAG top8 bitwise");
    std::cout << "dag_chain_top8_bitwise=PASS\n" << std::flush;
    hipEvent_t start{}, stop{}; check(hipEventCreate(&start)); check(hipEventCreate(&stop));
    std::array<hipGraph_t, 2> graphs{}; std::array<hipGraphExec_t, 2> exec{};
    for (int mode = 0; mode < 2; ++mode) {
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal)); launch(mode, true);
        check(hipStreamEndCapture(stream, &graphs[mode]));
        check(hipGraphInstantiate(&exec[mode], graphs[mode], nullptr, nullptr, 0));
    }
    float elapsed = 0; int warmed = 0;
    check(hipEventRecord(start, stream));
    do {
        for (int mode = 0; mode < 2; ++mode)
            for (int i = 0; i < 100; ++i) check(hipGraphLaunch(exec[mode], stream));
        warmed += 100; check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
        check(hipEventElapsedTime(&elapsed, start, stop));
    } while (warmed < 500 || elapsed < 100);
    std::array<std::array<double, 5>, 2> samples{};
    for (int trial = 0; trial < 5; ++trial)
        for (int order = 0; order < 2; ++order) {
            const int mode = (trial + order) % 2;
            check(hipEventRecord(start, stream));
            for (int i = 0; i < 30; ++i) check(hipGraphLaunch(exec[mode], stream));
            check(hipEventRecord(stop, stream)); check(hipEventSynchronize(stop));
            float ms = 0; check(hipEventElapsedTime(&ms, start, stop));
            samples[mode][trial] = double(ms) / 30;
        }
    auto base = samples[0]; std::sort(base.begin(), base.end());
    for (int mode = 0; mode < 2; ++mode) {
        auto sorted = samples[mode]; std::sort(sorted.begin(), sorted.end());
        std::cout << "{\"kind\":\"synthetic_c1_dag_chain\",\"backend\":\""
            << (mode ? "gate_router_then_down_expert" : "gate_then_down_router_then_expert")
            << "\",\"includes_actual_top8\":true,\"iterations\":30,\"trials\":5,\"warmup_iterations\":" << warmed
            << ",\"median_ms\":" << sorted[2] << ",\"speedup\":" << base[2] / sorted[2]
            << ",\"sample_max_over_min\":" << sorted[4] / sorted[0]
            << ",\"timing\":\"hip_gpu_events_graph\",\"cache_policy\":\"same_weights_repeated\""
            << ",\"all_outputs_bitwise\":\"PASS\",\"model_speed_claim\":false,\"samples_ms\":[";
        for (int i = 0; i < 5; ++i) std::cout << (i ? "," : "") << samples[mode][i];
        std::cout << "]}\n" << std::flush;
    }
    for (auto e : exec) check(hipGraphExecDestroy(e));
    for (auto g : graphs) check(hipGraphDestroy(g));
    check(hipEventDestroy(start)); check(hipEventDestroy(stop)); check(hipStreamDestroy(stream));
}
#endif

} // namespace fast_test

#ifndef G4_FAST_LINEAR_FIXTURE_ONLY
int main(int argc, char** argv) {
    try {
        if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--host-only") != 0 &&
                        std::strcmp(argv[1], "--fusion-only") != 0 &&
                        std::strcmp(argv[1], "--pair-only") != 0 &&
                        std::strcmp(argv[1], "--dag-only") != 0 &&
                        std::strcmp(argv[1], "--down-router-only") != 0 &&
                        std::strcmp(argv[1], "--repack-only") != 0))
            throw std::invalid_argument("Usage: fast_linear_test [--host-only|--fusion-only|--repack-only|--down-router-only|--dag-only]");
        fast_test::host_tests();
        if (argc == 2 && std::strcmp(argv[1], "--host-only") == 0) {
            std::cout << "gpu_correctness=NOT_RUN gpu_performance=NOT_RUN\n";
            return 0;
        }
        hipDeviceProp_t props{};
        int device = 0;
        fast_test::check(hipGetDevice(&device));
        fast_test::check(hipGetDeviceProperties(&props, device));
        fast_test::expect(props.warpSize == 32, "requires wave32 device");
        if (argc == 2 && std::strcmp(argv[1], "--dag-only") == 0) {
            fast_test::dag_fusion_test(false);
            fast_test::dag_fusion_test(false, true);
            fast_test::dag_fusion_test(true); return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--down-router-only") == 0) {
            fast_test::down_router_tests(); return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--repack-only") == 0) {
            fast_test::repack_tests(); return 0;
        }
        if (argc == 2 && std::strcmp(argv[1], "--pair-only") == 0) {
            fast_test::pair_tests(); return 0;
        }
        fast_test::fusion_tests();
        if (argc == 2) return 0;
        for (int cols : {32, 96, 704, 2816, 4096}) {
            fast_test::device_test(fast_test::Fixture(17, cols, 3, 1, 1, cols));
            fast_test::device_test(fast_test::Fixture(5, cols, 3, 1, 1, 0));
            fast_test::device_test(fast_test::Fixture(19, cols, 17, 5, 8, cols + 3, true, true));
            fast_test::device_test(fast_test::Fixture(9, cols, 8, 5, 1, cols, true));
        }
        fast_test::device_test(fast_test::Fixture(4096, 2816, 1, 1, 1, 2816));
        fast_test::device_test(fast_test::Fixture(1408, 2816, 8, 9, 8, 2816, true));
        fast_test::device_test(fast_test::Fixture(2816, 704, 8, 9, 1, 704, true));
        for (int cols : {32, 96, 704, 2816, 4096, 8192}) {
            fast_test::device_fdot2_test(fast_test::Fixture(19, cols, 3, 1, 1, cols));
            fast_test::device_fdot2_test(fast_test::Fixture(19, cols, 17, 5, 8, cols + 3, true, true));
            fast_test::device_fdot2_test(fast_test::Fixture(19, cols, 2, 1, 1, cols), true);
        }
        fast_test::device_fdot2_test(fast_test::Fixture(1024, 2816, 1, 1, 1, 2816));
        fast_test::device_fdot2_test(fast_test::Fixture(2816, 8192, 1, 1, 1, 8192));
        fast_test::device_fdot2_test(fast_test::Fixture(1408, 2816, 8, 9, 8, 2816, true));
        fast_test::device_fdot2_test(fast_test::Fixture(2816, 704, 8, 9, 1, 704, true));
    } catch (const std::exception& e) {
        std::cerr << "fast_linear_test: " << e.what() << '\n'; return 1;
    }
}
#endif
