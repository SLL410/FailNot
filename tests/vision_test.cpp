#include "g4/vision.hpp"
#include "g4/image.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("vision_test failed: " + msg);
}

void hip_ok(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

uint16_t float_to_bf16_rn_host(float f) {
    uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

float bf16_to_float_host(uint16_t b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

uint16_t float_to_fp16_host(float f) {
    uint32_t x = std::bit_cast<uint32_t>(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

float fp16_to_float_host(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0) { f <<= 1; --e; }
            f &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return std::bit_cast<float>(bits);
}

// Deterministic pseudo-random generator for reproducible tests.
float det_val(uint64_t seed, float scale = 1.0f) {
    uint64_t z = seed * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= (z >> 31);
    float u = static_cast<float>(z >> 40) * (1.0f / 16777216.0f); // [0, 1)
    return (u * 2.0f - 1.0f) * scale;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        hip_ok(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc DevBuf");
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        require(v.size() == count, "DevBuf upload size mismatch");
        hip_ok(hipMemcpy(ptr, v.data(), count * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        hip_ok(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return out;
    }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "max_abs_diff size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in comparison");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "cosine_similarity size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-30);
}

// --- CPU reference ops ---
void cpu_rmsnorm(const float* x, const float* w, float* out, uint32_t rows, uint32_t cols, float eps) {
    for (uint32_t r = 0; r < rows; ++r) {
        double ss = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            double v = x[size_t(r) * cols + c];
            ss += v * v;
        }
        float inv = static_cast<float>(1.0 / std::sqrt(ss / double(cols) + double(eps)));
        for (uint32_t c = 0; c < cols; ++c) {
            out[size_t(r) * cols + c] = x[size_t(r) * cols + c] * inv * (w ? w[c] : 1.0f);
        }
    }
}

void cpu_qk_norm_rope2d_bf16(const float* src, const float* norm_w,
                             const int32_t* pos_x, const int32_t* pos_y,
                             uint16_t* dst, uint32_t S, uint32_t H_heads, uint32_t D,
                             float eps, float theta) {
    const uint32_t half_d = D / 2;
    const uint32_t quarter_d = D / 4;
    std::vector<float> tmp(D);
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t h = 0; h < H_heads; ++h) {
            const float* row = src + (size_t(s) * H_heads + h) * D;
            uint16_t* out = dst + (size_t(s) * H_heads + h) * D;
            cpu_rmsnorm(row, norm_w, tmp.data(), 1, D, eps);
            for (uint32_t j = 0; j < quarter_d; ++j) {
                float inv_freq = static_cast<float>(
                    std::pow(double(theta), -2.0 * double(j) / double(half_d)));
                float ax = float(pos_x[s]) * inv_freq;
                float cx = std::cos(ax), sx = std::sin(ax);
                float a = tmp[j], b = tmp[j + quarter_d];
                out[j] = float_to_bf16_rn_host(a * cx - b * sx);
                out[j + quarter_d] = float_to_bf16_rn_host(b * cx + a * sx);

                float ay = float(pos_y[s]) * inv_freq;
                float cy = std::cos(ay), sy = std::sin(ay);
                float a2 = tmp[half_d + j], b2 = tmp[half_d + j + quarter_d];
                out[half_d + j] = float_to_bf16_rn_host(a2 * cy - b2 * sy);
                out[half_d + j + quarter_d] = float_to_bf16_rn_host(b2 * cy + a2 * sy);
            }
        }
    }
}

void cpu_vit_attention_bf16(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                            float* out_fp32, uint32_t S, uint32_t H_heads, uint32_t D, float scale) {
    const size_t stride = size_t(H_heads) * D;
    std::vector<double> scores(S);
    for (uint32_t h = 0; h < H_heads; ++h) {
        for (uint32_t qi = 0; qi < S; ++qi) {
            double max_s = -std::numeric_limits<double>::infinity();
            for (uint32_t ki = 0; ki < S; ++ki) {
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += double(bf16_to_float_host(q[qi * stride + h * D + d])) *
                           double(bf16_to_float_host(k[ki * stride + h * D + d]));
                }
                dot *= double(scale);
                scores[ki] = dot;
                max_s = std::max(max_s, dot);
            }
            double sum_p = 0.0;
            for (uint32_t ki = 0; ki < S; ++ki) {
                scores[ki] = std::exp(scores[ki] - max_s);
                sum_p += scores[ki];
            }
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t ki = 0; ki < S; ++ki) {
                    acc += scores[ki] * double(bf16_to_float_host(v[ki * stride + h * D + d]));
                }
                out_fp32[qi * stride + h * D + d] = static_cast<float>(acc / sum_p);
            }
        }
    }
}

void test_attention_value_range_concurrent() {
    constexpr uint32_t S = 65, heads = 2, dim = 72;
    constexpr size_t count = size_t(S) * heads * dim;
    constexpr size_t launches = 4;
    constexpr float magnitudes[] = {262144.0f, 0x1p-50f};
    std::vector<uint16_t> q(count), k(count), v(count);
    for (size_t i = 0; i < count; ++i) {
        q[i] = float_to_bf16_rn_host(det_val(i + 10, 0.5f));
        k[i] = float_to_bf16_rn_host(det_val(i + 20, 0.5f));
        v[i] = float_to_bf16_rn_host(magnitudes[i % 2] * (0.75f + det_val(i + 30, 0.2f)));
    }
    std::vector<float> ref(count);
    cpu_vit_attention_bf16(q.data(), k.data(), v.data(), ref.data(), S, heads, dim, 1.0f);

    DevBuf<uint16_t> dq(count), dk(count), dv(count), out_bf16(launches * count);
    DevBuf<float> out(launches * count);
    dq.upload(q); dk.upload(k); dv.upload(v);
    out.upload(std::vector<float>(out.count, std::numeric_limits<float>::quiet_NaN()));
    int device = 0;
    hip_ok(hipGetDevice(&device), "get attention test device");
    std::array<std::exception_ptr, launches> errors{};
    {
        std::vector<std::jthread> workers;
        workers.reserve(launches);
        for (size_t i = 0; i < launches; ++i) {
            workers.emplace_back([&, i] {
                try {
                    hip_ok(hipSetDevice(device), "set attention test device");
                    g4::vision_gpu::vit_tiled_attention_bf16(dq.ptr, dk.ptr, dv.ptr,
                        out_bf16.ptr + i * count, out.ptr + i * count, S, heads, dim, 1.0f, hipStreamPerThread);
                    hip_ok(hipStreamSynchronize(hipStreamPerThread), "sync concurrent attention");
                } catch (...) {
                    errors[i] = std::current_exception();
                }
            });
        }
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    const auto got = out.download();
    const auto got_bf16 = out_bf16.download();
    for (size_t i = 0; i < got.size(); ++i) {
        const size_t j = i % count;
        require(std::isfinite(got[i]) && std::fabs(got[i] - ref[j]) < magnitudes[j % 2] * 5e-4f,
                "concurrent attention must preserve the BF16 value range");
        require(got_bf16[i] == float_to_bf16_rn_host(got[i]), "concurrent attention BF16 output mismatch");
    }
}

void test_attention_large_finite_scores() {
    constexpr uint32_t patches = 65, heads = 3, dim = 72;
    constexpr size_t count = size_t(patches) * heads * dim;
    std::vector<uint16_t> q(count), k(count), v(count);
    for (uint32_t row = 0; row < patches; ++row) {
        const size_t base = size_t(row) * heads * dim;
        const float keys[] = {0x1.cp63f, row == patches - 1 ? -0x1.8p63f : -0x1.cp63f, 0x1.4p40f};
        for (uint32_t head = 0; head < heads; ++head) {
            const size_t offset = base + head * dim;
            q[offset] = float_to_bf16_rn_host(0x1p64f);
            k[offset] = float_to_bf16_rn_host(keys[head]);
            for (uint32_t d = 0; d < dim; ++d)
                v[offset + d] = float_to_bf16_rn_host(float(1 + row % 7 + d % 4));
        }
    }
    std::vector<float> ref(count);
    cpu_vit_attention_bf16(q.data(), k.data(), v.data(), ref.data(), patches, heads, dim, 1.0f);
    DevBuf<uint16_t> dq(count), dk(count), dv(count);
    DevBuf<float> out(count);
    dq.upload(q); dk.upload(k); dv.upload(v);
    out.upload(std::vector<float>(count, std::numeric_limits<float>::quiet_NaN()));
    g4::vision_gpu::vit_tiled_attention_bf16(dq.ptr, dk.ptr, dv.ptr, nullptr, out.ptr,
                                           patches, heads, dim, 1.0f, nullptr);
    hip_ok(hipDeviceSynchronize(), "sync attention with large finite scores");
    require(max_abs_diff(out.download(), ref) < 1e-5f,
            "attention with large finite scores must match the CPU reference");
}

void test_attention_scales_q_before_dot() {
    constexpr uint32_t dim = 72;
    DevBuf<uint16_t> qk(dim), v(dim);
    DevBuf<float> out(dim);
    qk.upload(std::vector<uint16_t>(dim, float_to_bf16_rn_host(0x1p64f)));
    v.upload(std::vector<uint16_t>(dim, float_to_bf16_rn_host(1.0f)));
    out.upload(std::vector<float>(dim, std::numeric_limits<float>::quiet_NaN()));

    // Each unscaled product is 2^128, but the scaled dot product fits in FP32.
    g4::vision_gpu::vit_tiled_attention_bf16(qk.ptr, qk.ptr, v.ptr, nullptr, out.ptr,
                                             1, 1, dim, 0x1p-8f, nullptr);
    require(out.download() == std::vector<float>(dim, 1.0f),
            "scaled single-key attention must return V exactly");
}

void test_attention_neg_inf_tile_then_finite() {
    // Regression test for (-INF) - (-INF) = NaN in vit_wmma_attention_bf16_d72_kernel online softmax:
    //   - Head 0 (mixed wave): even rows overflow tile 0 (k=0..63) to -INF and have finite score on tile 1 (k=64),
    //     while odd rows in the same wave have finite scores on tile 0 (triggering !__all(new_m == m) rescaling).
    //   - Head 1 (uniform -INF tile 0): all rows overflow tile 0 to -INF and recover on tile 1 (testing isfinite(m) on e0/e1).
    //   - Head 2 (all tiles -INF): all scores overflow to -INF; verifies 0 NaNs and 0.0f output matching scalar oracle.
    constexpr uint32_t S = 65, heads = 3, dim = 72;
    constexpr size_t count = size_t(S) * heads * dim;
    std::vector<uint16_t> q(count, 0), k(count, 0), v(count, 0);
    for (uint32_t row = 0; row < S; ++row) {
        const size_t base = size_t(row) * heads * dim;
        // Head 0: mixed wave (-INF on tile 0 for even rows, finite for odd rows)
        q[base + 0 * dim + 0] = float_to_bf16_rn_host((row % 2 == 0) ? 0x1p65f : 0x1p-65f);
        k[base + 0 * dim + 0] = float_to_bf16_rn_host((row < 64) ? -0x1p65f : 0x1p-65f);
        // Head 1: all rows -INF on tile 0, finite on tile 1
        q[base + 1 * dim + 0] = float_to_bf16_rn_host(0x1p65f);
        k[base + 1 * dim + 0] = float_to_bf16_rn_host((row < 64) ? -0x1p65f : 0x1p-65f);
        // Head 2: all rows -INF across all tiles
        q[base + 2 * dim + 0] = float_to_bf16_rn_host(0x1p65f);
        k[base + 2 * dim + 0] = float_to_bf16_rn_host(-0x1p65f);
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t d = 0; d < dim; ++d) {
                v[base + h * dim + d] = float_to_bf16_rn_host(
                    float(1 + ((row + h * 3 + d) % 11)) * 0.25f);
            }
        }
    }

    DevBuf<uint16_t> dq(count), dk(count), dv(count), out_bf16(count);
    DevBuf<float> out_wmma(count), out_scalar(count);
    dq.upload(q); dk.upload(k); dv.upload(v);
    out_wmma.upload(std::vector<float>(count, std::numeric_limits<float>::quiet_NaN()));
    out_scalar.upload(std::vector<float>(count, std::numeric_limits<float>::quiet_NaN()));

    g4::vision_gpu::vit_tiled_attention_bf16(dq.ptr, dk.ptr, dv.ptr, out_bf16.ptr, out_wmma.ptr,
                                             S, heads, dim, 1.0f, nullptr);
    g4::vision_gpu::vit_tiled_attention_bf16_scalar(dq.ptr, dk.ptr, dv.ptr, nullptr, out_scalar.ptr,
                                                    S, heads, dim, 1.0f, nullptr);
    hip_ok(hipDeviceSynchronize(), "sync attention neg_inf tile test");

    const auto got_wmma = out_wmma.download();
    const auto got_scalar = out_scalar.download();
    const auto got_bf16 = out_bf16.download();
    for (size_t i = 0; i < count; ++i) {
        require(std::isfinite(got_wmma[i]) && std::isfinite(got_scalar[i]),
                "non-finite value in (-INF)-(-INF) online softmax test");
        require(got_bf16[i] == float_to_bf16_rn_host(got_wmma[i]),
                "BF16 output mismatch in (-INF)-(-INF) online softmax test");
    }
    const float diff_scalar = max_abs_diff(got_wmma, got_scalar);
    require(diff_scalar < 1e-4f,
            "(-INF)-(-INF) WMMA vs scalar mismatch: " + std::to_string(diff_scalar));

    // Verify Heads 0 and 1 match CPU FP64 reference (where tile 0 score -2^130 has weight 0),
    // and Head 2 (all -INF in FP32) outputs exact 0.0f without NaNs.
    std::vector<float> ref_cpu(count);
    cpu_vit_attention_bf16(q.data(), k.data(), v.data(), ref_cpu.data(), S, heads, dim, 1.0f);
    for (uint32_t row = 0; row < S; ++row) {
        const size_t base = size_t(row) * heads * dim;
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t d = 0; d < dim; ++d) {
                const size_t idx = base + h * dim + d;
                require(std::fabs(got_wmma[idx] - ref_cpu[idx]) < 1e-4f,
                        "(-INF)-(-INF) WMMA vs CPU reference mismatch");
            }
        }
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t idx = base + 2 * dim + d;
            require(got_wmma[idx] == 0.0f && got_scalar[idx] == 0.0f,
                    "all-(-INF) head must output exact 0.0f");
        }
    }
}

// --- Test 1: Individual HIP Kernel Parity Tests ---
void test_kernels_parity() {
    using namespace g4::vision_gpu;
    std::cout << "[test] HIP vision kernel CPU-vs-GPU parity...\n";

    // 1a. 2D positional embedding
    {
        const uint32_t S = 45, H = 1152, pos_size = 32;
        std::vector<float> x(S * H), tbl_x(pos_size * H), tbl_y(pos_size * H);
        std::vector<int32_t> px(S), py(S);
        for (size_t i = 0; i < x.size(); ++i) x[i] = det_val(i + 1, 2.0f);
        for (size_t i = 0; i < tbl_x.size(); ++i) tbl_x[i] = det_val(i + 10000, 0.5f);
        for (size_t i = 0; i < tbl_y.size(); ++i) tbl_y[i] = det_val(i + 20000, 0.5f);
        for (uint32_t i = 0; i < S; ++i) { px[i] = int32_t(i % 9); py[i] = int32_t(i / 9); }

        std::vector<float> ref = x;
        for (uint32_t i = 0; i < S; ++i)
            for (uint32_t d = 0; d < H; ++d)
                ref[i * H + d] += tbl_x[size_t(px[i]) * H + d] + tbl_y[size_t(py[i]) * H + d];

        DevBuf<float> dx(x.size()), dtx(tbl_x.size()), dty(tbl_y.size());
        DevBuf<int32_t> dpx(S), dpy(S);
        dx.upload(x); dtx.upload(tbl_x); dty.upload(tbl_y); dpx.upload(px); dpy.upload(py);
        add_pos_embed_2d(dx.ptr, dtx.ptr, dty.ptr, dpx.ptr, dpy.ptr, S, H, pos_size, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync pos_embed");
        float diff = max_abs_diff(dx.download(), ref);
        require(diff < 1e-6f, "add_pos_embed_2d diff=" + std::to_string(diff));
    }

    // 1b. RMSNorm FP32 (weighted & scale-free) + BF16 + Post-RMSNorm residual add
    {
        const uint32_t rows = 37, cols = 1152;
        const float eps = 1e-6f;
        std::vector<float> x(rows * cols), w(cols), res(rows * cols);
        for (size_t i = 0; i < x.size(); ++i) x[i] = det_val(i + 300, 50.0f);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 1.0f + det_val(i + 9000, 0.25f);
        for (size_t i = 0; i < res.size(); ++i) res[i] = det_val(i + 50000, 30000.0f);

        std::vector<float> ref_w(rows * cols), ref_ns(rows * cols), ref_res = res;
        cpu_rmsnorm(x.data(), w.data(), ref_w.data(), rows, cols, eps);
        cpu_rmsnorm(x.data(), nullptr, ref_ns.data(), rows, cols, eps);
        for (size_t i = 0; i < ref_res.size(); ++i) ref_res[i] += ref_w[i];

        DevBuf<float> dx(x.size()), dw(w.size()), dout(x.size()), dres(res.size());
        DevBuf<uint16_t> dbf(x.size());
        dx.upload(x); dw.upload(w); dres.upload(res);

        rms_norm_fp32(dx.ptr, dw.ptr, dout.ptr, rows, cols, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync rms_norm_w");
        require(max_abs_diff(dout.download(), ref_w) < 1e-5f, "rms_norm weighted mismatch");

        rms_norm_fp32(dx.ptr, nullptr, dout.ptr, rows, cols, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync rms_norm_ns");
        require(max_abs_diff(dout.download(), ref_ns) < 1e-5f, "rms_norm noscale mismatch");

        rms_norm_fp32_to_bf16(dx.ptr, dw.ptr, dbf.ptr, rows, cols, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync rms_norm_bf16");
        auto got_bf = dbf.download();
        for (size_t i = 0; i < got_bf.size(); ++i) {
            float g = bf16_to_float_host(got_bf[i]);
            float r = bf16_to_float_host(float_to_bf16_rn_host(ref_w[i]));
            require(std::fabs(g - r) <= 1e-2f * std::max(1.0f, std::fabs(r)), "rms_norm_bf16 mismatch");
        }

        post_rmsnorm_residual_add(dx.ptr, dw.ptr, dres.ptr, rows, cols, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync post_rmsnorm_res");
        require(max_abs_diff(dres.download(), ref_res) < 5e-3f, "post_rmsnorm_residual_add mismatch");

        // Unaligned pointer slices (4B-aligned float / 2B-aligned BF16 with 4-multiple cols <= 2048)
        // must safely fall back to the scalar path without misaligned vector loads/stores.
        {
            constexpr size_t kOff = 1;
            std::vector<float> x_pad(x.size() + 4, 0.0f), w_pad(w.size() + 4, 0.0f), res_pad(res.size() + 4, 0.0f);
            std::copy(x.begin(), x.end(), x_pad.begin() + kOff);
            std::copy(w.begin(), w.end(), w_pad.begin() + kOff);
            std::copy(res.begin(), res.end(), res_pad.begin() + kOff);

            DevBuf<float> dx_u(x_pad.size()), dw_u(w_pad.size()), dout_u(x_pad.size()), dres_u(res_pad.size());
            DevBuf<uint16_t> dbf_u(x.size() + 4);
            dx_u.upload(x_pad); dw_u.upload(w_pad); dres_u.upload(res_pad);

            rms_norm_fp32(dx_u.ptr + kOff, dw_u.ptr + kOff, dout_u.ptr + kOff, rows, cols, eps, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync unaligned rms_norm_fp32");
            auto out_u = dout_u.download();
            std::vector<float> got_u(out_u.begin() + kOff, out_u.begin() + kOff + x.size());
            require(max_abs_diff(got_u, ref_w) < 1e-5f, "unaligned rms_norm_fp32 mismatch");

            rms_norm_fp32_to_bf16(dx_u.ptr + kOff, dw_u.ptr + kOff, dbf_u.ptr + kOff, rows, cols, eps, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync unaligned rms_norm_bf16");
            auto bf_u = dbf_u.download();
            for (size_t i = 0; i < x.size(); ++i) {
                float g = bf16_to_float_host(bf_u[i + kOff]);
                float r = bf16_to_float_host(float_to_bf16_rn_host(ref_w[i]));
                require(std::fabs(g - r) <= 1e-2f * std::max(1.0f, std::fabs(r)),
                        "unaligned rms_norm_fp32_to_bf16 mismatch");
            }

            post_rmsnorm_residual_add(dx_u.ptr + kOff, dw_u.ptr + kOff, dres_u.ptr + kOff,
                                      rows, cols, eps, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync unaligned post_rmsnorm_res");
            auto r_u = dres_u.download();
            std::vector<float> got_ru(r_u.begin() + kOff, r_u.begin() + kOff + res.size());
            require(max_abs_diff(got_ru, ref_res) < 5e-3f, "unaligned post_rmsnorm_residual_add mismatch");
        }
    }

    // 1c. QK-Norm + 2D Axial NeoX RoPE (head_dim=72 & head_dim=32) + V-Norm noscale
    for (uint32_t D : {72u, 32u}) {
        const uint32_t S = 35, H_heads = 16;
        const float eps = 1e-6f, theta = 100.0f;
        std::vector<float> src(S * H_heads * D), nw(D);
        std::vector<int32_t> px(S), py(S);
        for (size_t i = 0; i < src.size(); ++i) src[i] = det_val(i + 777 + D, 3.0f);
        for (uint32_t d = 0; d < D; ++d) nw[d] = 1.0f + det_val(d + 99, 0.3f);
        for (uint32_t s = 0; s < S; ++s) { px[s] = int32_t(s % 7); py[s] = int32_t(s / 7); }

        std::vector<uint16_t> ref_qk(src.size());
        cpu_qk_norm_rope2d_bf16(src.data(), nw.data(), px.data(), py.data(),
                                ref_qk.data(), S, H_heads, D, eps, theta);

        DevBuf<float> dsrc(src.size()), dnw(D);
        DevBuf<int32_t> dpx(S), dpy(S);
        DevBuf<uint16_t> ddst(src.size());
        dsrc.upload(src); dnw.upload(nw); dpx.upload(px); dpy.upload(py);

        qk_norm_rope2d_to_bf16(dsrc.ptr, dnw.ptr, dpx.ptr, dpy.ptr, ddst.ptr,
                               S, H_heads, D, eps, theta, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync qk_rope");
        auto got_qk = ddst.download();
        float max_d = 0.0f;
        for (size_t i = 0; i < got_qk.size(); ++i) {
            max_d = std::max(max_d, std::fabs(bf16_to_float_host(got_qk[i]) -
                                              bf16_to_float_host(ref_qk[i])));
        }
        require(max_d < 2e-2f, "qk_norm_rope2d D=" + std::to_string(D) + " max_d=" + std::to_string(max_d));

        // V-Norm noscale
        std::vector<float> ref_v(src.size());
        cpu_rmsnorm(src.data(), nullptr, ref_v.data(), S * H_heads, D, eps);
        v_norm_noscale_to_bf16(dsrc.ptr, ddst.ptr, S, H_heads, D, eps, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync v_norm");
        auto got_v = ddst.download();
        float max_vd = 0.0f;
        for (size_t i = 0; i < got_v.size(); ++i) {
            max_vd = std::max(max_vd, std::fabs(bf16_to_float_host(got_v[i]) - ref_v[i]));
        }
        require(max_vd < 2e-2f, "v_norm_noscale max_vd=" + std::to_string(max_vd));

        // Fused interleaved QKV per-head Q/K RMSNorm + 2D RoPE + V scale-free RMSNorm -> BF16
        {
            const uint32_t H = H_heads * D;
            std::vector<float> q_in(size_t(S) * H), k_in(size_t(S) * H), v_in(size_t(S) * H);
            std::vector<float> qkv_interleaved(size_t(S) * 3 * H), qw(D), kw(D);
            for (size_t i = 0; i < q_in.size(); ++i) {
                q_in[i] = det_val(i + 1111 + D, 3.0f);
                k_in[i] = det_val(i + 2222 + D, 3.0f);
                v_in[i] = det_val(i + 3333 + D, 3.0f);
            }
            for (uint32_t s = 0; s < S; ++s) {
                std::copy_n(q_in.data() + size_t(s) * H, H, qkv_interleaved.data() + (size_t(s) * 3 + 0) * H);
                std::copy_n(k_in.data() + size_t(s) * H, H, qkv_interleaved.data() + (size_t(s) * 3 + 1) * H);
                std::copy_n(v_in.data() + size_t(s) * H, H, qkv_interleaved.data() + (size_t(s) * 3 + 2) * H);
            }
            for (uint32_t d = 0; d < D; ++d) {
                qw[d] = 1.0f + det_val(d + 199, 0.3f);
                kw[d] = 1.0f + det_val(d + 299, 0.3f);
            }

            std::vector<uint16_t> ref_q(q_in.size()), ref_k(k_in.size());
            std::vector<float> ref_vf(v_in.size());
            cpu_qk_norm_rope2d_bf16(q_in.data(), qw.data(), px.data(), py.data(),
                                    ref_q.data(), S, H_heads, D, eps, theta);
            cpu_qk_norm_rope2d_bf16(k_in.data(), kw.data(), px.data(), py.data(),
                                    ref_k.data(), S, H_heads, D, eps, theta);
            cpu_rmsnorm(v_in.data(), nullptr, ref_vf.data(), S * H_heads, D, eps);

            DevBuf<float> dqkv(qkv_interleaved.size()), dqw(D), dkw(D);
            DevBuf<uint16_t> dq_out(q_in.size()), dk_out(k_in.size()), dv_out(v_in.size());
            dqkv.upload(qkv_interleaved); dqw.upload(qw); dkw.upload(kw);

            qkv_norm_rope2d_to_bf16(dqkv.ptr, dqw.ptr, dkw.ptr, dpx.ptr, dpy.ptr,
                                    dq_out.ptr, dk_out.ptr, dv_out.ptr,
                                    S, H_heads, D, eps, theta, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync qkv_norm_rope2d");

            auto gq = dq_out.download();
            auto gk = dk_out.download();
            auto gv = dv_out.download();
            float max_qd = 0.0f, max_kd = 0.0f, max_vd2 = 0.0f;
            for (size_t i = 0; i < gq.size(); ++i) {
                max_qd = std::max(max_qd, std::fabs(bf16_to_float_host(gq[i]) - bf16_to_float_host(ref_q[i])));
                max_kd = std::max(max_kd, std::fabs(bf16_to_float_host(gk[i]) - bf16_to_float_host(ref_k[i])));
                max_vd2 = std::max(max_vd2, std::fabs(bf16_to_float_host(gv[i]) - ref_vf[i]));
            }
            require(max_qd < 2e-2f, "qkv_norm_rope2d Q D=" + std::to_string(D) + " diff=" + std::to_string(max_qd));
            require(max_kd < 2e-2f, "qkv_norm_rope2d K D=" + std::to_string(D) + " diff=" + std::to_string(max_kd));
            require(max_vd2 < 2e-2f, "qkv_norm_rope2d V D=" + std::to_string(D) + " diff=" + std::to_string(max_vd2));
        }
    }

    // 1d. Tiled Online Bidirectional ViT Self-Attention (D=72 WMMA vs scalar FP32 oracle + D=32 generic)
    for (auto [S, H_heads, D, sc] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t, float>>{
             {1u, 16u, 72u, 1.0f},
             {17u, 16u, 72u, 1.0f},
             {65u, 16u, 72u, 1.0f},
             {137u, 16u, 72u, 1.0f},
             {257u, 16u, 72u, 0.125f},
             {45u, 4u, 32u, 1.0f}}) {
        const size_t n = size_t(S) * H_heads * D;
        std::vector<uint16_t> q(n), k(n), v(n);
        for (size_t i = 0; i < n; ++i) {
            q[i] = float_to_bf16_rn_host(det_val(i + 1001, 1.5f));
            k[i] = float_to_bf16_rn_host(det_val(i + 2002, 1.5f));
            v[i] = float_to_bf16_rn_host(det_val(i + 3003, 1.0f));
        }
        std::vector<float> ref(n);
        cpu_vit_attention_bf16(q.data(), k.data(), v.data(), ref.data(), S, H_heads, D, sc);

        DevBuf<uint16_t> dq(n), dk(n), dv(n), do_bf(n);
        DevBuf<float> do_fp(n), do_scalar_fp(n);
        dq.upload(q); dk.upload(k); dv.upload(v);

        // Verify scalar FP32 oracle matches CPU double-precision reference tightly.
        vit_tiled_attention_bf16_scalar(dq.ptr, dk.ptr, dv.ptr, nullptr, do_scalar_fp.ptr,
                                        S, H_heads, D, sc, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync vit_attn_scalar");
        auto got_scalar = do_scalar_fp.download();
        float scalar_diff = max_abs_diff(got_scalar, ref);
        require(scalar_diff < 2e-5f, "vit_tiled_attention_scalar S=" + std::to_string(S) +
                " D=" + std::to_string(D) + " diff=" + std::to_string(scalar_diff));

        // Verify active WMMA (D=72) / generic path against scalar oracle & CPU reference.
        vit_tiled_attention_bf16(dq.ptr, dk.ptr, dv.ptr, do_bf.ptr, do_fp.ptr,
                                 S, H_heads, D, sc, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync vit_attn");
        auto got_fp = do_fp.download();
        auto got_bf = do_bf.download();
        float diff_cpu = max_abs_diff(got_fp, ref);
        float diff_scalar = max_abs_diff(got_fp, got_scalar);
        double cos_scalar = cosine_similarity(got_fp, got_scalar);
        std::cout << "  [vit_attn S=" << S << " D=" << D << " sc=" << sc << "] "
                  << "max_abs_vs_scalar=" << diff_scalar
                  << " cos_vs_scalar=" << std::fixed << std::setprecision(7) << cos_scalar << "\n";
        require(diff_cpu < 5e-3f && diff_scalar < 5e-3f,
                "vit_tiled_attention S=" + std::to_string(S) +
                " D=" + std::to_string(D) + " diff=" + std::to_string(diff_scalar));
        require(cos_scalar >= 0.9999,
                "vit_tiled_attention cosine too low: " + std::to_string(cos_scalar));
        // Verify BF16 output matches FP32 output rounded to BF16.
        for (size_t i = 0; i < n; ++i) {
            require(got_bf[i] == float_to_bf16_rn_host(got_fp[i]),
                    "vit_tiled_attention BF16/FP32 output mismatch");
        }
    }

    // 1e. GeGLU (gelu_pytorch_tanh)
    {
        const size_t n = 4304 * 7;
        std::vector<float> g(n), u(n), ref(n);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (size_t i = 0; i < n; ++i) {
            g[i] = det_val(i + 44, 4.0f);
            u[i] = det_val(i + 88, 2.0f);
            float inner = kSqrt2OverPi * (g[i] + 0.044715f * g[i] * g[i] * g[i]);
            ref[i] = 0.5f * g[i] * (1.0f + std::tanh(inner)) * u[i];
        }
        DevBuf<float> dg(n), du(n);
        DevBuf<uint16_t> dbf(n);
        dg.upload(g); du.upload(u);
        geglu_fp32_to_bf16(dg.ptr, du.ptr, dbf.ptr, n, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync geglu_bf16");
        auto got_bf = dbf.download();
        for (size_t i = 0; i < n; ++i) {
            float gval = bf16_to_float_host(got_bf[i]);
            float rval = bf16_to_float_host(float_to_bf16_rn_host(ref[i]));
            require(std::fabs(gval - rval) <= 1e-2f * std::max(1.0f, std::fabs(rval)),
                    "geglu_fp32_to_bf16 mismatch");
        }
        geglu_inplace_fp32(dg.ptr, du.ptr, n, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync geglu");
        require(max_abs_diff(dg.download(), ref) < 1e-5f, "geglu_inplace_fp32 mismatch");

        // Interleaved Gate+Up GeGLU -> BF16: aligned vec4 path, non-4-multiple scalar fallback,
        // and unaligned-pointer scalar fallback.
        for (auto [rows, I, ptr_off] : std::vector<std::tuple<uint32_t, uint32_t, size_t>>{
                 {7u, 4304u, 0u}, // aligned vec4 path
                 {5u, 131u,  0u}, // non-4-multiple scalar fallback
                 {5u, 128u,  1u}, // unaligned base pointer scalar fallback
             }) {
            const size_t total_out = size_t(rows) * I;
            std::vector<float> gu(size_t(rows) * 2 * I + ptr_off + 4, 0.0f);
            std::vector<float> ref_i(total_out);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = 0; c < I; ++c) {
                    const size_t idx = size_t(r) * I + c;
                    const float gv = det_val(idx + 440 + I, 4.0f);
                    const float uv = det_val(idx + 880 + I, 2.0f);
                    gu[ptr_off + size_t(r) * (2 * I) + c] = gv;
                    gu[ptr_off + size_t(r) * (2 * I) + I + c] = uv;
                    const float inner = kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv);
                    ref_i[idx] = 0.5f * gv * (1.0f + std::tanh(inner)) * uv;
                }
            }
            DevBuf<float> dgu(gu.size());
            DevBuf<uint16_t> dout_i(total_out + ptr_off + 4);
            dgu.upload(gu);
            geglu_interleaved_fp32_to_bf16(dgu.ptr + ptr_off, dout_i.ptr + ptr_off, rows, I, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync geglu_interleaved");
            auto got_i = dout_i.download();
            for (size_t i = 0; i < total_out; ++i) {
                float gval = bf16_to_float_host(got_i[i + ptr_off]);
                float rval = bf16_to_float_host(float_to_bf16_rn_host(ref_i[i]));
                require(std::fabs(gval - rval) <= 1e-2f * std::max(1.0f, std::fabs(rval)),
                        "geglu_interleaved_fp32_to_bf16 mismatch (I=" + std::to_string(I) +
                        " off=" + std::to_string(ptr_off) + ")");
            }
        }
    }

    // 1f. 3x3 Spatial Pooling + sqrt(H) + (h - std_bias) * std_scale (testing >65504 range!)
    {
        const uint32_t gh = 9, gw = 12, H = 1152, pk = 3;
        const uint32_t n_soft = (gh / pk) * (gw / pk);
        std::vector<float> x(size_t(gh) * gw * H), sb(H), ss(H), ref(size_t(n_soft) * H);
        // Push values so pooled * sqrt(1152) exceeds FP16 max (65504)
        for (size_t i = 0; i < x.size(); ++i) x[i] = det_val(i + 123, 2500.0f);
        for (uint32_t d = 0; d < H; ++d) {
            sb[d] = det_val(d + 500, 50000.0f);
            ss[d] = 0.0001f + std::fabs(det_val(d + 900, 0.02f));
        }
        const float scale = std::sqrt(float(H)) / float(pk * pk);
        for (uint32_t r = 0; r < gh / pk; ++r) {
            for (uint32_t c = 0; c < gw / pk; ++c) {
                for (uint32_t d = 0; d < H; ++d) {
                    float sum = 0.0f;
                    for (uint32_t dr = 0; dr < pk; ++dr)
                        for (uint32_t dc = 0; dc < pk; ++dc)
                            sum += x[(size_t(r * pk + dr) * gw + (c * pk + dc)) * H + d];
                    float v = (sum * scale - sb[d]) * ss[d];
                    ref[(size_t(r) * (gw / pk) + c) * H + d] = v;
                }
            }
        }
        DevBuf<float> dx(x.size()), dsb(H), dss(H), dout(ref.size());
        dx.upload(x); dsb.upload(sb); dss.upload(ss);
        spatial_pool_and_std(dx.ptr, dsb.ptr, dss.ptr, dout.ptr, gh, gw, H, pk, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync pool_std");
        require(max_abs_diff(dout.download(), ref) < 1e-3f, "spatial_pool_and_std mismatch");
    }

    // 1g. Q8_0 dequant + F16/BF16 casts
    {
        const size_t blocks = 17, n = blocks * 32;
        std::vector<unsigned char> q8(blocks * 34);
        std::vector<float> ref_q8(n);
        for (size_t b = 0; b < blocks; ++b) {
            uint16_t d16 = float_to_fp16_host(0.05f + 0.01f * float(b));
            q8[b * 34 + 0] = static_cast<unsigned char>(d16 & 0xffu);
            q8[b * 34 + 1] = static_cast<unsigned char>((d16 >> 8) & 0xffu);
            float sc = fp16_to_float_host(d16);
            for (size_t j = 0; j < 32; ++j) {
                int8_t qv = static_cast<int8_t>((int(b * 7 + j * 13) % 255) - 127);
                q8[b * 34 + 2 + j] = static_cast<unsigned char>(qv);
                ref_q8[b * 32 + j] = sc * float(qv);
            }
        }
        DevBuf<unsigned char> dq8(q8.size());
        DevBuf<float> dout(n);
        dq8.upload(q8);
        dequant_q8_0_to_fp32(dq8.ptr, dout.ptr, n, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync q8_0");
        require(max_abs_diff(dout.download(), ref_q8) < 1e-6f, "dequant_q8_0 mismatch");
    }

    test_attention_neg_inf_tile_then_finite();
    std::cout << "[pass] HIP vision kernel parity tests passed.\n";
}

// --- Synthetic GGUF v3 builder for end-to-end VisionEncoder testing ---
using Bytes = std::vector<unsigned char>;
void put_u(Bytes& b, uint64_t v, unsigned width) {
    for (unsigned i = 0; i < width; ++i) b.push_back(static_cast<unsigned char>(v >> (8 * i)));
}
void put_str(Bytes& b, std::string_view s) {
    put_u(b, s.size(), 8);
    b.insert(b.end(), s.begin(), s.end());
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t dtype;
    Bytes raw;
};

struct SynthVisionModel {
    uint32_t H = 144; // 2 heads x 72 head_dim (exercises specialized D=72 tiled attention!)
    uint32_t I = 288; // divisible by 32 for Q8_0 tests
    uint32_t L = 2;
    uint32_t n_heads = 2;
    uint32_t head_dim = 72;
    uint32_t patch_size = 4;
    uint32_t pool_k = 3;
    uint32_t proj_dim = 160;
    uint32_t pos_size = 64;
    float eps = 1e-6f;
    float rope_theta = 100.0f;
    bool use_std_bias_scale = true;

    std::vector<float> patch_w;   // [H, 3*P*P]
    std::vector<float> pos_embd;  // [2, pos_size, H]
    std::vector<float> std_bias;  // [H]
    std::vector<float> std_scale; // [H]
    std::vector<float> proj_w;    // [proj_dim, H]

    struct Layer {
        std::vector<float> ln1, q_norm, k_norm, attn_post, ln2, ffn_post;
        std::vector<float> wq, wk, wv, wo, wgate, wup, wdown;
    };
    std::vector<Layer> layers;
};

Bytes encode_tensor_data(const std::vector<float>& vals, uint32_t dtype, std::vector<float>& quantized_ref) {
    Bytes out;
    quantized_ref.resize(vals.size());
    if (dtype == 0) { // F32
        out.resize(vals.size() * 4);
        std::memcpy(out.data(), vals.data(), out.size());
        quantized_ref = vals;
    } else if (dtype == 1) { // F16
        out.resize(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i) {
            uint16_t h = float_to_fp16_host(vals[i]);
            out[2 * i] = static_cast<unsigned char>(h & 0xffu);
            out[2 * i + 1] = static_cast<unsigned char>(h >> 8);
            quantized_ref[i] = fp16_to_float_host(h);
        }
    } else if (dtype == 30) { // BF16
        out.resize(vals.size() * 2);
        for (size_t i = 0; i < vals.size(); ++i) {
            uint16_t b = float_to_bf16_rn_host(vals[i]);
            out[2 * i] = static_cast<unsigned char>(b & 0xffu);
            out[2 * i + 1] = static_cast<unsigned char>(b >> 8);
            quantized_ref[i] = bf16_to_float_host(b);
        }
    } else if (dtype == 8) { // Q8_0
        require((vals.size() % 32) == 0, "Q8_0 requires multiple of 32");
        const size_t nblk = vals.size() / 32;
        out.resize(nblk * 34);
        for (size_t blk = 0; blk < nblk; ++blk) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(vals[blk * 32 + j]));
            float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            uint16_t d16 = float_to_fp16_host(scale);
            float d_eff = fp16_to_float_host(d16);
            out[blk * 34 + 0] = static_cast<unsigned char>(d16 & 0xffu);
            out[blk * 34 + 1] = static_cast<unsigned char>(d16 >> 8);
            for (size_t j = 0; j < 32; ++j) {
                int q = (d_eff > 0.0f) ? static_cast<int>(std::lround(vals[blk * 32 + j] / d_eff)) : 0;
                q = std::clamp(q, -127, 127);
                out[blk * 34 + 2 + j] = static_cast<unsigned char>(static_cast<int8_t>(q));
                quantized_ref[blk * 32 + j] = d_eff * float(q);
            }
        }
    } else {
        throw std::runtime_error("unsupported test dtype");
    }
    return out;
}

// Configurable num_heads so Q8_0 can use H=288 (divisible by 32).
SynthVisionModel make_synth_model_cfg(uint32_t linear_dtype, uint32_t n_heads,
                                      const std::filesystem::path& out_path) {
    SynthVisionModel m{};
    m.n_heads = n_heads;
    m.H = n_heads * m.head_dim;
    m.I = m.H * 2;
    const uint32_t P = 3 * m.patch_size * m.patch_size;
    uint64_t seed = 100 + linear_dtype * 10000 + n_heads * 999;
    auto fill_vec = [&](size_t n, float sc, float offset = 0.0f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = offset + det_val(++seed, sc);
        return v;
    };

    std::vector<SynthTensor> tensors;
    auto add_fp32 = [&](const std::string& name, std::vector<uint64_t> dims, const std::vector<float>& v) {
        std::vector<float> dummy;
        tensors.push_back({name, std::move(dims), 0u, encode_tensor_data(v, 0u, dummy)});
    };
    auto add_lin = [&](const std::string& name, std::vector<uint64_t> dims, uint32_t dtype,
                       const std::vector<float>& src, std::vector<float>& qref) {
        tensors.push_back({name, std::move(dims), dtype, encode_tensor_data(src, dtype, qref)});
    };

    const uint32_t patch_dtype = (linear_dtype == 8 && (P % 32) != 0) ? 0u : linear_dtype;
    add_lin("v.patch_embd.weight", {m.patch_size, m.patch_size, 3, m.H}, patch_dtype,
            fill_vec(size_t(m.H) * P, 0.2f), m.patch_w);

    m.pos_embd = fill_vec(size_t(2) * m.pos_size * m.H, 0.1f);
    add_fp32("v.position_embd.weight", {m.H, m.pos_size, 2}, m.pos_embd);

    m.std_bias = fill_vec(m.H, 50.0f);
    m.std_scale = fill_vec(m.H, 0.01f, 0.02f);
    add_fp32("v.std_bias", {m.H}, m.std_bias);
    add_fp32("v.std_scale", {m.H}, m.std_scale);

    add_lin("mm.input_projection.weight", {m.H, m.proj_dim}, linear_dtype,
            fill_vec(size_t(m.proj_dim) * m.H, 0.1f), m.proj_w);

    m.layers.resize(m.L);
    for (uint32_t l = 0; l < m.L; ++l) {
        std::string pfx = "v.blk." + std::to_string(l) + ".";
        auto& ly = m.layers[l];
        ly.ln1 = fill_vec(m.H, 0.15f, 1.0f);
        ly.q_norm = fill_vec(m.head_dim, 0.15f, 1.0f);
        ly.k_norm = fill_vec(m.head_dim, 0.15f, 1.0f);
        ly.attn_post = fill_vec(m.H, 0.15f, 1.0f);
        ly.ln2 = fill_vec(m.H, 0.15f, 1.0f);
        ly.ffn_post = fill_vec(m.H, 0.15f, 1.0f);
        add_fp32(pfx + "ln1.weight", {m.H}, ly.ln1);
        add_fp32(pfx + "attn_q_norm.weight", {m.head_dim}, ly.q_norm);
        add_fp32(pfx + "attn_k_norm.weight", {m.head_dim}, ly.k_norm);
        add_fp32(pfx + "attn_post_norm.weight", {m.H}, ly.attn_post);
        add_fp32(pfx + "ln2.weight", {m.H}, ly.ln2);
        add_fp32(pfx + "ffn_post_norm.weight", {m.H}, ly.ffn_post);

        add_lin(pfx + "attn_q.weight", {m.H, m.H}, linear_dtype, fill_vec(size_t(m.H) * m.H, 0.1f), ly.wq);
        add_lin(pfx + "attn_k.weight", {m.H, m.H}, linear_dtype, fill_vec(size_t(m.H) * m.H, 0.1f), ly.wk);
        add_lin(pfx + "attn_v.weight", {m.H, m.H}, linear_dtype, fill_vec(size_t(m.H) * m.H, 0.1f), ly.wv);
        add_lin(pfx + "attn_out.weight", {m.H, m.H}, linear_dtype, fill_vec(size_t(m.H) * m.H, 0.1f), ly.wo);
        add_lin(pfx + "ffn_gate.weight", {m.H, m.I}, linear_dtype, fill_vec(size_t(m.I) * m.H, 0.1f), ly.wgate);
        add_lin(pfx + "ffn_up.weight", {m.H, m.I}, linear_dtype, fill_vec(size_t(m.I) * m.H, 0.1f), ly.wup);
        add_lin(pfx + "ffn_down.weight", {m.I, m.H}, linear_dtype, fill_vec(size_t(m.H) * m.I, 0.1f), ly.wdown);
    }

    Bytes b;
    put_u(b, 0x46554747u, 4);
    put_u(b, 3u, 4);
    put_u(b, tensors.size(), 8);
    put_u(b, 13u, 8);

    auto kv_str = [&](std::string_view k, std::string_view v) { put_str(b, k); put_u(b, 8, 4); put_str(b, v); };
    auto kv_u32 = [&](std::string_view k, uint32_t v) { put_str(b, k); put_u(b, 4, 4); put_u(b, v, 4); };
    auto kv_f32 = [&](std::string_view k, float v) { put_str(b, k); put_u(b, 6, 4); put_u(b, std::bit_cast<uint32_t>(v), 4); };
    auto kv_bool = [&](std::string_view k, bool v) { put_str(b, k); put_u(b, 7, 4); put_u(b, v ? 1u : 0u, 1); };

    kv_str("general.architecture", "clip");
    kv_bool("clip.has_vision_encoder", true);
    kv_str("clip.vision.projector_type", "gemma4v");
    kv_u32("clip.vision.embedding_length", m.H);
    kv_u32("clip.vision.feed_forward_length", m.I);
    kv_u32("clip.vision.block_count", m.L);
    kv_u32("clip.vision.attention.head_count", m.n_heads);
    kv_u32("clip.vision.attention.head_dim", m.head_dim);
    kv_u32("clip.vision.patch_size", m.patch_size);
    kv_u32("clip.vision.projector.scale_factor", m.pool_k);
    kv_u32("clip.vision.projection_dim", m.proj_dim);
    kv_f32("clip.vision.attention.layer_norm_epsilon", m.eps);
    kv_f32("clip.vision.rope.freq_base", m.rope_theta);

    const uint64_t align = 32;
    uint64_t data_off = 0;
    std::vector<uint64_t> offsets;
    for (const auto& t : tensors) {
        data_off = (data_off + align - 1) & ~(align - 1);
        offsets.push_back(data_off);
        put_str(b, t.name);
        put_u(b, t.dims.size(), 4);
        for (uint64_t d : t.dims) put_u(b, d, 8);
        put_u(b, t.dtype, 4);
        put_u(b, data_off, 8);
        data_off += t.raw.size();
    }
    while (b.size() % align) b.push_back(0);
    const size_t data_start = b.size();
    b.resize(data_start + data_off, 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::memcpy(b.data() + data_start + offsets[i], tensors[i].raw.data(), tensors[i].raw.size());
    }

    std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    require(bool(f), "failed to write synthetic GGUF");
    return m;
}

void cpu_matmul(const float* x, const float* w, float* y, uint32_t N, uint32_t M, uint32_t K) {
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += double(x[size_t(n) * K + k]) * double(w[size_t(m) * K + k]);
            }
            y[size_t(n) * M + m] = static_cast<float>(acc);
        }
    }
}

std::vector<float> cpu_run_vision(const SynthVisionModel& m,
                                  const std::vector<float>& patches,
                                  uint32_t gw, uint32_t gh,
                                  bool match_bf16_attn_ctx,
                                  bool match_bf16_linear_inputs) {
    const uint32_t S = gw * gh;
    const uint32_t H = m.H, I = m.I, P = 3 * m.patch_size * m.patch_size;
    std::vector<int32_t> px(S), py(S);
    for (uint32_t r = 0; r < gh; ++r)
        for (uint32_t c = 0; c < gw; ++c) {
            px[r * gw + c] = int32_t(c);
            py[r * gw + c] = int32_t(r);
        }

    auto round_bf16_inplace = [](std::vector<float>& v) {
        for (float& x : v) x = bf16_to_float_host(float_to_bf16_rn_host(x));
    };

    std::vector<float> x(size_t(S) * H);
    cpu_matmul(patches.data(), m.patch_w.data(), x.data(), S, H, P);
    const float* tbl_x = m.pos_embd.data();
    const float* tbl_y = m.pos_embd.data() + size_t(m.pos_size) * H;
    for (uint32_t i = 0; i < S; ++i)
        for (uint32_t d = 0; d < H; ++d)
            x[i * H + d] += tbl_x[size_t(px[i]) * H + d] + tbl_y[size_t(py[i]) * H + d];

    std::vector<float> h_buf(size_t(S) * H), q_f(size_t(S) * H), k_f(size_t(S) * H), v_f(size_t(S) * H);
    std::vector<uint16_t> q_bf(size_t(S) * H), k_bf(size_t(S) * H), v_bf(size_t(S) * H);
    std::vector<float> attn_f(size_t(S) * H), o_f(size_t(S) * H);
    std::vector<float> gate(size_t(S) * I), up(size_t(S) * I), down(size_t(S) * H);

    for (uint32_t l = 0; l < m.L; ++l) {
        const auto& ly = m.layers[l];
        cpu_rmsnorm(x.data(), ly.ln1.data(), h_buf.data(), S, H, m.eps);
        if (match_bf16_linear_inputs) round_bf16_inplace(h_buf);
        cpu_matmul(h_buf.data(), ly.wq.data(), q_f.data(), S, H, H);
        cpu_matmul(h_buf.data(), ly.wk.data(), k_f.data(), S, H, H);
        cpu_matmul(h_buf.data(), ly.wv.data(), v_f.data(), S, H, H);

        cpu_qk_norm_rope2d_bf16(q_f.data(), ly.q_norm.data(), px.data(), py.data(),
                                q_bf.data(), S, m.n_heads, m.head_dim, m.eps, m.rope_theta);
        cpu_qk_norm_rope2d_bf16(k_f.data(), ly.k_norm.data(), px.data(), py.data(),
                                k_bf.data(), S, m.n_heads, m.head_dim, m.eps, m.rope_theta);
        cpu_rmsnorm(v_f.data(), nullptr, v_f.data(), S * m.n_heads, m.head_dim, m.eps);
        for (size_t i = 0; i < v_f.size(); ++i) v_bf[i] = float_to_bf16_rn_host(v_f[i]);

        cpu_vit_attention_bf16(q_bf.data(), k_bf.data(), v_bf.data(), attn_f.data(),
                               S, m.n_heads, m.head_dim, 1.0f);
        if (match_bf16_attn_ctx) round_bf16_inplace(attn_f);
        cpu_matmul(attn_f.data(), ly.wo.data(), o_f.data(), S, H, H);
        cpu_rmsnorm(o_f.data(), ly.attn_post.data(), o_f.data(), S, H, m.eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o_f[i];

        cpu_rmsnorm(x.data(), ly.ln2.data(), h_buf.data(), S, H, m.eps);
        if (match_bf16_linear_inputs) round_bf16_inplace(h_buf);
        cpu_matmul(h_buf.data(), ly.wgate.data(), gate.data(), S, I, H);
        cpu_matmul(h_buf.data(), ly.wup.data(), up.data(), S, I, H);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (size_t i = 0; i < gate.size(); ++i) {
            float u = gate[i];
            float g = 0.5f * u * (1.0f + std::tanh(kSqrt2OverPi * (u + 0.044715f * u * u * u)));
            gate[i] = g * up[i];
        }
        if (match_bf16_linear_inputs) round_bf16_inplace(gate);
        cpu_matmul(gate.data(), ly.wdown.data(), down.data(), S, H, I);
        cpu_rmsnorm(down.data(), ly.ffn_post.data(), down.data(), S, H, m.eps);
        for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
    }

    const uint32_t oh = gh / m.pool_k, ow = gw / m.pool_k, n_soft = oh * ow;
    std::vector<float> pooled(size_t(n_soft) * H);
    const float pscale = std::sqrt(float(H)) / float(m.pool_k * m.pool_k);
    for (uint32_t r = 0; r < oh; ++r) {
        for (uint32_t c = 0; c < ow; ++c) {
            for (uint32_t d = 0; d < H; ++d) {
                float sum = 0.0f;
                for (uint32_t dr = 0; dr < m.pool_k; ++dr)
                    for (uint32_t dc = 0; dc < m.pool_k; ++dc)
                        sum += x[(size_t(r * m.pool_k + dr) * gw + (c * m.pool_k + dc)) * H + d];
                float v = sum * pscale;
                if (m.use_std_bias_scale) v = (v - m.std_bias[d]) * m.std_scale[d];
                pooled[(size_t(r) * ow + c) * H + d] = v;
            }
        }
    }
    cpu_rmsnorm(pooled.data(), nullptr, pooled.data(), n_soft, H, m.eps);
    if (match_bf16_linear_inputs) round_bf16_inplace(pooled);
    std::vector<float> out(size_t(n_soft) * m.proj_dim);
    cpu_matmul(pooled.data(), m.proj_w.data(), out.data(), n_soft, m.proj_dim, H);
    return out;
}

bool proc_maps_contains(const std::string& needle) {
#ifdef _WIN32
    (void)needle;
    return false;
#else
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find(needle) != std::string::npos) return true;
    }
    return false;
#endif
}

void test_dynamic_stream_and_move(const std::filesystem::path& path, g4::VisionOptions opts,
                                  const g4::PatchInput& input, const std::vector<float>& ref,
                                  float tolerance) {
    struct Stream {
        hipStream_t handle = nullptr;
        ~Stream() { if (handle) (void)hipStreamDestroy(handle); }
    } stream;
    hip_ok(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), "create vision mount stream");
    opts.mode = g4::VisionMode::dynamic;
    g4::VisionEncoder encoder(path, opts);
    g4::ScopedVisionMount mount(encoder, nullptr, 0, stream.handle);

    bool rejected = false;
    try {
        (void)encoder.encode_image_host(input);
    } catch (const std::exception& e) {
        rejected = std::string_view(e.what()).find("encode must use the mount stream") != std::string_view::npos;
    }
    require(rejected, "dynamic encoder accepted a different stream");

    g4::VisionEncoder moved(std::move(encoder));
    const auto got = moved.encode_image_host(input, stream.handle);
    require(max_abs_diff(got, ref) < tolerance, "dynamic encode differed from the reference");
    mount.reset();
    require(!moved.is_gpu_mounted(), "the guard failed to unmount the moved encoder");
}

// --- Test 2: Full Synthetic VisionEncoder End-to-End across F32, F16, BF16, Q8_0 + mmap release + zero-alloc ---
void test_synthetic_end_to_end() {
    std::cout << "[test] End-to-end synthetic VisionEncoder across F32/F16/BF16/Q8_0...\n";
    struct Case { uint32_t dtype; const char* name; uint32_t n_heads; float exact_abs_tol; };
    const std::vector<Case> cases = {
        {0u,  "F32",  2u, 2e-3f},
        {1u,  "F16",  2u, 2e-3f},
        {30u, "BF16", 2u, 6e-3f},
        {8u,  "Q8_0", 4u, 5e-3f},
    };

    for (const auto& tc : cases) {
#ifdef _WIN32
        std::filesystem::path path = std::filesystem::temp_directory_path() /
            ("g4-vision-synth-" + std::to_string(_getpid()) + "-" + tc.name + ".gguf");
#else
        char tmpl[] = "/tmp/g4-vision-synth-XXXXXX";
        int fd = ::mkstemp(tmpl);
        require(fd >= 0, "mkstemp failed");
        ::close(fd);
        std::filesystem::path path(tmpl);
#endif

        auto model_ref = make_synth_model_cfg(tc.dtype, tc.n_heads, path);
        const uint32_t gw = 6, gh = 6, S = gw * gh, P = 3 * model_ref.patch_size * model_ref.patch_size;
        std::vector<float> patches(size_t(S) * P);
        for (size_t i = 0; i < patches.size(); ++i) patches[i] = det_val(i + 555, 1.0f);

        auto ref_exact = cpu_run_vision(model_ref, patches, gw, gh, true, tc.dtype == 30u);
        auto ref_fp32 = cpu_run_vision(model_ref, patches, gw, gh, false, false);

        g4::VisionOptions opts{};
        opts.max_soft_tokens = 70;
        auto insp = g4::inspect_vision(path, opts);
        require(insp.weight_bytes > 0 && insp.scratch_bytes > 0, "inspection bytes must be > 0");
        require(insp.max_patches == 70 * 9, "max_patches mismatch");

        // Construct from path -> GgufReader mmap MUST be released immediately!
        g4::VisionEncoder enc(path, opts);
        require(!proc_maps_contains(path.filename().string()),
                "mmproj GGUF mmap was not released after VisionEncoder construction!");
        g4::PatchInput pin{};
        pin.patches = patches.data();
        pin.grid_w = gw;
        pin.grid_h = gh;
        pin.patch_count = S;
        if (tc.dtype == 0u) {
            test_dynamic_stream_and_move(path, opts, pin, ref_exact, tc.exact_abs_tol);
        }
        // Remove file on disk right now to prove encoder holds zero file/mmap references.
        std::error_code ec;
        std::filesystem::remove(path, ec);
#ifdef _WIN32
        require(!ec, "failed to remove mmproj file on Windows (file handle/mapping still held)");
#endif

        // Verify out_is_device == true works on the very first call (before host encode) with no sync/timing
        DevBuf<float> d_out(ref_exact.size());
        uint32_t n_soft = enc.encode_image(pin, nullptr, d_out.ptr, true);
        hip_ok(hipDeviceSynchronize(), "sync dev encode");
        require(n_soft == (gw / 3) * (gh / 3), "n_soft return mismatch");
        auto got_dev = d_out.download();

        // Check host parity and exact agreement with first device-output call
        auto got_host = enc.encode_image_host(pin, nullptr);
        require(got_host.size() == ref_exact.size(), "output size mismatch");
        require(max_abs_diff(got_dev, got_host) == 0.0f, "device vs host output differed");
        float absd_exact = max_abs_diff(got_host, ref_exact);
        double cos_fp32 = cosine_similarity(got_host, ref_fp32);
        std::cout << "  [" << tc.name << "] exact_max_abs=" << absd_exact
                  << " vs_fp32_cos=" << std::fixed << std::setprecision(6) << cos_fp32 << "\n";
        require(absd_exact < tc.exact_abs_tol,
                std::string(tc.name) + " precision-matched max_abs too high: " + std::to_string(absd_exact));
        require(cos_fp32 > 0.9995,
                std::string(tc.name) + " cosine similarity vs FP32 too low: " + std::to_string(cos_fp32));

        // Verify zero-copy encode_image_device writes directly into internal static scratch (+0 B VRAM)
        uint32_t n_soft_zc = 0;
        const float* d_zc = enc.encode_image_device(pin, nullptr, n_soft_zc);
        require(d_zc != nullptr && n_soft_zc == n_soft, "encode_image_device pointer/count mismatch");
        std::vector<float> got_zc(ref_exact.size());
        hip_ok(hipMemcpy(got_zc.data(), d_zc, got_zc.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download encode_image_device");
        require(max_abs_diff(got_zc, got_host) == 0.0f, "encode_image_device vs host output differed");

        // Zero per-request hipMalloc/hipFree check across 5 consecutive encodes (host + device)
        size_t free_before = 0, total_mem = 0, free_after = 0;
        hip_ok(hipMemGetInfo(&free_before, &total_mem), "hipMemGetInfo before");
        for (int iter = 0; iter < 5; ++iter) {
            auto rep = enc.encode_image_host(pin, nullptr);
            require(max_abs_diff(rep, got_host) == 0.0f, "non-deterministic repeat encode");
            uint32_t n_rep_zc = 0;
            const float* p_rep_zc = enc.encode_image_device(pin, nullptr, n_rep_zc);
            require(p_rep_zc == d_zc && n_rep_zc == n_soft, "encode_image_device must reuse static scratch");
            hip_ok(hipDeviceSynchronize(), "sync repeat encode_image_device");
        }
        hip_ok(hipMemGetInfo(&free_after, &total_mem), "hipMemGetInfo after");
        require(enc.encode_alloc_count() == 0, "encode_alloc_count must remain 0");
        require(free_after == free_before,
                "free VRAM changed during repeated encode_image (" +
                std::to_string(free_before) + " -> " + std::to_string(free_after) + ")");
    }

    // Also test multi-chunk path (S = 2700 > kMaxQkvChunk=2560 and > kMaxMlpChunk=1536)
    {
#ifdef _WIN32
        std::filesystem::path path = std::filesystem::temp_directory_path() /
            ("g4-vision-chunk-" + std::to_string(_getpid()) + ".gguf");
#else
        char tmpl[] = "/tmp/g4-vision-chunk-XXXXXX";
        int fd = ::mkstemp(tmpl);
        require(fd >= 0, "mkstemp chunk failed");
        ::close(fd);
        std::filesystem::path path(tmpl);
#endif

        auto model_ref = make_synth_model_cfg(30u, 2u, path); // BF16
        g4::VisionOptions opts{};
        opts.max_soft_tokens = 560; // max_patches = 5040 > 2560
        g4::VisionEncoder enc(path, opts);
        std::error_code ec;
        std::filesystem::remove(path, ec);

        const uint32_t gw = 60, gh = 45, S = gw * gh; // 2700 patches -> 300 soft tokens
        const uint32_t P = 3 * model_ref.patch_size * model_ref.patch_size;
        std::vector<float> patches(size_t(S) * P);
        for (size_t i = 0; i < patches.size(); ++i) patches[i] = det_val(i + 919, 0.8f);
        g4::PatchInput pin{patches.data(), nullptr, nullptr, gw, gh, S};
        auto out = enc.encode_image_host(pin, nullptr);
        require(out.size() == 300 * model_ref.proj_dim, "chunked output size mismatch");
        for (float v : out) require(std::isfinite(v), "non-finite output in chunked S=2700 path");
        std::cout << "  [BF16 chunked S=2700] PASS (all " << out.size() << " outputs finite)\n";
    }

    std::cout << "[pass] Synthetic end-to-end tests passed.\n";
}

// --- Test 3: Real mmproj GGUF test (optional argv[1]) ---
void test_real_mmproj(const std::filesystem::path& mmproj_path) {
    std::cout << "[test] Real mmproj GGUF test: " << mmproj_path << "\n";

    // Inspect all 5 official Gemma 4 tiers and verify O(S) scratch bounds (never O(S^2)!)
    const uint32_t tiers[] = {70, 140, 280, 560, 1120};
    for (uint32_t tier : tiers) {
        auto insp = g4::inspect_vision(mmproj_path, g4::VisionOptions{tier, 0, false});
        const double w_mib = double(insp.weight_bytes) / (1024.0 * 1024.0);
        const double s_mib = double(insp.scratch_bytes) / (1024.0 * 1024.0);
        const double t_mib = double(insp.total_bytes()) / (1024.0 * 1024.0);
        std::cout << "  tier=" << std::setw(4) << tier
                  << " (S=" << std::setw(5) << insp.max_patches << ")"
                  << " weights=" << std::fixed << std::setprecision(2) << w_mib << " MiB"
                  << " scratch=" << s_mib << " MiB"
                  << " total=" << t_mib << " MiB\n";
        require(insp.projection_dim == 2816, "expected projection_dim=2816");
        require(insp.config.hidden_size == 1152 && insp.config.num_layers == 27 &&
                insp.config.num_heads == 16 && insp.config.head_dim == 72,
                "unexpected Gemma 4 vision config");
        // Strictly bounded O(S) scratchpad: even at 1120 tier (S=10,080), < 160 MiB (vs >6.5 GiB O(S^2))
        require(insp.scratch_bytes < (160ull << 20),
                "scratch arena exceeded 160 MiB O(S) bound at tier " + std::to_string(tier));
    }

    // Load at default 280 tier, verify immediate mmap release
    g4::VisionEncoder enc(mmproj_path, g4::VisionOptions{280, 0, false});
    require(!proc_maps_contains(mmproj_path.filename().string()),
            "real mmproj GGUF mmap was not released after VisionEncoder construction!");

    // Encode deterministic synthetic image (48x48 patches? 48*48=2304 <= 2520 -> 256 soft tokens)
    const uint32_t gw = 48, gh = 48, S = gw * gh;
    const uint32_t P = 3 * 16 * 16;
    std::vector<float> patches(size_t(S) * P);
    for (size_t i = 0; i < patches.size(); ++i) {
        patches[i] = det_val(i + 42, 1.0f);
    }
    g4::PatchInput pin{patches.data(), nullptr, nullptr, gw, gh, S};

    // Warmup
    auto emb0 = enc.encode_image_host(pin, nullptr);
    require(emb0.size() == 256ull * 2816ull, "real mmproj output size mismatch");
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    double l2_sum = 0.0;
    for (float v : emb0) {
        require(std::isfinite(v), "real mmproj produced non-finite embedding");
        min_v = std::min(min_v, v);
        max_v = std::max(max_v, v);
        l2_sum += double(v) * double(v);
    }
    const double rms = std::sqrt(l2_sum / double(emb0.size()));
    std::cout << "  real mmproj encode (S=2304 -> N_soft=256): min=" << min_v
              << " max=" << max_v << " rms=" << rms << "\n";
    require(max_v > min_v && rms > 1e-4, "real mmproj output appears degenerate/constant");

    // End-to-end parity against exact scalar FP32 attention oracle on real 27-layer mmproj
    {
        g4::vision_gpu::set_force_scalar_attention(true);
        auto emb_scalar = enc.encode_image_host(pin, nullptr);
        g4::vision_gpu::set_force_scalar_attention(false);
        const float ma = max_abs_diff(emb0, emb_scalar);
        const double cos_real = cosine_similarity(emb0, emb_scalar);
        std::cout << "  real mmproj WMMA vs scalar oracle (S=2304): max_abs="
                  << std::fixed << std::setprecision(6) << ma
                  << " cosine=" << std::setprecision(8) << cos_real << "\n";
        require(cos_real >= 0.9999,
                "real mmproj WMMA vs scalar cosine below 0.9999: " + std::to_string(cos_real));
    }

    // Zero-copy encode_image_device check + zero-alloc & determinism check across 3 consecutive encodes
    size_t free_before = 0, total_mem = 0, free_after = 0;
    hip_ok(hipMemGetInfo(&free_before, &total_mem), "hipMemGetInfo before real");
    {
        uint32_t n_soft_zc = 0;
        const float* d_zc = enc.encode_image_device(pin, nullptr, n_soft_zc);
        require(d_zc != nullptr && n_soft_zc == 256u, "real mmproj encode_image_device count mismatch");
        std::vector<float> emb_zc(emb0.size());
        hip_ok(hipMemcpy(emb_zc.data(), d_zc, emb_zc.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download real encode_image_device");
        require(max_abs_diff(emb_zc, emb0) == 0.0f, "real mmproj encode_image_device mismatch");
    }
    for (int i = 0; i < 3; ++i) {
        auto emb = enc.encode_image_host(pin, nullptr);
        require(max_abs_diff(emb, emb0) == 0.0f, "real mmproj non-deterministic repeat");
    }
    hip_ok(hipMemGetInfo(&free_after, &total_mem), "hipMemGetInfo after real");
    require(enc.encode_alloc_count() == 0, "encode_alloc_count must be 0");
    require(free_after == free_before, "VRAM delta detected during real mmproj encode");

    std::cout << "[pass] Real mmproj GGUF test passed (0 B VRAM delta, mmap released).\n";

    // Packed varlen multi-image batch test: decoupled tier=70, max_batch_soft_tokens=1120.
    // Verifies mixed-resolution (2x 70 + 1x 280) and 10-image 70-tier packed vs sequential parity
    // plus zero-copy encode_images_device exact match and 0 B VRAM delta.
    {
        g4::VisionOptions bopts{};
        bopts.max_soft_tokens = 70;
        bopts.max_batch_soft_tokens = 1120;
        g4::VisionEncoder benc(mmproj_path, bopts);
        require(benc.inspection().max_soft_tokens == 70u &&
                benc.inspection().max_batch_soft_tokens == 1120u &&
                benc.inspection().max_patches == 1120u * 9u,
                "decoupled vision batch inspection mismatch");

        const uint32_t P_b = 3u * 16u * 16u;
        const uint32_t D_proj = benc.inspection().projection_dim;
        // Mixed resolutions: img0 = 24x24 (576 patches, 64 soft), img1 = 48x48 (2304 patches, 256 soft), img2 = 24x24 (576 patches, 64 soft)
        struct Spec { uint32_t gw, gh, seed; };
        const Spec specs[3] = {{24u, 24u, 11u}, {48u, 48u, 73u}, {24u, 24u, 137u}};
        std::vector<std::vector<float>> seq_embs(3);
        std::vector<float> packed_patches;
        std::vector<uint32_t> patch_offs(3);
        for (size_t i = 0; i < 3; ++i) {
            const uint32_t Si = specs[i].gw * specs[i].gh;
            patch_offs[i] = static_cast<uint32_t>(packed_patches.size() / P_b);
            const size_t base = packed_patches.size();
            packed_patches.resize(base + size_t(Si) * P_b);
            for (size_t k = 0; k < size_t(Si) * P_b; ++k) {
                packed_patches[base + k] = det_val(k + specs[i].seed * 97u, 1.0f);
            }
            g4::PatchInput p{packed_patches.data() + base, nullptr, nullptr, specs[i].gw, specs[i].gh, Si};
            seq_embs[i] = benc.encode_image_host(p, nullptr);
        }
        std::vector<g4::PatchInput> batch_in(3);
        for (size_t i = 0; i < 3; ++i) {
            const uint32_t Si = specs[i].gw * specs[i].gh;
            batch_in[i] = {packed_patches.data() + size_t(patch_offs[i]) * P_b, nullptr, nullptr, specs[i].gw, specs[i].gh, Si};
        }
        std::vector<uint32_t> soffs, scnts;
        auto batch_host = benc.encode_images_host(batch_in, nullptr, &soffs, &scnts);
        require(soffs.size() == 3 && scnts.size() == 3 &&
                scnts[0] == 64u && scnts[1] == 256u && scnts[2] == 64u &&
                soffs[0] == 0u && soffs[1] == 64u && soffs[2] == 320u,
                "packed batch soft offsets/counts mismatch");

        size_t fb = 0, fa = 0, tm = 0;
        hip_ok(hipMemGetInfo(&fb, &tm), "hipMemGetInfo before packed device");
        std::vector<uint32_t> dev_offs, dev_cnts;
        const float* dev_ptr = benc.encode_images_device(batch_in, nullptr, dev_offs, dev_cnts);
        std::vector<float> batch_dev(batch_host.size());
        hip_ok(hipMemcpy(batch_dev.data(), dev_ptr, batch_dev.size() * sizeof(float), hipMemcpyDeviceToHost),
               "download packed encode_images_device");
        hip_ok(hipMemGetInfo(&fa, &tm), "hipMemGetInfo after packed device");
        require(fa == fb && benc.encode_alloc_count() == 0, "VRAM delta during packed encode_images_device");
        require(max_abs_diff(batch_dev, batch_host) == 0.0f, "packed device vs host mismatch");

        for (size_t i = 0; i < 3; ++i) {
            std::vector<float> slice(
                batch_host.begin() + size_t(soffs[i]) * D_proj,
                batch_host.begin() + size_t(soffs[i] + scnts[i]) * D_proj);
            const float ma = max_abs_diff(slice, seq_embs[i]);
            const double cs = cosine_similarity(slice, seq_embs[i]);
            std::cout << "  packed vs sequential img[" << i << "] (" << specs[i].gw << "x" << specs[i].gh
                      << "): max_abs=" << std::fixed << std::setprecision(6) << ma
                      << " cos=" << std::setprecision(8) << cs << "\n";
            // Different hipBLASLt split-K / tile algorithms across chunk remainders (e.g. N=768 vs 1536)
            // can shift 1-ULP BF16 boundaries over 27 layers (~cos 0.99996, matching WMMA-vs-scalar oracle).
            require(cs >= 0.99995 && ma <= 0.35f,
                    "packed multi-image parity drift on img " + std::to_string(i));
        }
        // Also verify cross-image attention isolation: perturbing img[1] patches MUST leave img[0]
        // and img[2] outputs 0-bit identical in packed mode!
        {
            std::vector<float> mod_patches = packed_patches;
            const size_t img1_base = size_t(patch_offs[1]) * P_b;
            for (size_t k = 0; k < size_t(specs[1].gw * specs[1].gh) * P_b; ++k) {
                mod_patches[img1_base + k] = -mod_patches[img1_base + k] * 0.5f + 0.25f;
            }
            std::vector<g4::PatchInput> mod_in(3);
            for (size_t i = 0; i < 3; ++i) {
                const uint32_t Si = specs[i].gw * specs[i].gh;
                mod_in[i] = {mod_patches.data() + size_t(patch_offs[i]) * P_b, nullptr, nullptr, specs[i].gw, specs[i].gh, Si};
            }
            auto mod_host = benc.encode_images_host(mod_in, nullptr);
            std::vector<float> s0_orig(batch_host.begin() + size_t(soffs[0]) * D_proj,
                                       batch_host.begin() + size_t(soffs[0] + scnts[0]) * D_proj);
            std::vector<float> s0_mod(mod_host.begin() + size_t(soffs[0]) * D_proj,
                                      mod_host.begin() + size_t(soffs[0] + scnts[0]) * D_proj);
            std::vector<float> s2_orig(batch_host.begin() + size_t(soffs[2]) * D_proj,
                                       batch_host.begin() + size_t(soffs[2] + scnts[2]) * D_proj);
            std::vector<float> s2_mod(mod_host.begin() + size_t(soffs[2]) * D_proj,
                                      mod_host.begin() + size_t(soffs[2] + scnts[2]) * D_proj);
            const float iso0 = max_abs_diff(s0_orig, s0_mod);
            const float iso2 = max_abs_diff(s2_orig, s2_mod);
            std::cout << "  cross-image isolation (perturb img[1]): img[0] diff=" << iso0
                      << " img[2] diff=" << iso2 << "\n";
            require(iso0 == 0.0f && iso2 == 0.0f, "cross-image leakage detected in packed batch!");
        }
        std::cout << "[pass] Packed varlen multi-image batch parity & zero-copy device handoff passed.\n";
    }
}

void bench_real_mmproj(const std::filesystem::path& mmproj_path) {
    std::cout << "\n[bench] 5-trial median VisionEncoder benchmark (280 / 560 / 1120 tiers + 10-img 70 packed)...\n";
    struct TierCfg { uint32_t tier, gw, gh; };
    const TierCfg cfgs[] = {
        {280u, 48u, 48u},  // S=2304, N_soft=256 (1024x1024 -> 768x768)
        {560u, 69u, 69u},  // S=4761, N_soft=529 (1024x1024 -> 1104x1104)
        {1120u, 99u, 99u}, // S=9801, N_soft=1089 (1024x1024 -> 1584x1584)
    };
    const uint32_t P = 3 * 16 * 16;
    for (const auto& tc : cfgs) {
        const uint32_t S = tc.gw * tc.gh;
        std::vector<float> patches(size_t(S) * P);
        for (size_t i = 0; i < patches.size(); ++i) patches[i] = det_val(i + 42 + tc.tier, 1.0f);
        g4::PatchInput pin{patches.data(), nullptr, nullptr, tc.gw, tc.gh, S};

        g4::VisionEncoder enc(mmproj_path, g4::VisionOptions{tc.tier, 0, false});
        const auto& insp = enc.inspection();
        // Warmup
        auto emb_opt = enc.encode_image_host(pin, nullptr);
        std::vector<double> ms;
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            emb_opt = enc.encode_image_host(pin, nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        auto sorted = ms;
        std::sort(sorted.begin(), sorted.end());
        std::cout << "  [tier=" << std::setw(4) << tc.tier << " S=" << std::setw(4) << S
                  << " scratch=" << std::fixed << std::setprecision(2)
                  << (double(insp.scratch_bytes) / (1024.0 * 1024.0)) << " MiB]"
                  << " median=" << std::setprecision(3) << sorted[2] << " ms (trials:";
        for (double x : ms) std::cout << " " << x;
        std::cout << ")\n";
    }

    // 10-image 70-tier (10 x 576 = 5,760 patches, 640 soft tokens) sequential vs packed on SAME arena (1120)
    {
        constexpr size_t B = 10;
        constexpr uint32_t gw = 24u, gh = 24u, S1 = gw * gh;
        std::vector<float> packed(B * size_t(S1) * P);
        std::vector<g4::PatchInput> inputs(B);
        for (size_t b = 0; b < B; ++b) {
            const size_t base = b * size_t(S1) * P;
            for (size_t i = 0; i < size_t(S1) * P; ++i) packed[base + i] = det_val(i + b * 31u, 1.0f);
            inputs[b] = {packed.data() + base, nullptr, nullptr, gw, gh, S1};
        }
        g4::VisionEncoder enc(mmproj_path, g4::VisionOptions{70u, 1120u, false});
        // Warmup both
        for (size_t b = 0; b < B; ++b) (void)enc.encode_image_host(inputs[b], nullptr);
        (void)enc.encode_images_host(inputs, nullptr);

        std::vector<double> seq_ms, pack_ms;
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t b = 0; b < B; ++b) (void)enc.encode_image_host(inputs[b], nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            seq_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)enc.encode_images_host(inputs, nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            pack_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        auto s_seq = seq_ms, s_pack = pack_ms;
        std::sort(s_seq.begin(), s_seq.end());
        std::sort(s_pack.begin(), s_pack.end());
        std::cout << "  [10-img 70 S=5760 same-arena=1120] sequential=" << std::setprecision(3) << s_seq[2]
                  << " ms vs packed=" << s_pack[2] << " ms (speedup="
                  << std::setprecision(2) << (s_seq[2] / s_pack[2]) << "x)\n";
    }
}

void test_parallel_rgb_byte_cap() {
    auto make_solid_bmp = [](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
        const uint32_t stride = (w * 3u + 3u) & ~3u;
        const uint32_t pix_bytes = stride * h;
        const uint32_t file_size = 54u + pix_bytes;
        std::vector<uint8_t> out(file_size, 0);
        out[0] = 'B'; out[1] = 'M';
        auto put32 = [&](size_t off, uint32_t v) {
            out[off + 0] = uint8_t(v & 0xFFu);
            out[off + 1] = uint8_t((v >> 8) & 0xFFu);
            out[off + 2] = uint8_t((v >> 16) & 0xFFu);
            out[off + 3] = uint8_t((v >> 24) & 0xFFu);
        };
        put32(2, file_size);
        put32(10, 54u);
        put32(14, 40u);
        put32(18, w);
        put32(22, h);
        out[26] = 1;
        out[28] = 24;
        put32(34, pix_bytes);
        std::vector<uint8_t> row(stride, 0);
        for (uint32_t x = 0; x < w; ++x) {
            row[x * 3 + 0] = b;
            row[x * 3 + 1] = g;
            row[x * 3 + 2] = r;
        }
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(out.data() + 54u + size_t(y) * stride, row.data(), stride);
        }
        return out;
    };
    // 4 x 2048x2048 (12 MiB RGB each = 48 MiB total) under an explicit 18 MiB semaphore cap
    // must serialize so peak_inflight_rgb_bytes <= 18 MiB.
    auto bmp_a = make_solid_bmp(2048, 2048, 220, 20, 20);
    auto bmp_b = make_solid_bmp(2048, 2048, 20, 220, 20);
    auto bmp_c = make_solid_bmp(2048, 2048, 20, 20, 220);
    auto bmp_d = make_solid_bmp(2048, 2048, 220, 220, 20);
    std::vector<std::span<const uint8_t>> spans = {bmp_a, bmp_b, bmp_c, bmp_d};
    g4::ImagePreprocessOptions popts{};
    popts.max_soft_tokens = 70;
    popts.max_threads = 4;
    g4::ImageLimits lim{};
    lim.max_encoded_bytes = 32ull << 20;
    g4::PackedImageBatch batch;
    constexpr size_t kCap18 = 18ull << 20;
    g4::preprocess_gemma4_images_parallel(spans, popts, lim, batch, kCap18);
    require(batch.geometries.size() == 4, "parallel byte-cap batch count mismatch");
    require(batch.peak_inflight_rgb_bytes <= kCap18,
            "RGB byte semaphore exceeded 18 MiB cap: " + std::to_string(batch.peak_inflight_rgb_bytes));
    std::cout << "[pass] Parallel RGB byte-semaphore cap verified (4x 12 MiB under 18 MiB cap -> peak="
              << (batch.peak_inflight_rgb_bytes >> 20) << " MiB).\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool bench_only = false;
        std::string mmproj_path;
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--bench") {
                bench_only = true;
            } else if (mmproj_path.empty()) {
                mmproj_path = argv[i];
            }
        }
        if (bench_only) {
            require(!mmproj_path.empty(), "--bench requires mmproj path");
            bench_real_mmproj(mmproj_path);
            return 0;
        }
        test_parallel_rgb_byte_cap();
        test_kernels_parity();
        test_attention_large_finite_scores();
        test_attention_scales_q_before_dot();
        test_attention_value_range_concurrent();
        test_synthetic_end_to_end();
        if (!mmproj_path.empty()) {
            test_real_mmproj(mmproj_path);
        }
        std::cout << "ALL VISION TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
