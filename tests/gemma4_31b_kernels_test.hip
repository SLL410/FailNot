#include "g4/models/gemma4_31b_kernels.hpp"
#include "g4/models/gemma4_31b_blas.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4;
using namespace g4::gpu;

namespace {

void hip_ok(hipError_t e, const char* msg) {
    if (e != hipSuccess) {
        std::cerr << "HIP ERROR (" << msg << "): " << hipGetErrorString(e) << "\n";
        std::exit(1);
    }
}

template<typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) hip_ok(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() { if (ptr) (void)hipFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        if (v.empty()) return;
        hip_ok(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0) hip_ok(hipMemcpy(out.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost), "D2H");
        return out;
    }
    void zero() {
        if (count > 0) hip_ok(hipMemset(ptr, 0, count * sizeof(T)), "memset");
    }
};

// Generate exact-FP16-representable Q4_0 weights (matching real Gemma 4 QAT checkpoints):
// scales are powers of 2 / 3-zero-mantissa FP16 values so scale * [-8..7] round-trips FP16 exactly.
std::vector<uint8_t> make_q4_weights(int rows, int cols, uint32_t seed, bool exact_half = true) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Exact-half friendly scales (small powers of 2 and 1.25/1.5x multiples)
    const float exact_scales[] = {0.015625f, 0.03125f, 0.0625f, 0.046875f, 0.0234375f, 0.0390625f};
    std::uniform_int_distribution<int> sc_idx(0, 5);
    std::uniform_real_distribution<float> sc_any(0.01f, 0.08f);

    const int blocks = cols / 32;
    std::vector<uint8_t> buf(size_t(rows) * blocks * 18, 0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            uint8_t* p = buf.data() + (size_t(r) * blocks + b) * 18;
            const float sf = exact_half ? exact_scales[sc_idx(rng)] : sc_any(rng);
            __half h = __float2half_rn(sf);
            std::memcpy(p, &h, 2);
            for (int i = 0; i < 16; ++i) {
                const uint8_t lo = uint8_t(nib_dist(rng));
                const uint8_t hi = uint8_t(nib_dist(rng));
                p[2 + i] = uint8_t(lo | (hi << 4));
            }
        }
    }
    return buf;
}

std::vector<double> dequant_q4_cpu_f64(const std::vector<uint8_t>& w, int rows, int cols) {
    const int blocks = cols / 32;
    std::vector<double> out(size_t(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* p = w.data() + (size_t(r) * blocks + b) * 18;
            __half h;
            std::memcpy(&h, p, 2);
            const double d = double(__half2float(h));
            for (int i = 0; i < 16; ++i) {
                const uint8_t packed = p[2 + i];
                out[size_t(r) * cols + b * 32 + i]      = d * double(int(packed & 0xFu) - 8);
                out[size_t(r) * cols + b * 32 + 16 + i] = d * double(int(packed >> 4) - 8);
            }
        }
    }
    return out;
}

std::vector<float> make_rand_f32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

double max_abs_diff(const std::vector<float>& got, const std::vector<double>& ref) {
    if (got.size() != ref.size()) {
        std::cerr << "Size mismatch: " << got.size() << " vs " << ref.size() << "\n";
        std::exit(1);
    }
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
        m = std::max(m, std::abs(double(got[i]) - ref[i]));
    }
    return m;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) std::exit(1);
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::infinity();
        m = std::max(m, std::abs(double(a[i]) - double(b[i])));
    }
    return m;
}

void check_tol(const char* name, double err, double tol) {
    std::printf("  [%-44s] max_abs = %.3e (tol %.1e) %s\n",
                name, err, tol, (err <= tol) ? "PASS" : "FAIL");
    if (!(err <= tol)) {
        std::cerr << "FAILED: " << name << " err=" << err << " > tol=" << tol << "\n";
        std::exit(1);
    }
}

void cpu_rms_norm_f64(const double* x, const double* w, double* out, int cols, double eps) {
    double s = 0.0;
    for (int i = 0; i < cols; ++i) s += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(s / double(cols) + eps);
    for (int i = 0; i < cols; ++i) out[i] = w ? (x[i] * inv * w[i]) : (x[i] * inv);
}

void cpu_rope_neox_f64(double* v, int dim, uint32_t pos, double base, const float* freqs) {
    const int half = dim / 2;
    for (int j = 0; j < half; ++j) {
        double factor = 1.0;
        if (freqs) {
            if (freqs[j] >= 1e20f) continue;
            factor = double(freqs[j]);
        }
        const double theta = double(pos) * std::pow(base, -2.0 * double(j) / double(dim)) / factor;
        const double cs = std::cos(theta);
        const double sn = std::sin(theta);
        const double x0 = v[j];
        const double x1 = v[j + half];
        v[j]        = x0 * cs - x1 * sn;
        v[j + half] = x0 * sn + x1 * cs;
    }
}

double cpu_gelu_tanh_f64(double x) {
    constexpr double kSqrt2OverPi = 0.79788456080286535588;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
}

// ============================================================================
// Test 1: Norms & Dense Fusions (Cols = 256, 512, 1024, 5376)
// ============================================================================
void test_norms_and_fusions() {
    std::printf("=== Test 1: Norms & Dense Fusions ===\n");
    const float eps = 1e-6f;
    const int widths[] = {256, 512, 1024, 5376};
    for (int cols : widths) {
        const int rows = 5;
        auto hx = make_rand_f32(size_t(rows) * cols, 100 + cols);
        auto hw = make_rand_f32(cols, 200 + cols, 0.5f, 1.5f);
        DevBuf<float> dx(hx.size()), dw(hw.size()), dout(hx.size());
        dx.upload(hx); dw.upload(hw);

        rms_norm_31b(dx.ptr, dw.ptr, dout.ptr, rows, cols, eps);
        hip_ok(hipDeviceSynchronize(), "rms_norm");
        auto got = dout.download();

        std::vector<double> ref(hx.size());
        std::vector<double> xd(cols), wd(cols);
        for (int c = 0; c < cols; ++c) wd[c] = hw[c];
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) xd[c] = hx[size_t(r) * cols + c];
            cpu_rms_norm_f64(xd.data(), wd.data(), ref.data() + size_t(r) * cols, cols, eps);
        }
        std::string label = "rms_norm_31b cols=" + std::to_string(cols);
        check_tol(label.c_str(), max_abs_diff(got, ref), 1e-5);
    }

    // post_attn_norm_dense_31b & ffn_finish_dense_31b for 1024 and 5376
    const int dense_widths[] = {1024, 5376};
    for (int cols : dense_widths) {
        const int rows = 4;
        auto hatt = make_rand_f32(size_t(rows) * cols, 300 + cols);
        auto hres = make_rand_f32(size_t(rows) * cols, 400 + cols);
        auto hpw  = make_rand_f32(cols, 500 + cols, 0.5f, 1.5f);
        auto hfw  = make_rand_f32(cols, 600 + cols, 0.5f, 1.5f);
        auto hnw  = make_rand_f32(cols, 700 + cols, 0.5f, 1.5f);
        std::vector<float> hsc = {0.73f};

        DevBuf<float> datt(hatt.size()), dres(hres.size()), dpw(cols), dfw(cols), dnw(cols);
        DevBuf<float> dffn(hatt.size()), dnext(hatt.size()), dsc(1);
        datt.upload(hatt); dres.upload(hres); dpw.upload(hpw); dfw.upload(hfw); dnw.upload(hnw); dsc.upload(hsc);

        // In-place res_out == res_in
        post_attn_norm_dense_31b(datt.ptr, dpw.ptr, dres.ptr, dfw.ptr, dres.ptr, dffn.ptr, rows, cols, eps);
        hip_ok(hipDeviceSynchronize(), "post_attn_norm_dense");
        auto got_res = dres.download();
        auto got_ffn = dffn.download();

        std::vector<double> ref_res(hatt.size()), ref_ffn(hatt.size());
        std::vector<double> pw(cols), fw(cols), nw(cols), tmp(cols), a(cols);
        for (int c = 0; c < cols; ++c) { pw[c] = hpw[c]; fw[c] = hfw[c]; nw[c] = hnw[c]; }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) a[c] = hatt[size_t(r) * cols + c];
            cpu_rms_norm_f64(a.data(), pw.data(), tmp.data(), cols, eps);
            for (int c = 0; c < cols; ++c) ref_res[size_t(r) * cols + c] = double(hres[size_t(r) * cols + c]) + tmp[c];
            cpu_rms_norm_f64(ref_res.data() + size_t(r) * cols, fw.data(), ref_ffn.data() + size_t(r) * cols, cols, eps);
        }
        check_tol(("post_attn_norm res cols=" + std::to_string(cols)).c_str(), max_abs_diff(got_res, ref_res), 1e-5);
        check_tol(("post_attn_norm ffn cols=" + std::to_string(cols)).c_str(), max_abs_diff(got_ffn, ref_ffn), 1e-5);

        // ffn_finish_dense_31b with fused next_norm_out
        ffn_finish_dense_31b(datt.ptr, dpw.ptr, dres.ptr, dsc.ptr, dnw.ptr, dres.ptr, dnext.ptr, rows, cols, eps);
        hip_ok(hipDeviceSynchronize(), "ffn_finish_dense");
        auto got_out = dres.download();
        auto got_next = dnext.download();

        std::vector<double> ref_out(hatt.size()), ref_next(hatt.size());
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) a[c] = hatt[size_t(r) * cols + c];
            cpu_rms_norm_f64(a.data(), pw.data(), tmp.data(), cols, eps);
            for (int c = 0; c < cols; ++c) {
                ref_out[size_t(r) * cols + c] = (ref_res[size_t(r) * cols + c] + tmp[c]) * double(hsc[0]);
            }
            cpu_rms_norm_f64(ref_out.data() + size_t(r) * cols, nw.data(), ref_next.data() + size_t(r) * cols, cols, eps);
        }
        check_tol(("ffn_finish out cols=" + std::to_string(cols)).c_str(), max_abs_diff(got_out, ref_out), 1e-5);
        check_tol(("ffn_finish next_norm cols=" + std::to_string(cols)).c_str(), max_abs_diff(got_next, ref_next), 1e-5);
    }
}

// ============================================================================
// Test 2: Q4 Matvec B=1..8, Multi-Proj, Gate-Up-GeGLU, WMMA Small-N, Embed, Argmax
// ============================================================================
void test_q4_linear_and_helpers() {
    std::printf("=== Test 2: Q4 Linear, Gate-Up-GeGLU, WMMA Small-N & Helpers ===\n");
    const int rows = 256, cols = 5376;
    auto hw = make_q4_weights(rows, cols, 1001, true);
    auto hw_f64 = dequant_q4_cpu_f64(hw, rows, cols);
    auto hw2 = make_q4_weights(128, cols, 1002, true);
    auto hw2_f64 = dequant_q4_cpu_f64(hw2, 128, cols);
    auto hw_up = make_q4_weights(rows, cols, 1003, true);
    auto hw_up_f64 = dequant_q4_cpu_f64(hw_up, rows, cols);

    DevBuf<uint8_t> dw(hw.size()), dw2(hw2.size()), dw_up(hw_up.size());
    dw.upload(hw); dw2.upload(hw2); dw_up.upload(hw_up);

    // q4_matvec_batch_31b for B = 1..8
    for (int B = 1; B <= 8; ++B) {
        auto hx = make_rand_f32(size_t(B) * cols, 2000 + B, -0.5f, 0.5f);
        DevBuf<float> dx(hx.size()), dy(size_t(B) * rows);
        dx.upload(hx);
        q4_matvec_batch_31b(dw.ptr, dx.ptr, dy.ptr, rows, cols, B);
        hip_ok(hipDeviceSynchronize(), "q4_matvec_batch");
        auto got = dy.download();

        std::vector<double> ref(size_t(B) * rows, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += hw_f64[size_t(r) * cols + c] * double(hx[size_t(b) * cols + c]);
                ref[size_t(b) * rows + r] = s;
            }
        }
        check_tol(("q4_matvec_batch_31b B=" + std::to_string(B)).c_str(), max_abs_diff(got, ref), 1e-4);
    }

    // q4_multi_proj_31b (count=2, B=8)
    {
        const int B = 8;
        auto hx = make_rand_f32(size_t(B) * cols, 2100, -0.5f, 0.5f);
        DevBuf<float> dx(hx.size()), dy1(size_t(B) * rows), dy2(size_t(B) * 128);
        dx.upload(hx);
        Q4Proj31B projs[2] = {{dw.ptr, dy1.ptr, rows}, {dw2.ptr, dy2.ptr, 128}};
        q4_multi_proj_31b(projs, 2, dx.ptr, cols, B);
        hip_ok(hipDeviceSynchronize(), "q4_multi_proj");
        auto g1 = dy1.download();
        auto g2 = dy2.download();

        std::vector<double> r1(size_t(B) * rows, 0.0), r2(size_t(B) * 128, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += hw_f64[size_t(r) * cols + c] * double(hx[size_t(b) * cols + c]);
                r1[size_t(b) * rows + r] = s;
            }
            for (int r = 0; r < 128; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += hw2_f64[size_t(r) * cols + c] * double(hx[size_t(b) * cols + c]);
                r2[size_t(b) * 128 + r] = s;
            }
        }
        check_tol("q4_multi_proj_31b proj0 B=8", max_abs_diff(g1, r1), 1e-4);
        check_tol("q4_multi_proj_31b proj1 B=8", max_abs_diff(g2, r2), 1e-4);
    }

    // q4_gate_up_gelu_31b (B=1, 4, 8)
    for (int B : {1, 4, 8}) {
        auto hx = make_rand_f32(size_t(B) * cols, 2200 + B, -0.3f, 0.3f);
        DevBuf<float> dx(hx.size()), dout(size_t(B) * rows);
        dx.upload(hx);
        q4_gate_up_gelu_31b(dw.ptr, dw_up.ptr, dx.ptr, dout.ptr, rows, cols, B);
        hip_ok(hipDeviceSynchronize(), "q4_gate_up_gelu");
        auto got = dout.download();

        std::vector<double> ref(size_t(B) * rows, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < rows; ++r) {
                double sg = 0.0, su = 0.0;
                for (int c = 0; c < cols; ++c) {
                    const double xv = double(hx[size_t(b) * cols + c]);
                    sg += hw_f64[size_t(r) * cols + c] * xv;
                    su += hw_up_f64[size_t(r) * cols + c] * xv;
                }
                ref[size_t(b) * rows + r] = cpu_gelu_tanh_f64(sg) * su;
            }
        }
        check_tol(("q4_gate_up_gelu_31b B=" + std::to_string(B)).c_str(), max_abs_diff(got, ref), 5e-4);
    }

    // q4_wmma_small_n_31b (B=2, 7, 8, 16)
    for (int B : {2, 7, 8, 16}) {
        auto hx = make_rand_f32(size_t(B) * cols, 2300 + B, -0.5f, 0.5f);
        DevBuf<float> dx(hx.size()), dy(size_t(B) * rows);
        dx.upload(hx);
        q4_wmma_small_n_31b(dw.ptr, dx.ptr, dy.ptr, rows, cols, B);
        hip_ok(hipDeviceSynchronize(), "q4_wmma_small_n");
        auto got = dy.download();

        std::vector<double> ref(size_t(B) * rows, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < rows; ++r) {
                double s = 0.0;
                for (int c = 0; c < cols; ++c) s += hw_f64[size_t(r) * cols + c] * double(hx[size_t(b) * cols + c]);
                ref[size_t(b) * rows + r] = s;
            }
        }
        check_tol(("q4_wmma_small_n_31b B=" + std::to_string(B)).c_str(), max_abs_diff(got, ref), 5e-4);
    }

    // embed_concat_31b + softcap_logits_31b + argmax_batch_31b
    {
        const int small_vocab = 64;
        auto hemb = make_q4_weights(small_vocab, 5376, 2400, true);
        auto hemb_f64 = dequant_q4_cpu_f64(hemb, small_vocab, 5376);
        auto hh = make_rand_f32(5376, 2401);
        std::vector<uint32_t> htok = {17u};
        const float sc = std::sqrt(5376.0f);

        DevBuf<uint8_t> demb(hemb.size());
        DevBuf<uint32_t> dtok(1);
        DevBuf<float> dh(5376), dxh(10752);
        demb.upload(hemb); dtok.upload(htok); dh.upload(hh);
        embed_concat_31b(demb.ptr, dtok.ptr, dh.ptr, dxh.ptr, sc);
        hip_ok(hipDeviceSynchronize(), "embed_concat");
        auto got = dxh.download();
        std::vector<double> ref(10752);
        for (int c = 0; c < 5376; ++c) {
            ref[c] = hemb_f64[size_t(17) * 5376 + c] * double(sc);
            ref[5376 + c] = double(hh[c]);
        }
        check_tol("embed_concat_31b [10752]", max_abs_diff(got, ref), 1e-4);

        // argmax_batch_31b with softcap=30 and NaN row
        const int V = 8192, B = 3;
        auto hlog = make_rand_f32(size_t(B) * V, 2500, -10.0f, 10.0f);
        hlog[0 * V + 1234] = 42.0f;
        hlog[1 * V + 7777] = 99.0f;
        hlog[2 * V + 500]  = std::numeric_limits<float>::quiet_NaN();
        DevBuf<float> dlog(hlog.size()), dvals(B);
        DevBuf<int32_t> dids(B);
        dlog.upload(hlog);
        const size_t ws_b = argmax_batch_31b_workspace_bytes(V, B);
        DevBuf<uint8_t> dws(ws_b);
        argmax_batch_31b(dlog.ptr, V, dids.ptr, B, dws.ptr, ws_b, dvals.ptr, 30.0f);
        hip_ok(hipDeviceSynchronize(), "argmax_batch");
        auto ids = dids.download();
        auto vals = dvals.download();
        const bool ok = (ids[0] == 1234 && ids[1] == 7777 && ids[2] == -1 && std::isnan(vals[2]));
        check_tol("argmax_batch_31b softcap+NaN", ok ? 0.0 : 1.0, 0.0);
    }
}

// ============================================================================
// Test 3: Q4Blas31B (K = 5376, 16384, 21504 inside 64 MiB arena)
// ============================================================================
void test_q4_blas_31b() {
    std::printf("=== Test 3: Q4Blas31B (K=5376, 16384, 21504 in 64 MiB) ===\n");
    Q4Blas31B blas;
    DevBuf<uint32_t> dstat(1);

    struct Shape { int N, M, K; const char* name; };
    const Shape shapes[] = {
        {64,  256,   5376,  "Q4Blas31B N=64 M=256 K=5376"},
        {32,  5376,  16384, "Q4Blas31B N=32 M=5376 K=16384"},
        {32,  5376,  21504, "Q4Blas31B N=32 M=5376 K=21504"},
        {16,  21504, 5376,  "Q4Blas31B N=16 M=21504 K=5376"},
    };

    for (const auto& s : shapes) {
        auto hw = make_q4_weights(s.M, s.K, 3000 + s.K + s.M, true);
        auto hx = make_rand_f32(size_t(s.N) * s.K, 3100 + s.K, -0.25f, 0.25f);
        DevBuf<uint8_t> dw(hw.size());
        DevBuf<float> dx(hx.size()), dy(size_t(s.N) * s.M);
        dw.upload(hw); dx.upload(hx);

        // Compute FP64 reference on a sampled subset of rows (all rows for M<=256, 64 rows for huge M)
        // so the test finishes quickly while covering every M-tile and K-tile!
        std::vector<int> check_rows;
        const int step = std::max(1, s.M / 64);
        for (int r = 0; r < s.M; r += step) check_rows.push_back(r);
        if (check_rows.back() != s.M - 1) check_rows.push_back(s.M - 1);

        std::vector<double> ref(size_t(s.N) * check_rows.size(), 0.0);
        const int blocks = s.K / 32;
        for (size_t ri = 0; ri < check_rows.size(); ++ri) {
            const int r = check_rows[ri];
            std::vector<double> wrow(s.K);
            for (int b = 0; b < blocks; ++b) {
                const uint8_t* p = hw.data() + (size_t(r) * blocks + b) * 18;
                __half h; std::memcpy(&h, p, 2);
                const double d = double(__half2float(h));
                for (int i = 0; i < 16; ++i) {
                    const uint8_t pk = p[2 + i];
                    wrow[b * 32 + i]      = d * double(int(pk & 0xFu) - 8);
                    wrow[b * 32 + 16 + i] = d * double(int(pk >> 4) - 8);
                }
            }
            for (int n = 0; n < s.N; ++n) {
                double acc = 0.0;
                for (int c = 0; c < s.K; ++c) acc += wrow[c] * double(hx[size_t(n) * s.K + c]);
                ref[size_t(n) * check_rows.size() + ri] = acc;
            }
        }

        // Lossless 2-pass (skip_lo = false)
        blas.set_fast_mode(false);
        dstat.zero();
        blas.enqueue(dw.ptr, dx.ptr, dy.ptr, s.N, s.M, s.K, dstat.ptr);
        hip_ok(hipDeviceSynchronize(), "Q4Blas31B lossless");
        auto got_all = dy.download();
        auto st = dstat.download();
        double err_2pass = 0.0;
        for (int n = 0; n < s.N; ++n) {
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const float g = got_all[size_t(n) * s.M + check_rows[ri]];
                err_2pass = std::max(err_2pass, std::abs(double(g) - ref[size_t(n) * check_rows.size() + ri]));
            }
        }
        check_tol((std::string(s.name) + " [2-pass]").c_str(), st[0] ? 999.0 : err_2pass, 2e-3);

        // Fast 1-pass (skip_lo = true)
        blas.set_fast_mode(true);
        dstat.zero();
        blas.enqueue(dw.ptr, dx.ptr, dy.ptr, s.N, s.M, s.K, dstat.ptr);
        hip_ok(hipDeviceSynchronize(), "Q4Blas31B skip_lo");
        got_all = dy.download();
        double err_1pass = 0.0;
        for (int n = 0; n < s.N; ++n) {
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const float g = got_all[size_t(n) * s.M + check_rows[ri]];
                err_1pass = std::max(err_1pass, std::abs(double(g) - ref[size_t(n) * check_rows.size() + ri]));
            }
        }
        check_tol((std::string(s.name) + " [skip_lo]").c_str(), err_1pass, 2e-2);
    }
}

// ============================================================================
// Test 4: Local SWA Attention (QH=32, KVH=16, D=256, G=2, W=1024, Ring Wrap & MTP)
// ============================================================================
void test_local_swa_attention() {
    std::printf("=== Test 4: Local SWA Attention (QH=32, KVH=16, D=256, Ring Wrap & MTP) ===\n");
    constexpr int QH = 32, KVH = 16, D = 256, G = 2;
    constexpr uint32_t CAP = 1056;
    constexpr uint32_t TOTAL_POS = 1120; // wraps ring buffer past 1056!
    const float eps = 1e-6f;

    auto hqw = make_rand_f32(D, 4001, 0.15f, 0.35f);
    auto hkw = make_rand_f32(D, 4002, 0.15f, 0.35f);
    DevBuf<float> dqw(D), dkw(D);
    dqw.upload(hqw); dkw.upload(hkw);

    // Populate TOTAL_POS tokens into FP32 and FP16 ring caches, keeping exact FP64 K/V history.
    auto hk_raw_all = make_rand_f32(size_t(TOTAL_POS) * KVH * D, 4003, -0.5f, 0.5f);
    auto hv_raw_all = make_rand_f32(size_t(TOTAL_POS) * KVH * D, 4004, -0.5f, 0.5f);

    std::vector<double> k_hist_f64(size_t(TOTAL_POS) * KVH * D);
    std::vector<double> v_hist_f64(size_t(TOTAL_POS) * KVH * D);
    std::vector<double> kw_d(D);
    for (int d = 0; d < D; ++d) kw_d[d] = hkw[d];
    for (uint32_t pos = 0; pos < TOTAL_POS; ++pos) {
        for (int kh = 0; kh < KVH; ++kh) {
            std::vector<double> ktmp(D), vtmp(D);
            for (int d = 0; d < D; ++d) {
                ktmp[d] = hk_raw_all[(size_t(pos) * KVH + kh) * D + d];
                vtmp[d] = hv_raw_all[(size_t(pos) * KVH + kh) * D + d];
            }
            cpu_rms_norm_f64(ktmp.data(), kw_d.data(), k_hist_f64.data() + (size_t(pos) * KVH + kh) * D, D, eps);
            cpu_rope_neox_f64(k_hist_f64.data() + (size_t(pos) * KVH + kh) * D, D, pos, 10000.0, nullptr);
            cpu_rms_norm_f64(vtmp.data(), nullptr, v_hist_f64.data() + (size_t(pos) * KVH + kh) * D, D, eps);
        }
    }

    DevBuf<float> dk_raw(hk_raw_all.size()), dv_raw(hv_raw_all.size());
    dk_raw.upload(hk_raw_all); dv_raw.upload(hv_raw_all);

    auto run_local_fmt = [&](KvFormat fmt, double tol, const char* tag) {
        const size_t cache_bytes = size_t(CAP) * kv_token_bytes(fmt, KVH, D);
        DevBuf<uint8_t> dck(cache_bytes), dcv(cache_bytes);
        dck.zero(); dcv.zero();

        KvStore31BParams sp{};
        sp.batch = TOTAL_POS;
        sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
        sp.capacity = CAP; sp.start_position = 0; sp.ring = true;
        sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 10000.0;
        qkv_norm_rope_kvstore_local_31b(nullptr, dk_raw.ptr, dv_raw.ptr, dqw.ptr, dkw.ptr,
                                        dck.ptr, dcv.ptr, nullptr, sp);
        hip_ok(hipDeviceSynchronize(), "local kvstore");

        // Test single-session causal verify (B = 8 at positions TOTAL_POS-8 .. TOTAL_POS-1)
        const int B = 8;
        std::vector<uint32_t> hpos(B);
        for (int b = 0; b < B; ++b) hpos[b] = TOTAL_POS - B + b;
        auto hq_raw = make_rand_f32(size_t(B) * QH * D, 4100 + int(fmt), -0.5f, 0.5f);
        DevBuf<float> dq(hq_raw.size()), dout(hq_raw.size());
        DevBuf<uint32_t> dpos(B);
        dq.upload(hq_raw); dpos.upload(hpos);

        // Apply Q norm + RoPE via q_norm_rope_mtp_31b (exact same Q transform!)
        q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, nullptr, dpos.ptr, B, QH, D, eps, 10000.0);

        Attn31BParams ap{};
        ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
        ap.capacity = CAP; ap.window = 1024; ap.ring = true;
        ap.separate_caches = false; ap.exclusive_kv_end = false; ap.splits = 16;
        const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
        DevBuf<uint8_t> dws(ws_b);
        decode_attn_local_31b(dq.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos.ptr,
                              dout.ptr, dws.ptr, ws_b, ap);
        hip_ok(hipDeviceSynchronize(), "decode_attn_local");
        auto got = dout.download();

        // FP64 oracle for verify B=8
        auto hq_rot = dq.download();
        std::vector<double> ref(size_t(B) * QH * D, 0.0);
        for (int b = 0; b < B; ++b) {
            const uint32_t pos = hpos[b];
            const uint32_t k_start = (pos + 1 > 1024) ? (pos + 1 - 1024) : 0;
            const uint32_t k_end = pos + 1;
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                std::vector<double> scores(k_end - k_start);
                double mx = -1e300;
                for (uint32_t pk = k_start; pk < k_end; ++pk) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += double(hq_rot[(size_t(b) * QH + qh) * D + d]) *
                               k_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                    }
                    scores[pk - k_start] = dot;
                    mx = std::max(mx, dot);
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = k_start; pk < k_end; ++pk) {
                    const double w = std::exp(scores[pk - k_start] - mx);
                    l += w;
                    for (int d = 0; d < D; ++d) acc[d] += w * v_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                }
                for (int d = 0; d < D; ++d) ref[(size_t(b) * QH + qh) * D + d] = acc[d] / l;
            }
        }
        check_tol((std::string("local SWA verify B=8 ring ") + tag).c_str(), max_abs_diff(got, ref), tol);

        // MTP exclusive_kv_end = true at pos0 = TOTAL_POS (attends [TOTAL_POS-1023 .. TOTAL_POS-1])
        if (fmt == KvFormat::f32 || fmt == KvFormat::f16) {
            std::vector<uint32_t> hpos_mtp = {TOTAL_POS};
            DevBuf<uint32_t> dpos_mtp(1);
            dpos_mtp.upload(hpos_mtp);
            DevBuf<float> dq_mtp(QH * D), dout_mtp(QH * D);
            std::vector<float> hq_mtp = make_rand_f32(QH * D, 4200, -0.5f, 0.5f);
            dq_mtp.upload(hq_mtp);
            q_norm_rope_mtp_31b(dq_mtp.ptr, dqw.ptr, nullptr, dpos_mtp.ptr, 1, QH, D, eps, 10000.0);

            Attn31BParams mp = ap;
            mp.batch = 1; mp.exclusive_kv_end = true; mp.splits = 16;
            decode_attn_local_31b(dq_mtp.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos_mtp.ptr,
                                  dout_mtp.ptr, dws.ptr, ws_b, mp);
            hip_ok(hipDeviceSynchronize(), "mtp local excl");
            auto got_mtp = dout_mtp.download();
            auto hq_mtp_rot = dq_mtp.download();

            std::vector<double> ref_mtp(QH * D, 0.0);
            const uint32_t k_start = TOTAL_POS + 1 - 1024;
            const uint32_t k_end = TOTAL_POS;
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                std::vector<double> scores(k_end - k_start);
                double mx = -1e300;
                for (uint32_t pk = k_start; pk < k_end; ++pk) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += double(hq_mtp_rot[qh * D + d]) * k_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                    }
                    scores[pk - k_start] = dot;
                    mx = std::max(mx, dot);
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = k_start; pk < k_end; ++pk) {
                    const double w = std::exp(scores[pk - k_start] - mx);
                    l += w;
                    for (int d = 0; d < D; ++d) acc[d] += w * v_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                }
                for (int d = 0; d < D; ++d) ref_mtp[qh * D + d] = acc[d] / l;
            }
            check_tol((std::string("local SWA MTP exclusive_kv_end ") + tag).c_str(), max_abs_diff(got_mtp, ref_mtp), tol);
        }

        // BlasLocalAttn31B prefill (N=32 at start_position=TOTAL_POS-32 with ring wrap)
        if (fmt == KvFormat::f16) {
            const int N = 32;
            const uint32_t start_pos = TOTAL_POS - N;
            auto hq_pf = make_rand_f32(size_t(N) * QH * D, 4300, -0.5f, 0.5f);
            DevBuf<float> dq_pf(hq_pf.size()), dout_pf(hq_pf.size());
            dq_pf.upload(hq_pf);

            BlasLocalAttn31B blas_local(64, 512);
            PrefillAttn31BParams pp{};
            pp.query_heads = QH; pp.kv_heads = KVH; pp.head_dim = D;
            pp.start_position = start_pos; pp.N = N;
            pp.kv_begin = 0; pp.kv_end = TOTAL_POS;
            pp.capacity = CAP; pp.window = 1024; pp.ring = true;
            pp.k_fmt = fmt; pp.v_fmt = fmt;
            blas_local.enqueue(dq_pf.ptr, dck.ptr, dcv.ptr, dout_pf.ptr, pp);
            hip_ok(hipDeviceSynchronize(), "BlasLocalAttn31B");
            auto got_pf = dout_pf.download();

            std::vector<double> ref_pf(size_t(N) * QH * D, 0.0);
            for (int n = 0; n < N; ++n) {
                const uint32_t pos = start_pos + n;
                const uint32_t ks = pos + 1 - 1024;
                const uint32_t ke = pos + 1;
                for (int qh = 0; qh < QH; ++qh) {
                    const int kh = qh / G;
                    std::vector<double> sc(ke - ks);
                    double mx = -1e300;
                    for (uint32_t pk = ks; pk < ke; ++pk) {
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += double(hq_pf[(size_t(n) * QH + qh) * D + d]) * k_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                        sc[pk - ks] = dot;
                        mx = std::max(mx, dot);
                    }
                    double l = 0.0;
                    std::vector<double> acc(D, 0.0);
                    for (uint32_t pk = ks; pk < ke; ++pk) {
                        const double w = std::exp(sc[pk - ks] - mx);
                        l += w;
                        for (int d = 0; d < D; ++d) acc[d] += w * v_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                    }
                    for (int d = 0; d < D; ++d) ref_pf[(size_t(n) * QH + qh) * D + d] = acc[d] / l;
                }
            }
            check_tol("BlasLocalAttn31B tiled prefill FP16", max_abs_diff(got_pf, ref_pf), 3e-3);
        }
    };

    run_local_fmt(KvFormat::f32,  1e-5, "F32");
    run_local_fmt(KvFormat::f16,  1e-3, "F16");
    run_local_fmt(KvFormat::q8_0, 3e-2, "Q8_0");
    run_local_fmt(KvFormat::q4_0, 2e-1, "Q4_0");

    // Test stage_write=true + BlasLocalAttn31B with split history + staged K/V + bidir span
    {
        const uint32_t hist_len = 1040;
        const int stage_len = 32;
        const size_t hist_bytes = size_t(CAP) * kv_token_bytes(KvFormat::f16, KVH, D);
        const size_t stg_bytes = size_t(stage_len) * kv_token_bytes(KvFormat::f16, KVH, D);
        DevBuf<uint8_t> dck(hist_bytes), dcv(hist_bytes), dsk(stg_bytes), dsv(stg_bytes);

        KvStore31BParams sp_hist{};
        sp_hist.batch = hist_len; sp_hist.query_heads = QH; sp_hist.kv_heads = KVH; sp_hist.head_dim = D;
        sp_hist.capacity = CAP; sp_hist.start_position = 0; sp_hist.ring = true;
        sp_hist.k_fmt = KvFormat::f16; sp_hist.v_fmt = KvFormat::f16; sp_hist.eps = eps; sp_hist.rope_base = 10000.0;
        qkv_norm_rope_kvstore_local_31b(nullptr, dk_raw.ptr, dv_raw.ptr, dqw.ptr, dkw.ptr,
                                        dck.ptr, dcv.ptr, nullptr, sp_hist);

        // Stage tokens [hist_len .. hist_len + stage_len) into linear scratch [0..stage_len)
        KvStore31BParams sp_stg = sp_hist;
        sp_stg.batch = stage_len; sp_stg.start_position = hist_len;
        sp_stg.capacity = uint32_t(stage_len); sp_stg.stage_write = true;
        qkv_norm_rope_kvstore_local_31b(nullptr,
                                        dk_raw.ptr + size_t(hist_len) * KVH * D,
                                        dv_raw.ptr + size_t(hist_len) * KVH * D,
                                        dqw.ptr, dkw.ptr, dsk.ptr, dsv.ptr, nullptr, sp_stg);

        auto hq_pf = make_rand_f32(size_t(stage_len) * QH * D, 4400, -0.5f, 0.5f);
        DevBuf<float> dq_pf(hq_pf.size()), dout_pf(hq_pf.size());
        dq_pf.upload(hq_pf);

        BlasLocalAttn31B blas_local(64, 512);
        PrefillAttn31BParams pp{};
        pp.query_heads = QH; pp.kv_heads = KVH; pp.head_dim = D;
        pp.start_position = hist_len; pp.N = stage_len;
        pp.kv_begin = 0; pp.kv_end = hist_len + stage_len;
        pp.capacity = CAP; pp.window = 1024; pp.ring = true;
        pp.k_fmt = KvFormat::f16; pp.v_fmt = KvFormat::f16;
        pp.stage_k = dsk.ptr; pp.stage_v = dsv.ptr;
        pp.stage_begin = hist_len; pp.stage_count = uint32_t(stage_len);
        pp.bidir_span_count = 1;
        pp.bidir_spans[0] = BidirSpan{hist_len + 4, hist_len + 20};
        blas_local.enqueue(dq_pf.ptr, dck.ptr, dcv.ptr, dout_pf.ptr, pp);
        hip_ok(hipDeviceSynchronize(), "BlasLocalAttn31B staged+bidir");
        auto got = dout_pf.download();

        std::vector<double> ref(size_t(stage_len) * QH * D, 0.0);
        for (int n = 0; n < stage_len; ++n) {
            const uint32_t pos = hist_len + n;
            const uint32_t ks = pos + 1 - 1024;
            const uint32_t ke = (pos >= hist_len + 4 && pos < hist_len + 20) ? (hist_len + 20) : (pos + 1);
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                std::vector<double> sc(ke - ks);
                double mx = -1e300;
                for (uint32_t pk = ks; pk < ke; ++pk) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(hq_pf[(size_t(n) * QH + qh) * D + d]) * k_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                    sc[pk - ks] = dot;
                    mx = std::max(mx, dot);
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = ks; pk < ke; ++pk) {
                    const double w = std::exp(sc[pk - ks] - mx);
                    l += w;
                    for (int d = 0; d < D; ++d) acc[d] += w * v_hist_f64[(size_t(pk) * KVH + kh) * D + d];
                }
                for (int d = 0; d < D; ++d) ref[(size_t(n) * QH + qh) * D + d] = acc[d] / l;
            }
        }
        check_tol("BlasLocalAttn31B stage_write+bidir F16", max_abs_diff(got, ref), 1e-3);
    }
}

// ============================================================================
// Test 5: Global Single-Tensor k_eq_v == Dual-KV == FP64 Oracle (Linear, Paged, MTP, Prefill)
// ============================================================================
void test_global_keqv_attention() {
    std::printf("=== Test 5: Global k_eq_v == Dual-KV == FP64 Oracle (Linear, Paged, MTP, Prefill) ===\n");
    constexpr int QH = 32, KVH = 4, D = 512, G = 8;
    constexpr uint32_t SEQ_LEN = 300;
    constexpr uint32_t CAP = 320;
    const float eps = 1e-6f;

    // Exact Gemma 4 proportional RoPE table: [0..63] = 1.0f, [64..255] = 1e30f
    std::vector<float> hfreqs(256, 1e30f);
    for (int i = 0; i < 64; ++i) hfreqs[i] = 1.0f;

    auto hqw = make_rand_f32(D, 5001, 0.12f, 0.28f);
    auto hkw = make_rand_f32(D, 5002, 0.12f, 0.28f);
    auto hk_raw_all = make_rand_f32(size_t(SEQ_LEN) * KVH * D, 5003, -0.5f, 0.5f);

    DevBuf<float> dqw(D), dkw(D), dfreqs(256), dk_raw(hk_raw_all.size());
    dqw.upload(hqw); dkw.upload(hkw); dfreqs.upload(hfreqs); dk_raw.upload(hk_raw_all);

    // Exact FP64 ground truth for S (V) and K_rot = RoPE_prop(S * w_k_norm)
    std::vector<double> s_hist(size_t(SEQ_LEN) * KVH * D);
    std::vector<double> k_hist(size_t(SEQ_LEN) * KVH * D);
    for (uint32_t pos = 0; pos < SEQ_LEN; ++pos) {
        for (int kh = 0; kh < KVH; ++kh) {
            std::vector<double> raw(D);
            for (int d = 0; d < D; ++d) raw[d] = hk_raw_all[(size_t(pos) * KVH + kh) * D + d];
            double* s_ptr = s_hist.data() + (size_t(pos) * KVH + kh) * D;
            double* k_ptr = k_hist.data() + (size_t(pos) * KVH + kh) * D;
            cpu_rms_norm_f64(raw.data(), nullptr, s_ptr, D, eps);
            for (int d = 0; d < D; ++d) k_ptr[d] = s_ptr[d] * double(hkw[d]);
            cpu_rope_neox_f64(k_ptr, D, pos, 1000000.0, hfreqs.data());
        }
    }

    // Build a shuffled physical page table for paged KV verification (64 tokens/page)
    const uint32_t num_pages = kv_pages_for_tokens(CAP); // 5 pages
    std::vector<int32_t> hpage_table = {3, 1, 4, 0, 2};
    DevBuf<int32_t> dpage_table(num_pages);
    dpage_table.upload(hpage_table);

    auto run_global_fmt = [&](KvFormat fmt, double tol_oracle, double tol_keqv_vs_dual, const char* tag) {
        const size_t bytes_lin = size_t(CAP) * kv_token_bytes(fmt, KVH, D);
        const size_t bytes_paged = size_t(num_pages * kKvPageTokens) * kv_token_bytes(fmt, KVH, D);

        DevBuf<uint8_t> d_keqv_lin(bytes_lin);
        DevBuf<uint8_t> d_dual_k(bytes_lin), d_dual_v(bytes_lin);
        DevBuf<uint8_t> d_keqv_paged(bytes_paged);

        // Store linear k_eq_v (SINGLE tensor S!)
        KvStore31BParams sp{};
        sp.batch = SEQ_LEN; sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
        sp.capacity = CAP; sp.start_position = 0; sp.ring = false; sp.keqv = true;
        sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 1000000.0;
        qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                             d_keqv_lin.ptr, nullptr, nullptr, sp);

        // Store linear dual-KV (!keqv)
        KvStore31BParams sp_dual = sp;
        sp_dual.keqv = false;
        qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                             d_dual_k.ptr, d_dual_v.ptr, nullptr, sp_dual);

        // Store paged k_eq_v
        KvStore31BParams sp_paged = sp;
        sp_paged.page_table = dpage_table.ptr;
        sp_paged.page_table_stride = num_pages;
        sp_paged.sessions[0] = 0;
        qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                             d_keqv_paged.ptr, nullptr, nullptr, sp_paged);
        hip_ok(hipDeviceSynchronize(), "global kvstore");

        // Verify B=8 causal decode [SEQ_LEN-8 .. SEQ_LEN-1]
        const int B = 8;
        std::vector<uint32_t> hpos(B);
        for (int b = 0; b < B; ++b) hpos[b] = SEQ_LEN - B + b;
        auto hq_raw = make_rand_f32(size_t(B) * QH * D, 5100 + int(fmt), -0.5f, 0.5f);
        DevBuf<float> dq(hq_raw.size()), dout_keqv(hq_raw.size()), dout_dual(hq_raw.size()), dout_paged(hq_raw.size());
        DevBuf<uint32_t> dpos(B);
        dq.upload(hq_raw); dpos.upload(hpos);
        q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, dfreqs.ptr, dpos.ptr, B, QH, D, eps, 1000000.0);

        Attn31BParams ap{};
        ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
        ap.capacity = CAP; ap.window = 0; ap.ring = false;
        ap.separate_caches = false; ap.exclusive_kv_end = false; ap.keqv = true; ap.splits = 16;
        const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
        DevBuf<uint8_t> dws(ws_b);

        decode_attn_global_keqv_31b(dq.ptr, d_keqv_lin.ptr, dkw.ptr, fmt, dpos.ptr,
                                    dout_keqv.ptr, dws.ptr, ws_b, ap);

        Attn31BParams ap_dual = ap;
        ap_dual.keqv = false;
        decode_attn_global_keqv_31b(dq.ptr, d_dual_k.ptr, dkw.ptr, fmt, dpos.ptr,
                                    dout_dual.ptr, dws.ptr, ws_b, ap_dual, nullptr, d_dual_v.ptr, fmt);

        Attn31BParams ap_paged = ap;
        ap_paged.page_table = dpage_table.ptr;
        ap_paged.page_table_stride = num_pages;
        ap_paged.sessions[0] = 0;
        decode_attn_global_keqv_31b(dq.ptr, d_keqv_paged.ptr, dkw.ptr, fmt, dpos.ptr,
                                    dout_paged.ptr, dws.ptr, ws_b, ap_paged);
        hip_ok(hipDeviceSynchronize(), "decode_attn_global");

        auto got_keqv  = dout_keqv.download();
        auto got_dual  = dout_dual.download();
        auto got_paged = dout_paged.download();
        auto hq_rot    = dq.download();

        // FP64 oracle
        std::vector<double> ref(size_t(B) * QH * D, 0.0);
        for (int b = 0; b < B; ++b) {
            const uint32_t ke = hpos[b] + 1;
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                std::vector<double> sc(ke);
                double mx = -1e300;
                for (uint32_t pk = 0; pk < ke; ++pk) {
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(hq_rot[(size_t(b) * QH + qh) * D + d]) * k_hist[(size_t(pk) * KVH + kh) * D + d];
                    sc[pk] = dot;
                    mx = std::max(mx, dot);
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = 0; pk < ke; ++pk) {
                    const double w = std::exp(sc[pk] - mx);
                    l += w;
                    for (int d = 0; d < D; ++d) acc[d] += w * s_hist[(size_t(pk) * KVH + kh) * D + d];
                }
                for (int d = 0; d < D; ++d) ref[(size_t(b) * QH + qh) * D + d] = acc[d] / l;
            }
        }

        check_tol((std::string("global k_eq_v vs FP64 oracle ") + tag).c_str(), max_abs_diff(got_keqv, ref), tol_oracle);
        check_tol((std::string("global k_eq_v == dual-KV ") + tag).c_str(), max_abs_diff_f32(got_keqv, got_dual), tol_keqv_vs_dual);
        check_tol((std::string("global k_eq_v paged == linear ") + tag).c_str(), max_abs_diff_f32(got_keqv, got_paged), 0.0);

        // MTP exclusive_kv_end = true (paged & linear at pos0 = SEQ_LEN)
        if (fmt == KvFormat::f32 || fmt == KvFormat::f16) {
            std::vector<uint32_t> hp_mtp = {SEQ_LEN};
            DevBuf<uint32_t> dp_mtp(1);
            dp_mtp.upload(hp_mtp);
            auto hq_m = make_rand_f32(QH * D, 5200, -0.5f, 0.5f);
            DevBuf<float> dq_m(QH * D), do_m_keqv(QH * D), do_m_dual(QH * D);
            dq_m.upload(hq_m);
            q_norm_rope_mtp_31b(dq_m.ptr, dqw.ptr, dfreqs.ptr, dp_mtp.ptr, 1, QH, D, eps, 1000000.0);

            Attn31BParams mp = ap_paged;
            mp.batch = 1; mp.exclusive_kv_end = true;
            decode_attn_global_keqv_31b(dq_m.ptr, d_keqv_paged.ptr, dkw.ptr, fmt, dp_mtp.ptr,
                                        do_m_keqv.ptr, dws.ptr, ws_b, mp);
            Attn31BParams mp_d = ap_dual;
            mp_d.batch = 1; mp_d.exclusive_kv_end = true;
            decode_attn_global_keqv_31b(dq_m.ptr, d_dual_k.ptr, dkw.ptr, fmt, dp_mtp.ptr,
                                        do_m_dual.ptr, dws.ptr, ws_b, mp_d, nullptr, d_dual_v.ptr, fmt);
            hip_ok(hipDeviceSynchronize(), "global mtp excl");
            check_tol((std::string("global MTP excl k_eq_v(paged)==dual ") + tag).c_str(),
                      max_abs_diff_f32(do_m_keqv.download(), do_m_dual.download()), tol_keqv_vs_dual);
        }

        // BlasGlobalAttn31B multi-tile prefill (tile_tokens=128 over SEQ_LEN=300, N=32)
        if (fmt == KvFormat::f16) {
            const int N = 32;
            const uint32_t start_pos = SEQ_LEN - N;
            auto hq_pf = make_rand_f32(size_t(N) * QH * D, 5300, -0.5f, 0.5f);
            DevBuf<float> dq_pf(hq_pf.size()), do_pf_keqv(hq_pf.size()), do_pf_dual(hq_pf.size()), do_pf_paged(hq_pf.size());
            dq_pf.upload(hq_pf);

            BlasGlobalAttn31B blas_glob(64, 128);
            PrefillAttn31BParams pp{};
            pp.query_heads = QH; pp.kv_heads = KVH; pp.head_dim = D;
            pp.start_position = start_pos; pp.N = N;
            pp.kv_begin = 0; pp.kv_end = SEQ_LEN;
            pp.capacity = CAP; pp.window = 0; pp.ring = false; pp.keqv = true;
            pp.k_fmt = fmt; pp.v_fmt = fmt;

            blas_glob.enqueue(dq_pf.ptr, d_keqv_lin.ptr, dkw.ptr, dfreqs.ptr, do_pf_keqv.ptr, pp);

            PrefillAttn31BParams pp_dual = pp;
            pp_dual.keqv = false;
            blas_glob.enqueue(dq_pf.ptr, d_dual_k.ptr, dkw.ptr, dfreqs.ptr, do_pf_dual.ptr, pp_dual, nullptr, d_dual_v.ptr);

            PrefillAttn31BParams pp_paged = pp;
            pp_paged.page_table = dpage_table.ptr;
            blas_glob.enqueue(dq_pf.ptr, d_keqv_paged.ptr, dkw.ptr, dfreqs.ptr, do_pf_paged.ptr, pp_paged);
            hip_ok(hipDeviceSynchronize(), "BlasGlobalAttn31B");

            auto g_keqv  = do_pf_keqv.download();
            auto g_dual  = do_pf_dual.download();
            auto g_paged = do_pf_paged.download();
            check_tol("BlasGlobalAttn31B k_eq_v == dual-KV F16", max_abs_diff_f32(g_keqv, g_dual), 1e-3);
            check_tol("BlasGlobalAttn31B paged == linear F16",   max_abs_diff_f32(g_keqv, g_paged), 0.0);
        }
    };

    run_global_fmt(KvFormat::f32,  1e-5, 1e-5, "F32");
    run_global_fmt(KvFormat::f16,  1e-3, 1e-3, "F16");
    run_global_fmt(KvFormat::q8_0, 3e-2, 3e-2, "Q8_0");
    run_global_fmt(KvFormat::q4_0, 2e-1, 2e-1, "Q4_0");

    // High-position 128K+ proportional RoPE test (pos = 131072..131079) proving zero float-angle drift!
    {
        constexpr uint32_t HIGH_BASE = 131072; // page 2048
        constexpr uint32_t HIGH_LEN = 16;
        const uint32_t pt_stride = (HIGH_BASE + HIGH_LEN) / kKvPageTokens + 1;
        std::vector<int32_t> hpt(pt_stride, 0);
        hpt[HIGH_BASE >> kKvPageShift] = 0;
        DevBuf<int32_t> dpt(pt_stride);
        dpt.upload(hpt);

        const size_t pool_bytes = size_t(kKvPageTokens) * kv_token_bytes(KvFormat::f32, KVH, D);
        DevBuf<uint8_t> d_s_pool(pool_bytes), d_k_pool(pool_bytes), d_v_pool(pool_bytes);

        KvStore31BParams sp{};
        sp.batch = HIGH_LEN; sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
        sp.start_position = HIGH_BASE; sp.ring = false; sp.keqv = true;
        sp.k_fmt = KvFormat::f32; sp.v_fmt = KvFormat::f32; sp.eps = eps; sp.rope_base = 1000000.0;
        sp.page_table = dpt.ptr; sp.page_table_stride = pt_stride; sp.sessions[0] = 0;
        qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                             d_s_pool.ptr, nullptr, nullptr, sp);
        KvStore31BParams sp_d = sp;
        sp_d.keqv = false;
        qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                             d_k_pool.ptr, d_v_pool.ptr, nullptr, sp_d);

        std::vector<uint32_t> hpos = {HIGH_BASE + HIGH_LEN - 1};
        DevBuf<uint32_t> dpos(1); dpos.upload(hpos);
        auto hq = make_rand_f32(QH * D, 5999, -0.5f, 0.5f);
        DevBuf<float> dq(QH * D), do_keqv(QH * D), do_dual(QH * D);
        dq.upload(hq);
        q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, dfreqs.ptr, dpos.ptr, 1, QH, D, eps, 1000000.0);

        Attn31BParams ap{};
        ap.batch = 1; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
        ap.kv_begin = HIGH_BASE; ap.window = 0; ap.ring = false; ap.keqv = true; ap.splits = 1;
        ap.page_table = dpt.ptr; ap.page_table_stride = pt_stride; ap.sessions[0] = 0;
        decode_attn_global_keqv_31b(dq.ptr, d_s_pool.ptr, dkw.ptr, KvFormat::f32, dpos.ptr,
                                    do_keqv.ptr, nullptr, 0, ap);
        Attn31BParams ap_d = ap; ap_d.keqv = false;
        decode_attn_global_keqv_31b(dq.ptr, d_k_pool.ptr, dkw.ptr, KvFormat::f32, dpos.ptr,
                                    do_dual.ptr, nullptr, 0, ap_d, nullptr, d_v_pool.ptr, KvFormat::f32);
        hip_ok(hipDeviceSynchronize(), "high-pos 128K keqv");
        check_tol("global k_eq_v == dual-KV @ pos=131087 F32",
                  max_abs_diff_f32(do_keqv.download(), do_dual.download()), 1e-6);
    }

    // Multi-session separate_caches=true (B=4) test for global k_eq_v (linear offsets)
    {
        constexpr int B = 4;
        const size_t sess_bytes = size_t(CAP) * kv_token_bytes(KvFormat::f16, KVH, D);
        DevBuf<uint8_t> d_all_s(B * sess_bytes);
        d_all_s.zero();

        // Populate each of 4 sessions with different prefixes (lens: 32, 64, 96, 128)
        const uint32_t lens[B] = {32, 64, 96, 128};
        for (int s = 0; s < B; ++s) {
            KvStore31BParams sp{};
            sp.batch = int(lens[s]); sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
            sp.capacity = CAP; sp.start_position = 0; sp.ring = false; sp.keqv = true;
            sp.k_fmt = KvFormat::f16; sp.eps = eps; sp.rope_base = 1000000.0;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_raw.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_all_s.ptr + size_t(s) * sess_bytes, nullptr, nullptr, sp);
        }

        std::vector<uint32_t> hpos = {lens[0] - 1, lens[1] - 1, lens[2] - 1, lens[3] - 1};
        DevBuf<uint32_t> dpos(B); dpos.upload(hpos);
        auto hq = make_rand_f32(size_t(B) * QH * D, 5888, -0.5f, 0.5f);
        DevBuf<float> dq(hq.size()), dout_batched(hq.size()), dout_single(QH * D);
        dq.upload(hq);
        q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, dfreqs.ptr, dpos.ptr, B, QH, D, eps, 1000000.0);

        Attn31BParams ap{};
        ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
        ap.capacity = CAP; ap.window = 0; ap.ring = false;
        ap.separate_caches = true; ap.keqv = true; ap.splits = 8;
        for (int s = 0; s < B; ++s) ap.cache_k_byte_offsets[s] = int64_t(s) * int64_t(sess_bytes);
        const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
        DevBuf<uint8_t> dws(ws_b);

        decode_attn_global_keqv_31b(dq.ptr, d_all_s.ptr, dkw.ptr, KvFormat::f16, dpos.ptr,
                                    dout_batched.ptr, dws.ptr, ws_b, ap);
        hip_ok(hipDeviceSynchronize(), "multi-session keqv");
        auto got_b = dout_batched.download();

        // Compare every session b against independent B=1 call!
        double max_diff = 0.0;
        for (int s = 0; s < B; ++s) {
            Attn31BParams ap1 = ap;
            ap1.batch = 1; ap1.separate_caches = false; ap1.cache_k_byte_offsets[0] = 0;
            decode_attn_global_keqv_31b(dq.ptr + size_t(s) * QH * D,
                                        d_all_s.ptr + size_t(s) * sess_bytes,
                                        dkw.ptr, KvFormat::f16, dpos.ptr + s,
                                        dout_single.ptr, dws.ptr, ws_b, ap1);
            hip_ok(hipDeviceSynchronize(), "single-session keqv");
            auto got_1 = dout_single.download();
            std::vector<float> slice(got_b.begin() + size_t(s) * QH * D,
                                     got_b.begin() + size_t(s + 1) * QH * D);
            max_diff = std::max(max_diff, max_abs_diff_f32(slice, got_1));
        }
        check_tol("global k_eq_v separate_caches B=4 == B=1", max_diff, 0.0);
    }
}

// ============================================================================
// Test 6: Microbenchmark B=1 vs B=8 Single-Weight-Read Effective GB/s
// ============================================================================
void run_microbench() {
    std::printf("=== Test 6: RX 7900 XTX Single-Weight-Read Microbenchmark ===\n");
    constexpr int M = 21504, K = 5376; // Real Gemma 4 31B ffn_gate / ffn_up shape (65.03 MB)
    const size_t w_bytes = size_t(M) * (K / 32) * 18;
    auto hw = make_q4_weights(M, K, 6001, true);
    auto hw2 = make_q4_weights(M, K, 6002, true);
    auto hx = make_rand_f32(size_t(16) * K, 6003, -0.5f, 0.5f);

    DevBuf<uint8_t> dw(hw.size()), dw2(hw2.size());
    DevBuf<float> dx(hx.size()), dy(size_t(16) * M);
    dw.upload(hw); dw2.upload(hw2); dx.upload(hx);

    hipEvent_t t0, t1;
    hip_ok(hipEventCreate(&t0), "ev0");
    hip_ok(hipEventCreate(&t1), "ev1");

    auto bench = [&](const char* label, double total_w_bytes, int iters, auto&& fn) {
        for (int i = 0; i < 5; ++i) fn();
        hip_ok(hipDeviceSynchronize(), "warmup");
        hip_ok(hipEventRecord(t0), "t0");
        for (int i = 0; i < iters; ++i) fn();
        hip_ok(hipEventRecord(t1), "t1");
        hip_ok(hipEventSynchronize(t1), "sync");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, t0, t1), "elapsed");
        const double avg_ms = double(ms) / iters;
        const double gbps = (total_w_bytes / 1e9) / (avg_ms / 1e3);
        std::printf("  %-36s : %.4f ms  (eff weight BW = %.1f GB/s)\n", label, avg_ms, gbps);
        return avg_ms;
    };

    const double t_b1 = bench("q4_matvec_batch_31b [21504x5376] B=1", double(w_bytes), 40, [&]() {
        q4_matvec_batch_31b(dw.ptr, dx.ptr, dy.ptr, M, K, 1);
    });
    const double t_b4 = bench("q4_matvec_batch_31b [21504x5376] B=4", double(w_bytes), 40, [&]() {
        q4_matvec_batch_31b(dw.ptr, dx.ptr, dy.ptr, M, K, 4);
    });
    const double t_b8 = bench("q4_matvec_batch_31b [21504x5376] B=8", double(w_bytes), 40, [&]() {
        q4_matvec_batch_31b(dw.ptr, dx.ptr, dy.ptr, M, K, 8);
    });
    bench("q4_gate_up_gelu_31b [21504x5376] B=1", double(2 * w_bytes), 30, [&]() {
        q4_gate_up_gelu_31b(dw.ptr, dw2.ptr, dx.ptr, dy.ptr, M, K, 1);
    });
    bench("q4_gate_up_gelu_31b [21504x5376] B=8", double(2 * w_bytes), 30, [&]() {
        q4_gate_up_gelu_31b(dw.ptr, dw2.ptr, dx.ptr, dy.ptr, M, K, 8);
    });
    const double t_wmma8 = bench("q4_wmma_small_n_31b [21504x5376] B=8", double(w_bytes), 40, [&]() {
        q4_wmma_small_n_31b(dw.ptr, dx.ptr, dy.ptr, M, K, 8);
    });
    const double t_wmma16 = bench("q4_wmma_small_n_31b [21504x5376] B=16", double(w_bytes), 40, [&]() {
        q4_wmma_small_n_31b(dw.ptr, dx.ptr, dy.ptr, M, K, 16);
    });
    std::printf("  --> B=4/B=1 ratio = %.2fx | B=8/B=1 ratio = %.2fx | WMMA B=8/B=1 = %.2fx | WMMA B=16/B=1 = %.2fx\n",
                t_b4 / t_b1, t_b8 / t_b1, t_wmma8 / t_b1, t_wmma16 / t_b1);

    (void)hipEventDestroy(t0);
    (void)hipEventDestroy(t1);
}

// ============================================================================
// Test 7: 14K Long-Context Global k_eq_v & Local SWA B=1 / B=8 Microbenchmark
// ============================================================================
void run_attn_14k_microbench() {
    std::printf("=== Test 7: 14K Global k_eq_v (10 layers) & 1024 Local SWA (50 layers) Microbench ===\n");
    constexpr uint32_t CTX_14K = 14000; // 14000 * 4 * 512 * 2 * 10 = 573.44 MB (~547 MiB; matches 14K bench)
    constexpr int QH = 32, KVH_G = 4, D_G = 512;
    constexpr int KVH_L = 16, D_L = 256;
    constexpr uint32_t CAP_L = 1056;
    constexpr int kGlobalLayers = 10;
    constexpr int kLocalLayers = 50;

    auto hq_g = make_rand_f32(size_t(8) * QH * D_G, 7001, -0.5f, 0.5f);
    auto hkw_g = make_rand_f32(D_G, 7002, 0.15f, 0.30f);
    DevBuf<float> dq_g(hq_g.size()), dkw_g(D_G), dout_g(hq_g.size());
    dq_g.upload(hq_g); dkw_g.upload(hkw_g);

    hipEvent_t t0, t1;
    hip_ok(hipEventCreate(&t0), "ev0");
    hip_ok(hipEventCreate(&t1), "ev1");

    auto bench_5trials = [&](const char* label, double total_bytes, int layers_label, int iters, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        hip_ok(hipDeviceSynchronize(), "warmup");
        double trials[5];
        for (int tr = 0; tr < 5; ++tr) {
            hip_ok(hipEventRecord(t0), "t0");
            for (int i = 0; i < iters; ++i) fn();
            hip_ok(hipEventRecord(t1), "t1");
            hip_ok(hipEventSynchronize(t1), "sync");
            float ms = 0.0f;
            hip_ok(hipEventElapsedTime(&ms, t0, t1), "elapsed");
            trials[tr] = double(ms) / iters;
        }
        std::sort(trials, trials + 5);
        const double med_ms = trials[2];
        const double gbps = (total_bytes / 1e9) / (med_ms / 1e3);
        std::printf("  %-42s : %.3f ms / %dL  (eff KV BW = %.1f GB/s)\n",
                    label, med_ms, layers_label, gbps);
        return med_ms;
    };

    auto run_global_14k = [&](KvFormat fmt, const char* tag) {
        const size_t layer_bytes = size_t(CTX_14K) * kv_token_bytes(fmt, KVH_G, D_G);
        // Allocate all 10 distinct layer KV buffers (> 96 MB L3 Infinity Cache) for honest cold-DRAM timing!
        DevBuf<uint8_t> d_s_all(size_t(kGlobalLayers) * layer_bytes);
        std::vector<uint8_t> h_init(layer_bytes, 0x38);
        if (fmt == KvFormat::f16) {
            auto* hp = reinterpret_cast<__half*>(h_init.data());
            const size_t n = layer_bytes / sizeof(__half);
            for (size_t i = 0; i < n; ++i) hp[i] = __float2half_rn(0.05f * float((i % 17) - 8));
        }
        for (int l = 0; l < kGlobalLayers; ++l) {
            hip_ok(hipMemcpy(d_s_all.ptr + size_t(l) * layer_bytes, h_init.data(),
                             layer_bytes, hipMemcpyHostToDevice), "H2D 14k layer");
        }

        for (int B : {1, 8}) {
            std::vector<uint32_t> hpos(B);
            for (int b = 0; b < B; ++b) hpos[b] = CTX_14K - uint32_t(B) + uint32_t(b);
            DevBuf<uint32_t> dpos(B);
            dpos.upload(hpos);

            Attn31BParams ap{};
            ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH_G; ap.head_dim = D_G;
            ap.capacity = CTX_14K; ap.position_upper_bound = CTX_14K;
            ap.window = 0; ap.ring = false; ap.separate_caches = false;
            ap.keqv = true; ap.splits = 0; // auto splits!
            const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
            DevBuf<uint8_t> dws(ws_b);

            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "global 14K %s k_eq_v B=%d (splits=%d)",
                          tag, B, decode_attn_31b_splits(ap));
            bench_5trials(lbl, double(layer_bytes) * kGlobalLayers, kGlobalLayers, (B == 1) ? 5 : 3, [&]() {
                for (int l = 0; l < kGlobalLayers; ++l) {
                    decode_attn_global_keqv_31b(dq_g.ptr, d_s_all.ptr + size_t(l) * layer_bytes,
                                                dkw_g.ptr, fmt, dpos.ptr,
                                                dout_g.ptr, dws.ptr, ws_b, ap);
                }
            });
        }
    };

    run_global_14k(KvFormat::f16, "FP16");
    run_global_14k(KvFormat::q8_0, "Q8_0");

    // Local SWA 1024-tok FP16 B=1 & B=8 (50 distinct layers > 96 MB L3 for cold-DRAM timing)
    {
        const size_t layer_bytes = size_t(CAP_L) * kv_token_bytes(KvFormat::f16, KVH_L, D_L);
        DevBuf<uint8_t> dck_all(size_t(kLocalLayers) * layer_bytes);
        DevBuf<uint8_t> dcv_all(size_t(kLocalLayers) * layer_bytes);
        dck_all.zero(); dcv_all.zero();
        auto hq_l = make_rand_f32(size_t(8) * QH * D_L, 7101, -0.5f, 0.5f);
        DevBuf<float> dq_l(hq_l.size()), dout_l(hq_l.size());
        dq_l.upload(hq_l);

        for (int B : {1, 8}) {
            std::vector<uint32_t> hpos(B);
            for (int b = 0; b < B; ++b) hpos[b] = 2048u - uint32_t(B) + uint32_t(b);
            DevBuf<uint32_t> dpos(B);
            dpos.upload(hpos);

            Attn31BParams ap{};
            ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH_L; ap.head_dim = D_L;
            ap.capacity = CAP_L; ap.window = 1024; ap.ring = true;
            ap.separate_caches = false; ap.splits = 0;
            const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
            DevBuf<uint8_t> dws(ws_b);

            const double active_kv_bytes = double(1024) * double(kv_token_bytes(KvFormat::f16, KVH_L, D_L)) * 2.0 * kLocalLayers;
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "local SWA 1024 FP16 B=%d (splits=%d)",
                          B, decode_attn_31b_splits(ap));
            bench_5trials(lbl, active_kv_bytes, kLocalLayers, 5, [&]() {
                for (int l = 0; l < kLocalLayers; ++l) {
                    decode_attn_local_31b(dq_l.ptr,
                                          dck_all.ptr + size_t(l) * layer_bytes,
                                          dcv_all.ptr + size_t(l) * layer_bytes,
                                          KvFormat::f16, KvFormat::f16,
                                          dpos.ptr, dout_l.ptr, dws.ptr, ws_b, ap);
                }
            });
        }
    }

    (void)hipEventDestroy(t0);
    (void)hipEventDestroy(t1);
}

// ============================================================================
// Test 8: 8-Bit Speculative Tree Mask FP64-Oracle Tests (Local SWA & Global k_eq_v)
// ============================================================================
void test_speculative_tree_mask_attention() {
    std::printf("=== Test 8: 8-Bit Speculative Tree Mask (Local SWA & Global k_eq_v vs FP64 Oracle) ===\n");
    constexpr int B = 8;
    const float eps = 1e-6f;
    // Branching speculative tree with non-monotonic / duplicate RoPE depths:
    //   0 (d+0) -> 1 (d+1), 2 (d+1)
    //   1 (d+1) -> 3 (d+2), 4 (d+2); 2 (d+1) -> 5 (d+2)
    //   3 (d+2) -> 6 (d+3);          5 (d+2) -> 7 (d+3)
    const uint32_t depth_off[B] = {0, 1, 1, 2, 2, 2, 3, 3};
    const uint8_t tree_masks[B] = {0x01u, 0x03u, 0x05u, 0x0Bu, 0x13u, 0x25u, 0x4Bu, 0xA5u};

    // --- 8A: Local SWA Branching Tree with Ring Wrap (PREFIX_LEN = 1200 > CAP = 1056) ---
    {
        constexpr int QH = 32, KVH = 16, D = 256, G = 2;
        constexpr uint32_t W = 1024, CAP = 1056, PREFIX_LEN = 1200;

        auto hqw = make_rand_f32(D, 8001, 0.15f, 0.30f);
        auto hkw = make_rand_f32(D, 8002, 0.15f, 0.30f);
        auto hk_pref = make_rand_f32(size_t(PREFIX_LEN) * KVH * D, 8003, -0.4f, 0.4f);
        auto hv_pref = make_rand_f32(size_t(PREFIX_LEN) * KVH * D, 8004, -0.4f, 0.4f);
        auto hk_tree = make_rand_f32(size_t(B) * KVH * D, 8005, -0.4f, 0.4f);
        auto hv_tree = make_rand_f32(size_t(B) * KVH * D, 8006, -0.4f, 0.4f);
        auto hq_tree = make_rand_f32(size_t(B) * QH * D, 8007, -0.4f, 0.4f);

        std::vector<uint32_t> hpos_tree(B);
        for (int b = 0; b < B; ++b) hpos_tree[b] = PREFIX_LEN + depth_off[b];

        DevBuf<float> dqw(D), dkw(D), dk_pref(hk_pref.size()), dv_pref(hv_pref.size());
        DevBuf<float> dk_tree(hk_tree.size()), dv_tree(hv_tree.size()), dq_tree(hq_tree.size());
        DevBuf<uint32_t> dpos_tree(B);
        dqw.upload(hqw); dkw.upload(hkw); dk_pref.upload(hk_pref); dv_pref.upload(hv_pref);
        dk_tree.upload(hk_tree); dv_tree.upload(hv_tree); dpos_tree.upload(hpos_tree);

        // Build FP64 ground truth for prefix [0..PREFIX_LEN-1] and tree nodes [0..B-1].
        std::vector<double> k_pref_f64(size_t(PREFIX_LEN) * KVH * D), v_pref_f64(size_t(PREFIX_LEN) * KVH * D);
        std::vector<double> k_tree_f64(size_t(B) * KVH * D), v_tree_f64(size_t(B) * KVH * D);
        std::vector<double> q_tree_f64(size_t(B) * QH * D);
        std::vector<double> qw_d(D), kw_d(D), raw(D);
        for (int d = 0; d < D; ++d) { qw_d[d] = hqw[d]; kw_d[d] = hkw[d]; }

        for (uint32_t pos = 0; pos < PREFIX_LEN; ++pos) {
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk_pref[(size_t(pos) * KVH + kh) * D + d];
                double* kp = k_pref_f64.data() + (size_t(pos) * KVH + kh) * D;
                cpu_rms_norm_f64(raw.data(), kw_d.data(), kp, D, eps);
                cpu_rope_neox_f64(kp, D, pos, 10000.0, nullptr);
                for (int d = 0; d < D; ++d) raw[d] = hv_pref[(size_t(pos) * KVH + kh) * D + d];
                cpu_rms_norm_f64(raw.data(), nullptr, v_pref_f64.data() + (size_t(pos) * KVH + kh) * D, D, eps);
            }
        }
        for (int j = 0; j < B; ++j) {
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk_tree[(size_t(j) * KVH + kh) * D + d];
                double* kp = k_tree_f64.data() + (size_t(j) * KVH + kh) * D;
                cpu_rms_norm_f64(raw.data(), kw_d.data(), kp, D, eps);
                cpu_rope_neox_f64(kp, D, hpos_tree[j], 10000.0, nullptr);
                for (int d = 0; d < D; ++d) raw[d] = hv_tree[(size_t(j) * KVH + kh) * D + d];
                cpu_rms_norm_f64(raw.data(), nullptr, v_tree_f64.data() + (size_t(j) * KVH + kh) * D, D, eps);
            }
            for (int qh = 0; qh < QH; ++qh) {
                for (int d = 0; d < D; ++d) raw[d] = hq_tree[(size_t(j) * QH + qh) * D + d];
                double* qp = q_tree_f64.data() + (size_t(j) * QH + qh) * D;
                cpu_rms_norm_f64(raw.data(), qw_d.data(), qp, D, eps);
                cpu_rope_neox_f64(qp, D, hpos_tree[j], 10000.0, nullptr);
            }
        }

        // Exact FP64 oracle for Local SWA tree attention
        std::vector<double> ref(size_t(B) * QH * D, 0.0);
        for (int b = 0; b < B; ++b) {
            const uint32_t pref_s = (hpos_tree[b] + 1u > W) ? (hpos_tree[b] + 1u - W) : 0u;
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                const double* qp = q_tree_f64.data() + (size_t(b) * QH + qh) * D;
                double mx = -1e300;
                std::vector<double> sc_pref(PREFIX_LEN - pref_s, -1e300);
                for (uint32_t pk = pref_s; pk < PREFIX_LEN; ++pk) {
                    const double* kp = k_pref_f64.data() + (size_t(pk) * KVH + kh) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                    sc_pref[pk - pref_s] = dot;
                    mx = std::max(mx, dot);
                }
                double sc_tree[B];
                for (int j = 0; j < B; ++j) {
                    if ((tree_masks[b] >> j) & 1u) {
                        const double* kp = k_tree_f64.data() + (size_t(j) * KVH + kh) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                        sc_tree[j] = dot;
                        mx = std::max(mx, dot);
                    } else {
                        sc_tree[j] = -1e300;
                    }
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = pref_s; pk < PREFIX_LEN; ++pk) {
                    const double w = std::exp(sc_pref[pk - pref_s] - mx);
                    l += w;
                    const double* vp = v_pref_f64.data() + (size_t(pk) * KVH + kh) * D;
                    for (int d = 0; d < D; ++d) acc[d] += w * vp[d];
                }
                for (int j = 0; j < B; ++j) {
                    if ((tree_masks[b] >> j) & 1u) {
                        const double w = std::exp(sc_tree[j] - mx);
                        l += w;
                        const double* vp = v_tree_f64.data() + (size_t(j) * KVH + kh) * D;
                        for (int d = 0; d < D; ++d) acc[d] += w * vp[d];
                    }
                }
                for (int d = 0; d < D; ++d) ref[(size_t(b) * QH + qh) * D + d] = acc[d] / l;
            }
        }

        auto run_local_tree = [&](KvFormat fmt, double tol, const char* tag) {
            const size_t cb = size_t(CAP) * kv_token_bytes(fmt, KVH, D);
            DevBuf<uint8_t> dck(cb), dcv(cb);
            DevBuf<float> dout(size_t(B) * QH * D);

            // Store prefix
            KvStore31BParams sp{};
            sp.batch = PREFIX_LEN; sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
            sp.capacity = CAP; sp.start_position = 0; sp.ring = true;
            sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 10000.0;
            qkv_norm_rope_kvstore_local_31b(nullptr, dk_pref.ptr, dv_pref.ptr, dqw.ptr, dkw.ptr,
                                            dck.ptr, dcv.ptr, nullptr, sp);

            // Store tree nodes at contiguous ring slots [PREFIX_LEN..PREFIX_LEN+B-1] with tree-depth RoPE!
            dq_tree.upload(hq_tree);
            KvStore31BParams sp_t = sp;
            sp_t.batch = B;
            sp_t.separate_kv_slot_pos = true;
            sp_t.kv_slot_base = PREFIX_LEN;
            qkv_norm_rope_kvstore_local_31b(dq_tree.ptr, dk_tree.ptr, dv_tree.ptr, dqw.ptr, dkw.ptr,
                                            dck.ptr, dcv.ptr, dpos_tree.ptr, sp_t);

            Attn31BParams ap{};
            ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
            ap.capacity = CAP; ap.window = W; ap.ring = true;
            ap.separate_caches = false; ap.splits = 16;
            ap.use_tree_mask = true; ap.tree_kv_base = PREFIX_LEN;
            for (int b = 0; b < B; ++b) ap.tree_mask[b] = tree_masks[b];
            const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
            DevBuf<uint8_t> dws(ws_b);

            decode_attn_local_31b(dq_tree.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos_tree.ptr,
                                  dout.ptr, dws.ptr, ws_b, ap);
            hip_ok(hipDeviceSynchronize(), "local tree attn");
            check_tol((std::string("local SWA tree mask B=8 ring ") + tag).c_str(),
                      max_abs_diff(dout.download(), ref), tol);

            // Also verify linear-chain tree mask matches use_tree_mask = false!
            if (fmt == KvFormat::f16) {
                std::vector<uint32_t> hpos_lin(B);
                for (int b = 0; b < B; ++b) hpos_lin[b] = PREFIX_LEN + uint32_t(b);
                DevBuf<uint32_t> dpos_lin(B); dpos_lin.upload(hpos_lin);
                dq_tree.upload(hq_tree);
                sp_t.separate_kv_slot_pos = false;
                qkv_norm_rope_kvstore_local_31b(dq_tree.ptr, dk_tree.ptr, dv_tree.ptr, dqw.ptr, dkw.ptr,
                                                dck.ptr, dcv.ptr, dpos_lin.ptr, sp_t);

                Attn31BParams ap_ref = ap; ap_ref.use_tree_mask = false;
                Attn31BParams ap_chain = ap; ap_chain.use_tree_mask = true; ap_chain.tree_kv_base = PREFIX_LEN;
                for (int b = 0; b < B; ++b) ap_chain.tree_mask[b] = uint8_t((1u << (b + 1)) - 1u);

                DevBuf<float> dout_ref(size_t(B) * QH * D), dout_chain(size_t(B) * QH * D);
                decode_attn_local_31b(dq_tree.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos_lin.ptr,
                                      dout_ref.ptr, dws.ptr, ws_b, ap_ref);
                decode_attn_local_31b(dq_tree.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos_lin.ptr,
                                      dout_chain.ptr, dws.ptr, ws_b, ap_chain);
                hip_ok(hipDeviceSynchronize(), "local chain==causal");
                check_tol("local SWA linear-chain tree == causal F16",
                          max_abs_diff_f32(dout_chain.download(), dout_ref.download()), 1e-6);
            }
        };
        run_local_tree(KvFormat::f32,  1e-5, "F32");
        run_local_tree(KvFormat::f16,  1e-3, "F16");
        run_local_tree(KvFormat::q8_0, 3e-2, "Q8_0");
    }

    // --- 8B: Global k_eq_v Branching Tree (Linear, Paged == Linear, Dual-KV == k_eq_v, B=1 & B=8) ---
    {
        constexpr int QH = 32, KVH = 4, D = 512, G = 8;
        constexpr uint32_t PREFIX_LEN = 300, CAP = 320;
        std::vector<float> hfreqs(256, 1e30f);
        for (int i = 0; i < 64; ++i) hfreqs[i] = 1.0f;

        auto hqw = make_rand_f32(D, 8101, 0.12f, 0.28f);
        auto hkw = make_rand_f32(D, 8102, 0.12f, 0.28f);
        auto hk_pref = make_rand_f32(size_t(PREFIX_LEN) * KVH * D, 8103, -0.4f, 0.4f);
        auto hk_tree = make_rand_f32(size_t(B) * KVH * D, 8104, -0.4f, 0.4f);
        auto hq_tree = make_rand_f32(size_t(B) * QH * D, 8105, -0.4f, 0.4f);

        std::vector<uint32_t> hpos_tree(B);
        for (int b = 0; b < B; ++b) hpos_tree[b] = PREFIX_LEN + depth_off[b];

        DevBuf<float> dqw(D), dkw(D), dfreqs(256), dk_pref(hk_pref.size()), dk_tree(hk_tree.size()), dq_tree(hq_tree.size());
        DevBuf<uint32_t> dpos_tree(B);
        dqw.upload(hqw); dkw.upload(hkw); dfreqs.upload(hfreqs);
        dk_pref.upload(hk_pref); dk_tree.upload(hk_tree); dpos_tree.upload(hpos_tree);

        const uint32_t num_pages = kv_pages_for_tokens(CAP);
        std::vector<int32_t> hpt = {4, 2, 0, 3, 1};
        DevBuf<int32_t> dpt(num_pages); dpt.upload(hpt);

        // FP64 ground truth for prefix S/K and tree S/K (with tree-depth RoPE!)
        std::vector<double> s_pref(size_t(PREFIX_LEN) * KVH * D), k_pref(size_t(PREFIX_LEN) * KVH * D);
        std::vector<double> s_tree(size_t(B) * KVH * D), k_tree(size_t(B) * KVH * D);
        std::vector<double> q_tree_f64(size_t(B) * QH * D);
        std::vector<double> qw_d(D), raw(D);
        for (int d = 0; d < D; ++d) qw_d[d] = hqw[d];

        for (uint32_t pos = 0; pos < PREFIX_LEN; ++pos) {
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk_pref[(size_t(pos) * KVH + kh) * D + d];
                double* sp = s_pref.data() + (size_t(pos) * KVH + kh) * D;
                double* kp = k_pref.data() + (size_t(pos) * KVH + kh) * D;
                cpu_rms_norm_f64(raw.data(), nullptr, sp, D, eps);
                for (int d = 0; d < D; ++d) kp[d] = sp[d] * double(hkw[d]);
                cpu_rope_neox_f64(kp, D, pos, 1000000.0, hfreqs.data());
            }
        }
        for (int j = 0; j < B; ++j) {
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk_tree[(size_t(j) * KVH + kh) * D + d];
                double* sp = s_tree.data() + (size_t(j) * KVH + kh) * D;
                double* kp = k_tree.data() + (size_t(j) * KVH + kh) * D;
                cpu_rms_norm_f64(raw.data(), nullptr, sp, D, eps);
                for (int d = 0; d < D; ++d) kp[d] = sp[d] * double(hkw[d]);
                cpu_rope_neox_f64(kp, D, hpos_tree[j], 1000000.0, hfreqs.data());
            }
            for (int qh = 0; qh < QH; ++qh) {
                for (int d = 0; d < D; ++d) raw[d] = hq_tree[(size_t(j) * QH + qh) * D + d];
                double* qp = q_tree_f64.data() + (size_t(j) * QH + qh) * D;
                cpu_rms_norm_f64(raw.data(), qw_d.data(), qp, D, eps);
                cpu_rope_neox_f64(qp, D, hpos_tree[j], 1000000.0, hfreqs.data());
            }
        }

        std::vector<double> ref(size_t(B) * QH * D, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int qh = 0; qh < QH; ++qh) {
                const int kh = qh / G;
                const double* qp = q_tree_f64.data() + (size_t(b) * QH + qh) * D;
                double mx = -1e300;
                std::vector<double> sc_p(PREFIX_LEN, -1e300);
                for (uint32_t pk = 0; pk < PREFIX_LEN; ++pk) {
                    const double* kp = k_pref.data() + (size_t(pk) * KVH + kh) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                    sc_p[pk] = dot;
                    mx = std::max(mx, dot);
                }
                double sc_t[B];
                for (int j = 0; j < B; ++j) {
                    if ((tree_masks[b] >> j) & 1u) {
                        const double* kp = k_tree.data() + (size_t(j) * KVH + kh) * D;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                        sc_t[j] = dot;
                        mx = std::max(mx, dot);
                    } else {
                        sc_t[j] = -1e300;
                    }
                }
                double l = 0.0;
                std::vector<double> acc(D, 0.0);
                for (uint32_t pk = 0; pk < PREFIX_LEN; ++pk) {
                    const double w = std::exp(sc_p[pk] - mx);
                    l += w;
                    const double* vp = s_pref.data() + (size_t(pk) * KVH + kh) * D;
                    for (int d = 0; d < D; ++d) acc[d] += w * vp[d];
                }
                for (int j = 0; j < B; ++j) {
                    if ((tree_masks[b] >> j) & 1u) {
                        const double w = std::exp(sc_t[j] - mx);
                        l += w;
                        const double* vp = s_tree.data() + (size_t(j) * KVH + kh) * D;
                        for (int d = 0; d < D; ++d) acc[d] += w * vp[d];
                    }
                }
                for (int d = 0; d < D; ++d) ref[(size_t(b) * QH + qh) * D + d] = acc[d] / l;
            }
        }

        auto run_global_tree = [&](KvFormat fmt, double tol_oracle, double tol_dual, const char* tag) {
            const size_t bytes_lin = size_t(CAP) * kv_token_bytes(fmt, KVH, D);
            const size_t bytes_paged = size_t(num_pages * kKvPageTokens) * kv_token_bytes(fmt, KVH, D);
            DevBuf<uint8_t> d_keqv_lin(bytes_lin), d_keqv_paged(bytes_paged);
            DevBuf<uint8_t> d_dual_k(bytes_lin), d_dual_v(bytes_lin);

            KvStore31BParams sp{};
            sp.batch = PREFIX_LEN; sp.query_heads = QH; sp.kv_heads = KVH; sp.head_dim = D;
            sp.capacity = CAP; sp.start_position = 0; sp.ring = false; sp.keqv = true;
            sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 1000000.0;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_pref.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_keqv_lin.ptr, nullptr, nullptr, sp);
            KvStore31BParams sp_d = sp; sp_d.keqv = false;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_pref.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_dual_k.ptr, d_dual_v.ptr, nullptr, sp_d);
            KvStore31BParams sp_p = sp; sp_p.page_table = dpt.ptr; sp_p.page_table_stride = num_pages;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_pref.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_keqv_paged.ptr, nullptr, nullptr, sp_p);

            // Store tree nodes with separate_kv_slot_pos = true (slots PREFIX_LEN..+7, RoPE = dpos_tree!)
            dq_tree.upload(hq_tree);
            KvStore31BParams sp_t = sp;
            sp_t.batch = B; sp_t.separate_kv_slot_pos = true; sp_t.kv_slot_base = PREFIX_LEN;
            qkv_norm_rope_kvstore_global_keqv_31b(dq_tree.ptr, dk_tree.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_keqv_lin.ptr, nullptr, dpos_tree.ptr, sp_t);
            KvStore31BParams sp_td = sp_t; sp_td.keqv = false;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_tree.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_dual_k.ptr, d_dual_v.ptr, dpos_tree.ptr, sp_td);
            KvStore31BParams sp_tp = sp_t; sp_tp.page_table = dpt.ptr; sp_tp.page_table_stride = num_pages;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk_tree.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 d_keqv_paged.ptr, nullptr, dpos_tree.ptr, sp_tp);

            Attn31BParams ap{};
            ap.batch = B; ap.query_heads = QH; ap.kv_heads = KVH; ap.head_dim = D;
            ap.capacity = CAP; ap.window = 0; ap.ring = false; ap.keqv = true; ap.splits = 16;
            ap.use_tree_mask = true; ap.tree_kv_base = PREFIX_LEN;
            for (int b = 0; b < B; ++b) ap.tree_mask[b] = tree_masks[b];
            const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
            DevBuf<uint8_t> dws(ws_b);
            DevBuf<float> dout_lin(size_t(B) * QH * D), dout_paged(size_t(B) * QH * D), dout_dual(size_t(B) * QH * D);

            decode_attn_global_keqv_31b(dq_tree.ptr, d_keqv_lin.ptr, dkw.ptr, fmt, dpos_tree.ptr,
                                        dout_lin.ptr, dws.ptr, ws_b, ap);
            Attn31BParams ap_p = ap; ap_p.page_table = dpt.ptr; ap_p.page_table_stride = num_pages;
            decode_attn_global_keqv_31b(dq_tree.ptr, d_keqv_paged.ptr, dkw.ptr, fmt, dpos_tree.ptr,
                                        dout_paged.ptr, dws.ptr, ws_b, ap_p);
            Attn31BParams ap_d = ap; ap_d.keqv = false;
            decode_attn_global_keqv_31b(dq_tree.ptr, d_dual_k.ptr, dkw.ptr, fmt, dpos_tree.ptr,
                                        dout_dual.ptr, dws.ptr, ws_b, ap_d, nullptr, d_dual_v.ptr, fmt);
            hip_ok(hipDeviceSynchronize(), "global tree attn");

            auto g_lin = dout_lin.download();
            auto g_pag = dout_paged.download();
            auto g_dua = dout_dual.download();
            check_tol((std::string("global tree mask B=8 vs FP64 ") + tag).c_str(), max_abs_diff(g_lin, ref), tol_oracle);
            check_tol((std::string("global tree mask B=8 == dual ") + tag).c_str(), max_abs_diff_f32(g_lin, g_dua), tol_dual);
            check_tol((std::string("global tree mask B=8 paged==lin ") + tag).c_str(), max_abs_diff_f32(g_lin, g_pag), 0.0);

            // Also verify B=1 tree mask path (root node 0!) on F16
            if (fmt == KvFormat::f16) {
                Attn31BParams ap1 = ap;
                ap1.batch = 1; ap1.tree_mask[0] = tree_masks[0]; ap1.splits = 16;
                DevBuf<float> dout1(QH * D);
                decode_attn_global_keqv_31b(dq_tree.ptr, d_keqv_lin.ptr, dkw.ptr, fmt, dpos_tree.ptr,
                                            dout1.ptr, dws.ptr, ws_b, ap1);
                hip_ok(hipDeviceSynchronize(), "global tree B=1");
                std::vector<double> ref0(ref.begin(), ref.begin() + QH * D);
                check_tol("global tree mask B=1 vs FP64 F16", max_abs_diff(dout1.download(), ref0), tol_oracle);
            }
        };

        run_global_tree(KvFormat::f32,  1e-5, 1e-5, "F32");
        run_global_tree(KvFormat::f16,  1e-3, 1e-3, "F16");
        run_global_tree(KvFormat::q8_0, 3e-2, 3e-2, "Q8_0");
        run_global_tree(KvFormat::q4_0, 2e-1, 2e-1, "Q4_0");
    }
}

// ============================================================================
// Test 9: Multi-GPU TP=2 / TP=4 Dynamic Head-Shard FP64-Oracle Tests
// ============================================================================
void test_tp_head_sharding() {
    std::printf("=== Test 9: Multi-GPU TP=2 & TP=4 Head-Shard FP64-Oracle Tests ===\n");
    const float eps = 1e-6f;

    // --- 9A: Local SWA TP=2 (QH=16, KVH=8, G=2) & TP=4 (QH=8, KVH=4, G=2) ---
    struct TpCfg { int qh, kvh; const char* tag; };
    const TpCfg local_cfgs[] = {{16, 8, "TP=2 (QH=16,KVH=8)"}, {8, 4, "TP=4 (QH=8,KVH=4)"}};
    for (const auto& cfg : local_cfgs) {
        constexpr int D = 256;
        constexpr uint32_t W = 1024, CAP = 1056, SEQ = 220;
        const int G = cfg.qh / cfg.kvh;

        auto hqw = make_rand_f32(D, 9001 + cfg.qh, 0.15f, 0.30f);
        auto hkw = make_rand_f32(D, 9002 + cfg.qh, 0.15f, 0.30f);
        auto hk = make_rand_f32(size_t(SEQ) * cfg.kvh * D, 9003 + cfg.qh, -0.4f, 0.4f);
        auto hv = make_rand_f32(size_t(SEQ) * cfg.kvh * D, 9004 + cfg.qh, -0.4f, 0.4f);
        DevBuf<float> dqw(D), dkw(D), dk(hk.size()), dv(hv.size());
        dqw.upload(hqw); dkw.upload(hkw); dk.upload(hk); dv.upload(hv);

        std::vector<double> k_f64(size_t(SEQ) * cfg.kvh * D), v_f64(size_t(SEQ) * cfg.kvh * D);
        std::vector<double> kw_d(D), raw(D);
        for (int d = 0; d < D; ++d) kw_d[d] = hkw[d];
        for (uint32_t pos = 0; pos < SEQ; ++pos) {
            for (int kh = 0; kh < cfg.kvh; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk[(size_t(pos) * cfg.kvh + kh) * D + d];
                double* kp = k_f64.data() + (size_t(pos) * cfg.kvh + kh) * D;
                cpu_rms_norm_f64(raw.data(), kw_d.data(), kp, D, eps);
                cpu_rope_neox_f64(kp, D, pos, 10000.0, nullptr);
                for (int d = 0; d < D; ++d) raw[d] = hv[(size_t(pos) * cfg.kvh + kh) * D + d];
                cpu_rms_norm_f64(raw.data(), nullptr, v_f64.data() + (size_t(pos) * cfg.kvh + kh) * D, D, eps);
            }
        }

        for (KvFormat fmt : {KvFormat::f32, KvFormat::f16}) {
            const double tol = (fmt == KvFormat::f32) ? 1e-5 : 1e-3;
            const char* ftag = (fmt == KvFormat::f32) ? "F32" : "F16";
            const size_t cb = size_t(CAP) * kv_token_bytes(fmt, cfg.kvh, D);
            DevBuf<uint8_t> dck(cb), dcv(cb);
            KvStore31BParams sp{};
            sp.batch = SEQ; sp.query_heads = cfg.qh; sp.kv_heads = cfg.kvh; sp.head_dim = D;
            sp.capacity = CAP; sp.start_position = 0; sp.ring = true;
            sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 10000.0;
            qkv_norm_rope_kvstore_local_31b(nullptr, dk.ptr, dv.ptr, dqw.ptr, dkw.ptr,
                                            dck.ptr, dcv.ptr, nullptr, sp);

            for (int B : {1, 8}) {
                std::vector<uint32_t> hpos(B);
                for (int b = 0; b < B; ++b) hpos[b] = SEQ - uint32_t(B) + uint32_t(b);
                auto hq = make_rand_f32(size_t(B) * cfg.qh * D, 9100 + cfg.qh + B, -0.4f, 0.4f);
                DevBuf<float> dq(hq.size()), dout(hq.size());
                DevBuf<uint32_t> dpos(B);
                dq.upload(hq); dpos.upload(hpos);
                q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, nullptr, dpos.ptr, B, cfg.qh, D, eps, 10000.0);

                Attn31BParams ap{};
                ap.batch = B; ap.query_heads = cfg.qh; ap.kv_heads = cfg.kvh; ap.head_dim = D;
                ap.capacity = CAP; ap.window = W; ap.ring = true; ap.splits = 0;
                const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
                DevBuf<uint8_t> dws(ws_b);
                decode_attn_local_31b(dq.ptr, dck.ptr, dcv.ptr, fmt, fmt, dpos.ptr,
                                      dout.ptr, dws.ptr, ws_b, ap);
                hip_ok(hipDeviceSynchronize(), "tp local attn");

                auto hq_rot = dq.download();
                std::vector<double> ref(size_t(B) * cfg.qh * D, 0.0);
                for (int b = 0; b < B; ++b) {
                    const uint32_t ke = hpos[b] + 1u;
                    for (int qh = 0; qh < cfg.qh; ++qh) {
                        const int kh = qh / G;
                        std::vector<double> sc(ke);
                        double mx = -1e300;
                        for (uint32_t pk = 0; pk < ke; ++pk) {
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d)
                                dot += double(hq_rot[(size_t(b) * cfg.qh + qh) * D + d]) * k_f64[(size_t(pk) * cfg.kvh + kh) * D + d];
                            sc[pk] = dot; mx = std::max(mx, dot);
                        }
                        double l = 0.0; std::vector<double> acc(D, 0.0);
                        for (uint32_t pk = 0; pk < ke; ++pk) {
                            const double w = std::exp(sc[pk] - mx); l += w;
                            for (int d = 0; d < D; ++d) acc[d] += w * v_f64[(size_t(pk) * cfg.kvh + kh) * D + d];
                        }
                        for (int d = 0; d < D; ++d) ref[(size_t(b) * cfg.qh + qh) * D + d] = acc[d] / l;
                    }
                }
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "local %s B=%d %s", cfg.tag, B, ftag);
                check_tol(lbl, max_abs_diff(dout.download(), ref), tol);
            }
        }
    }

    // --- 9B: Global k_eq_v TP=2 (QH=16,KVH=2,G=8), TP=4 (QH=8,KVH=1,G=8), & dynamic G=4 (QH=16,KVH=4) ---
    const TpCfg global_cfgs[] = {
        {16, 2, "TP=2 (QH=16,KVH=2)"},
        {8,  1, "TP=4 (QH=8,KVH=1)"},
        {16, 4, "dynG=4 (QH=16,KVH=4)"}
    };
    std::vector<float> hfreqs(256, 1e30f);
    for (int i = 0; i < 64; ++i) hfreqs[i] = 1.0f;
    DevBuf<float> dfreqs(256); dfreqs.upload(hfreqs);

    for (const auto& cfg : global_cfgs) {
        constexpr int D = 512;
        constexpr uint32_t SEQ = 260, CAP = 320;
        const int G = cfg.qh / cfg.kvh;

        auto hqw = make_rand_f32(D, 9201 + cfg.qh + cfg.kvh, 0.12f, 0.28f);
        auto hkw = make_rand_f32(D, 9202 + cfg.qh + cfg.kvh, 0.12f, 0.28f);
        auto hk = make_rand_f32(size_t(SEQ) * cfg.kvh * D, 9203 + cfg.qh + cfg.kvh, -0.4f, 0.4f);
        DevBuf<float> dqw(D), dkw(D), dk(hk.size());
        dqw.upload(hqw); dkw.upload(hkw); dk.upload(hk);

        const uint32_t num_pages = kv_pages_for_tokens(CAP);
        std::vector<int32_t> hpt = {2, 4, 1, 3, 0};
        DevBuf<int32_t> dpt(num_pages); dpt.upload(hpt);

        std::vector<double> s_f64(size_t(SEQ) * cfg.kvh * D), k_f64(size_t(SEQ) * cfg.kvh * D);
        std::vector<double> raw(D);
        for (uint32_t pos = 0; pos < SEQ; ++pos) {
            for (int kh = 0; kh < cfg.kvh; ++kh) {
                for (int d = 0; d < D; ++d) raw[d] = hk[(size_t(pos) * cfg.kvh + kh) * D + d];
                double* sp = s_f64.data() + (size_t(pos) * cfg.kvh + kh) * D;
                double* kp = k_f64.data() + (size_t(pos) * cfg.kvh + kh) * D;
                cpu_rms_norm_f64(raw.data(), nullptr, sp, D, eps);
                for (int d = 0; d < D; ++d) kp[d] = sp[d] * double(hkw[d]);
                cpu_rope_neox_f64(kp, D, pos, 1000000.0, hfreqs.data());
            }
        }

        for (KvFormat fmt : {KvFormat::f32, KvFormat::f16}) {
            const double tol = (fmt == KvFormat::f32) ? 1e-5 : 1e-3;
            const char* ftag = (fmt == KvFormat::f32) ? "F32" : "F16";
            const size_t blin = size_t(CAP) * kv_token_bytes(fmt, cfg.kvh, D);
            const size_t bpag = size_t(num_pages * kKvPageTokens) * kv_token_bytes(fmt, cfg.kvh, D);
            DevBuf<uint8_t> ds_lin(blin), ds_pag(bpag);

            KvStore31BParams sp{};
            sp.batch = SEQ; sp.query_heads = cfg.qh; sp.kv_heads = cfg.kvh; sp.head_dim = D;
            sp.capacity = CAP; sp.start_position = 0; sp.ring = false; sp.keqv = true;
            sp.k_fmt = fmt; sp.v_fmt = fmt; sp.eps = eps; sp.rope_base = 1000000.0;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 ds_lin.ptr, nullptr, nullptr, sp);
            KvStore31BParams sp_p = sp; sp_p.page_table = dpt.ptr; sp_p.page_table_stride = num_pages;
            qkv_norm_rope_kvstore_global_keqv_31b(nullptr, dk.ptr, dqw.ptr, dkw.ptr, dfreqs.ptr,
                                                 ds_pag.ptr, nullptr, nullptr, sp_p);

            for (int B : {1, 8}) {
                std::vector<uint32_t> hpos(B);
                for (int b = 0; b < B; ++b) hpos[b] = SEQ - uint32_t(B) + uint32_t(b);
                auto hq = make_rand_f32(size_t(B) * cfg.qh * D, 9300 + cfg.qh + cfg.kvh + B, -0.4f, 0.4f);
                DevBuf<float> dq(hq.size()), dout_lin(hq.size()), dout_pag(hq.size());
                DevBuf<uint32_t> dpos(B);
                dq.upload(hq); dpos.upload(hpos);
                q_norm_rope_mtp_31b(dq.ptr, dqw.ptr, dfreqs.ptr, dpos.ptr, B, cfg.qh, D, eps, 1000000.0);

                Attn31BParams ap{};
                ap.batch = B; ap.query_heads = cfg.qh; ap.kv_heads = cfg.kvh; ap.head_dim = D;
                ap.capacity = CAP; ap.position_upper_bound = SEQ;
                ap.window = 0; ap.ring = false; ap.keqv = true; ap.splits = 0; // test auto splits too!
                const size_t ws_b = decode_attn_31b_workspace_bytes(ap);
                DevBuf<uint8_t> dws(ws_b);

                decode_attn_global_keqv_31b(dq.ptr, ds_lin.ptr, dkw.ptr, fmt, dpos.ptr,
                                            dout_lin.ptr, dws.ptr, ws_b, ap);
                Attn31BParams ap_p = ap; ap_p.page_table = dpt.ptr; ap_p.page_table_stride = num_pages;
                decode_attn_global_keqv_31b(dq.ptr, ds_pag.ptr, dkw.ptr, fmt, dpos.ptr,
                                            dout_pag.ptr, dws.ptr, ws_b, ap_p);
                hip_ok(hipDeviceSynchronize(), "tp global attn");

                auto g_lin = dout_lin.download();
                auto g_pag = dout_pag.download();
                auto hq_rot = dq.download();

                std::vector<double> ref(size_t(B) * cfg.qh * D, 0.0);
                for (int b = 0; b < B; ++b) {
                    const uint32_t ke = hpos[b] + 1u;
                    for (int qh = 0; qh < cfg.qh; ++qh) {
                        const int kh = qh / G;
                        std::vector<double> sc(ke);
                        double mx = -1e300;
                        for (uint32_t pk = 0; pk < ke; ++pk) {
                            double dot = 0.0;
                            for (int d = 0; d < D; ++d)
                                dot += double(hq_rot[(size_t(b) * cfg.qh + qh) * D + d]) * k_f64[(size_t(pk) * cfg.kvh + kh) * D + d];
                            sc[pk] = dot; mx = std::max(mx, dot);
                        }
                        double l = 0.0; std::vector<double> acc(D, 0.0);
                        for (uint32_t pk = 0; pk < ke; ++pk) {
                            const double w = std::exp(sc[pk] - mx); l += w;
                            for (int d = 0; d < D; ++d) acc[d] += w * s_f64[(size_t(pk) * cfg.kvh + kh) * D + d];
                        }
                        for (int d = 0; d < D; ++d) ref[(size_t(b) * cfg.qh + qh) * D + d] = acc[d] / l;
                    }
                }
                char lbl1[80], lbl2[80];
                std::snprintf(lbl1, sizeof(lbl1), "global %s B=%d %s", cfg.tag, B, ftag);
                std::snprintf(lbl2, sizeof(lbl2), "global %s B=%d paged==lin %s", cfg.tag, B, ftag);
                check_tol(lbl1, max_abs_diff(g_lin, ref), tol);
                check_tol(lbl2, max_abs_diff_f32(g_lin, g_pag), 0.0);
            }
        }
    }
}

} // namespace

int main() {
    hipDeviceProp_t prop{};
    hip_ok(hipGetDeviceProperties(&prop, 0), "props");
    std::printf("Device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    test_norms_and_fusions();
    test_q4_linear_and_helpers();
    test_q4_blas_31b();
    test_local_swa_attention();
    test_global_keqv_attention();
    test_speculative_tree_mask_attention();
    test_tp_head_sharding();
    run_microbench();
    run_attn_14k_microbench();

    std::printf("\nALL GEMMA 4 31B KERNEL TESTS PASSED!\n");
    return 0;
}
