#include "g4/models/gemma4_31b_wmma.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4::gpu::m31b;

namespace {

#define HIP_CHECK(call)                                                                      \
    do {                                                                                     \
        hipError_t _e = (call);                                                              \
        if (_e != hipSuccess) {                                                              \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e), __FILE__, \
                         __LINE__);                                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    explicit DevBuf(size_t n) : bytes(n) {
        if (n > 0) HIP_CHECK(hipMalloc(&ptr, n));
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const void* src, size_t n) const {
        HIP_CHECK(hipMemcpy(ptr, src, n, hipMemcpyHostToDevice));
    }
    void download(void* dst, size_t n) const {
        HIP_CHECK(hipMemcpy(dst, ptr, n, hipMemcpyDeviceToHost));
    }
};

uint16_t float_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float f16_bits_to_float(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

std::vector<uint8_t> make_random_q4(int rows, int cols, uint64_t seed, float scale_mag = 0.08f) {
    const int blocks = cols / 32;
    std::vector<uint8_t> w(size_t(rows) * size_t(blocks) * 18);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> sd(-scale_mag, scale_mag);
    std::uniform_int_distribution<int> qd(0, 255);
    for (size_t b = 0; b < size_t(rows) * size_t(blocks); ++b) {
        uint8_t* p = w.data() + b * 18;
        float sc = sd(rng);
        // Inject occasional tiny/subnormal-adjacent and zero scales to stress edge cases.
        if ((b % 1009) == 7) sc = 0.0f;
        else if ((b % 1009) == 13) sc = 1e-5f;
        uint16_t sb = float_to_f16_bits(sc);
        std::memcpy(p, &sb, 2);
        for (int i = 0; i < 16; ++i) p[2 + i] = static_cast<uint8_t>(qd(rng));
    }
    return w;
}

std::vector<float> make_random_x(int rows, int cols, uint64_t seed, float mag = 2.0f) {
    std::vector<float> x(size_t(rows) * size_t(cols));
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, mag);
    for (float& v : x) v = nd(rng);
    // Inject a few large activations (within FP16 normal range) to stress dual-half precision.
    if (x.size() > 37) {
        x[17] = 127.3125f;
        x[35] = -89.625f;
    }
    return x;
}

double gelu_tanh_f64(double x) {
    constexpr double kSqrt2OverPi = 0.7978845608028654;
    constexpr double kCoeff = 0.044715;
    return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

void cpu_q4_gemm_f64(const uint8_t* w, const float* x, std::vector<double>& y,
                     int M, int N, int K) {
    y.assign(size_t(N) * size_t(M), 0.0);
    const int blocks = K / 32;
    for (int n = 0; n < N; ++n) {
        const float* xn = x + size_t(n) * K;
        for (int m = 0; m < M; ++m) {
            const uint8_t* wm = w + size_t(m) * size_t(blocks) * 18;
            double acc = 0.0;
            for (int qb = 0; qb < blocks; ++qb) {
                const uint8_t* bp = wm + size_t(qb) * 18;
                uint16_t sb;
                std::memcpy(&sb, bp, 2);
                const double d = double(f16_bits_to_float(sb));
                const float* xb = xn + qb * 32;
                double bsum = 0.0;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t packed = bp[2 + i];
                    bsum += double(int(packed & 15) - 8) * double(xb[i]);
                    bsum += double(int(packed >> 4) - 8) * double(xb[i + 16]);
                }
                acc += d * bsum;
            }
            y[size_t(n) * M + m] = acc;
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    bool all_finite = true;
};

ErrStats compare_f64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats st{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) {
            st.all_finite = false;
            return st;
        }
        const double diff = std::abs(double(got[i]) - ref[i]);
        st.max_abs = std::max(st.max_abs, diff);
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

void assert_pass(const char* name, const ErrStats& st, double max_rel_l2) {
    std::printf("  [ACC] %-44s rel_l2=%.3e max_abs=%.3e %s\n",
                name, st.rel_l2, st.max_abs,
                (st.all_finite && st.rel_l2 <= max_rel_l2) ? "PASS" : "FAIL");
    if (!st.all_finite || st.rel_l2 > max_rel_l2) {
        std::fprintf(stderr, "FAILED accuracy gate: %s (rel_l2=%.3e > %.3e)\n",
                     name, st.rel_l2, max_rel_l2);
        std::exit(1);
    }
}

void run_accuracy_suite() {
    std::printf("=== FP64-Oracle Accuracy Suite ===\n");

    // 1. B=1 GEMV (aligned4, odd M, unaligned/odd-blocks fallback, TP shard shape)
    for (auto [M, K, unaligned, label] : std::vector<std::tuple<int, int, bool, const char*>>{
             {256, 5376, false, "b1_gemv [256x5376] aligned4"},
             {137, 2048, false, "b1_gemv [137x2048] odd-M"},
             {96, 96, false, "b1_gemv [96x96] odd-blocks"},
             {128, 512, true, "b1_gemv [128x512] unaligned+2B"},
             {512, 8192, false, "b1_gemv [512x8192] K>=8192"},
             {137, 16384, false, "b1_gemv [137x16384] quadrow+tail"}}) {
        auto hw = make_random_q4(M, K, 100 + M + K);
        auto hx = make_random_x(1, K, 200 + M);
        std::vector<double> ref;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, 1, K);

        DevBuf dw(hw.size() + 4), dx(hx.size() * 4), dy(size_t(M) * 4);
        const size_t off = unaligned ? 2 : 0;
        HIP_CHECK(hipMemcpy(static_cast<uint8_t*>(dw.ptr) + off, hw.data(), hw.size(), hipMemcpyHostToDevice));
        dx.upload(hx.data(), hx.size() * 4);
        q4_gemv_b1_31b(static_cast<uint8_t*>(dw.ptr) + off, static_cast<float*>(dx.ptr),
                       static_cast<float*>(dy.ptr), M, K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(M);
        dy.download(got.data(), size_t(M) * 4);
        assert_pass(label, compare_f64(got, ref), 5e-6);
    }

    // 2. B=1 Fused QKV (3-proj & 2-proj) and Fused Gate+Up+GeGLU
    {
        const int K = 1024, Mq = 256, Mk = 128, Mv = 131;
        auto wq = make_random_q4(Mq, K, 301), wk = make_random_q4(Mk, K, 302), wv = make_random_q4(Mv, K, 303);
        auto hx = make_random_x(1, K, 304);
        std::vector<double> rq, rk, rv;
        cpu_q4_gemm_f64(wq.data(), hx.data(), rq, Mq, 1, K);
        cpu_q4_gemm_f64(wk.data(), hx.data(), rk, Mk, 1, K);
        cpu_q4_gemm_f64(wv.data(), hx.data(), rv, Mv, 1, K);

        DevBuf dwq(wq.size()), dwk(wk.size()), dwv(wv.size()), dx(hx.size() * 4);
        DevBuf dyq(Mq * 4), dyk(Mk * 4), dyv(Mv * 4);
        dwq.upload(wq.data(), wq.size());
        dwk.upload(wk.data(), wk.size());
        dwv.upload(wv.data(), wv.size());
        dx.upload(hx.data(), hx.size() * 4);

        QkvProj31B p3{dwq.ptr, dwk.ptr, dwv.ptr, static_cast<float*>(dyq.ptr),
                      static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr), Mq, Mk, Mv};
        q4_qkv_b1_31b(p3, static_cast<float*>(dx.ptr), K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gq(Mq), gk(Mk), gv(Mv);
        dyq.download(gq.data(), Mq * 4);
        dyk.download(gk.data(), Mk * 4);
        dyv.download(gv.data(), Mv * 4);
        assert_pass("b1_qkv 3-proj Q", compare_f64(gq, rq), 5e-6);
        assert_pass("b1_qkv 3-proj K", compare_f64(gk, rk), 5e-6);
        assert_pass("b1_qkv 3-proj V (odd M)", compare_f64(gv, rv), 5e-6);

        QkvProj31B p2{dwq.ptr, dwk.ptr, nullptr, static_cast<float*>(dyq.ptr),
                      static_cast<float*>(dyk.ptr), nullptr, Mq, Mk, 0};
        q4_qkv_b1_31b(p2, static_cast<float*>(dx.ptr), K);
        HIP_CHECK(hipDeviceSynchronize());
        dyq.download(gq.data(), Mq * 4);
        dyk.download(gk.data(), Mk * 4);
        assert_pass("b1_qkv 2-proj QK", compare_f64(gq, rq), 5e-6);

        // Fused Gate+Up+GeGLU B=1
        const int Mg = 197;
        auto wg = make_random_q4(Mg, K, 310), wu = make_random_q4(Mg, K, 311);
        std::vector<double> rg, ru, rgu(Mg);
        cpu_q4_gemm_f64(wg.data(), hx.data(), rg, Mg, 1, K);
        cpu_q4_gemm_f64(wu.data(), hx.data(), ru, Mg, 1, K);
        for (int i = 0; i < Mg; ++i) rgu[i] = gelu_tanh_f64(rg[i]) * ru[i];
        DevBuf dwg(wg.size()), dwu(wu.size()), dyo(Mg * 4);
        dwg.upload(wg.data(), wg.size());
        dwu.upload(wu.data(), wu.size());
        q4_gate_up_gelu_b1_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                               static_cast<float*>(dyo.ptr), Mg, K);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> go(Mg);
        dyo.download(go.data(), Mg * 4);
        assert_pass("b1_gate_up_gelu [197x1024]", compare_f64(go, rgu), 1e-5);
    }

    // 3. Fused LM Head + Argmax + Online LSE MaxProb (MTP K=1024 & Target K=5376, softcap & raw)
    for (auto [V, K, cap, nt, label] : std::vector<std::tuple<int, int, float, bool, const char*>>{
             {4096, 1024, 0.0f, true, "lm_head_argmax [4096x1024] raw NT"},
             {4099, 1024, 30.0f, false, "lm_head_argmax [4099x1024] cap=30"},
             {1024, 5376, 30.0f, true, "lm_head_argmax [1024x5376] cap=30 NT"}}) {
        auto hw = make_random_q4(V, K, 400 + V + K, 0.05f);
        auto hx = make_random_x(1, K, 450 + K, 0.5f);
        std::vector<double> ref_raw;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref_raw, V, 1, K);
        std::vector<double> ref(V);
        double best_v = -1e300;
        int32_t best_id = -1;
        for (int i = 0; i < V; ++i) {
            double v = (cap > 0.0f) ? double(cap) * std::tanh(ref_raw[i] / double(cap)) : ref_raw[i];
            ref[i] = v;
            if (v > best_v) { best_v = v; best_id = i; }
        }
        double sum_exp = 0.0;
        for (int i = 0; i < V; ++i) sum_exp += std::exp(ref[i] - best_v);
        const double ref_prob = 1.0 / sum_exp;

        DevBuf dw(hw.size()), dx(hx.size() * 4), did(4), dmax(4), dprob(4), dlogits(size_t(V) * 4);
        const size_t wsb = q4_lm_head_argmax_31b_workspace_bytes(V);
        DevBuf dws(wsb);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        q4_lm_head_argmax_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K,
                              static_cast<int32_t*>(did.ptr), static_cast<float*>(dmax.ptr),
                              static_cast<float*>(dprob.ptr), dws.ptr, wsb,
                              cap, nt, static_cast<float*>(dlogits.ptr));
        HIP_CHECK(hipDeviceSynchronize());
        int32_t gid = -999;
        float gmax = 0.0f, gprob = 0.0f;
        std::vector<float> glogits(V);
        did.download(&gid, 4);
        dmax.download(&gmax, 4);
        dprob.download(&gprob, 4);
        dlogits.download(glogits.data(), size_t(V) * 4);
        const double prob_err = std::abs(double(gprob) - ref_prob);
        const double max_err = std::abs(double(gmax) - best_v);
        const bool ok = (gid == best_id) && (max_err < 1e-4) && (prob_err < 1e-5);
        std::printf("  [ACC] %-44s id=%d/%d max_err=%.2e prob_err=%.2e %s\n",
                    label, gid, best_id, max_err, prob_err, ok ? "PASS" : "FAIL");
        if (!ok) std::exit(1);
        assert_pass("  -> lm_head materialized logits", compare_f64(glogits, ref), 5e-6);
    }

    // 4. Verify WMMA (B = 2, 3, 5, 8, 10) - 2-pass & 1-pass + QKV + Gate+Up+GeGLU
    for (int B : {2, 3, 5, 8, 10}) {
        const int M = 197, K = 512;
        auto hw = make_random_q4(M, K, 500 + B);
        auto hx = make_random_x(B, K, 600 + B);
        std::vector<double> ref;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, B, K);
        DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(B) * M * 4), dstat(4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        HIP_CHECK(hipMemset(dstat.ptr, 0, 4));

        Verify31BOptions o2{WmmaPrecision31B::two_pass, static_cast<uint32_t*>(dstat.ptr)};
        q4_verify_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B, o2);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(size_t(B) * M);
        dy.download(got.data(), got.size() * 4);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "verify_gemm B=%d 2-pass [197x512]", B);
        assert_pass(buf, compare_f64(got, ref), 5e-6);

        Verify31BOptions o1{WmmaPrecision31B::fast_fp16, static_cast<uint32_t*>(dstat.ptr)};
        q4_verify_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B, o1);
        HIP_CHECK(hipDeviceSynchronize());
        dy.download(got.data(), got.size() * 4);
        std::snprintf(buf, sizeof(buf), "verify_gemm B=%d 1-pass [197x512]", B);
        assert_pass(buf, compare_f64(got, ref), 2e-3);
    }

    // Verify MWaves=1,2,4 dispatch paths (M=128/K=8192 -> 1x4, M=7000/K=128 -> 2x2, M=12800/K=128 -> 4x1)
    for (auto [M, K, label] : std::vector<std::tuple<int, int, const char*>>{
             {128, 8192, "verify_gemm B=8 MW1xKW4 [128x8192]"},
             {7000, 128, "verify_gemm B=8 MW2xKW2 [7000x128]"},
             {12800, 128, "verify_gemm B=8 MW4xKW1 [12800x128]"},
             {128, 96, "verify_gemm B=8 odd-blocks [128x96]"}}) {
        const int B = 8;
        auto hw = make_random_q4(M, K, 700 + M);
        auto hx = make_random_x(B, K, 750 + K);
        std::vector<double> ref;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, B, K);
        DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(B) * M * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        q4_verify_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(size_t(B) * M);
        dy.download(got.data(), got.size() * 4);
        assert_pass(label, compare_f64(got, ref), 5e-6);
    }

    // Verify Fused QKV & Fused Gate+Up+GeGLU (B = 8, 2-pass & 1-pass)
    {
        const int B = 8, K = 512, Mq = 256, Mk = 128, Mv = 131;
        auto wq = make_random_q4(Mq, K, 801), wk = make_random_q4(Mk, K, 802), wv = make_random_q4(Mv, K, 803);
        auto hx = make_random_x(B, K, 804);
        std::vector<double> rq, rk, rv;
        cpu_q4_gemm_f64(wq.data(), hx.data(), rq, Mq, B, K);
        cpu_q4_gemm_f64(wk.data(), hx.data(), rk, Mk, B, K);
        cpu_q4_gemm_f64(wv.data(), hx.data(), rv, Mv, B, K);
        DevBuf dwq(wq.size()), dwk(wk.size()), dwv(wv.size()), dx(hx.size() * 4);
        DevBuf dyq(size_t(B) * Mq * 4), dyk(size_t(B) * Mk * 4), dyv(size_t(B) * Mv * 4);
        dwq.upload(wq.data(), wq.size());
        dwk.upload(wk.data(), wk.size());
        dwv.upload(wv.data(), wv.size());
        dx.upload(hx.data(), hx.size() * 4);
        QkvProj31B p3{dwq.ptr, dwk.ptr, dwv.ptr, static_cast<float*>(dyq.ptr),
                      static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr), Mq, Mk, Mv};
        q4_verify_qkv_31b(p3, static_cast<float*>(dx.ptr), K, B);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gq(size_t(B) * Mq), gk(size_t(B) * Mk), gv(size_t(B) * Mv);
        dyq.download(gq.data(), gq.size() * 4);
        dyk.download(gk.data(), gk.size() * 4);
        dyv.download(gv.data(), gv.size() * 4);
        assert_pass("verify_qkv B=8 2-pass Q", compare_f64(gq, rq), 5e-6);
        assert_pass("verify_qkv B=8 2-pass K", compare_f64(gk, rk), 5e-6);
        assert_pass("verify_qkv B=8 2-pass V", compare_f64(gv, rv), 5e-6);

        // Gate+Up+GeGLU verify
        const int Mg = 259;
        auto wg = make_random_q4(Mg, K, 810), wu = make_random_q4(Mg, K, 811);
        std::vector<double> rg, ru, rgu(size_t(B) * Mg);
        cpu_q4_gemm_f64(wg.data(), hx.data(), rg, Mg, B, K);
        cpu_q4_gemm_f64(wu.data(), hx.data(), ru, Mg, B, K);
        for (size_t i = 0; i < rgu.size(); ++i) rgu[i] = gelu_tanh_f64(rg[i]) * ru[i];
        DevBuf dwg(wg.size()), dwu(wu.size()), dyo(rgu.size() * 4);
        dwg.upload(wg.data(), wg.size());
        dwu.upload(wu.data(), wu.size());
        q4_verify_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                                   static_cast<float*>(dyo.ptr), Mg, K, B,
                                   Verify31BOptions{WmmaPrecision31B::two_pass, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> go(rgu.size());
        dyo.download(go.data(), go.size() * 4);
        assert_pass("verify_gate_up_gelu B=8 2-pass", compare_f64(go, rgu), 1e-5);
        q4_verify_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                                   static_cast<float*>(dyo.ptr), Mg, K, B,
                                   Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        dyo.download(go.data(), go.size() * 4);
        assert_pass("verify_gate_up_gelu B=8 1-pass", compare_f64(go, rgu), 3e-3);
    }

    // 5. Prefill WMMA (N = 16, 37, 64, 131, 256) - 2-pass & 1-pass + Fused Gate+Up+GeGLU
    for (int N : {16, 37, 64, 131, 256}) {
        const int M = 261, K = 256;
        auto hw = make_random_q4(M, K, 900 + N);
        auto hx = make_random_x(N, K, 950 + N);
        std::vector<double> ref;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, N, K);
        DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(N) * M * 4), dstat(4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        HIP_CHECK(hipMemset(dstat.ptr, 0, 4));

        Prefill31BOptions o2{WmmaPrecision31B::two_pass, static_cast<uint32_t*>(dstat.ptr)};
        q4_prefill_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K, o2);
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(size_t(N) * M);
        dy.download(got.data(), got.size() * 4);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "prefill_gemm N=%d 2-pass [261x256]", N);
        assert_pass(buf, compare_f64(got, ref), 5e-6);

        Prefill31BOptions o1{WmmaPrecision31B::fast_fp16, static_cast<uint32_t*>(dstat.ptr)};
        q4_prefill_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K, o1);
        HIP_CHECK(hipDeviceSynchronize());
        dy.download(got.data(), got.size() * 4);
        std::snprintf(buf, sizeof(buf), "prefill_gemm N=%d 1-pass [261x256]", N);
        assert_pass(buf, compare_f64(got, ref), 2e-3);
    }

    // Prefill N=1024 + Prefill Fused Gate+Up+GeGLU N=64, 256 + unaligned K=96
    {
        const int M = 128, N = 1024, K = 128;
        auto hw = make_random_q4(M, K, 1001);
        auto hx = make_random_x(N, K, 1002);
        std::vector<double> ref;
        cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, N, K);
        DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(N) * M * 4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        q4_prefill_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K,
                            Prefill31BOptions{WmmaPrecision31B::two_pass, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(size_t(N) * M);
        dy.download(got.data(), got.size() * 4);
        assert_pass("prefill_gemm N=1024 2-pass [128x128]", compare_f64(got, ref), 5e-6);
        q4_prefill_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K,
                            Prefill31BOptions{WmmaPrecision31B::fast_fp16, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        dy.download(got.data(), got.size() * 4);
        assert_pass("prefill_gemm N=1024 1-pass [128x128]", compare_f64(got, ref), 2e-3);
    }
    for (int N : {16, 64, 256}) {
        const int M = 192, K = 192;
        auto wg = make_random_q4(M, K, 1100 + N), wu = make_random_q4(M, K, 1150 + N);
        auto hx = make_random_x(N, K, 1180 + N);
        std::vector<double> rg, ru, rgu(size_t(N) * M);
        cpu_q4_gemm_f64(wg.data(), hx.data(), rg, M, N, K);
        cpu_q4_gemm_f64(wu.data(), hx.data(), ru, M, N, K);
        for (size_t i = 0; i < rgu.size(); ++i) rgu[i] = gelu_tanh_f64(rg[i]) * ru[i];
        DevBuf dwg(wg.size()), dwu(wu.size()), dx(hx.size() * 4), dy(rgu.size() * 4);
        dwg.upload(wg.data(), wg.size());
        dwu.upload(wu.data(), wu.size());
        dx.upload(hx.data(), hx.size() * 4);
        q4_prefill_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                                    static_cast<float*>(dy.ptr), M, N, K,
                                    Prefill31BOptions{WmmaPrecision31B::two_pass, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> got(rgu.size());
        dy.download(got.data(), got.size() * 4);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "prefill_gate_up_gelu N=%d 2-pass", N);
        assert_pass(buf, compare_f64(got, rgu), 1e-5);
        q4_prefill_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                                    static_cast<float*>(dy.ptr), M, N, K,
                                    Prefill31BOptions{WmmaPrecision31B::fast_fp16, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        dy.download(got.data(), got.size() * 4);
        std::snprintf(buf, sizeof(buf), "prefill_gate_up_gelu N=%d 1-pass", N);
        assert_pass(buf, compare_f64(got, rgu), 3e-3);
    }

    // 6. Sticky non-finite status flag check & LM head NaN rejection
    {
        const int M = 64, N = 16, K = 64;
        auto hw = make_random_q4(M, K, 1201);
        auto hx = make_random_x(N, K, 1202);
        hx[7] = std::numeric_limits<float>::quiet_NaN();
        DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(N) * M * 4), dstat(4);
        dw.upload(hw.data(), hw.size());
        dx.upload(hx.data(), hx.size() * 4);
        HIP_CHECK(hipMemset(dstat.ptr, 0, 4));
        q4_prefill_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K,
                            Prefill31BOptions{WmmaPrecision31B::two_pass, static_cast<uint32_t*>(dstat.ptr)});
        HIP_CHECK(hipDeviceSynchronize());
        uint32_t st = 0;
        dstat.download(&st, 4);
        const bool ok = (st & kStatusNonFinite) != 0u;
        std::printf("  [ACC] %-44s status=0x%x %s\n", "sticky non-finite detection", st, ok ? "PASS" : "FAIL");
        if (!ok) std::exit(1);

        // LM head NaN rejection
        DevBuf did(4), dmax(4), dprob(4), dws(q4_lm_head_argmax_31b_workspace_bytes(M));
        q4_lm_head_argmax_31b(dw.ptr, static_cast<float*>(dx.ptr), M, K,
                              static_cast<int32_t*>(did.ptr), static_cast<float*>(dmax.ptr),
                              static_cast<float*>(dprob.ptr), dws.ptr, dws.bytes, 30.0f, true, nullptr);
        HIP_CHECK(hipDeviceSynchronize());
        int32_t id = 0;
        float ml = 0, mp = 0;
        did.download(&id, 4); dmax.download(&ml, 4); dprob.download(&mp, 4);
        const bool ok_nan = (id == -1) && std::isnan(ml) && std::isnan(mp);
        std::printf("  [ACC] %-44s id=%d %s\n", "lm_head NaN rejection", id, ok_nan ? "PASS" : "FAIL");
        if (!ok_nan) std::exit(1);
    }

    // 7. Phase-4: Verify B=1,2,4,8,12,16,20 (2-pass, fast_fp16, x_fp16, out_fp16 chaining, odd TP shapes)
    {
        for (int B : {1, 2, 4, 8, 12, 16, 20}) {
            const int M = 197, K = 1056; // K >= 1024 with non-multiple-of-32-block tail (33 blocks -> unaligned4) + odd M!
            auto hw = make_random_q4(M, K, 1300 + B);
            auto hx = make_random_x(B, K, 1400 + B);
            std::vector<_Float16> hxh(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) hxh[i] = _Float16(hx[i]);
            std::vector<double> ref;
            cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, B, K);

            DevBuf dw(hw.size()), dx(hx.size() * 4), dxh(hxh.size() * 2), dy(size_t(B) * M * 4);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            dxh.upload(hxh.data(), hxh.size() * 2);

            std::vector<float> got(size_t(B) * M);
            char buf[80];

            q4_verify_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B,
                               Verify31BOptions{WmmaPrecision31B::two_pass, nullptr});
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "verify_gemm B=%-2d 2-pass [197x1056]", B);
            assert_pass(buf, compare_f64(got, ref), 5e-6);

            q4_verify_gemm_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B,
                               Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr});
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "verify_gemm B=%-2d 1-pass f32x [197x1056]", B);
            assert_pass(buf, compare_f64(got, ref), 2e-3);

            q4_verify_gemm_31b(dw.ptr, nullptr, static_cast<float*>(dy.ptr), M, K, B,
                               Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr}, nullptr,
                               static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "verify_gemm B=%-2d 1-pass x_fp16 [197x1056]", B);
            assert_pass(buf, compare_f64(got, ref), 2e-3);
        }

        // Direct q4_gemv_bn_31b (B=1,2,3,4,6; aligned4 & unaligned K=96; f32x & x_fp16)
        for (auto [B, M, K] : std::vector<std::tuple<int, int, int>>{
                 {1, 131, 1024}, {2, 131, 1024}, {3, 131, 1024}, {4, 131, 1024}, {6, 131, 96}}) {
            auto hw = make_random_q4(M, K, 1500 + B * 17 + K);
            auto hx = make_random_x(B, K, 1550 + B);
            std::vector<_Float16> hxh(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) hxh[i] = _Float16(hx[i]);
            std::vector<double> ref;
            cpu_q4_gemm_f64(hw.data(), hx.data(), ref, M, B, K);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dxh(hxh.size() * 2), dy(size_t(B) * M * 4);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            dxh.upload(hxh.data(), hxh.size() * 2);
            std::vector<float> got(size_t(B) * M);
            char buf[80];
            q4_gemv_bn_31b(dw.ptr, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, B);
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "gemv_bn B=%d f32x [%dx%d]", B, M, K);
            assert_pass(buf, compare_f64(got, ref), 5e-6);

            q4_gemv_bn_31b(dw.ptr, nullptr, static_cast<float*>(dy.ptr), M, K, B, nullptr,
                           static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "gemv_bn B=%d x_fp16 [%dx%d]", B, M, K);
            assert_pass(buf, compare_f64(got, ref), 2e-3);
        }

        // Verify QKV (3-proj & 2-proj k_eq_v) + Gate+Up+GeGLU out_fp16 -> Down x_fp16 chain for B=8, 12, 16!
        for (int B : {8, 12, 16}) {
            const int K = 1024, Mq = 256, Mk = 128, Mv = 131, Mg = 256, Mdn = 131;
            auto wq = make_random_q4(Mq, K, 1600 + B), wk = make_random_q4(Mk, K, 1610 + B), wv = make_random_q4(Mv, K, 1620 + B);
            auto wg = make_random_q4(Mg, K, 1630 + B), wu = make_random_q4(Mg, K, 1640 + B), wd = make_random_q4(Mdn, Mg, 1650 + B);
            auto hx = make_random_x(B, K, 1660 + B, 0.5f);
            std::vector<_Float16> hxh(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) hxh[i] = _Float16(hx[i]);
            std::vector<double> rq, rk, rv, rg, ru;
            cpu_q4_gemm_f64(wq.data(), hx.data(), rq, Mq, B, K);
            cpu_q4_gemm_f64(wk.data(), hx.data(), rk, Mk, B, K);
            cpu_q4_gemm_f64(wv.data(), hx.data(), rv, Mv, B, K);
            cpu_q4_gemm_f64(wg.data(), hx.data(), rg, Mg, B, K);
            cpu_q4_gemm_f64(wu.data(), hx.data(), ru, Mg, B, K);
            std::vector<double> rgu(size_t(B) * Mg);
            std::vector<float> rgu_f32(size_t(B) * Mg);
            for (size_t i = 0; i < rgu.size(); ++i) {
                rgu[i] = gelu_tanh_f64(rg[i]) * ru[i];
                rgu_f32[i] = float(rgu[i]);
            }
            std::vector<double> rdn;
            cpu_q4_gemm_f64(wd.data(), rgu_f32.data(), rdn, Mdn, B, Mg);

            DevBuf dwq(wq.size()), dwk(wk.size()), dwv(wv.size()), dwg(wg.size()), dwu(wu.size()), dwd(wd.size());
            DevBuf dx(hx.size() * 4), dxh(hxh.size() * 2);
            DevBuf dyq(size_t(B) * Mq * 4), dyk(size_t(B) * Mk * 4), dyv(size_t(B) * Mv * 4);
            DevBuf dgu(size_t(B) * Mg * 4), dgu_h(size_t(B) * Mg * 2), ddn(size_t(B) * Mdn * 4);
            dwq.upload(wq.data(), wq.size()); dwk.upload(wk.data(), wk.size()); dwv.upload(wv.data(), wv.size());
            dwg.upload(wg.data(), wg.size()); dwu.upload(wu.data(), wu.size()); dwd.upload(wd.data(), wd.size());
            dx.upload(hx.data(), hx.size() * 4); dxh.upload(hxh.data(), hxh.size() * 2);

            QkvProj31B p3{dwq.ptr, dwk.ptr, dwv.ptr, static_cast<float*>(dyq.ptr),
                          static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr), Mq, Mk, Mv};
            q4_verify_qkv_31b(p3, static_cast<float*>(dx.ptr), K, B,
                              Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr}, nullptr,
                              static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> gq(size_t(B) * Mq), gk(size_t(B) * Mk), gv(size_t(B) * Mv);
            dyq.download(gq.data(), gq.size() * 4); dyk.download(gk.data(), gk.size() * 4); dyv.download(gv.data(), gv.size() * 4);
            char buf[80];
            std::snprintf(buf, sizeof(buf), "verify_qkv B=%d 1p x_fp16 3-proj V", B);
            assert_pass(buf, compare_f64(gv, rv), 2e-3);

            // 2-proj k_eq_v global layer
            QkvProj31B p2{dwq.ptr, dwk.ptr, nullptr, static_cast<float*>(dyq.ptr),
                          static_cast<float*>(dyk.ptr), nullptr, Mq, Mk, 0};
            q4_verify_qkv_31b(p2, static_cast<float*>(dx.ptr), K, B,
                              Verify31BOptions{WmmaPrecision31B::two_pass, nullptr});
            HIP_CHECK(hipDeviceSynchronize());
            dyq.download(gq.data(), gq.size() * 4); dyk.download(gk.data(), gk.size() * 4);
            std::snprintf(buf, sizeof(buf), "verify_qkv B=%d 2p 2-proj QK", B);
            assert_pass(buf, compare_f64(gk, rk), 5e-6);

            // Gate+Up+GeGLU (writes both float y and _Float16 out_fp16) -> chained into Down via x_fp16!
            q4_verify_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<float*>(dx.ptr),
                                       static_cast<float*>(dgu.ptr), Mg, K, B,
                                       Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr}, nullptr,
                                       static_cast<const _Float16*>(dxh.ptr),
                                       static_cast<_Float16*>(dgu_h.ptr));
            q4_verify_gemm_31b(dwd.ptr, nullptr, static_cast<float*>(ddn.ptr), Mdn, Mg, B,
                               Verify31BOptions{WmmaPrecision31B::fast_fp16, nullptr}, nullptr,
                               static_cast<const _Float16*>(dgu_h.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> ggu(size_t(B) * Mg), gdn(size_t(B) * Mdn);
            dgu.download(ggu.data(), ggu.size() * 4);
            ddn.download(gdn.data(), gdn.size() * 4);
            std::snprintf(buf, sizeof(buf), "verify_gu->down fp16 chain B=%d", B);
            assert_pass(buf, compare_f64(gdn, rdn), 5e-3);
        }
    }

    // 8. Phase-4: Fused Prefill QKV (3-proj & 2-proj k_eq_v, N = 16, 64, 256, 512, 2-pass & 1-pass)
    for (int N : {16, 64, 256, 512}) {
        const int K = 256, Mq = 256, Mk = 128, Mv = 131;
        auto wq = make_random_q4(Mq, K, 1700 + N), wk = make_random_q4(Mk, K, 1710 + N), wv = make_random_q4(Mv, K, 1720 + N);
        auto hx = make_random_x(N, K, 1730 + N);
        std::vector<double> rq, rk, rv;
        cpu_q4_gemm_f64(wq.data(), hx.data(), rq, Mq, N, K);
        cpu_q4_gemm_f64(wk.data(), hx.data(), rk, Mk, N, K);
        cpu_q4_gemm_f64(wv.data(), hx.data(), rv, Mv, N, K);

        DevBuf dwq(wq.size()), dwk(wk.size()), dwv(wv.size()), dx(hx.size() * 4);
        DevBuf dyq(size_t(N) * Mq * 4), dyk(size_t(N) * Mk * 4), dyv(size_t(N) * Mv * 4);
        dwq.upload(wq.data(), wq.size()); dwk.upload(wk.data(), wk.size()); dwv.upload(wv.data(), wv.size());
        dx.upload(hx.data(), hx.size() * 4);

        QkvProj31B p3{dwq.ptr, dwk.ptr, dwv.ptr, static_cast<float*>(dyq.ptr),
                      static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr), Mq, Mk, Mv};
        q4_prefill_qkv_31b(p3, static_cast<float*>(dx.ptr), N, K,
                           Prefill31BOptions{WmmaPrecision31B::two_pass, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> gq(size_t(N) * Mq), gk(size_t(N) * Mk), gv(size_t(N) * Mv);
        dyq.download(gq.data(), gq.size() * 4); dyk.download(gk.data(), gk.size() * 4); dyv.download(gv.data(), gv.size() * 4);
        char buf[80];
        std::snprintf(buf, sizeof(buf), "prefill_qkv N=%d 2p 3-proj V", N);
        assert_pass(buf, compare_f64(gv, rv), 5e-6);

        QkvProj31B p2{dwq.ptr, dwk.ptr, nullptr, static_cast<float*>(dyq.ptr),
                      static_cast<float*>(dyk.ptr), nullptr, Mq, Mk, 0};
        q4_prefill_qkv_31b(p2, static_cast<float*>(dx.ptr), N, K,
                           Prefill31BOptions{WmmaPrecision31B::fast_fp16, nullptr});
        HIP_CHECK(hipDeviceSynchronize());
        dyq.download(gq.data(), gq.size() * 4); dyk.download(gk.data(), gk.size() * 4);
        std::snprintf(buf, sizeof(buf), "prefill_qkv N=%d 1p 2-proj k_eq_v K", N);
        assert_pass(buf, compare_f64(gk, rk), 2e-3);
    }

    // 9. Phase-4: Batched Fused Verify LM Head Argmax (B=1,2,4,8,12,16,18; softcap; ties; NaN; NT)
    {
        for (int B : {1, 2, 4, 8, 12, 16, 18}) {
            const int V = 2053, K = 512;
            const float cap = (B % 2 == 0) ? 30.0f : 0.0f;
            const bool nt = (B != 4);
            auto hw = make_random_q4(V, K, 1800 + B, 0.05f);
            auto hx = make_random_x(B, K, 1850 + B, 0.5f);
            std::vector<double> ref_raw;
            cpu_q4_gemm_f64(hw.data(), hx.data(), ref_raw, V, B, K);
            std::vector<int32_t> ref_ids(B, -1);
            for (int b = 0; b < B; ++b) {
                double best_v = -1e300;
                int32_t best_i = -1;
                for (int r = 0; r < V; ++r) {
                    const double raw = ref_raw[size_t(b) * V + r];
                    const double val = (cap > 0.0f) ? double(cap) * std::tanh(raw / double(cap)) : raw;
                    if (best_i < 0 || val > best_v || (val == best_v && r < best_i)) {
                        best_v = val;
                        best_i = r;
                    }
                }
                ref_ids[b] = best_i;
            }
            const size_t wsb = q4_verify_lm_head_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dids(size_t(B) * 4), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_verify_lm_head_argmax_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B,
                                         static_cast<int32_t*>(dids.ptr), dws.ptr, wsb, cap, nt);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int32_t> gids(B, -999);
            dids.download(gids.data(), size_t(B) * 4);
            bool ok = (gids == ref_ids);
            std::printf("  [ACC] verify_lm_head_argmax B=%-2d cap=%.0f nt=%d       %s\n",
                        B, cap, nt ? 1 : 0, ok ? "PASS" : "FAIL");
            if (!ok) {
                for (int b = 0; b < B; ++b) {
                    if (gids[b] != ref_ids[b])
                        std::fprintf(stderr, "    b=%d got=%d ref=%d\n", b, gids[b], ref_ids[b]);
                }
                std::exit(1);
            }
        }

        // Exact lowest-ID tie-breaking + per-row NaN isolation test (B=8)
        {
            const int V = 256, K = 128, B = 8;
            const int blocks = K / 32;
            const size_t rb = size_t(blocks) * 18;
            std::vector<uint8_t> hw(size_t(V) * rb, 0);
            // Set rows 17, 63, 199 to identical positive Q4 weights -> exact tie, lowest ID (17) MUST win!
            for (int r : {17, 63, 199}) {
                uint8_t* p = hw.data() + size_t(r) * rb;
                const uint16_t sb = float_to_f16_bits(1.0f);
                std::memcpy(p, &sb, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = 0xFFu; // +7 on all 32 nibbles
            }
            std::vector<float> hx(size_t(B) * K, 1.0f);
            hx[size_t(3) * K + 5] = std::numeric_limits<float>::quiet_NaN(); // corrupt batch row 3 only
            const size_t wsb = q4_verify_lm_head_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dids(size_t(B) * 4), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_verify_lm_head_argmax_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B,
                                         static_cast<int32_t*>(dids.ptr), dws.ptr, wsb, 30.0f, true);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int32_t> gids(B, -999);
            dids.download(gids.data(), size_t(B) * 4);
            bool ok = true;
            for (int b = 0; b < B; ++b) {
                const int32_t exp_id = (b == 3) ? -1 : 17;
                if (gids[b] != exp_id) ok = false;
            }
            std::printf("  [ACC] %-44s %s\n", "verify_lm_head tie-break + per-row NaN", ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }

        // Fast direct-X (fast_fp16 + x_fp16) verify LM head: B=8,16 + saturation tie-break + NaN
        for (int B : {8, 16}) {
            const int V = 4099, K = 512;
            auto hw = make_random_q4(V, K, 1810 + B, 0.05f);
            auto hx = make_random_x(B, K, 1820 + B, 0.5f);
            std::vector<_Float16> hxh(hx.size());
            std::vector<float> hx_q(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) {
                hxh[i] = _Float16(hx[i]);
                hx_q[i] = float(hxh[i]);
            }
            std::vector<double> ref_raw;
            cpu_q4_gemm_f64(hw.data(), hx_q.data(), ref_raw, V, B, K);

            const size_t wsb = q4_verify_lm_head_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dxh(hxh.size() * 2), dids(size_t(B) * 4), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            dxh.upload(hxh.data(), hxh.size() * 2);

            for (int use_h16 : {0, 1}) {
                q4_verify_lm_head_argmax_31b(dw.ptr, use_h16 ? nullptr : static_cast<float*>(dx.ptr),
                                             V, K, B, static_cast<int32_t*>(dids.ptr), dws.ptr, wsb,
                                             30.0f, true, nullptr, WmmaPrecision31B::fast_fp16,
                                             use_h16 ? static_cast<const _Float16*>(dxh.ptr) : nullptr);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<int32_t> gids(B, -999);
                dids.download(gids.data(), size_t(B) * 4);
                bool ok = true;
                for (int b = 0; b < B; ++b) {
                    double best_v = -1e300;
                    int32_t best_i = -1;
                    for (int r = 0; r < V; ++r) {
                        const double v = 30.0 * std::tanh(ref_raw[size_t(b) * V + r] / 30.0);
                        if (best_i < 0 || v > best_v) { best_v = v; best_i = r; }
                    }
                    if (gids[b] != best_i) {
                        ok = false;
                        std::fprintf(stderr, "    fast_dx lm_head B=%d h16=%d b=%d got=%d exp=%d\n",
                                     B, use_h16, b, gids[b], best_i);
                    }
                }
                std::printf("  [ACC] verify_lm_head fast_dx B=%-2d h16=%d         %s\n",
                            B, use_h16, ok ? "PASS" : "FAIL");
                if (!ok) std::exit(1);
            }
        }
        {
            // Softcap saturation tie-break (two rows both saturate tanhf -> lowest id wins) + per-row NaN
            const int V = 256, K = 512, B = 16;
            const size_t rb = size_t(K / 32) * 18;
            std::vector<uint8_t> hw(size_t(V) * rb, 0);
            auto set_const_row = [&](int r, float scale) {
                uint8_t* p = hw.data() + size_t(r) * rb;
                const uint16_t sb = float_to_f16_bits(scale);
                for (int blk = 0; blk < K / 32; ++blk) {
                    std::memcpy(p + blk * 18, &sb, 2);
                    for (int i = 0; i < 16; ++i) p[blk * 18 + 2 + i] = 0xFFu; // +7
                }
            };
            // Row 19: raw ~ 512*7*0.1 = 358.4 -> tanhf(358.4/30) == 1.0f; Row 83: raw ~ 716.8 -> also 1.0f!
            // Row 19 MUST beat Row 83 due to post-softcap tie-break to lowest id!
            set_const_row(19, 0.1f);
            set_const_row(83, 0.2f);
            std::vector<_Float16> hxh(size_t(B) * K, _Float16(1.0f));
            hxh[size_t(5) * K + 7] = _Float16(std::numeric_limits<float>::quiet_NaN());
            const size_t wsb = q4_verify_lm_head_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dxh(hxh.size() * 2), dids(size_t(B) * 4), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dxh.upload(hxh.data(), hxh.size() * 2);
            q4_verify_lm_head_argmax_31b(dw.ptr, nullptr, V, K, B,
                                         static_cast<int32_t*>(dids.ptr), dws.ptr, wsb,
                                         30.0f, true, nullptr, WmmaPrecision31B::fast_fp16,
                                         static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<int32_t> gids(B, -999);
            dids.download(gids.data(), size_t(B) * 4);
            bool ok = true;
            for (int b = 0; b < B; ++b) {
                const int32_t exp_id = (b == 5) ? -1 : 19;
                if (gids[b] != exp_id) ok = false;
            }
            std::printf("  [ACC] %-44s %s\n", "verify_lm_head fast_dx sat-tie + NaN", ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }
    }

    // 10. Phase-4: Batched Fused LM Head Top-2 Exact Softmax (B=1,2,3,4,6 + vocab=1 + tie + NaN)
    {
        struct alignas(16) Top2Check {
            int32_t id0;
            float prob0;
            int32_t id1;
            float prob1;
            uint32_t bad;
            uint32_t pad[3];
        };
        static_assert(sizeof(Top2Check) == 32);

        for (int B : {1, 2, 3, 4, 6}) {
            const int V = 4099, K = 512;
            const bool nt = (B != 3);
            auto hw = make_random_q4(V, K, 1900 + B, 0.05f);
            auto hx = make_random_x(B, K, 1950 + B, 0.5f);
            std::vector<double> ref_raw;
            cpu_q4_gemm_f64(hw.data(), hx.data(), ref_raw, V, B, K);

            const size_t wsb = q4_lm_head_top2_batch_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dout(size_t(B) * sizeof(Top2Check)), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_lm_head_top2_batch_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B,
                                      dout.ptr, dws.ptr, wsb, nt);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<Top2Check> got(B);
            dout.download(got.data(), size_t(B) * sizeof(Top2Check));

            double max_perr = 0.0;
            bool ok = true;
            for (int b = 0; b < B; ++b) {
                double v0 = -1e300, v1 = -1e300;
                int32_t i0 = -1, i1 = -1;
                for (int r = 0; r < V; ++r) {
                    const double v = ref_raw[size_t(b) * V + r];
                    if (i0 < 0 || v > v0 || (v == v0 && r < i0)) {
                        v1 = v0; i1 = i0; v0 = v; i0 = r;
                    } else if (i1 < 0 || v > v1 || (v == v1 && r < i1)) {
                        v1 = v; i1 = r;
                    }
                }
                double se = 0.0;
                for (int r = 0; r < V; ++r) se += std::exp(ref_raw[size_t(b) * V + r] - v0);
                const double p0 = 1.0 / se;
                const double p1 = std::exp(v1 - v0) / se;
                const double e0 = std::abs(double(got[b].prob0) - p0);
                const double e1 = std::abs(double(got[b].prob1) - p1);
                max_perr = std::max(max_perr, std::max(e0, e1));
                if (got[b].bad != 0u || got[b].id0 != i0 || got[b].id1 != i1 || e0 > 2e-5 || e1 > 2e-5) {
                    ok = false;
                    std::fprintf(stderr, "    top2 b=%d got=(%d,%.6f,%d,%.6f,bad=%u) ref=(%d,%.6f,%d,%.6f)\n",
                                 b, got[b].id0, got[b].prob0, got[b].id1, got[b].prob1, got[b].bad, i0, p0, i1, p1);
                }
            }
            std::printf("  [ACC] lm_head_top2_batch B=%d nt=%d              max_prob_err=%.2e %s\n",
                        B, nt ? 1 : 0, max_perr, ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }

        // Edge cases: vocab=1 + tie-breaking + per-row NaN
        {
            const int V = 1, K = 64, B = 2;
            auto hw = make_random_q4(V, K, 2001);
            auto hx = make_random_x(B, K, 2002);
            const size_t wsb = q4_lm_head_top2_batch_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dout(size_t(B) * sizeof(Top2Check)), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_lm_head_top2_batch_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B, dout.ptr, dws.ptr, wsb, true);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<Top2Check> got(B);
            dout.download(got.data(), size_t(B) * sizeof(Top2Check));
            bool ok = true;
            for (int b = 0; b < B; ++b) {
                ok &= (got[b].bad == 0u && got[b].id0 == 0 && std::abs(got[b].prob0 - 1.0f) < 1e-5f &&
                       got[b].id1 == -1 && got[b].prob1 == 0.0f);
            }
            std::printf("  [ACC] %-44s %s\n", "lm_head_top2 vocab=1 edge case", ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }
        {
            const int V = 128, K = 128, B = 2;
            const size_t rb = size_t(K / 32) * 18;
            std::vector<uint8_t> hw(size_t(V) * rb, 0);
            for (int r : {11, 29, 77}) {
                uint8_t* p = hw.data() + size_t(r) * rb;
                const uint16_t sb = float_to_f16_bits(0.5f);
                std::memcpy(p, &sb, 2);
                for (int i = 0; i < 16; ++i) p[2 + i] = 0xFFu;
            }
            std::vector<float> hx(size_t(B) * K, 1.0f);
            hx[K + 3] = std::numeric_limits<float>::quiet_NaN(); // row 1 bad, row 0 clean
            const size_t wsb = q4_lm_head_top2_batch_ws_bytes_31b(V, B);
            DevBuf dw(hw.size()), dx(hx.size() * 4), dout(size_t(B) * sizeof(Top2Check)), dws(wsb);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            q4_lm_head_top2_batch_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B, dout.ptr, dws.ptr, wsb, true);
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<Top2Check> got(B);
            dout.download(got.data(), size_t(B) * sizeof(Top2Check));
            const bool ok = (got[0].bad == 0u && got[0].id0 == 11 && got[0].id1 == 29 &&
                             got[1].bad == 1u && got[1].id0 == -1 && got[1].id1 == -1 &&
                             std::isnan(got[1].prob0) && std::isnan(got[1].prob1));
            std::printf("  [ACC] %-44s %s\n", "lm_head_top2 tie-break + per-row NaN", ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }
    }

    // ========================================================================
    // Audit Regression Suite (31B):
    //   1. [P2] two_pass LM Head 1-ULP near-tie (1.000360012 vs 1.000360131 -> ID 1)
    //   2. [P2] Fused GeGLU out_fp16 overflow (FP32=262144 -> +inf -> status != 0)
    //   3. [P3] Verify GEMM / QKV / GateUpGeGLU B=1,2,3 honors explicit x_fp16
    // ========================================================================
    {
        // Regression 1: two_pass LM Head near-tie ordering reversal (1.000360012 vs 1.000360131)
        // Both values round identically in 2-pass hi/lo FP16 (~22-bit mantissa), but differ by
        // 1 FP32 ULP (0x3f800bcc vs 0x3f800bcd). ID 1 MUST win identically to B=1 across B=1,4,5,8,16!
        const int V = 128, K = 512;
        const size_t rb = size_t(K / 32) * 18;
        std::vector<uint8_t> hw(size_t(V) * rb, 0);
        const uint16_t sc1 = float_to_f16_bits(1.0f);
        auto set_row_unit = [&](int row, int blk) {
            uint8_t* p = hw.data() + size_t(row) * rb + size_t(blk) * 18;
            std::memcpy(p, &sc1, 2);
            for (int j = 0; j < 16; ++j) p[2 + j] = 0x88u; // 0 everywhere
            p[2] = 0x89u; // elem 0 = +1 (lo=9 -> 9-8=+1, hi=8 -> 0)
        };
        set_row_unit(0, 0); // row 0 dot = x[0]  = 1.000360012f
        set_row_unit(1, 1); // row 1 dot = x[32] = 1.000360131f
        DevBuf dw(hw.size());
        dw.upload(hw.data(), hw.size());

        for (float cap : {0.0f, 30.0f}) {
            for (int B : {1, 4, 5, 8, 16}) {
                std::vector<float> hx(size_t(B) * K, 0.0f);
                for (int b = 0; b < B; ++b) {
                    hx[size_t(b) * K + 0] = 1.000360012f;
                    hx[size_t(b) * K + 32] = 1.000360131f;
                }
                const size_t wsb = q4_verify_lm_head_ws_bytes_31b(V, B);
                DevBuf dx(hx.size() * 4), dids(size_t(B) * 4), dws(wsb);
                dx.upload(hx.data(), hx.size() * 4);
                q4_verify_lm_head_argmax_31b(dw.ptr, static_cast<float*>(dx.ptr), V, K, B,
                                             static_cast<int32_t*>(dids.ptr), dws.ptr, wsb,
                                             cap, true, nullptr, WmmaPrecision31B::two_pass, nullptr);
                HIP_CHECK(hipDeviceSynchronize());
                std::vector<int32_t> got(B, -1);
                dids.download(got.data(), size_t(B) * 4);
                bool ok = true;
                for (int b = 0; b < B; ++b) ok &= (got[b] == 1);
                if (!ok) {
                    std::fprintf(stderr, "  FAIL [AUDIT-1] 31B LM head near-tie B=%d cap=%.0f got[0]=%d (expected 1)\n",
                                 B, cap, got[0]);
                    std::exit(1);
                }
            }
        }
        std::printf("  [ACC] %-44s PASS\n", "AUDIT-1: 31B LM head 1-ULP near-tie B=1..16");
    }

    {
        // Regression 2: Fused GeGLU out_fp16 overflow (FP32 = 262144.0f -> out_fp16 = +inf -> status != 0)
        const int M = 32, K = 512;
        const size_t rb = size_t(K / 32) * 18;
        std::vector<uint8_t> hwg(size_t(M) * rb, 0), hwu(size_t(M) * rb, 0);
        const uint16_t sc1 = float_to_f16_bits(1.0f);
        auto fill_unit_8 = [&](std::vector<uint8_t>& buf, int row) {
            uint8_t* p = buf.data() + size_t(row) * rb;
            std::memcpy(p, &sc1, 2);
            for (int j = 0; j < 16; ++j) p[2 + j] = 0x88u;
            // elements 0..7 = +1 (lo nibbles of bytes 0..7)
            for (int j = 0; j < 8; ++j) p[2 + j] = 0x89u;
        };
        fill_unit_8(hwg, 0);
        fill_unit_8(hwu, 0);
        DevBuf dwg(hwg.size()), dwu(hwu.size());
        dwg.upload(hwg.data(), hwg.size());
        dwu.upload(hwu.data(), hwu.size());

        for (WmmaPrecision31B prec : {WmmaPrecision31B::two_pass, WmmaPrecision31B::fast_fp16}) {
            for (int B : {1, 4, 5, 8}) {
                std::vector<float> hx(size_t(B) * K, 0.0f);
                std::vector<_Float16> hxh(size_t(B) * K, _Float16(0.0f));
                for (int b = 0; b < B; ++b) {
                    for (int j = 0; j < 8; ++j) {
                        hx[size_t(b) * K + j] = 64.0f; // dot = 8 * 64 = 512 -> GeGLU = 512 * 512 = 262144
                        hxh[size_t(b) * K + j] = _Float16(64.0f);
                    }
                }
                DevBuf dx(hx.size() * 4), dxh(hxh.size() * 2);
                DevBuf dy(size_t(B) * M * 4), dyh(size_t(B) * M * 2), dstat(4);
                dx.upload(hx.data(), hx.size() * 4);
                dxh.upload(hxh.data(), hxh.size() * 2);
                uint32_t zero = 0u;
                dstat.upload(&zero, 4);

                Verify31BOptions opts{prec, static_cast<uint32_t*>(dstat.ptr)};
                const _Float16* xh_ptr = (prec == WmmaPrecision31B::fast_fp16)
                                             ? static_cast<const _Float16*>(dxh.ptr)
                                             : nullptr;
                q4_verify_gate_up_gelu_31b(dwg.ptr, dwu.ptr,
                                           static_cast<const float*>(dx.ptr),
                                           static_cast<float*>(dy.ptr),
                                           M, K, B, opts, nullptr,
                                           xh_ptr, static_cast<_Float16*>(dyh.ptr));
                HIP_CHECK(hipDeviceSynchronize());

                std::vector<float> gy(size_t(B) * M);
                std::vector<_Float16> gyh(size_t(B) * M);
                uint32_t st = 0u;
                dy.download(gy.data(), gy.size() * 4);
                dyh.download(gyh.data(), gyh.size() * 2);
                dstat.download(&st, 4);

                bool ok = (st != 0u) && ((st & kStatusHalfOverflow) != 0u);
                for (int b = 0; b < B; ++b) {
                    const float vf = gy[size_t(b) * M];
                    const float vh = float(gyh[size_t(b) * M]);
                    ok &= (std::fabs(vf - 262144.0f) < 1.0f);
                    ok &= (std::isinf(vh) && vh > 0.0f);
                }
                if (!ok) {
                    std::fprintf(stderr, "  FAIL [AUDIT-2] 31B GeGLU out_fp16 overflow prec=%d B=%d st=0x%x y0=%.1f yh0=%.1f\n",
                                 int(prec), B, st, gy[0], float(gyh[0]));
                    std::exit(1);
                }
            }
        }
        std::printf("  [ACC] %-44s PASS\n", "AUDIT-2: 31B GeGLU out_fp16 overflow status");
    }

    {
        // Regression 3: Verify GEMM / QKV / GateUpGeGLU at B=1,2,3 honors explicit x_fp16 (distinct from FP32 x)
        const int M = 64, K = 128;
        auto hw = make_random_q4(M, K, 9101);
        auto hwk = make_random_q4(M, K, 9102);
        auto hwv = make_random_q4(M, K, 9103);
        auto hwu = make_random_q4(M, K, 9104);
        DevBuf dw(hw.size()), dwk(hwk.size()), dwv(hwv.size()), dwu(hwu.size());
        dw.upload(hw.data(), hw.size());
        dwk.upload(hwk.data(), hwk.size());
        dwv.upload(hwv.data(), hwv.size());
        dwu.upload(hwu.data(), hwu.size());

        for (int B : {1, 2, 3}) {
            // Distinct FP32 x (+1.25f) vs explicit x_fp16 (-1.5f)
            std::vector<float> hx_f32(size_t(B) * K, 1.25f);
            std::vector<float> hx_ref_from_h16(size_t(B) * K, -1.5f);
            std::vector<_Float16> hx_fp16(size_t(B) * K, _Float16(-1.5f));

            std::vector<double> ref_gemm, ref_k, ref_v, ref_u, ref_gu(size_t(B) * M);
            cpu_q4_gemm_f64(hw.data(), hx_ref_from_h16.data(), ref_gemm, M, B, K);
            cpu_q4_gemm_f64(hwk.data(), hx_ref_from_h16.data(), ref_k, M, B, K);
            cpu_q4_gemm_f64(hwv.data(), hx_ref_from_h16.data(), ref_v, M, B, K);
            cpu_q4_gemm_f64(hwu.data(), hx_ref_from_h16.data(), ref_u, M, B, K);
            for (size_t i = 0; i < ref_gu.size(); ++i) {
                ref_gu[i] = gelu_tanh_f64(ref_gemm[i]) * ref_u[i];
            }

            DevBuf dx(hx_f32.size() * 4), dxh(hx_fp16.size() * 2);
            DevBuf dy(size_t(B) * M * 4), dyk(size_t(B) * M * 4), dyv(size_t(B) * M * 4);
            dx.upload(hx_f32.data(), hx_f32.size() * 4);
            dxh.upload(hx_fp16.data(), hx_fp16.size() * 2);

            Verify31BOptions vo{WmmaPrecision31B::fast_fp16, nullptr};

            // verify_gemm
            q4_verify_gemm_31b(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr),
                               M, K, B, vo, nullptr, static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> got(size_t(B) * M);
            dy.download(got.data(), got.size() * 4);
            const auto st_g = compare_f64(got, ref_gemm);
            if (!st_g.all_finite || st_g.max_abs > 2e-3) {
                std::fprintf(stderr, "  FAIL [AUDIT-3] 31B verify_gemm B=%d ignored x_fp16 (err=%.3e)\n",
                             B, st_g.max_abs);
                std::exit(1);
            }

            // verify_qkv
            QkvProj31B qkv{dw.ptr, dwk.ptr, dwv.ptr,
                           static_cast<float*>(dy.ptr), static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr),
                           M, M, M};
            q4_verify_qkv_31b(qkv, static_cast<const float*>(dx.ptr), K, B, vo, nullptr,
                              static_cast<const _Float16*>(dxh.ptr));
            HIP_CHECK(hipDeviceSynchronize());
            std::vector<float> gq(size_t(B) * M), gk(size_t(B) * M), gv(size_t(B) * M);
            dy.download(gq.data(), gq.size() * 4);
            dyk.download(gk.data(), gk.size() * 4);
            dyv.download(gv.data(), gv.size() * 4);
            const auto sq = compare_f64(gq, ref_gemm);
            const auto sk = compare_f64(gk, ref_k);
            const auto sv = compare_f64(gv, ref_v);
            if (!sq.all_finite || sq.max_abs > 2e-3 || !sk.all_finite || sk.max_abs > 2e-3 || !sv.all_finite || sv.max_abs > 2e-3) {
                std::fprintf(stderr, "  FAIL [AUDIT-3] 31B verify_qkv B=%d ignored x_fp16\n", B);
                std::exit(1);
            }

            // verify_gate_up_gelu
            q4_verify_gate_up_gelu_31b(dw.ptr, dwu.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr),
                                       M, K, B, vo, nullptr, static_cast<const _Float16*>(dxh.ptr), nullptr);
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            const auto sgu = compare_f64(got, ref_gu);
            if (!sgu.all_finite || sgu.max_abs > 5e-3) {
                std::fprintf(stderr, "  FAIL [AUDIT-3] 31B verify_gate_up_gelu B=%d ignored x_fp16 (err=%.3e)\n",
                             B, sgu.max_abs);
                std::exit(1);
            }
        }
        std::printf("  [ACC] %-44s PASS\n", "AUDIT-3: 31B B=1,2,3 honors explicit x_fp16");
    }

    // 12. Wave-6B Dual-Issue 24-bit FP32 Exact Accuracy Gate (B = 3..8, rel_l2 <= 5e-7)
    {
        for (int B : {3, 4, 5, 6, 7, 8}) {
            // M = 1091 (>1024, odd), K = 768 (24 blocks = 16 + 8 tail, aligned4)
            const int M = 1091, K = 768;
            auto hwg = make_random_q4(M, K, 9600 + B);
            auto hwu = make_random_q4(M, K, 9620 + B);
            auto hwk = make_random_q4(129, K, 9640 + B);
            auto hwv = make_random_q4(129, K, 9660 + B);
            auto hx = make_random_x(B, K, 9680 + B, 1.5f);

            std::vector<double> rg, ru, rk, rv, rgu(size_t(B) * M);
            cpu_q4_gemm_f64(hwg.data(), hx.data(), rg, M, B, K);
            cpu_q4_gemm_f64(hwu.data(), hx.data(), ru, M, B, K);
            cpu_q4_gemm_f64(hwk.data(), hx.data(), rk, 129, B, K);
            cpu_q4_gemm_f64(hwv.data(), hx.data(), rv, 129, B, K);
            for (size_t i = 0; i < rgu.size(); ++i) rgu[i] = gelu_tanh_f64(rg[i]) * ru[i];

            DevBuf dwg(hwg.size()), dwu(hwu.size()), dwk(hwk.size()), dwv(hwv.size());
            DevBuf dx(hx.size() * 4), dy(size_t(B) * M * 4), dyk(size_t(B) * 129 * 4), dyv(size_t(B) * 129 * 4), dstat(4);
            dwg.upload(hwg.data(), hwg.size());
            dwu.upload(hwu.data(), hwu.size());
            dwk.upload(hwk.data(), hwk.size());
            dwv.upload(hwv.data(), hwv.size());
            dx.upload(hx.data(), hx.size() * 4);
            uint32_t zero = 0u, st = 0u;
            dstat.upload(&zero, 4);

            Verify31BOptions opts{WmmaPrecision31B::two_pass, static_cast<uint32_t*>(dstat.ptr)};
            std::vector<float> got(size_t(B) * M), gk(size_t(B) * 129), gv(size_t(B) * 129);
            char buf[80];

            q4_verify_gemm_31b(dwg.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr),
                               M, K, B, opts);
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            dstat.download(&st, 4);
            std::snprintf(buf, sizeof(buf), "dual_f32 verify_gemm B=%d [1091x768]", B);
            assert_pass(buf, compare_f64(got, rg), 5e-7);
            if (st != 0u) { std::fprintf(stderr, "FAIL dual_f32 gemm status=0x%x\n", st); std::exit(1); }

            QkvProj31B qkv{dwg.ptr, dwk.ptr, dwv.ptr,
                           static_cast<float*>(dy.ptr), static_cast<float*>(dyk.ptr), static_cast<float*>(dyv.ptr),
                           M, 129, 129};
            q4_verify_qkv_31b(qkv, static_cast<const float*>(dx.ptr), K, B, opts);
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            dyk.download(gk.data(), gk.size() * 4);
            dyv.download(gv.data(), gv.size() * 4);
            std::snprintf(buf, sizeof(buf), "dual_f32 verify_qkv B=%d [1091/129x768]", B);
            assert_pass(buf, compare_f64(got, rg), 5e-7);
            assert_pass("  qkv K", compare_f64(gk, rk), 5e-7);
            assert_pass("  qkv V", compare_f64(gv, rv), 5e-7);

            q4_verify_gate_up_gelu_31b(dwg.ptr, dwu.ptr, static_cast<const float*>(dx.ptr),
                                       static_cast<float*>(dy.ptr), M, K, B, opts);
            HIP_CHECK(hipDeviceSynchronize());
            dy.download(got.data(), got.size() * 4);
            std::snprintf(buf, sizeof(buf), "dual_f32 verify_gu B=%d [1091x768]", B);
            assert_pass(buf, compare_f64(got, rgu), 5e-7);
        }

        // Dual-FP32 sticky NaN detection at B=8
        {
            const int M = 1056, K = 512, B = 8;
            auto hw = make_random_q4(M, K, 9701);
            auto hx = make_random_x(B, K, 9702, 1.0f);
            hx[size_t(5) * K + 19] = std::numeric_limits<float>::quiet_NaN();
            DevBuf dw(hw.size()), dx(hx.size() * 4), dy(size_t(B) * M * 4), dstat(4);
            dw.upload(hw.data(), hw.size());
            dx.upload(hx.data(), hx.size() * 4);
            uint32_t zero = 0u, st = 0u;
            dstat.upload(&zero, 4);
            q4_verify_gemm_31b(dw.ptr, static_cast<const float*>(dx.ptr), static_cast<float*>(dy.ptr),
                               M, K, B, Verify31BOptions{WmmaPrecision31B::two_pass, static_cast<uint32_t*>(dstat.ptr)});
            HIP_CHECK(hipDeviceSynchronize());
            dstat.download(&st, 4);
            const bool ok = (st & kStatusNonFinite) != 0u;
            std::printf("  [ACC] %-44s status=0x%x %s\n", "dual_f32 B=8 sticky NaN status", st, ok ? "PASS" : "FAIL");
            if (!ok) std::exit(1);
        }
    }

    std::printf("ALL FP64-ORACLE ACCURACY TESTS PASSED!\n\n");
}

template <typename Fn>
double bench_5trials_ms(Fn&& fn, int warmup = 4, int iters_per_trial = 20) {
    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    for (int i = 0; i < warmup; ++i) fn(i);
    HIP_CHECK(hipDeviceSynchronize());

    double trials[5];
    for (int tr = 0; tr < 5; ++tr) {
        HIP_CHECK(hipEventRecord(t0));
        for (int i = 0; i < iters_per_trial; ++i) fn(tr * iters_per_trial + i);
        HIP_CHECK(hipEventRecord(t1));
        HIP_CHECK(hipEventSynchronize(t1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
        trials[tr] = double(ms) / double(iters_per_trial);
    }
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
    std::sort(trials, trials + 5);
    return trials[2]; // median of 5 trials
}

void run_microbench_suite() {
    hipDeviceProp_t prop{};
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::printf("=== 5-Trial Cold-VRAM Microbenchmarks (%s, %s, %d WGPs) ===\n",
                prop.name, prop.gcnArchName, prop.multiProcessorCount);

    // 4-slot rotating weight pool (4 * 65.03 MB = 260 MB > 2.7x of 96 MiB Infinity Cache)
    // guarantees honest cold-VRAM bandwidth for every B=1 GEMV and B=8 Verify trial!
    constexpr int kSlots = 4;
    const size_t bytes_ffn = size_t(kFfn) * size_t(kHidden / 32) * 18;      // 65.03 MB
    const size_t bytes_qkv = size_t(kQkvLocal) * size_t(kHidden / 32) * 18; // 49.55 MB
    const size_t bytes_ol  = size_t(kHidden) * size_t(kOutLocal / 32) * 18; // 24.77 MB
    const size_t bytes_og  = size_t(kHidden) * size_t(kOutGlobal / 32) * 18;// 49.55 MB
    const size_t bytes_mtp_embd = size_t(kVocab) * size_t(kMtpHidden / 32) * 18; // 144 MiB

    // Stride each slot to 256-byte aligned 68 MiB -> 4 slots = 272 MiB (> 2.8x IC), plus 2nd pool for up!
    const size_t slot_stride = (bytes_ffn + 255) & ~size_t(255);
    DevBuf dw_pool_a(slot_stride * kSlots);
    DevBuf dw_pool_b(slot_stride * kSlots);
    DevBuf dw_mtp_embd(bytes_mtp_embd * 2); // 288 MiB (2x 144 MiB > 3x IC)
    DevBuf dx(size_t(1024) * kFfn * sizeof(float));
    DevBuf dxh(size_t(16) * kFfn * sizeof(_Float16));
    DevBuf dy(size_t(1024) * kFfn * sizeof(float));
    DevBuf dyh(size_t(16) * kFfn * sizeof(_Float16));
    DevBuf dy2(size_t(1024) * kQkvLocal * sizeof(float));
    DevBuf dy3(size_t(1024) * kQkvLocal * sizeof(float));

    HIP_CHECK(hipMemset(dw_pool_a.ptr, 0x34, slot_stride * kSlots));
    HIP_CHECK(hipMemset(dw_pool_b.ptr, 0x34, slot_stride * kSlots));
    HIP_CHECK(hipMemset(dw_mtp_embd.ptr, 0x34, bytes_mtp_embd * 2));
    HIP_CHECK(hipMemset(dx.ptr, 0x3c, size_t(1024) * kFfn * sizeof(float)));
    HIP_CHECK(hipMemset(dxh.ptr, 0x3c, size_t(16) * kFfn * sizeof(_Float16)));

    auto slot_a = [&](int iter) -> const void* {
        return static_cast<const uint8_t*>(dw_pool_a.ptr) + size_t(iter & (kSlots - 1)) * slot_stride;
    };
    auto slot_b = [&](int iter) -> const void* {
        return static_cast<const uint8_t*>(dw_pool_b.ptr) + size_t(iter & (kSlots - 1)) * slot_stride;
    };
    // 10-slot sub-pool for smaller 24.8 MB weights (ol [5376x8192]) so total footprint = 248 MB > 2.5x IC!
    const size_t ol_stride = (bytes_ol + 255) & ~size_t(255);
    auto slot_ol = [&](int iter) -> const void* {
        return static_cast<const uint8_t*>(dw_pool_a.ptr) + size_t(iter % 10) * ol_stride;
    };

    // --- 1. B=1 High-BW GEMV (Cold VRAM) ---
    std::printf("\n-- 1. High-BW B=1 GEMV / QKV / Gate+Up+GeGLU / LM Head (Cold VRAM) --\n");
    auto bench_b1 = [&](const char* name, int M, int K, bool use_ol_pool = false) {
        const double bytes = double(size_t(M) * size_t(K / 32) * 18) + double(size_t(K + M) * 4);
        const double ms = bench_5trials_ms([&](int it) {
            const void* wp = use_ol_pool ? slot_ol(it) : slot_a(it);
            q4_gemv_b1_31b(wp, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K);
        }, 4, 24);
        const double gbps = (bytes / 1e9) / (ms / 1e3);
        std::printf("  %-34s %7.4f ms  %6.1f GB/s\n", name, ms, gbps);
        return ms;
    };
    const double b1_ffn_up  = bench_b1("b1_gemv [21504x5376]", kFfn, kHidden);
    const double b1_ffn_dn  = bench_b1("b1_gemv [5376x21504]", kHidden, kFfn);
    const double b1_qkv_loc = bench_b1("b1_gemv [16384x5376]", kQkvLocal, kHidden);
    const double b1_o_glob  = bench_b1("b1_gemv [5376x16384]", kHidden, kOutGlobal);
    const double b1_o_loc   = bench_b1("b1_gemv [5376x8192]",  kHidden, kOutLocal, true);

    const double b1_gu = bench_5trials_ms([&](int it) {
        q4_gate_up_gelu_b1_31b(slot_a(it), slot_b(it), static_cast<float*>(dx.ptr),
                               static_cast<float*>(dy.ptr), kFfn, kHidden);
    }, 4, 20);
    {
        const double bytes = 2.0 * double(bytes_ffn) + double(size_t(kHidden + kFfn) * 4);
        std::printf("  %-34s %7.4f ms  %6.1f GB/s\n", "b1_gate_up_gelu [21504x5376]",
                    b1_gu, (bytes / 1e9) / (b1_gu / 1e3));
    }

    const size_t q_bytes = size_t(8192) * size_t(kHidden / 32) * 18;
    const size_t k_bytes = size_t(4096) * size_t(kHidden / 32) * 18;
    auto make_qkv_loc = [&](int it) {
        const auto* base = static_cast<const uint8_t*>(slot_a(it));
        return QkvProj31B{base, base + q_bytes, base + q_bytes + k_bytes,
                          static_cast<float*>(dy.ptr), static_cast<float*>(dy2.ptr),
                          static_cast<float*>(dy3.ptr), 8192, 4096, 4096};
    };
    auto make_qkv_glob = [&](int it) {
        const auto* base = static_cast<const uint8_t*>(slot_a(it));
        return QkvProj31B{base, base + q_bytes, nullptr,
                          static_cast<float*>(dy.ptr), static_cast<float*>(dy2.ptr), nullptr,
                          8192, 2048, 0};
    };
    const double b1_qkv_f_loc = bench_5trials_ms([&](int it) {
        q4_qkv_b1_31b(make_qkv_loc(it), static_cast<float*>(dx.ptr), kHidden);
    }, 4, 24);
    const double b1_qkv_f_glob = bench_5trials_ms([&](int it) {
        q4_qkv_b1_31b(make_qkv_glob(it), static_cast<float*>(dx.ptr), kHidden);
    }, 4, 24);
    std::printf("  %-34s %7.4f ms  %6.1f GB/s\n", "b1_qkv_fused local (8k+4k+4k)",
                b1_qkv_f_loc, (double(bytes_qkv) / 1e9) / (b1_qkv_f_loc / 1e3));
    std::printf("  %-34s %7.4f ms  %6.1f GB/s\n", "b1_qkv_fused global (8k+2k)",
                b1_qkv_f_glob, (double(size_t(kQkvGlobal) * size_t(kHidden / 32) * 18) / 1e9) / (b1_qkv_f_glob / 1e3));

    // MTP LM Head + Argmax + MaxProb [262144 x 1024] (144 MiB x 2 rotating -> cold VRAM)
    {
        DevBuf did(4), dmax(4), dprob(4), dws(q4_lm_head_argmax_31b_workspace_bytes(kVocab));
        const double ms_lm = bench_5trials_ms([&](int it) {
            const void* wp = static_cast<const uint8_t*>(dw_mtp_embd.ptr) + size_t(it & 1) * bytes_mtp_embd;
            q4_lm_head_argmax_31b(wp, static_cast<float*>(dx.ptr), kVocab, kMtpHidden,
                                  static_cast<int32_t*>(did.ptr), static_cast<float*>(dmax.ptr),
                                  static_cast<float*>(dprob.ptr), dws.ptr, dws.bytes, 0.0f, true, nullptr);
        }, 3, 12);
        std::printf("  %-34s %7.4f ms  %6.1f GB/s\n", "lm_head_argmax+prob [262144x1024]",
                    ms_lm, (double(bytes_mtp_embd) / 1e9) / (ms_lm / 1e3));
    }

    const double proj_b1_linear_ms =
        48.0 * (b1_qkv_f_loc + b1_o_loc + b1_gu + b1_ffn_dn) +
        12.0 * (b1_qkv_f_glob + b1_o_glob + b1_gu + b1_ffn_dn);
    std::printf("  >> Projected 60-layer 31B B=1 cold-VRAM linear: %.2f ms (linear ceiling: %.1f tok/s)\n",
                proj_b1_linear_ms, 1000.0 / proj_b1_linear_ms);
    (void)b1_qkv_loc; (void)bytes_ol; (void)bytes_og;

    // --- 2. MTP Verify B = 2, 4, 8, 16 (Cold VRAM: 2-pass, 1-pass f32x, 1-pass x_fp16+out_fp16) ---
    for (int B : {2, 4, 8, 16}) {
        for (int mode = 0; mode < 3; ++mode) {
            if (B <= 4 && mode == 2) continue;
            const WmmaPrecision31B prec = (mode == 0) ? WmmaPrecision31B::two_pass : WmmaPrecision31B::fast_fp16;
            const bool use_h16 = (mode == 2);
            const char* pname = (mode == 0) ? "2-pass (hi+lo/256)"
                              : (mode == 1) ? "1-pass (fast_fp16 f32x)"
                                            : "1-pass (fast_fp16 x_fp16+out_fp16)";
            std::printf("\n-- 2. 31B Verify B=%d [%s] (Cold VRAM) --\n", B, pname);
            Verify31BOptions vo{prec, nullptr};
            const _Float16* xh_arg = use_h16 ? static_cast<const _Float16*>(dxh.ptr) : nullptr;
            _Float16* yh_arg = use_h16 ? static_cast<_Float16*>(dyh.ptr) : nullptr;

            auto bench_vb = [&](const char* name, int M, int K, double b1_ref, bool use_ol_pool = false) {
                const double bytes = double(size_t(M) * size_t(K / 32) * 18);
                const double flops = 2.0 * double(M) * double(B) * double(K);
                const double ms = bench_5trials_ms([&](int it) {
                    const void* wp = use_ol_pool ? slot_ol(it) : slot_a(it);
                    q4_verify_gemm_31b(wp, static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr),
                                       M, K, B, vo, nullptr, xh_arg);
                }, 4, 24);
                std::printf("  %-34s %7.4f ms  %6.1f GB/s  %5.1f TFLOPS  (%.2fx B=1)\n",
                            name, ms, (bytes / 1e9) / (ms / 1e3), (flops / 1e12) / (ms / 1e3),
                            b1_ref > 0 ? (ms / b1_ref) : 0.0);
                return ms;
            };

            const double vb_ffn_up = bench_vb("verify_gemm [21504x5376]", kFfn, kHidden, b1_ffn_up);
            const double vb_ffn_dn = bench_vb("verify_gemm [5376x21504]", kHidden, kFfn, b1_ffn_dn);
            const double vb_o_glob = bench_vb("verify_gemm [5376x16384]", kHidden, kOutGlobal, b1_o_glob);
            const double vb_o_loc  = bench_vb("verify_gemm [5376x8192]",  kHidden, kOutLocal, b1_o_loc, true);

            const double vb_qkv_loc = bench_5trials_ms([&](int it) {
                q4_verify_qkv_31b(make_qkv_loc(it), static_cast<float*>(dx.ptr), kHidden, B, vo, nullptr, xh_arg);
            }, 4, 24);
            const double vb_qkv_glob = bench_5trials_ms([&](int it) {
                q4_verify_qkv_31b(make_qkv_glob(it), static_cast<float*>(dx.ptr), kHidden, B, vo, nullptr, xh_arg);
            }, 4, 24);
            const double vb_gu = bench_5trials_ms([&](int it) {
                q4_verify_gate_up_gelu_31b(slot_a(it), slot_b(it), static_cast<float*>(dx.ptr),
                                           static_cast<float*>(dy.ptr), kFfn, kHidden, B, vo, nullptr, xh_arg, yh_arg);
            }, 4, 20);
            std::printf("  %-34s %7.4f ms  %6.1f GB/s  (%.2fx B=1)\n", "verify_qkv local (8k+4k+4k)",
                        vb_qkv_loc, (double(bytes_qkv) / 1e9) / (vb_qkv_loc / 1e3), vb_qkv_loc / b1_qkv_f_loc);
            std::printf("  %-34s %7.4f ms  %6.1f GB/s  (%.2fx B=1)\n", "verify_qkv global (8k+2k)",
                        vb_qkv_glob, (double(size_t(kQkvGlobal) * size_t(kHidden / 32) * 18) / 1e9) / (vb_qkv_glob / 1e3),
                        vb_qkv_glob / b1_qkv_f_glob);
            std::printf("  %-34s %7.4f ms  %6.1f GB/s  (%.2fx B=1)\n", "verify_gate_up_gelu [21504]",
                        vb_gu, (2.0 * double(bytes_ffn) / 1e9) / (vb_gu / 1e3), vb_gu / b1_gu);

            const double proj_vb_ms =
                48.0 * (vb_qkv_loc + vb_o_loc + vb_gu + vb_ffn_dn) +
                12.0 * (vb_qkv_glob + vb_o_glob + vb_gu + vb_ffn_dn);
            std::printf("  >> Projected 60-layer 31B B=%d [%s] verify linear: %.2f ms (up=%.4f ms)\n",
                        B, pname, proj_vb_ms, vb_ffn_up);
        }
    }

    // --- 2b. MTP B=1 & B=2 (M=1024/8192/262144) & Fused Batched LM Head Benchmarks ---
    std::printf("\n-- 2b. MTP B=1/B=2 & Batched Fused LM Head (Cold VRAM) --\n");
    {
        for (auto [M, K, lbl] : std::vector<std::tuple<int, int, const char*>>{
                 {1024, 1024, "MTP [1024x1024]"},
                 {8192, 1024, "MTP [8192x1024]"},
                 {1024, 8192, "MTP [1024x8192]"}}) {
            const double bytes = double(size_t(M) * size_t(K / 32) * 18);
            const double ms1 = bench_5trials_ms([&](int it) {
                q4_verify_gemm_31b(slot_a(it), static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, 1);
            }, 4, 24);
            const double ms2 = bench_5trials_ms([&](int it) {
                q4_verify_gemm_31b(slot_a(it), static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, K, 2);
            }, 4, 24);
            std::printf("  %-24s B=1: %7.4f ms (%5.1f GB/s) | B=2: %7.4f ms (%5.1f GB/s) [%.2fx]\n",
                        lbl, ms1, (bytes / 1e9) / (ms1 / 1e3), ms2, (bytes / 1e9) / (ms2 / 1e3), ms2 / ms1);
        }

        // Batched MTP Top-2 Softmax LM Head [262144 x 1024] (B=1, 2)
        const size_t wsb_t2 = q4_lm_head_top2_batch_ws_bytes_31b(kVocab, 2);
        DevBuf dt2(2 * 32), dws_t2(wsb_t2);
        for (int B : {1, 2}) {
            const double ms = bench_5trials_ms([&](int it) {
                const void* wp = static_cast<const uint8_t*>(dw_mtp_embd.ptr) + size_t(it & 1) * bytes_mtp_embd;
                q4_lm_head_top2_batch_31b(wp, static_cast<float*>(dx.ptr), kVocab, kMtpHidden, B,
                                          dt2.ptr, dws_t2.ptr, wsb_t2, true);
            }, 3, 12);
            std::printf("  lm_head_top2_batch [262144x1024] B=%d: %7.4f ms  %6.1f GB/s\n",
                        B, ms, (double(bytes_mtp_embd) / 1e9) / (ms / 1e3));
        }

        // Target 31B Verify LM Head Argmax [262144 x 5376] (756 MiB x 2 rotating -> 1.51 GiB cold VRAM!)
        const size_t bytes_31b_embd = size_t(kVocab) * size_t(kHidden / 32) * 18;
        DevBuf dw_31b_embd(bytes_31b_embd * 2);
        HIP_CHECK(hipMemset(dw_31b_embd.ptr, 0x34, bytes_31b_embd * 2));
        const size_t wsb_vlm = q4_verify_lm_head_ws_bytes_31b(kVocab, 16);
        DevBuf dids(16 * sizeof(int32_t)), dws_vlm(wsb_vlm);
        for (int B : {1, 8, 16}) {
            const double ms = bench_5trials_ms([&](int it) {
                const void* wp = static_cast<const uint8_t*>(dw_31b_embd.ptr) + size_t(it & 1) * bytes_31b_embd;
                q4_verify_lm_head_argmax_31b(wp, static_cast<float*>(dx.ptr), kVocab, kHidden, B,
                                             static_cast<int32_t*>(dids.ptr), dws_vlm.ptr, wsb_vlm, 30.0f, true);
            }, 2, 6);
            std::printf("  verify_lm_head_argmax [262144x5376] B=%-2d cap=30 NT: %7.4f ms  %6.1f GB/s\n",
                        B, ms, (double(bytes_31b_embd) / 1e9) / (ms / 1e3));
        }
    }

    // --- 3. 31B Prefill WMMA (N = 512, 1024; including fused q4_prefill_qkv_31b!) ---
    for (WmmaPrecision31B prec : {WmmaPrecision31B::two_pass, WmmaPrecision31B::fast_fp16}) {
        const char* pname = (prec == WmmaPrecision31B::two_pass) ? "2-pass (skip0)" : "1-pass (ULTRA_FAST)";
        std::printf("\n-- 3. 31B Prefill Fused Q4->FP16 WMMA [%s] --\n", pname);
        Prefill31BOptions po{prec, nullptr};

        for (int N : {512, 1024}) {
            const int iters = (N >= 1024) ? 5 : 8;
            auto bench_p = [&](const char* name, int M, int K) {
                const double flops = 2.0 * double(M) * double(N) * double(K);
                const double ms = bench_5trials_ms([&](int it) {
                    q4_prefill_gemm_31b(slot_a(it), static_cast<float*>(dx.ptr), static_cast<float*>(dy.ptr), M, N, K, po);
                }, 3, iters);
                const double tflops = (flops / 1e12) / (ms / 1e3);
                std::printf("  N=%-4d %-26s %7.3f ms  %6.2f TFLOPS\n", N, name, ms, tflops);
                return ms;
            };
            const double p_up   = bench_p("gemm [21504x5376]", kFfn, kHidden);
            const double p_dn   = bench_p("gemm [5376x21504]", kHidden, kFfn);
            const double p_ol   = bench_p("gemm [5376x8192]",  kHidden, kOutLocal);
            const double p_og   = bench_p("gemm [5376x16384]", kHidden, kOutGlobal);
            const double p_qkvl = bench_5trials_ms([&](int it) {
                q4_prefill_qkv_31b(make_qkv_loc(it), static_cast<float*>(dx.ptr), N, kHidden, po);
            }, 3, iters);
            const double p_qkvg = bench_5trials_ms([&](int it) {
                q4_prefill_qkv_31b(make_qkv_glob(it), static_cast<float*>(dx.ptr), N, kHidden, po);
            }, 3, iters);
            const double p_gu   = bench_5trials_ms([&](int it) {
                q4_prefill_gate_up_gelu_31b(slot_a(it), slot_b(it), static_cast<float*>(dx.ptr),
                                            static_cast<float*>(dy.ptr), kFfn, N, kHidden, po);
            }, 3, iters);
            std::printf("  N=%-4d %-26s %7.3f ms  %6.2f TFLOPS\n", N, "prefill_qkv local", p_qkvl,
                        (2.0 * double(kQkvLocal) * N * kHidden / 1e12) / (p_qkvl / 1e3));
            std::printf("  N=%-4d %-26s %7.3f ms  %6.2f TFLOPS\n", N, "prefill_qkv global", p_qkvg,
                        (2.0 * double(kQkvGlobal) * N * kHidden / 1e12) / (p_qkvg / 1e3));
            std::printf("  N=%-4d %-26s %7.3f ms  %6.2f TFLOPS\n", N, "gate_up_gelu [21504x5376]", p_gu,
                        (4.0 * double(kFfn) * N * kHidden / 1e12) / (p_gu / 1e3));

            const double proj_ms =
                48.0 * (p_qkvl + p_ol + p_gu + p_dn) +
                12.0 * (p_qkvg + p_og + p_gu + p_dn);
            const double proj_tok_s = double(N) / (proj_ms / 1e3);
            std::printf("  >> Projected 60-layer 31B Prefill N=%d linear: %.1f ms (%.0f tok/s) [unfused up=%.3f ms]\n",
                        N, proj_ms, proj_tok_s, p_up);
        }
    }
}

} // namespace

int main() {
    run_accuracy_suite();
    run_microbench_suite();
    return 0;
}
