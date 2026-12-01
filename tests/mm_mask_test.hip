#include "g4/blas_local_attention.hpp"
#include "g4/gguf.hpp"
#include "g4/kv_quant.hpp"
#include "g4/model.hpp"
#include "g4/prefill_kernels.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace g4;
using namespace g4::gpu;

constexpr int QH = 16;
constexpr int KVH = 8;
constexpr int D = 256;
constexpr uint32_t W = 1024;
constexpr uint32_t H_MODEL = 2816;
constexpr uint32_t V_MODEL = 262144;

void hip_ok(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(e));
}
void expect(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(std::string("mm_mask_test FAIL: ") + msg);
}
template<class F> void expect_throws_invalid(F&& f, const char* msg) {
    bool threw = false;
    try { f(); } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, msg);
}

template<class T> struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        if (n) hip_ok(hipMalloc(&p, n * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& v) : DevBuf(v.size()) { put(v); }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void put(const std::vector<T>& v) {
        expect(v.size() == n, "DevBuf put size mismatch");
        if (n) hip_ok(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> out(n);
        if (n) hip_ok(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

struct Stream {
    hipStream_t s = nullptr;
    Stream() { hip_ok(hipStreamCreate(&s)); }
    ~Stream() { if (s) { (void)hipStreamSynchronize(s); (void)hipStreamDestroy(s); } }
};

float hash_val(uint64_t i, uint64_t seed) {
    i += seed * 0x9e3779b97f4a7c15ull;
    i = (i ^ (i >> 30)) * 0xbf58476d1ce4e5b9ull;
    i = (i ^ (i >> 27)) * 0x94d049bb133111ebull;
    return float(int((i ^ (i >> 31)) & 65535) - 32768) / 65536.f;
}

// Exact FP64 CPU oracle for Gemma 4 local sliding-window attention with
// intra-image bidirectional masking:
//   allow(q, k) = ((k <= q) || (same_image_span(q, k))) && (q - k < 1024).
// Reads history keys from ring/linear `hist_k/hist_v` and staged keys in
// `[stage_begin, stage_begin + stage_count)` from `stage_k/stage_v`.
std::vector<float> cpu_local_bidir_oracle(
    const std::vector<float>& q,
    const std::vector<float>& hist_k, const std::vector<float>& hist_v,
    uint32_t hist_cap, bool hist_ring,
    const std::vector<float>& stage_k, const std::vector<float>& stage_v,
    uint32_t stage_begin, uint32_t stage_count,
    uint32_t start_pos, const std::vector<int>& query_rows,
    uint32_t kv_begin, uint32_t kv_end,
    uint32_t bidir_begin, uint32_t bidir_end) {
    std::vector<float> out;
    out.reserve(query_rows.size() * QH * D);
    const uint64_t stage_end = uint64_t(stage_begin) + stage_count;

    auto key_ptr = [&](uint64_t pos, int kh) -> const float* {
        if (stage_count > 0 && pos >= stage_begin && pos < stage_end) {
            return stage_k.data() + ((pos - stage_begin) * KVH + kh) * D;
        }
        const uint64_t slot = hist_ring ? (pos % hist_cap) : pos;
        return hist_k.data() + (slot * KVH + kh) * D;
    };
    auto val_ptr = [&](uint64_t pos, int kh) -> const float* {
        if (stage_count > 0 && pos >= stage_begin && pos < stage_end) {
            return stage_v.data() + ((pos - stage_begin) * KVH + kh) * D;
        }
        const uint64_t slot = hist_ring ? (pos % hist_cap) : pos;
        return hist_v.data() + (slot * KVH + kh) * D;
    };

    for (int qi : query_rows) {
        const uint64_t q_pos = uint64_t(start_pos) + uint64_t(qi);
        for (int h = 0; h < QH; ++h) {
            const int kh = h / 2;
            const float* qrow = q.data() + (size_t(qi) * QH + h) * D;
            std::vector<uint64_t> allowed;
            std::vector<double> scores;
            double mx = -std::numeric_limits<double>::infinity();
            for (uint64_t k_pos = kv_begin; k_pos < kv_end; ++k_pos) {
                const bool causal = (k_pos <= q_pos);
                const bool same_img = (bidir_begin < bidir_end) &&
                                      (q_pos >= bidir_begin && q_pos < bidir_end) &&
                                      (k_pos >= bidir_begin && k_pos < bidir_end);
                const bool in_window = (int64_t(q_pos) - int64_t(k_pos) < int64_t(W));
                if ((causal || same_img) && in_window) {
                    const float* krow = key_ptr(k_pos, kh);
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) dot += double(qrow[d]) * double(krow[d]);
                    allowed.push_back(k_pos);
                    scores.push_back(dot);
                    mx = std::max(mx, dot);
                }
            }
            double den = 0.0;
            for (double& s : scores) { s = std::exp(s - mx); den += s; }
            for (int d = 0; d < D; ++d) {
                double num = 0.0;
                for (size_t i = 0; i < allowed.size(); ++i) {
                    num += scores[i] * double(val_ptr(allowed[i], kh)[d]);
                }
                out.push_back(den > 0.0 ? float(num / den) : 0.f);
            }
        }
    }
    return out;
}

std::vector<float> select_rows(const std::vector<float>& full, const std::vector<int>& rows) {
    std::vector<float> out;
    out.reserve(rows.size() * QH * D);
    for (int r : rows) {
        out.insert(out.end(), full.begin() + size_t(r) * QH * D, full.begin() + size_t(r + 1) * QH * D);
    }
    return out;
}

void check_near(const std::vector<float>& got, const std::vector<float>& ref,
                float atol, float rtol, const char* label) {
    expect(got.size() == ref.size(), "size mismatch in check_near");
    double max_err = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::abs(double(got[i]) - double(ref[i]));
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i]) || err > atol + rtol * std::abs(ref[i])) {
            throw std::runtime_error(std::string(label) + " mismatch at i=" + std::to_string(i) +
                                     " got=" + std::to_string(got[i]) + " ref=" + std::to_string(ref[i]) +
                                     " err=" + std::to_string(err));
        }
        max_err = std::max(max_err, err);
    }
    std::cout << "  PASS " << label << " max_abs=" << max_err << "\n";
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    expect(a.size() == b.size(), "size mismatch in max_abs_diff");
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::abs(double(a[i]) - double(b[i])));
    return mx;
}

// Test 1: BlasLocalAttention (FP32 + FP16 WMMA) & attention_prefill on 280-token bidirectional span.
void test_blas_local_280() {
    std::cout << "[Test 1] BlasLocalAttention & attention_prefill on 280-token image span\n";
    Stream stream;
    for (uint32_t start : {0u, 50u, 10000u}) {
        constexpr int L = 280;
        const uint32_t cap = 1535;
        const uint32_t kv_begin = start >= W ? (start - (W - 1)) : 0u;
        const uint32_t kv_end = start + L;

        PrefillAttention a{};
        a.query_heads = QH; a.kv_heads = KVH; a.key_dim = a.value_dim = D;
        a.start_position = start; a.N = L;
        a.kv_begin = kv_begin; a.kv_end = kv_end;
        a.capacity = cap; a.window = W; a.ring = true; a.max_splits = 64;
        a.bidir_begin = start; a.bidir_end = kv_end;

        std::vector<float> q(size_t(L) * QH * D);
        for (size_t i = 0; i < q.size(); ++i) q[i] = hash_val(i, 11 + start) * 0.25f;

        std::vector<__half> k_h(size_t(cap) * KVH * D, __float2half_rn(19.f));
        std::vector<__half> v_h(size_t(cap) * KVH * D, __float2half_rn(-17.f));
        std::vector<float> k_ref(size_t(cap) * KVH * D, 19.f);
        std::vector<float> v_ref(size_t(cap) * KVH * D, -17.f);
        for (uint32_t p = kv_begin; p < kv_end; ++p) {
            const uint32_t slot = p % cap;
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) {
                    const size_t abs_i = (size_t(p) * KVH + kh) * D + d;
                    const size_t idx = (size_t(slot) * KVH + kh) * D + d;
                    const __half hk = __float2half_rn(hash_val(abs_i, 3) * 0.25f);
                    const __half hv = __float2half_rn(hash_val(abs_i, 7));
                    k_h[idx] = hk; v_h[idx] = hv;
                    k_ref[idx] = __half2float(hk); v_ref[idx] = __half2float(hv);
                }
            }
        }

        const std::vector<int> rows = {0, 1, 69, 139, 140, 278, 279};
        const auto ref = cpu_local_bidir_oracle(
            q, k_ref, v_ref, cap, true, {}, {}, 0, 0,
            start, rows, kv_begin, kv_end, a.bidir_begin, a.bidir_end);

        DevBuf<float> dq(q), dout_fp32(q.size()), dout_wmma(q.size()), dout_scalar(q.size());
        DevBuf<__half> dk(k_h), dv(v_h);

        // 1a. BlasLocalAttention FP32 path
        {
            BlasLocalAttentionConfig cfg{};
            cfg.enabled = true; cfg.max_queries = 512; cfg.online_softmax = false;
            DevBuf<unsigned char> ws(BlasLocalAttention::workspace_bytes(cfg));
            BlasLocalAttention blas(cfg, ws.p, ws.n, stream.s);
            blas.enqueue(dq.p, dk.p, dv.p, dout_fp32.p, a);
            hip_ok(hipStreamSynchronize(stream.s));
            check_near(select_rows(dout_fp32.get(), rows), ref, 5e-5f, 2e-4f,
                       ("BlasLocal FP32 280 start=" + std::to_string(start)).c_str());
        }
        // 1b. BlasLocalAttention FP16 WMMA path
        {
            BlasLocalAttentionConfig cfg{};
            cfg.enabled = true; cfg.max_queries = 512; cfg.online_softmax = true;
            DevBuf<unsigned char> ws(BlasLocalAttention::workspace_bytes(cfg));
            BlasLocalAttention blas(cfg, ws.p, ws.n, stream.s);
            blas.enqueue(dq.p, dk.p, dv.p, dout_wmma.p, a);
            hip_ok(hipStreamSynchronize(stream.s));
            check_near(select_rows(dout_wmma.get(), rows), ref, 2e-3f, 2e-3f,
                       ("BlasLocal WMMA 280 start=" + std::to_string(start)).c_str());
        }
        // 1c. attention_prefill scalar path
        {
            DevBuf<unsigned char> ws(attention_prefill_workspace_bytes(a));
            attention_prefill(dq.p, dk.p, dv.p, dout_scalar.p, ws.p, ws.n, a, stream.s);
            hip_ok(hipStreamSynchronize(stream.s));
            check_near(select_rows(dout_scalar.get(), rows), ref, 5e-5f, 2e-4f,
                       ("attention_prefill 280 start=" + std::to_string(start)).c_str());
        }

        // 1d. Bidirectional sensitivity test: perturbing the LAST image token (start+279)
        // MUST change the output of the FIRST image token (row 0)!
        const auto base_row0 = select_rows(dout_fp32.get(), {0});
        {
            const uint32_t last_slot = (kv_end - 1) % cap;
            for (int kh = 0; kh < KVH; ++kh)
                for (int d = 0; d < D; ++d)
                    v_h[(size_t(last_slot) * KVH + kh) * D + d] = __float2half_rn(4.0f);
            dk.put(k_h); dv.put(v_h);
            BlasLocalAttentionConfig cfg{};
            cfg.enabled = true; cfg.max_queries = 512; cfg.online_softmax = false;
            DevBuf<unsigned char> ws(BlasLocalAttention::workspace_bytes(cfg));
            BlasLocalAttention blas(cfg, ws.p, ws.n, stream.s);
            blas.enqueue(dq.p, dk.p, dv.p, dout_fp32.p, a);
            hip_ok(hipStreamSynchronize(stream.s));
            const double diff = max_abs_diff(select_rows(dout_fp32.get(), {0}), base_row0);
            expect(diff > 1e-3, "row 0 failed to attend bidirectionally to row 279");
        }
    }
}

// Test 2: Atomic 560-token and 1120-token image spans with split history-ring (cap=1535) + staging K/V,
// exact Gemma 4 1120 asymmetry check (q=0 sees k=1119; q=1119 does NOT see k=0..95), and post-commit ring check.
void test_atomic_staged_spans() {
    std::cout << "[Test 2] Split history-ring + staged K/V on 280, 560, and 1120 spans (cap=1535)\n";
    Stream stream;
    constexpr uint32_t cap = 1535;
    for (uint32_t L : {280u, 560u, 1120u}) {
        for (uint32_t start : {10u, 10000u}) {
            const uint32_t kv_begin = start >= W ? (start - (W - 1)) : 0u;
            const uint32_t kv_end = start + L;

            // Populate history ring [kv_begin, start) with cap = 1535.
            std::vector<__half> hist_k_h(size_t(cap) * KVH * D, __float2half_rn(23.f));
            std::vector<__half> hist_v_h(size_t(cap) * KVH * D, __float2half_rn(-29.f));
            std::vector<float> hist_k_ref(size_t(cap) * KVH * D, 23.f);
            std::vector<float> hist_v_ref(size_t(cap) * KVH * D, -29.f);
            for (uint32_t p = kv_begin; p < start; ++p) {
                const uint32_t slot = p % cap;
                for (int kh = 0; kh < KVH; ++kh) {
                    for (int d = 0; d < D; ++d) {
                        const size_t abs_i = (size_t(p) * KVH + kh) * D + d;
                        const size_t idx = (size_t(slot) * KVH + kh) * D + d;
                        const __half hk = __float2half_rn(hash_val(abs_i, 101) * 0.25f);
                        const __half hv = __float2half_rn(hash_val(abs_i, 211));
                        hist_k_h[idx] = hk; hist_v_h[idx] = hv;
                        hist_k_ref[idx] = __half2float(hk); hist_v_ref[idx] = __half2float(hv);
                    }
                }
            }

            // Populate staged image K/V [start, start + L) in FP16.
            std::vector<__half> stage_k_h(size_t(L) * KVH * D);
            std::vector<__half> stage_v_h(size_t(L) * KVH * D);
            std::vector<float> stage_k_ref(size_t(L) * KVH * D);
            std::vector<float> stage_v_ref(size_t(L) * KVH * D);
            for (uint32_t i = 0; i < L; ++i) {
                const uint32_t p = start + i;
                for (int kh = 0; kh < KVH; ++kh) {
                    for (int d = 0; d < D; ++d) {
                        const size_t abs_i = (size_t(p) * KVH + kh) * D + d;
                        const size_t idx = (size_t(i) * KVH + kh) * D + d;
                        const __half hk = __float2half_rn(hash_val(abs_i, 307) * 0.25f);
                        const __half hv = __float2half_rn(hash_val(abs_i, 401));
                        stage_k_h[idx] = hk; stage_v_h[idx] = hv;
                        stage_k_ref[idx] = __half2float(hk); stage_v_ref[idx] = __half2float(hv);
                    }
                }
            }

            std::vector<float> q_all(size_t(L) * QH * D);
            for (size_t i = 0; i < q_all.size(); ++i) q_all[i] = hash_val(i, 503 + L + start) * 0.25f;

            DevBuf<__half> d_hk(hist_k_h), d_hv(hist_v_h), d_sk(stage_k_h), d_sv(stage_v_h);
            DevBuf<float> d_q(q_all), d_out(q_all.size());
            DevBuf<unsigned char> scratch(32ull << 20);

            // Run in sub-batches of <= 512 (exact same schedule as Model::run_atomic_image_span).
            for (uint32_t b = 0; b < L; b += 512) {
                const int c = int(std::min<uint32_t>(512u, L - b));
                LocalBidirAttention lba{};
                lba.start_position = start + b;
                lba.N = c;
                lba.kv_begin = (start + b >= W) ? (start + b - (W - 1)) : 0u;
                lba.kv_end = kv_end;
                lba.hist_capacity = cap;
                lba.hist_ring = true;
                lba.stage_begin = start;
                lba.stage_count = L;
                lba.window = W;
                lba.bidir_begin = start;
                lba.bidir_end = kv_end;
                lba.k_fmt = KvFormat::f16;
                lba.v_fmt = KvFormat::f16;
                attention_prefill_local_bidir(
                    d_q.p + size_t(b) * QH * D, d_hk.p, d_hv.p, d_sk.p, d_sv.p,
                    d_out.p + size_t(b) * QH * D, scratch.p, scratch.n, lba, stream.s);
            }
            hip_ok(hipStreamSynchronize(stream.s));
            const auto gpu_out = d_out.get();

            std::vector<int> check_rows = {0, 1, int(L / 4), int(L / 2), int(L - 2), int(L - 1)};
            if (L == 1120) {
                check_rows.push_back(95);
                check_rows.push_back(96);
                check_rows.push_back(511);
                check_rows.push_back(512);
                check_rows.push_back(1023);
                check_rows.push_back(1024);
            }
            std::sort(check_rows.begin(), check_rows.end());
            check_rows.erase(std::unique(check_rows.begin(), check_rows.end()), check_rows.end());

            const auto ref = cpu_local_bidir_oracle(
                q_all, hist_k_ref, hist_v_ref, cap, true,
                stage_k_ref, stage_v_ref, start, L,
                start, check_rows, kv_begin, kv_end, start, kv_end);
            check_near(select_rows(gpu_out, check_rows), ref, 5e-5f, 2e-4f,
                       ("LocalBidir staged L=" + std::to_string(L) + " start=" + std::to_string(start)).c_str());

            // Exact 1120-token Gemma 4 SWA+bidirectional asymmetry test!
            if (L == 1120 && start == 10000) {
                LocalBidirAttention lba0{};
                lba0.start_position = start; lba0.N = 1;
                lba0.kv_begin = kv_begin; lba0.kv_end = kv_end;
                lba0.hist_capacity = cap; lba0.hist_ring = true;
                lba0.stage_begin = start; lba0.stage_count = L;
                lba0.window = W; lba0.bidir_begin = start; lba0.bidir_end = kv_end;

                LocalBidirAttention lba1119{};
                lba1119.start_position = start + 1119; lba1119.N = 1;
                lba1119.kv_begin = start + 1119 - (W - 1); lba1119.kv_end = kv_end;
                lba1119.hist_capacity = cap; lba1119.hist_ring = true;
                lba1119.stage_begin = start; lba1119.stage_count = L;
                lba1119.window = W; lba1119.bidir_begin = start; lba1119.bidir_end = kv_end;

                // Capture unperturbed N=1 baselines with matching split counts.
                DevBuf<float> d_out0(QH * D), d_out1119(QH * D);
                attention_prefill_local_bidir(d_q.p, d_hk.p, d_hv.p, d_sk.p, d_sv.p, d_out0.p, scratch.p, scratch.n, lba0, stream.s);
                attention_prefill_local_bidir(
                    d_q.p + size_t(1119) * QH * D, d_hk.p, d_hv.p, d_sk.p, d_sv.p,
                    d_out1119.p, scratch.p, scratch.n, lba1119, stream.s);
                hip_ok(hipStreamSynchronize(stream.s));
                const auto base_q0 = d_out0.get();
                const auto base_q1119 = d_out1119.get();

                // 1) Perturb k = start + 1119 -> MUST change q = start + 0 (q - k = -1119 < 1024).
                auto sv_mod = stage_v_h;
                for (int kh = 0; kh < KVH; ++kh)
                    for (int d = 0; d < D; ++d)
                        sv_mod[(size_t(1119) * KVH + kh) * D + d] = __float2half_rn(7.5f);
                d_sv.put(sv_mod);
                attention_prefill_local_bidir(d_q.p, d_hk.p, d_hv.p, d_sk.p, d_sv.p, d_out0.p, scratch.p, scratch.n, lba0, stream.s);
                hip_ok(hipStreamSynchronize(stream.s));
                const double diff_q0 = max_abs_diff(d_out0.get(), base_q0);
                expect(diff_q0 > 1e-3, "1120 asymmetry: q=0 MUST attend to k=1119");

                // 2) Restore stage_v, perturb k = start + 0..95 -> MUST leave q = start + 1119 0-bit identical!
                sv_mod = stage_v_h;
                for (uint32_t pos_i = 0; pos_i < 96; ++pos_i)
                    for (int kh = 0; kh < KVH; ++kh)
                        for (int d = 0; d < D; ++d)
                            sv_mod[(size_t(pos_i) * KVH + kh) * D + d] = __float2half_rn(-9.0f);
                d_sv.put(sv_mod);
                attention_prefill_local_bidir(
                    d_q.p + size_t(1119) * QH * D, d_hk.p, d_hv.p, d_sk.p, d_sv.p,
                    d_out1119.p, scratch.p, scratch.n, lba1119, stream.s);
                hip_ok(hipStreamSynchronize(stream.s));
                const double diff_q1119_masked = max_abs_diff(d_out1119.get(), base_q1119);
                expect(diff_q1119_masked == 0.0, "1120 asymmetry: q=1119 MUST NOT attend to k=0..95 (q-k >= 1024)");

                // 3) Perturb k = start + 96 -> MUST change q = start + 1119 (1119 - 96 = 1023 < 1024)!
                for (int kh = 0; kh < KVH; ++kh)
                    for (int d = 0; d < D; ++d)
                        sv_mod[(size_t(96) * KVH + kh) * D + d] = __float2half_rn(9.0f);
                d_sv.put(sv_mod);
                attention_prefill_local_bidir(
                    d_q.p + size_t(1119) * QH * D, d_hk.p, d_hv.p, d_sk.p, d_sv.p,
                    d_out1119.p, scratch.p, scratch.n, lba1119, stream.s);
                hip_ok(hipStreamSynchronize(stream.s));
                const double diff_q1119_vis = max_abs_diff(d_out1119.get(), base_q1119);
                expect(diff_q1119_vis > 1e-3, "1120 asymmetry: q=1119 MUST attend to k=96 (q-k = 1023)");
                d_sv.put(stage_v_h); // restore
                std::cout << "  PASS 1120 exact Gemma 4 SWA+bidir asymmetry (q0->k1119 diff=" << diff_q0
                          << ", q1119->k0..95 diff=0, q1119->k96 diff=" << diff_q1119_vis << ")\n";
            }

            // Commit staged KV to local ring and verify subsequent causal text token at pos = kv_end!
            kv_commit_staged_to_cache(
                d_sk.p, d_sv.p, d_hk.p, d_hv.p, KvFormat::f16, KvFormat::f16,
                KVH, D, 0, start, L, cap, true, stream.s);
            // Append one text token at kv_end.
            std::vector<float> q_next(QH * D), k_next(KVH * D), v_next(KVH * D);
            for (size_t i = 0; i < q_next.size(); ++i) q_next[i] = hash_val(i, 701) * 0.25f;
            for (size_t i = 0; i < k_next.size(); ++i) k_next[i] = hash_val(i, 709) * 0.25f;
            for (size_t i = 0; i < v_next.size(); ++i) v_next[i] = hash_val(i, 719);
            DevBuf<float> dq_next(q_next), dk_next(k_next), dv_next(v_next), dout_next(QH * D);
            kv_copy_prefill(dk_next.p, dv_next.p, d_hk.p, d_hv.p, KVH, D, D, kv_end, 1, cap, true, stream.s);

            LocalBidirAttention lba_next{};
            lba_next.start_position = kv_end; lba_next.N = 1;
            lba_next.kv_begin = (kv_end >= W) ? (kv_end - (W - 1)) : 0u;
            lba_next.kv_end = kv_end + 1;
            lba_next.hist_capacity = cap; lba_next.hist_ring = true;
            lba_next.window = W;
            attention_prefill_local_bidir(dq_next.p, d_hk.p, d_hv.p, nullptr, nullptr, dout_next.p, scratch.p, scratch.n, lba_next, stream.s);
            hip_ok(hipStreamSynchronize(stream.s));

            // Update CPU ring oracle to match post-commit ring + kv_end text token.
            for (uint32_t i = 0; i < L; ++i) {
                const uint32_t slot = (start + i) % cap;
                std::copy_n(stage_k_ref.begin() + size_t(i) * KVH * D, KVH * D, hist_k_ref.begin() + size_t(slot) * KVH * D);
                std::copy_n(stage_v_ref.begin() + size_t(i) * KVH * D, KVH * D, hist_v_ref.begin() + size_t(slot) * KVH * D);
            }
            {
                const uint32_t slot = kv_end % cap;
                for (size_t i = 0; i < size_t(KVH) * D; ++i) {
                    hist_k_ref[size_t(slot) * KVH * D + i] = __half2float(__float2half_rn(k_next[i]));
                    hist_v_ref[size_t(slot) * KVH * D + i] = __half2float(__float2half_rn(v_next[i]));
                }
            }
            const auto ref_next = cpu_local_bidir_oracle(
                q_next, hist_k_ref, hist_v_ref, cap, true, {}, {}, 0, 0,
                kv_end, {0}, lba_next.kv_begin, kv_end + 1, 0, 0);
            check_near(dout_next.get(), ref_next, 5e-5f, 2e-4f,
                       ("Post-commit causal text after L=" + std::to_string(L) + " start=" + std::to_string(start)).c_str());
        }
    }
}

// Test 3: Q8_0 / mixed quantized KV support + global-layer bidir rejection + boundary helper + text-only parity.
void test_quant_validation_and_text_parity() {
    std::cout << "[Test 3] Quantized KV bidir, validation, image boundary helper, and text-only 0-bit parity\n";
    Stream stream;
    // 3a. Global layer (window == 0) MUST reject bidirectional span!
    {
        PrefillAttention g{};
        g.query_heads = 16; g.kv_heads = 2; g.key_dim = g.value_dim = 512;
        g.start_position = 0; g.N = 16; g.kv_begin = 0; g.kv_end = 16;
        g.capacity = 64; g.window = 0; g.ring = false; g.max_splits = 32;
        g.bidir_begin = 4; g.bidir_end = 12;
        expect_throws_invalid([&] { (void)attention_prefill_workspace_bytes(g); },
                              "global layer (window=0) must reject bidirectional span");
    }

    // 3b. Image boundary helper
    {
        const std::vector<std::pair<uint32_t, uint32_t>> spans = {{10, 290}, {350, 1470}};
        expect(Model::is_valid_image_boundary(0, spans), "pos 0 valid");
        expect(Model::is_valid_image_boundary(10, spans), "exact image start valid");
        expect(!Model::is_valid_image_boundary(11, spans), "interior img1 invalid");
        expect(!Model::is_valid_image_boundary(289, spans), "interior img1 end-1 invalid");
        expect(Model::is_valid_image_boundary(290, spans), "exact image end valid");
        expect(Model::is_valid_image_boundary(350, spans), "exact img2 start valid");
        expect(!Model::is_valid_image_boundary(900, spans), "interior img2 invalid");
        expect(Model::is_valid_image_boundary(1470, spans), "exact img2 end valid");
        expect(Model::is_valid_image_boundary(2000, spans), "after img2 valid");
        expect(Model::is_valid_image_boundary(42, {}), "empty spans always valid");
        std::cout << "  PASS Model::is_valid_image_boundary\n";
    }

    // 3c. Q8_0 quantized local bidirectional attention vs FP64 oracle
    {
        constexpr uint32_t L = 140, start = 20, cap = 1535;
        const uint32_t kv_end = start + L;
        std::vector<float> q(size_t(L) * QH * D), hk_f(size_t(start) * KVH * D), hv_f(size_t(start) * KVH * D);
        std::vector<float> sk_f(size_t(L) * KVH * D), sv_f(size_t(L) * KVH * D);
        for (size_t i = 0; i < q.size(); ++i) q[i] = hash_val(i, 801) * 0.25f;
        for (size_t i = 0; i < hk_f.size(); ++i) { hk_f[i] = hash_val(i, 809) * 0.25f; hv_f[i] = hash_val(i, 811); }
        for (size_t i = 0; i < sk_f.size(); ++i) { sk_f[i] = hash_val(i, 821) * 0.25f; sv_f[i] = hash_val(i, 823); }

        DevBuf<float> dq(q), d_hk_f(hk_f), d_hv_f(hv_f), d_sk_f(sk_f), d_sv_f(sv_f), dout(q.size());
        const size_t q8_tb = kv_token_bytes(KvFormat::q8_0, KVH, D);
        DevBuf<unsigned char> d_hk_q(size_t(cap) * q8_tb), d_hv_q(size_t(cap) * q8_tb);
        DevBuf<unsigned char> d_sk_q(size_t(L) * q8_tb), d_sv_q(size_t(L) * q8_tb);
        kv_store_prefill_quant(d_hk_f.p, d_hv_f.p, d_hk_q.p, d_hv_q.p, KvFormat::q8_0, KvFormat::q8_0, KVH, D, 0, int(start), cap, true, stream.s);
        kv_store_prefill_quant(d_sk_f.p, d_sv_f.p, d_sk_q.p, d_sv_q.p, KvFormat::q8_0, KvFormat::q8_0, KVH, D, 0, int(L), L, false, stream.s);

        LocalBidirAttention lba{};
        lba.start_position = start; lba.N = int(L);
        lba.kv_begin = 0; lba.kv_end = kv_end;
        lba.hist_capacity = cap; lba.hist_ring = true;
        lba.stage_begin = start; lba.stage_count = L;
        lba.window = W; lba.bidir_begin = start; lba.bidir_end = kv_end;
        lba.k_fmt = KvFormat::q8_0; lba.v_fmt = KvFormat::q8_0;
        attention_prefill_local_bidir(dq.p, d_hk_q.p, d_hv_q.p, d_sk_q.p, d_sv_q.p, dout.p, nullptr, 0, lba, stream.s);
        hip_ok(hipStreamSynchronize(stream.s));

        const std::vector<int> rows = {0, 1, 70, 139};
        std::vector<float> hist_k_pad(size_t(cap) * KVH * D, 0.f), hist_v_pad(size_t(cap) * KVH * D, 0.f);
        std::copy(hk_f.begin(), hk_f.end(), hist_k_pad.begin());
        std::copy(hv_f.begin(), hv_f.end(), hist_v_pad.begin());
        const auto ref = cpu_local_bidir_oracle(
            q, hist_k_pad, hist_v_pad, cap, true, sk_f, sv_f, start, L,
            start, rows, 0, kv_end, start, kv_end);
        check_near(select_rows(dout.get(), rows), ref, 1.5e-2f, 2e-2f, "LocalBidir Q8_0 L=140");
    }

    // 3d. Text-only zero-regression check: saturated N=512, count=1535 with bidir=0 vs FP64 oracle.
    {
        constexpr int N = 512;
        constexpr uint32_t start = 10000, cap = 1535;
        PrefillAttention a{};
        a.query_heads = QH; a.kv_heads = KVH; a.key_dim = a.value_dim = D;
        a.start_position = start; a.N = N;
        a.kv_begin = start - (W - 1); a.kv_end = start + N;
        a.capacity = cap; a.window = W; a.ring = true; a.max_splits = 64;

        std::vector<float> q(size_t(N) * QH * D);
        for (size_t i = 0; i < q.size(); ++i) q[i] = hash_val(i, 907) * 0.25f;
        std::vector<__half> k_h(size_t(cap) * KVH * D);
        std::vector<__half> v_h(size_t(cap) * KVH * D);
        std::vector<float> k_ref(size_t(cap) * KVH * D), v_ref(size_t(cap) * KVH * D);
        for (uint32_t p = a.kv_begin; p < a.kv_end; ++p) {
            const uint32_t slot = p % cap;
            for (int kh = 0; kh < KVH; ++kh) {
                for (int d = 0; d < D; ++d) {
                    const size_t abs_i = (size_t(p) * KVH + kh) * D + d;
                    const size_t idx = (size_t(slot) * KVH + kh) * D + d;
                    k_h[idx] = __float2half_rn(hash_val(abs_i, 911) * 0.25f);
                    v_h[idx] = __float2half_rn(hash_val(abs_i, 919));
                    k_ref[idx] = __half2float(k_h[idx]);
                    v_ref[idx] = __half2float(v_h[idx]);
                }
            }
        }
        DevBuf<float> dq(q), dout_fp32(q.size()), dout_wmma(q.size());
        DevBuf<__half> dk(k_h), dv(v_h);
        const std::vector<int> rows = {0, 1, 255, 256, 510, 511};
        const auto ref = cpu_local_bidir_oracle(
            q, k_ref, v_ref, cap, true, {}, {}, 0, 0,
            start, rows, a.kv_begin, a.kv_end, 0, 0);
        {
            BlasLocalAttentionConfig cfg{}; cfg.enabled = true; cfg.max_queries = 512; cfg.online_softmax = false;
            DevBuf<unsigned char> ws(BlasLocalAttention::workspace_bytes(cfg));
            BlasLocalAttention blas(cfg, ws.p, ws.n, stream.s);
            blas.enqueue(dq.p, dk.p, dv.p, dout_fp32.p, a);
            hip_ok(hipStreamSynchronize(stream.s));
            check_near(select_rows(dout_fp32.get(), rows), ref, 5e-5f, 2e-4f, "Text-only sat1535 FP32");
        }
        {
            BlasLocalAttentionConfig cfg{}; cfg.enabled = true; cfg.max_queries = 512; cfg.online_softmax = true;
            DevBuf<unsigned char> ws(BlasLocalAttention::workspace_bytes(cfg));
            BlasLocalAttention blas(cfg, ws.p, ws.n, stream.s);
            blas.enqueue(dq.p, dk.p, dv.p, dout_wmma.p, a);
            hip_ok(hipStreamSynchronize(stream.s));
            check_near(select_rows(dout_wmma.get(), rows), ref, 2e-3f, 2e-3f, "Text-only sat1535 WMMA");
        }
    }
}

// Test 4: Real-model end-to-end multimodal prefill, text-only 0-bit parity, 280/560/1120 spans,
// host vs device embedding parity, can_truncate/truncate image boundary safety, and VRAM budget check.
void test_real_model(const std::string& model_path) {
    std::cout << "[Test 4] Real-model multimodal prefill & text-only parity: " << model_path << "\n";
    GgufReader reader(model_path);

    // 4a. VRAM admission check: vision_max_tokens=0 vs 280 (+0 B) vs 1120 (+0 B KV, ~22 MiB shared staging).
    ModelOptions opts{};
    opts.context = 4096;
    opts.sessions = 2;
    opts.diagnostic_name = "mm_mask_test";
    opts.kv_format = KvFormat::f16;
    opts.paged_kv = true;
    opts.kv_pool_tokens = 4096;
    opts.prefill_backend = PrefillBackend::wmma;
    opts.prefill_chunk = 1024;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;
    opts.decode_graph = true;

    const auto insp_text = inspect_model(reader, opts);
    auto opts_280 = opts; opts_280.vision_max_tokens = 280;
    const auto insp_280 = inspect_model(reader, opts_280);
    expect(insp_280.total_bytes() == insp_text.total_bytes(), "vision_max_tokens=280 must add +0 B VRAM");
    expect(insp_280.kv_bytes == insp_text.kv_bytes, "vision_max_tokens=280 must keep kv_bytes identical");

    auto opts_1120 = opts; opts_1120.vision_max_tokens = 1120;
    const auto insp_1120 = inspect_model(reader, opts_1120);
    expect(insp_1120.kv_bytes == insp_text.kv_bytes, "vision_max_tokens=1120 must keep local_capacity=1535 (+0 B KV)");
    const uint64_t stage_delta = insp_1120.workspace_bytes - insp_text.workspace_bytes;
    expect(stage_delta > (20ull << 20) && stage_delta < (25ull << 20), "vision_max_tokens=1120 staging must be ~22 MiB");
    std::cout << "  PASS VRAM accounting (text/280 delta=0 B, 1120 kv_delta=0 B, stage_delta="
              << (stage_delta >> 20) << " MiB)\n";

    gpu::set_linear_backend(gpu::LinearBackend::packed4);
    Model model(reader, opts_1120);
    expect(model.local_cache_capacity() == 1535u, "local_cache_capacity must stay 1535");
    expect(model.hidden_dim() == H_MODEL, "Model::hidden_dim() must return 2816");

    // 4b. Text-only 0-bit regression parity: prefill() vs prefill_multimodal(..., {})
    {
        std::vector<uint32_t> prompt = {2, 105, 2364, 107, 4521, 611, 235248, 235274, 107, 105, 4368, 107};
        std::vector<float> raw0(V_MODEL), raw1(V_MODEL);
        const uint32_t tok0 = model.prefill(0, prompt, raw0);
        const uint32_t tok1 = model.prefill_multimodal(1, prompt, {}, raw1);
        expect(tok0 == tok1, "empty image_spans must match prefill token ID");
        expect(std::memcmp(raw0.data(), raw1.data(), raw0.size() * sizeof(float)) == 0,
               "empty image_spans must be 100% bitwise identical to text-only prefill");
        const uint32_t dec0 = model.step(0, tok0);
        const uint32_t dec1 = model.step(1, tok1);
        expect(dec0 == dec1, "post-prefill decode step must be identical");
        std::cout << "  PASS text-only 0-bit parity (tok=" << tok0 << " next=" << dec0 << ")\n";
    }

    // Helper to synthesize realistic unit-RMS projected vision embeddings [N_soft, 2816].
    auto make_embeds = [](uint32_t n_soft, uint64_t seed) {
        std::vector<float> e(size_t(n_soft) * H_MODEL);
        for (size_t i = 0; i < e.size(); ++i) e[i] = hash_val(i, seed) * 0.5f;
        return e;
    };

    const auto pages_before = model.paged_kv_stats();
    const auto pos_before = model.position(0);
    std::vector<uint32_t> oversized_tokens(opts_1120.vision_max_tokens + 1, 258880);
    auto oversized_embeddings = make_embeds(uint32_t(oversized_tokens.size()), 1);
    ImageEmbeddingSpan oversized{0, uint32_t(oversized_tokens.size()), H_MODEL, oversized_embeddings.data()};
    expect_throws_invalid([&] { (void)model.prefill_multimodal(0, oversized_tokens, std::span(&oversized, 1)); },
                          "image span above configured cap must throw");
    expect(model.position(0) == pos_before && model.paged_kv_stats().session_pages == pages_before.session_pages,
           "oversized image span must leave session position and KV pages intact");

    // 4c. 280-token image span: host vs device embedding parity + can_truncate/truncate safety
    {
        model.reset(0);
        model.reset(1);
        constexpr uint32_t img_off = 5, img_len = 280;
        std::vector<uint32_t> tokens;
        tokens.insert(tokens.end(), {2, 105, 2364, 107, 255999}); // prefix + BOI
        tokens.insert(tokens.end(), img_len, 258880);             // 280 soft tokens
        tokens.insert(tokens.end(), {258882, 4521, 107, 105, 4368, 107}); // EOI + text

        auto emb = make_embeds(img_len, 12345);
        DevBuf<float> d_emb(emb);
        ImageEmbeddingSpan sp_host{img_off, img_len, model.hidden_dim(), emb.data(), nullptr};
        ImageEmbeddingSpan sp_dev{img_off, img_len, model.hidden_dim(), nullptr, d_emb.p};

        std::vector<float> raw_host(V_MODEL), raw_dev(V_MODEL);
        const uint32_t t_host = model.prefill_multimodal(0, tokens, std::span(&sp_host, 1), raw_host);
        const uint32_t t_dev = model.prefill_multimodal(1, tokens, std::span(&sp_dev, 1), raw_dev);
        expect(t_host == t_dev, "host vs device embedding token mismatch");
        expect(std::memcmp(raw_host.data(), raw_dev.data(), raw_host.size() * sizeof(float)) == 0,
               "host vs device embedding logits must be bitwise identical");
        expect(model.position(0) == tokens.size(), "position after 280 multimodal prefill");

        // Validation failure must leave session intact!
        const uint32_t saved_pos = model.position(0);
        ImageEmbeddingSpan bad_null{0, 1, model.hidden_dim(), nullptr, nullptr};
        expect_throws_invalid([&] { (void)model.prefill_multimodal(0, std::vector<uint32_t>{4521}, std::span(&bad_null, 1)); },
                              "null host and device embeddings must throw");
        // Mismatched / zero projector width MUST throw BEFORE dereferencing smaller buffers!
        std::vector<float> short_buf(1152, 0.f);
        ImageEmbeddingSpan bad_zero_dim{0, 1, 0, short_buf.data(), nullptr};
        expect_throws_invalid([&] { (void)model.prefill_multimodal(0, std::vector<uint32_t>{4521}, std::span(&bad_zero_dim, 1)); },
                              "zero embedding_dim must throw");
        ImageEmbeddingSpan bad_narrow_dim{0, 1, 1152, short_buf.data(), nullptr};
        expect_throws_invalid([&] { (void)model.prefill_multimodal(0, std::vector<uint32_t>{4521}, std::span(&bad_narrow_dim, 1)); },
                              "mismatched narrow embedding_dim (1152) must throw");
        ImageEmbeddingSpan bad_wide_dim{0, 1, 4096, emb.data(), nullptr};
        expect_throws_invalid([&] { (void)model.prefill_multimodal(0, std::vector<uint32_t>{4521}, std::span(&bad_wide_dim, 1)); },
                              "mismatched wide embedding_dim (4096) must throw");
        expect(model.position(0) == saved_pos, "validation failure must leave session position intact");

        // can_truncate / truncate image boundary safety!
        expect(model.can_truncate(0, img_off), "truncate right before image must be allowed");
        expect(!model.can_truncate(0, img_off + 1), "truncate inside image (start+1) must be rejected");
        expect(!model.can_truncate(0, img_off + img_len - 1), "truncate inside image (end-1) must be rejected");
        expect_throws_invalid([&] { model.truncate(0, img_off + 10); }, "truncate inside image must throw");
        expect(model.can_truncate(0, img_off + img_len), "truncate right after image must be allowed");
        model.truncate(0, img_off + img_len);
        expect(model.position(0) == img_off + img_len, "position after truncate to image end");
        const uint32_t cont = model.prefill(0, std::vector<uint32_t>{258882, 4521, 107});
        expect(cont < V_MODEL, "continuation after truncate to image end must succeed");
        std::cout << "  PASS 280-token real-model prefill (host==device bitwise, tok=" << t_host
                  << ", can_truncate/truncate image boundary safe)\n";
    }

    // 4d. 560-token and 1120-token atomic staged spans with preceding >1024 text forcing ring wrap!
    for (uint32_t img_len : {560u, 1120u}) {
        model.reset(0);
        // Preceding 1100 text tokens forces start_pos = 1100 > 1024 and end > 1535 (ring wrap!).
        constexpr uint32_t prefix_len = 1100;
        std::vector<uint32_t> tokens(prefix_len, 4521);
        tokens[0] = 2;
        tokens.back() = 255999; // BOI
        tokens.insert(tokens.end(), img_len, 258880);
        tokens.insert(tokens.end(), {258882, 611, 107, 105, 4368, 107});

        auto emb = make_embeds(img_len, 54321 + img_len);
        ImageEmbeddingSpan sp{prefix_len, img_len, model.hidden_dim(), emb.data(), nullptr};
        std::vector<float> raw(V_MODEL);
        const uint32_t tok = model.prefill_multimodal(0, tokens, std::span(&sp, 1), raw);
        expect(tok < V_MODEL, "atomic large-image prefill returned invalid token");
        for (float f : raw) expect(std::isfinite(f), "nonfinite logit from large-image prefill");
        const uint32_t next_tok = model.step(0, tok);
        expect(next_tok < V_MODEL, "decode step after large-image prefill failed");

        // Verify sample_prefill_logits replay parity!
        const uint32_t replay_tok = model.sample_prefill_logits(0, raw);
        expect(replay_tok == tok, "sample_prefill_logits replay must match multimodal prefill token");
        std::cout << "  PASS " << img_len << "-token atomic ring-wrapped real-model prefill (prefix="
                  << prefix_len << ", total=" << tokens.size() << ", tok=" << tok
                  << ", next=" << next_tok << ")\n";
    }
}

void test_image_dumps_and_direct_span_limit(const std::string& model_path) {
    GgufReader reader(model_path);
    const auto root = std::filesystem::temp_directory_path() /
        ("g4-mm-dump-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    expect(std::filesystem::create_directory(root), "could not create dump fixture");
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(path, error); }
    } cleanup{root};
    const std::vector<uint32_t> prompt{2, 258880, 258880, 258880};
    std::vector<float> embeddings(3ull * H_MODEL);
    for (size_t i = 0; i < embeddings.size(); ++i) embeddings[i] = hash_val(i, 135);
    const ImageEmbeddingSpan image{1, 3, H_MODEL, embeddings.data()};
    ModelOptions opts;
    opts.context = 128;
    opts.sessions = 1;
    opts.paged_kv = true;
    opts.diagnostic_name = "mm-image-dump";
    opts.prefill_backend = PrefillBackend::wmma;
    opts.prefill_chunk = 4;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;

    for (uint32_t cap : {0u, 2u, 3u}) {
        opts.vision_max_tokens = cap;
        Model model(reader, opts);
        if (cap < image.token_count) {
            expect_throws_invalid([&] { (void)model.prefill_multimodal(0, prompt, std::span(&image, 1)); },
                                  "direct image span above configured cap must throw");
            expect(model.position(0) == 0 && model.paged_kv_stats().session_pages[0] == 0,
                   "direct span rejection must precede page reservation");
        } else {
            expect(model.prefill_multimodal(0, prompt, std::span(&image, 1)) < V_MODEL,
                   "direct image span at the configured cap must succeed");
        }
    }

    opts.prefill_chunk = 2;
    opts.dump_dir = root.string();
    Model model(reader, opts);
    expect(model.prefill_multimodal(0, prompt, std::span(&image, 1)) < V_MODEL,
           "staged image span at the configured cap must succeed");
    for (uint32_t position = 1; position < prompt.size(); ++position) {
        const auto dir = root / ("token_" + std::to_string(position));
        for (uint32_t layer = 0; layer < 30; ++layer) {
            const auto suffix = "_layer_" + std::to_string(layer);
            const uint32_t kv_width = layer % 6 == 5 ? 1024 : 2048;
            const uint32_t query_width = layer % 6 == 5 ? 8192 : 4096;
            for (auto name : {"key", "value"}) {
                expect(std::filesystem::file_size(dir / (name + suffix + ".f32")) == kv_width * sizeof(float),
                       "image K/V dump shape mismatch");
                expect(std::filesystem::file_size(dir / (std::string("cache_") + name + suffix + ".f16")) == kv_width * 2,
                       "image FP16 cache dump shape mismatch");
            }
            for (auto name : {"query", "attention"}) {
                expect(std::filesystem::file_size(dir / (name + suffix + ".f32")) == query_width * sizeof(float),
                       "image query or attention dump shape mismatch");
            }
            expect(std::filesystem::file_size(dir / ("layer_" + std::to_string(layer) + ".f32")) == H_MODEL * sizeof(float),
                   "image layer output dump shape mismatch");
            expect(std::filesystem::file_size(dir / ("router_scaled_weights" + suffix + ".f32")) == 8 * sizeof(float),
                   "image router dump shape mismatch");
        }
        const bool last = position + 1 == prompt.size();
        expect(std::filesystem::exists(dir / "raw_logits.f32") == last, "image raw logits must be final-position only");
        if (last) {
            expect(std::filesystem::file_size(dir / "raw_logits.f32") == V_MODEL * sizeof(float), "image raw logits shape");
            expect(std::filesystem::file_size(dir / "logits.f32") == V_MODEL * sizeof(float), "image softcapped logits shape");
            expect(std::filesystem::file_size(dir / "final_hidden.f32") == H_MODEL * sizeof(float), "image final hidden shape");
        }
    }
    std::cout << "  PASS image span admission and staged tensor dumps\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::unitbuf;
        test_blas_local_280();
        test_atomic_staged_spans();
        test_quant_validation_and_text_parity();
        if (argc >= 2) {
            test_real_model(argv[1]);
            test_image_dumps_and_direct_span_limit(argv[1]);
            std::cout << "PASS mm_mask_test (synthetic + real model)\n";
        } else {
            std::cout << "PASS mm_mask_test (synthetic GPU gates; real-model gate NOT_RUN without model path)\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL mm_mask_test: " << e.what() << "\n";
        return 1;
    }
}
