#include "g4/kv_quant.hpp"
#include "g4/blas_attention.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(e));
}
void expect(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("FAIL: " + msg);
}
template<class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) { check(hipMalloc(&p, std::max<size_t>(1, count) * sizeof(T))); }
    ~DevBuf() { if (p) (void)hipFree(p); }
    void put(const std::vector<T>& v, hipStream_t s) {
        check(hipMemcpyAsync(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice, s));
    }
    std::vector<T> get(size_t count, hipStream_t s) {
        std::vector<T> v(count);
        check(hipMemcpyAsync(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost, s));
        check(hipStreamSynchronize(s));
        return v;
    }
};

std::vector<float> cpu_attention(const std::vector<float>& q, const std::vector<float>& k,
                                 const std::vector<float>& v, int queries, int kv_heads, int dim,
                                 uint32_t start_pos, uint32_t window) {
    const int gqa = 16 / kv_heads;
    std::vector<float> out(size_t(queries) * 16 * dim, 0.f);
    for (int qi = 0; qi < queries; ++qi) {
        const uint32_t pos = start_pos + uint32_t(qi);
        const uint32_t kv_end = pos + 1;
        const uint32_t kv_begin = (window > 0 && kv_end > window) ? (kv_end - window) : 0u;
        for (int qh = 0; qh < 16; ++qh) {
            const int kh = qh / gqa;
            const float* qrow = q.data() + (size_t(qi) * 16 + qh) * dim;
            std::vector<float> scores(kv_end - kv_begin);
            float m = -INFINITY;
            for (uint32_t t = kv_begin; t < kv_end; ++t) {
                const float* krow = k.data() + (size_t(t) * kv_heads + kh) * dim;
                float s = 0.f;
                for (int d = 0; d < dim; ++d) s += qrow[d] * krow[d];
                scores[t - kv_begin] = s;
                m = std::max(m, s);
            }
            float sum = 0.f;
            for (float& s : scores) { s = std::exp(s - m); sum += s; }
            float* orow = out.data() + (size_t(qi) * 16 + qh) * dim;
            for (uint32_t t = kv_begin; t < kv_end; ++t) {
                const float w = scores[t - kv_begin] / sum;
                const float* vrow = v.data() + (size_t(t) * kv_heads + kh) * dim;
                for (int d = 0; d < dim; ++d) orow[d] += w * vrow[d];
            }
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

void test_decode_all_pairs(hipStream_t s) {
    std::mt19937 rng(7711);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const g4::KvFormat fmts[] = {g4::KvFormat::f16, g4::KvFormat::q8_0, g4::KvFormat::q4_0};

    for (bool full : {true, false}) {
        const int kv_heads = full ? 2 : 8;
        const int dim = full ? 512 : 256;
        const uint32_t cap = full ? 128 : 64;
        const uint32_t window = full ? 0 : 32;
        const bool ring = !full;
        const int B = 4;
        const uint32_t hist_len = full ? 72 : 52; // > window for local ring test

        std::vector<std::vector<float>> hk(B), hv(B);
        std::vector<float> hq(size_t(B) * 16 * dim);
        for (float& x : hq) x = dist(rng);
        for (int b = 0; b < B; ++b) {
            hk[b].resize(size_t(hist_len + 1) * kv_heads * dim);
            hv[b].resize(size_t(hist_len + 1) * kv_heads * dim);
            for (float& x : hk[b]) x = dist(rng);
            for (float& x : hv[b]) x = dist(rng);
        }

        // Exact FP32 reference for all B sessions at decode step pos = hist_len.
        std::vector<float> ref(size_t(B) * 16 * dim);
        for (int b = 0; b < B; ++b) {
            std::vector<float> qb(hq.begin() + size_t(b) * 16 * dim, hq.begin() + size_t(b + 1) * 16 * dim);
            auto rb = cpu_attention(qb, hk[b], hv[b], 1, kv_heads, dim, hist_len, window);
            std::copy(rb.begin(), rb.end(), ref.begin() + size_t(b) * 16 * dim);
        }

        DevBuf<float> dq(hq.size()), dout(hq.size());
        dq.put(hq, s);
        std::vector<float> hdk(size_t(B) * kv_heads * dim), hdv(size_t(B) * kv_heads * dim);
        for (int b = 0; b < B; ++b) {
            const size_t off = size_t(hist_len) * kv_heads * dim;
            std::copy_n(hk[b].data() + off, size_t(kv_heads) * dim, hdk.data() + size_t(b) * kv_heads * dim);
            std::copy_n(hv[b].data() + off, size_t(kv_heads) * dim, hdv.data() + size_t(b) * kv_heads * dim);
        }
        DevBuf<float> ddk(hdk.size()), ddv(hdv.size());
        ddk.put(hdk, s); ddv.put(hdv, s);
        DevBuf<uint32_t> dpos(B);
        std::vector<uint32_t> hpos(B, hist_len);
        dpos.put(hpos, s);
        DevBuf<unsigned char> ws(size_t(B) * 16 * 32 * (dim + 2) * 4);

        for (auto kf : fmts) for (auto vf : fmts) {
            const size_t k_sess = size_t(cap) * g4::kv_token_bytes(kf, kv_heads, dim);
            const size_t v_sess = size_t(cap) * g4::kv_token_bytes(vf, kv_heads, dim);
            const size_t stride = k_sess + v_sess;
            DevBuf<unsigned char> cache(size_t(B) * stride);

            // Prefill [0, hist_len) for each session
            for (int b = 0; b < B; ++b) {
                DevBuf<float> tmpk(size_t(hist_len) * kv_heads * dim);
                DevBuf<float> tmpv(size_t(hist_len) * kv_heads * dim);
                tmpk.put(std::vector<float>(hk[b].begin(), hk[b].begin() + tmpk.n), s);
                tmpv.put(std::vector<float>(hv[b].begin(), hv[b].begin() + tmpv.n), s);
                unsigned char* ck = cache.p + size_t(b) * stride;
                unsigned char* cv = ck + k_sess;
                g4::gpu::kv_store_prefill_quant(tmpk.p, tmpv.p, ck, cv, kf, vf,
                                                kv_heads, dim, 0, int(hist_len), cap, ring, s);
            }

            // Decode store + decode attention for all B sessions (including asymmetric K/V offsets)
            g4::gpu::KvStoreDecodeParams sp{};
            sp.batch = B; sp.kv_heads = kv_heads; sp.head_dim = dim;
            sp.capacity = cap; sp.ring = ring; sp.k_fmt = kf; sp.v_fmt = vf;
            g4::gpu::DecodeAttnQuantParams dp{};
            dp.batch = B; dp.query_heads = 16; dp.kv_heads = kv_heads; dp.head_dim = dim;
            dp.capacity = cap; dp.position_upper_bound = hist_len + 1;
            dp.window = window; dp.ring = ring; dp.splits = 8; dp.k_fmt = kf; dp.v_fmt = vf;
            for (int b = 0; b < B; ++b) {
                sp.cache_k_byte_offsets[b] = int64_t(size_t(b) * stride);
                sp.cache_v_byte_offsets[b] = int64_t(size_t(b) * stride);
                dp.cache_k_byte_offsets[b] = int64_t(size_t(b) * stride);
                dp.cache_v_byte_offsets[b] = int64_t(size_t(b) * stride);
            }

            // Capture and replay in a HIP Graph to verify capture safety!
            hipGraph_t graph; hipGraphExec_t exec;
            check(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            g4::gpu::kv_store_decode_quant(ddk.p, ddv.p, cache.p, cache.p + k_sess, dpos.p, sp, s);
            g4::gpu::decode_attention_quant(dq.p, cache.p, cache.p + k_sess, dpos.p, dout.p, ws.p, ws.n, dp, s);
            check(hipStreamEndCapture(s, &graph));
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            check(hipGraphLaunch(exec, s));
            auto got = dout.get(hq.size(), s);
            check(hipGraphExecDestroy(exec)); check(hipGraphDestroy(graph));

            const float diff = max_abs_diff(ref, got);
            const float tol = (kf == g4::KvFormat::q4_0 || vf == g4::KvFormat::q4_0) ? 0.05f :
                              (kf == g4::KvFormat::q8_0 || vf == g4::KvFormat::q8_0) ? 0.005f : 0.001f;
            if (diff > tol) {
                throw std::runtime_error(std::string("decode mismatch full=") + (full ? "1" : "0") +
                    " K=" + g4::kv_format_name(kf) + " V=" + g4::kv_format_name(vf) +
                    " diff=" + std::to_string(diff) + " tol=" + std::to_string(tol));
            }
        }
    }
    std::puts("PASS kv_quant decode + HIP-Graph (all 9 K/V pairs, global & local ring, B=4)");
}

void test_prefill_blas_quant(hipStream_t s) {
    std::mt19937 rng(9913);
    std::uniform_real_distribution<float> dist(-0.20f, 0.20f);

    g4::gpu::BlasAttentionConfig cfg{};
    cfg.enabled = true; cfg.max_queries = 128; cfg.include_local = true; cfg.online_softmax = true;
    const size_t ws_bytes = g4::gpu::BlasAttention::workspace_bytes(cfg);
    DevBuf<unsigned char> ws(ws_bytes);
    g4::gpu::BlasAttention attn(cfg, ws.p, ws_bytes, s);

    const std::pair<g4::KvFormat, g4::KvFormat> pairs[] = {
        {g4::KvFormat::f16, g4::KvFormat::q8_0},
        {g4::KvFormat::q8_0, g4::KvFormat::q8_0},
        {g4::KvFormat::q8_0, g4::KvFormat::q4_0},
        {g4::KvFormat::q4_0, g4::KvFormat::q4_0},
    };
    for (bool full : {true, false}) {
        const int kv_heads = full ? 2 : 8;
        const int dim = full ? 512 : 256;
        const int N = 64;
        const uint32_t cap = full ? 256 : 128;
        const uint32_t window = full ? 0 : 1024;
        std::vector<float> hq(size_t(N) * 16 * dim), hk(size_t(N) * kv_heads * dim), hv(size_t(N) * kv_heads * dim);
        for (float& x : hq) x = dist(rng);
        for (float& x : hk) x = dist(rng);
        for (float& x : hv) x = dist(rng);
        auto ref = cpu_attention(hq, hk, hv, N, kv_heads, dim, 0, window);
        DevBuf<float> dq(hq.size()), dk(hk.size()), dv(hv.size()), dout(hq.size());
        dq.put(hq, s); dk.put(hk, s); dv.put(hv, s);

        g4::gpu::PrefillAttention pa{};
        pa.query_heads = 16; pa.kv_heads = kv_heads; pa.key_dim = dim; pa.value_dim = dim;
        pa.N = N; pa.start_position = 0; pa.kv_begin = 0; pa.kv_end = N;
        pa.capacity = cap; pa.window = window; pa.ring = !full;

        for (auto [kf, vf] : pairs) {
            DevBuf<unsigned char> ck(size_t(cap) * g4::kv_token_bytes(kf, kv_heads, dim));
            DevBuf<unsigned char> cv(size_t(cap) * g4::kv_token_bytes(vf, kv_heads, dim));
            g4::gpu::kv_store_prefill_quant(dk.p, dv.p, ck.p, cv.p, kf, vf, kv_heads, dim, 0, N, cap, !full, s);
            attn.enqueue_quant(dq.p, ck.p, cv.p, kf, vf, dout.p, pa);
            auto got = dout.get(hq.size(), s);
            const float diff = max_abs_diff(ref, got);
            const float tol = (kf == g4::KvFormat::q4_0 || vf == g4::KvFormat::q4_0) ? 0.05f : 0.005f;
            expect(diff <= tol, std::string("prefill mismatch full=") + (full ? "1" : "0") +
                   " K=" + g4::kv_format_name(kf) + " V=" + g4::kv_format_name(vf) +
                   " diff=" + std::to_string(diff));
        }
    }
    std::puts("PASS BlasAttention::enqueue_quant (global & local WMMA, f16/q8_0/q4_0 pairs)");
}
} // namespace

int main() {
    hipStream_t s = nullptr;
    check(hipStreamCreate(&s));
    test_decode_all_pairs(s);
    test_prefill_blas_quant(s);
    check(hipStreamDestroy(s));
    return 0;
}
