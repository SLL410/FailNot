#include "g4/models/gemma4_26b_verify_attn.hpp"
#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g4;
using namespace g4::gpu::m26b;

namespace {

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

template<class T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) hip_ok(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void zero() {
        if (ptr && count > 0) hip_ok(hipMemset(ptr, 0, count * sizeof(T)), "hipMemset");
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) throw std::runtime_error("DevBuf upload overflow");
        if (!h.empty()) hip_ok(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download(size_t n = 0) const {
        const size_t cnt = (n == 0) ? count : n;
        std::vector<T> h(cnt);
        if (cnt > 0) hip_ok(hipMemcpy(h.data(), ptr, cnt * sizeof(T), hipMemcpyDeviceToHost), "D2H");
        return h;
    }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed = 0x123456789abcdef0ull) : s(seed) {}
    uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ull;
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        const double u = double(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return float(lo + (hi - lo) * u);
    }
};

int g_failures = 0;

void check_tol(const char* name, double err, double tol) {
    const bool ok = std::isfinite(err) && (err <= tol);
    std::printf("[%s] %-58s max_err=%.3e (tol=%.3e)\n", ok ? "PASS" : "FAIL", name, err, tol);
    if (!ok) ++g_failures;
}

void check_cond(const char* name, bool cond) {
    std::printf("[%s] %-58s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++g_failures;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (!(std::isnan(a[i]) && std::isnan(b[i]))) return std::numeric_limits<double>::infinity();
            continue;
        }
        mx = std::max(mx, std::abs(double(a[i]) - double(b[i])));
    }
    return mx;
}

// Host FP16 <-> FP32 helpers matching __half2float / __float2half_rn.
inline uint16_t f32_to_f16_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __half h{};
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// CPU FP64 RoPE frequency: base^(-2*j/dim) computed strictly via exp/log (zero libm power calls).
inline double fp64_rope_omega(int j, int dim, double base) {
    return std::exp((-2.0 * double(j) / double(dim)) * std::log(base));
}

// CPU FP64 per-head RMSNorm + NeoX RoPE.
void cpu_norm_rope_head(const float* src, const float* w, const float* rope_freqs,
                        int dim, uint32_t pos, float eps, double rope_base, bool apply_rope,
                        std::vector<double>& out) {
    out.resize(dim);
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) ss += double(src[d]) * double(src[d]);
    const double inv = 1.0 / std::sqrt(ss / double(dim) + double(eps));
    for (int d = 0; d < dim; ++d) {
        out[d] = double(src[d]) * inv * (w ? double(w[d]) : 1.0);
    }
    if (apply_rope) {
        const int half = dim / 2;
        for (int j = 0; j < half; ++j) {
            bool do_rot = true;
            double factor = 1.0;
            if (rope_freqs) {
                if (rope_freqs[j] >= 1e20f) do_rot = false;
                else factor = double(rope_freqs[j]);
            }
            if (do_rot) {
                const double angle = double(pos) * fp64_rope_omega(j, dim, rope_base) / factor;
                const double sn = std::sin(angle);
                const double cs = std::cos(angle);
                const double a = out[j];
                const double b = out[j + half];
                out[j]        = a * cs - b * sn;
                out[j + half] = a * sn + b * cs;
            }
        }
    }
}

// CPU encode / decode KV rows matching src/kv_quant.hip bitwise.
void cpu_encode_kv_row(const float* src, uint8_t* dst, KvFormat fmt, int dim) {
    if (fmt == KvFormat::f32) {
        std::memcpy(dst, src, size_t(dim) * 4);
    } else if (fmt == KvFormat::f16) {
        for (int d = 0; d < dim; ++d) {
            const uint16_t bits = f32_to_f16_bits(src[d]);
            std::memcpy(dst + size_t(d) * 2, &bits, 2);
        }
    } else if (fmt == KvFormat::q8_0) {
        for (int blk = 0; blk < dim / 32; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[blk * 32 + i]));
            const uint16_t hs = f32_to_f16_bits(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
            const float rs = f16_bits_to_f32(hs);
            const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = int(std::nearbyint(src[blk * 32 + i] * inv));
                q = std::max(-127, std::min(127, q));
                dst[blk * 32 + i] = uint8_t(int8_t(q));
            }
            std::memcpy(dst + dim + blk * 2, &hs, 2);
        }
    } else { // q4_0
        for (int blk = 0; blk < dim / 32; ++blk) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[blk * 32 + i]));
            const uint16_t hs = f32_to_f16_bits(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
            const float rs = f16_bits_to_f32(hs);
            const float inv = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q0 = int(std::nearbyint(src[blk * 32 + 2 * i] * inv));
                int q1 = int(std::nearbyint(src[blk * 32 + 2 * i + 1] * inv));
                q0 = std::max(-7, std::min(7, q0)) + 8;
                q1 = std::max(-7, std::min(7, q1)) + 8;
                dst[blk * 16 + i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
            }
            std::memcpy(dst + dim / 2 + blk * 2, &hs, 2);
        }
    }
}

void cpu_decode_kv_row(const uint8_t* src, KvFormat fmt, int dim, std::vector<double>& out) {
    out.resize(dim);
    if (fmt == KvFormat::f32) {
        const float* fp = reinterpret_cast<const float*>(src);
        for (int d = 0; d < dim; ++d) out[d] = double(fp[d]);
    } else if (fmt == KvFormat::f16) {
        for (int d = 0; d < dim; ++d) {
            uint16_t bits = 0;
            std::memcpy(&bits, src + size_t(d) * 2, 2);
            out[d] = double(f16_bits_to_f32(bits));
        }
    } else if (fmt == KvFormat::q8_0) {
        for (int blk = 0; blk < dim / 32; ++blk) {
            uint16_t hs = 0;
            std::memcpy(&hs, src + dim + blk * 2, 2);
            const double s = double(f16_bits_to_f32(hs));
            for (int i = 0; i < 32; ++i) {
                const int8_t q = static_cast<int8_t>(src[blk * 32 + i]);
                out[blk * 32 + i] = double(q) * s;
            }
        }
    } else { // q4_0
        for (int blk = 0; blk < dim / 32; ++blk) {
            uint16_t hs = 0;
            std::memcpy(&hs, src + dim / 2 + blk * 2, 2);
            const double s = double(f16_bits_to_f32(hs));
            for (int i = 0; i < 32; ++i) {
                const uint8_t b = src[(blk * 32 + i) / 2];
                const int q = ((i & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
                out[blk * 32 + i] = double(q) * s;
            }
        }
    }
}

// CPU FP64 reference attention reading directly from encoded KV caches.
std::vector<float> cpu_attn_ref(const std::vector<float>& q,
                                const std::vector<uint8_t>& ck,
                                const std::vector<uint8_t>& cv,
                                KvFormat kf, KvFormat vf,
                                const std::vector<uint32_t>& positions,
                                const Attn26BParams& p,
                                const std::vector<int32_t>* h_pt,
                                const uint16_t* tmask_override,
                                uint32_t kv_base_override,
                                bool use_tree_mask) {
    const int D = p.head_dim;
    const int g = p.query_heads / p.kv_heads;
    const size_t k_rb = kv_head_row_bytes(kf, uint32_t(D));
    const size_t v_rb = kv_head_row_bytes(vf, uint32_t(D));
    std::vector<float> out(size_t(p.batch) * size_t(p.query_heads) * size_t(D), 0.0f);
    std::vector<double> kd, vd;

    for (int b = 0; b < p.batch; ++b) {
        const uint32_t pos = p.exclusive_kv_end ? positions[0] : positions[b];
        uint32_t s = 0u, e = 0u;
        if (use_tree_mask) {
            uint32_t ps = p.kv_begin;
            if (p.window > 0 && pos + 1u > p.window) {
                ps = std::max(ps, pos + 1u - p.window);
            }
            s = std::min(ps, kv_base_override);
            e = kv_base_override + uint32_t(p.batch);
        } else {
            if (p.exclusive_kv_end) {
                if (pos <= p.kv_begin) { s = pos; e = pos; }
                else {
                    s = p.kv_begin;
                    if (p.window > 0 && pos + 1u > p.window) s = std::max(s, pos + 1u - p.window);
                    e = pos;
                }
            } else {
                s = p.kv_begin;
                if (p.window > 0 && pos + 1u > p.window) s = std::max(s, pos + 1u - p.window);
                e = pos + 1u;
            }
        }
        const uint16_t mask_b = tmask_override ? tmask_override[b] : p.tree_mask[b];

        for (int qh = 0; qh < p.query_heads; ++qh) {
            const int kh = qh / g;
            const float* qrow = q.data() + (size_t(b) * p.query_heads + qh) * D;
            std::vector<uint32_t> keys;
            for (uint32_t pk = s; pk < e; ++pk) {
                if (use_tree_mask && pk >= kv_base_override) {
                    const uint32_t j = pk - kv_base_override;
                    if (j >= uint32_t(p.batch) || (((mask_b >> j) & 1u) == 0u)) continue;
                }
                keys.push_back(pk);
            }
            if (keys.empty()) continue;

            std::vector<double> scores(keys.size(), 0.0);
            double mx = -std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < keys.size(); ++i) {
                const uint32_t pk = keys[i];
                const uint32_t slot = h_pt
                    ? ((uint32_t((*h_pt)[size_t(p.session) * p.page_table_stride + (pk >> kKvPageShift)]) << kKvPageShift) | (pk & kKvPageMask))
                    : (p.ring ? (pk % p.capacity) : pk);
                cpu_decode_kv_row(ck.data() + (size_t(slot) * p.kv_heads + kh) * k_rb, kf, D, kd);
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += double(qrow[d]) * kd[d];
                scores[i] = dot;
                if (dot > mx) mx = dot;
            }
            double lsum = 0.0;
            std::vector<double> acc(D, 0.0);
            for (size_t i = 0; i < keys.size(); ++i) {
                const double w = std::exp(scores[i] - mx);
                lsum += w;
                const uint32_t pk = keys[i];
                const uint32_t slot = h_pt
                    ? ((uint32_t((*h_pt)[size_t(p.session) * p.page_table_stride + (pk >> kKvPageShift)]) << kKvPageShift) | (pk & kKvPageMask))
                    : (p.ring ? (pk % p.capacity) : pk);
                cpu_decode_kv_row(cv.data() + (size_t(slot) * p.kv_heads + kh) * v_rb, vf, D, vd);
                for (int d = 0; d < D; ++d) acc[d] += w * vd[d];
            }
            float* dst = out.data() + (size_t(b) * p.query_heads + qh) * D;
            for (int d = 0; d < D; ++d) dst[d] = float(acc[d] / lsum);
        }
    }
    return out;
}

// ============================================================================
// Test 1: RoPE Tables & q_norm_rope_mtp_26b up to pos = 200,000
// ============================================================================
void test_rope_and_mtp_q() {
    Rng rng(101);
    const std::vector<uint32_t> test_positions = {0u, 1u, 1023u, 15000u, 199999u, 200000u};
    std::vector<float> rope_freqs_256(256, 1e30f);
    for (int i = 0; i < 64; ++i) rope_freqs_256[i] = 1.0f;
    DevBuf<float> d_rf(256);
    d_rf.upload(rope_freqs_256);

    for (int mode = 0; mode < 3; ++mode) {
        const int dim = (mode == 0) ? 256 : 512;
        const double base = (mode == 0) ? 10000.0 : (mode == 1 ? 1000000.0 : 500000.0);
        const bool use_rf = (mode == 1);
        const int qh = 16;
        const int B = 2;

        std::vector<float> h_w(dim);
        for (float& x : h_w) x = rng.uniform(0.5f, 1.5f);
        DevBuf<float> d_w(dim);
        d_w.upload(h_w);

        double max_err = 0.0;
        for (uint32_t pos0 : test_positions) {
            std::vector<float> h_q(size_t(B) * qh * dim);
            for (float& x : h_q) x = rng.uniform(-2.0f, 2.0f);

            DevBuf<float> d_q(h_q.size());
            d_q.upload(h_q);
            DevBuf<uint32_t> d_pos0(1);
            d_pos0.upload({pos0});

            q_norm_rope_mtp_26b(d_q.ptr, d_w.ptr, use_rf ? d_rf.ptr : nullptr,
                                d_pos0.ptr, B, qh, dim, 1e-6f, base, nullptr);
            hip_ok(hipDeviceSynchronize(), "q_norm_rope_mtp_26b");
            auto got = d_q.download();

            std::vector<float> ref(h_q.size());
            std::vector<double> hd;
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < qh; ++h) {
                    const size_t off = (size_t(b) * qh + h) * dim;
                    cpu_norm_rope_head(h_q.data() + off, h_w.data(), use_rf ? rope_freqs_256.data() : nullptr,
                                       dim, pos0, 1e-6f, base, true, hd);
                    for (int d = 0; d < dim; ++d) ref[off + d] = float(hd[d]);
                }
            }
            max_err = std::max(max_err, max_abs_diff(got, ref));
        }
        const char* label = (mode == 0) ? "T1 q_norm_rope_mtp D=256 base=1e4 pos<=200k"
                          : (mode == 1) ? "T1 q_norm_rope_mtp D=512 base=1e6 prop64 pos<=200k"
                                        : "T1 q_norm_rope_mtp D=512 custom base=5e5 pos<=200k";
        check_tol(label, max_err, 5e-5);
    }
}

// ============================================================================
// Test 2: qkv_norm_rope_kvstore_verify_26b (ring + paged + copy_v_from_k + d_kv_slot_base)
// ============================================================================
void test_qkv_kvstore() {
    Rng rng(202);
    const KvFormat fmts[4] = {KvFormat::f16, KvFormat::q8_0, KvFormat::q4_0, KvFormat::f32};
    std::vector<float> rope_freqs_256(256, 1e30f);
    for (int i = 0; i < 64; ++i) rope_freqs_256[i] = 1.0f;
    DevBuf<float> d_rf(256);
    d_rf.upload(rope_freqs_256);

    // 2A: Local SWA ring wrap + d_kv_slot_base
    for (KvFormat fmt : fmts) {
        const int B = 8, QH = 16, KVH = 8, D = 256;
        const uint32_t cap = 1535;
        const uint32_t slot_base = 1532; // wraps 1532..1534, 0..4
        std::vector<uint32_t> h_pos = {1532, 1533, 1533, 1534, 1534, 1535, 1536, 1537};

        std::vector<float> h_q(B * QH * D), h_k(B * KVH * D), h_v(B * KVH * D);
        std::vector<float> h_wq(D), h_wk(D);
        for (float& x : h_q) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_k) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_v) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_wq) x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_wk) x = rng.uniform(0.5f, 1.5f);

        const size_t tok_b = kv_token_bytes(fmt, KVH, D);
        DevBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_wq(D), d_wk(D);
        d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v); d_wq.upload(h_wq); d_wk.upload(h_wk);
        DevBuf<uint32_t> d_pos(B), d_sb(1);
        d_pos.upload(h_pos); d_sb.upload({slot_base});
        DevBuf<uint8_t> d_ck(size_t(cap) * tok_b), d_cv(size_t(cap) * tok_b);
        d_ck.zero(); d_cv.zero();

        qkv_norm_rope_kvstore_verify_26b(d_q.ptr, d_k.ptr, d_v.ptr, d_wq.ptr, d_wk.ptr, nullptr,
                                         d_ck.ptr, d_cv.ptr, fmt, fmt, d_pos.ptr, d_sb.ptr,
                                         B, QH, KVH, D, cap, true, false, 1e-6f, 10000.0,
                                         nullptr, 0, 0, nullptr);
        hip_ok(hipDeviceSynchronize(), "qkv local");

        auto got_q = d_q.download();
        auto got_ck = d_ck.download();
        auto got_cv = d_cv.download();

        double q_err = 0.0, kv_err = 0.0;
        std::vector<double> ref_h, dec_h;
        const size_t rb = kv_head_row_bytes(fmt, D);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < QH; ++h) {
                const size_t off = (size_t(b) * QH + h) * D;
                cpu_norm_rope_head(h_q.data() + off, h_wq.data(), nullptr, D, h_pos[b], 1e-6f, 10000.0, true, ref_h);
                for (int d = 0; d < D; ++d) q_err = std::max(q_err, std::abs(double(got_q[off + d]) - ref_h[d]));
            }
            const uint32_t slot = (slot_base + uint32_t(b)) % cap;
            for (int kh = 0; kh < KVH; ++kh) {
                const size_t off = (size_t(b) * KVH + kh) * D;
                cpu_norm_rope_head(h_k.data() + off, h_wk.data(), nullptr, D, h_pos[b], 1e-6f, 10000.0, true, ref_h);
                cpu_decode_kv_row(got_ck.data() + (size_t(slot) * KVH + kh) * rb, fmt, D, dec_h);
                for (int d = 0; d < D; ++d) kv_err = std::max(kv_err, std::abs(dec_h[d] - ref_h[d]));

                cpu_norm_rope_head(h_v.data() + off, nullptr, nullptr, D, h_pos[b], 1e-6f, 10000.0, false, ref_h);
                cpu_decode_kv_row(got_cv.data() + (size_t(slot) * KVH + kh) * rb, fmt, D, dec_h);
                for (int d = 0; d < D; ++d) kv_err = std::max(kv_err, std::abs(dec_h[d] - ref_h[d]));
            }
        }
        const double kv_tol = (fmt == KvFormat::f32) ? 1e-5
                            : (fmt == KvFormat::f16) ? 5e-3
                            : (fmt == KvFormat::q8_0) ? 5e-2 : 0.45;
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T2A qkv_kvstore local ring+slot_base %s (Q)", kv_format_name(fmt));
        check_tol(lbl, q_err, 5e-5);
        std::snprintf(lbl, sizeof(lbl), "T2A qkv_kvstore local ring+slot_base %s (KV)", kv_format_name(fmt));
        check_tol(lbl, kv_err, kv_tol);
    }

    // 2B: Global Dual-KV paged + copy_v_from_k (v == nullptr) spanning page boundary
    for (KvFormat fmt : fmts) {
        const int B = 8, QH = 16, KVH = 2, D = 512;
        const uint32_t sess = 2, pt_stride = 8, pool_pages = 8;
        const uint32_t pool_tokens = pool_pages * kKvPageTokens;
        std::vector<int32_t> h_pt(4 * pt_stride, 0);
        // Shuffle physical pages for session 2
        h_pt[sess * pt_stride + 0] = 5;
        h_pt[sess * pt_stride + 1] = 2;
        h_pt[sess * pt_stride + 2] = 7;

        const uint32_t slot_base = 61; // spans logical page 0 [61..63] and page 1 [64..68]
        std::vector<uint32_t> h_pos = {61, 62, 62, 63, 64, 65, 66, 67};

        std::vector<float> h_q(B * QH * D), h_k(B * KVH * D), h_wq(D), h_wk(D);
        for (float& x : h_q) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_k) x = rng.uniform(-1.5f, 1.5f);
        for (float& x : h_wq) x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_wk) x = rng.uniform(0.5f, 1.5f);

        const size_t tok_b = kv_token_bytes(fmt, KVH, D);
        DevBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_wq(D), d_wk(D);
        d_q.upload(h_q); d_k.upload(h_k); d_wq.upload(h_wq); d_wk.upload(h_wk);
        DevBuf<uint32_t> d_pos(B), d_sb(1);
        d_pos.upload(h_pos); d_sb.upload({slot_base});
        DevBuf<int32_t> d_pt(h_pt.size());
        d_pt.upload(h_pt);
        DevBuf<uint8_t> d_ck(size_t(pool_tokens) * tok_b), d_cv(size_t(pool_tokens) * tok_b);
        d_ck.zero(); d_cv.zero();

        qkv_norm_rope_kvstore_verify_26b(d_q.ptr, d_k.ptr, nullptr, d_wq.ptr, d_wk.ptr, d_rf.ptr,
                                         d_ck.ptr, d_cv.ptr, fmt, fmt, d_pos.ptr, d_sb.ptr,
                                         B, QH, KVH, D, pool_tokens, false, true, 1e-6f, 1000000.0,
                                         d_pt.ptr, pt_stride, sess, nullptr);
        hip_ok(hipDeviceSynchronize(), "qkv global paged");

        auto got_q = d_q.download();
        auto got_ck = d_ck.download();
        auto got_cv = d_cv.download();

        double q_err = 0.0, kv_err = 0.0;
        std::vector<double> ref_h, dec_h;
        const size_t rb = kv_head_row_bytes(fmt, D);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < QH; ++h) {
                const size_t off = (size_t(b) * QH + h) * D;
                cpu_norm_rope_head(h_q.data() + off, h_wq.data(), rope_freqs_256.data(), D, h_pos[b], 1e-6f, 1000000.0, true, ref_h);
                for (int d = 0; d < D; ++d) q_err = std::max(q_err, std::abs(double(got_q[off + d]) - ref_h[d]));
            }
            const uint32_t lpos = slot_base + uint32_t(b);
            const uint32_t slot = (uint32_t(h_pt[sess * pt_stride + (lpos >> kKvPageShift)]) << kKvPageShift) | (lpos & kKvPageMask);
            for (int kh = 0; kh < KVH; ++kh) {
                const size_t off = (size_t(b) * KVH + kh) * D;
                cpu_norm_rope_head(h_k.data() + off, h_wk.data(), rope_freqs_256.data(), D, h_pos[b], 1e-6f, 1000000.0, true, ref_h);
                cpu_decode_kv_row(got_ck.data() + (size_t(slot) * KVH + kh) * rb, fmt, D, dec_h);
                for (int d = 0; d < D; ++d) kv_err = std::max(kv_err, std::abs(dec_h[d] - ref_h[d]));

                // V comes from raw K with unit RMSNorm and NO RoPE!
                cpu_norm_rope_head(h_k.data() + off, nullptr, nullptr, D, h_pos[b], 1e-6f, 1000000.0, false, ref_h);
                cpu_decode_kv_row(got_cv.data() + (size_t(slot) * KVH + kh) * rb, fmt, D, dec_h);
                for (int d = 0; d < D; ++d) kv_err = std::max(kv_err, std::abs(dec_h[d] - ref_h[d]));
            }
        }
        const double kv_tol = (fmt == KvFormat::f32) ? 1e-5
                            : (fmt == KvFormat::f16) ? 5e-3
                            : (fmt == KvFormat::q8_0) ? 5e-2 : 0.45;
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T2B qkv_kvstore global paged+copyV %s (Q)", kv_format_name(fmt));
        check_tol(lbl, q_err, 5e-5);
        std::snprintf(lbl, sizeof(lbl), "T2B qkv_kvstore global paged+copyV %s (KV)", kv_format_name(fmt));
        check_tol(lbl, kv_err, kv_tol);
    }
}

// ============================================================================
// Test 3: verify_attn_local_26b (B=1,2,5,8; f16/q8_0/q4_0/f32/mixed; ring; excl; tree; TP)
// ============================================================================
void test_verify_attn_local() {
    Rng rng(303);
    struct LocalCase {
        int B, QH, KVH;
        KvFormat kf, vf;
        uint32_t pos0, cap, window;
        bool ring, excl, tree;
        const char* tag;
    };
    const std::vector<LocalCase> cases = {
        {1, 16, 8, KvFormat::f16,  KvFormat::f16,  1400, 1535, 1024, true,  false, false, "B1 f16 ring"},
        {2, 16, 8, KvFormat::f16,  KvFormat::f16,  1400, 1535, 1024, true,  false, false, "B2 f16 ring"},
        {5, 16, 8, KvFormat::f16,  KvFormat::f16,  1533, 1535, 1024, true,  false, false, "B5 f16 ring-wrap"},
        {8, 16, 8, KvFormat::f16,  KvFormat::f16,  1532, 1535, 1024, true,  false, false, "B8 f16 ring-wrap"},
        {5, 16, 8, KvFormat::q8_0, KvFormat::q8_0, 1533, 1535, 1024, true,  false, false, "B5 q8_0 ring-wrap"},
        {8, 16, 8, KvFormat::q4_0, KvFormat::q4_0, 1532, 1535, 1024, true,  false, false, "B8 q4_0 ring-wrap"},
        {5, 16, 8, KvFormat::f32,  KvFormat::f32,  1200, 1535, 1024, true,  false, false, "B5 f32 ring"},
        {5, 16, 8, KvFormat::q8_0, KvFormat::f16,  1200, 1535, 1024, true,  false, false, "B5 mixed q8/f16"},
        {2, 16, 8, KvFormat::f16,  KvFormat::f16,  1500, 1535, 1024, true,  true,  false, "B2 MTP excl pos=1500"},
        {2, 16, 8, KvFormat::f16,  KvFormat::f16,  0,    1535, 1024, true,  true,  false, "B2 MTP excl pos=0"},
        {8, 16, 8, KvFormat::f16,  KvFormat::f16,  1532, 1535, 1024, true,  false, true,  "B8 tree-mask ring-wrap"},
        {8, 16, 8, KvFormat::q8_0, KvFormat::q8_0, 1532, 1535, 1024, true,  false, true,  "B8 tree-mask q8_0"},
        {6,  8, 4, KvFormat::f16,  KvFormat::f16,  1200, 1535, 1024, true,  false, false, "B6 TP2 QH=8 KVH=4"},
        {5,  8, 2, KvFormat::f16,  KvFormat::f16,  1200, 1535, 1024, true,  false, false, "B5 G=4 totalQ=20"},
    };

    const uint16_t kTreeMask8[8] = {
        0x0001u, 0x0003u, 0x0005u, 0x000Bu, 0x0015u, 0x002Bu, 0x006Bu, 0x00EBu
    };

    for (const auto& c : cases) {
        const int D = 256;
        std::vector<float> h_q(size_t(c.B) * c.QH * D);
        for (float& x : h_q) x = rng.uniform(-0.25f, 0.25f);

        const size_t k_rb = kv_head_row_bytes(c.kf, D);
        const size_t v_rb = kv_head_row_bytes(c.vf, D);
        std::vector<uint8_t> h_ck(size_t(c.cap) * c.KVH * k_rb, 0);
        std::vector<uint8_t> h_cv(size_t(c.cap) * c.KVH * v_rb, 0);
        std::vector<float> tmp(D);
        // Populate active window + tree slots
        const uint32_t fill_lo = (c.pos0 > c.window + 16u) ? (c.pos0 - c.window - 16u) : 0u;
        const uint32_t fill_hi = c.pos0 + uint32_t(c.B) + 4u;
        for (uint32_t pk = fill_lo; pk < fill_hi; ++pk) {
            const uint32_t slot = c.ring ? (pk % c.cap) : pk;
            if (slot >= c.cap) continue;
            for (int kh = 0; kh < c.KVH; ++kh) {
                for (float& x : tmp) x = rng.uniform(-0.25f, 0.25f);
                cpu_encode_kv_row(tmp.data(), h_ck.data() + (size_t(slot) * c.KVH + kh) * k_rb, c.kf, D);
                for (float& x : tmp) x = rng.uniform(-0.5f, 0.5f);
                cpu_encode_kv_row(tmp.data(), h_cv.data() + (size_t(slot) * c.KVH + kh) * v_rb, c.vf, D);
            }
        }

        std::vector<uint32_t> h_pos(c.B);
        for (int b = 0; b < c.B; ++b) h_pos[b] = c.excl ? c.pos0 : (c.pos0 + uint32_t(b));

        Attn26BParams p{};
        p.batch = c.B;
        p.query_heads = c.QH;
        p.kv_heads = c.KVH;
        p.head_dim = D;
        p.capacity = c.cap;
        p.position_upper_bound = c.pos0 + uint32_t(c.B);
        p.kv_begin = 0;
        p.window = c.window;
        p.ring = c.ring;
        p.exclusive_kv_end = c.excl;
        if (c.tree) {
            for (int b = 0; b < c.B; ++b) p.tree_mask[b] = kTreeMask8[b];
        }

        const size_t ws_b = verify_attn_26b_ws_bytes(p);
        DevBuf<float> d_q(h_q.size()), d_out(h_q.size());
        DevBuf<uint8_t> d_ck(h_ck.size()), d_cv(h_cv.size()), d_ws(ws_b);
        DevBuf<uint32_t> d_pos(c.excl ? 1 : c.B);
        d_q.upload(h_q); d_ck.upload(h_ck); d_cv.upload(h_cv);
        if (c.excl) d_pos.upload({c.pos0}); else d_pos.upload(h_pos);

        verify_attn_local_26b(d_q.ptr, d_ck.ptr, d_cv.ptr, c.kf, c.vf, d_pos.ptr,
                              d_out.ptr, d_ws.ptr, ws_b, p, nullptr);
        hip_ok(hipDeviceSynchronize(), "verify_attn_local_26b");
        auto got = d_out.download();
        auto ref = cpu_attn_ref(h_q, h_ck, h_cv, c.kf, c.vf, h_pos, p, nullptr, nullptr, c.pos0, c.tree);

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T3 local %s", c.tag);
        const double tol = (c.kf == KvFormat::f32 || c.B == 1) ? 1e-4 : 3e-3;
        check_tol(lbl, max_abs_diff(got, ref), tol);

        if (c.tree) {
            DevBuf<uint16_t> d_tm(c.B);
            DevBuf<uint32_t> d_base(1);
            std::vector<uint16_t> h_tm(c.B);
            for (int b = 0; b < c.B; ++b) h_tm[b] = kTreeMask8[b];
            d_tm.upload(h_tm);
            d_base.upload({c.pos0});
            Attn26BParams p_dev = p;
            for (int b = 0; b < kMaxVerifyBatch26B; ++b) p_dev.tree_mask[b] = 0u;
            p_dev.d_tree_mask = d_tm.ptr;
            p_dev.d_tree_kv_base = d_base.ptr;
            DevBuf<float> d_out2(h_q.size());
            verify_attn_local_26b(d_q.ptr, d_ck.ptr, d_cv.ptr, c.kf, c.vf, d_pos.ptr,
                                  d_out2.ptr, d_ws.ptr, ws_b, p_dev, nullptr);
            hip_ok(hipDeviceSynchronize(), "verify_attn_local_26b dev tree");
            auto got2 = d_out2.download();
            std::snprintf(lbl, sizeof(lbl), "T3 local %s dev_mask==host_mask", c.tag);
            check_tol(lbl, max_abs_diff(got, got2), 0.0);
        }
    }
}

// ============================================================================
// Test 4: verify_attn_global_26b (B=1,2,5,8; f16/q8_0/q4_0/f32/mixed; linear & paged; excl; tree; TP)
// ============================================================================
void test_verify_attn_global() {
    Rng rng(404);
    // Split policy sanity checks
    {
        Attn26BParams p_tiny{}; p_tiny.batch = 5; p_tiny.query_heads = 16; p_tiny.kv_heads = 2; p_tiny.head_dim = 512;
        p_tiny.position_upper_bound = 128; p_tiny.capacity = 4096;
        check_cond("T4 splits tiny ctx == 1", verify_attn_26b_splits(p_tiny) == 1);
        Attn26BParams p_15k = p_tiny; p_15k.position_upper_bound = 15000; p_15k.capacity = 16384;
        const int sp15k = verify_attn_26b_splits(p_15k);
        check_cond("T4 splits 15K B=5 in [16..48]", sp15k >= 16 && sp15k <= 48);
        Attn26BParams p_exp = p_15k; p_exp.splits = 24;
        check_cond("T4 splits explicit override == 24", verify_attn_26b_splits(p_exp) == 24);
    }

    struct GlobalCase {
        int B, QH, KVH;
        KvFormat kf, vf;
        uint32_t pos0;
        bool paged, excl, tree;
        const char* tag;
    };
    const std::vector<GlobalCase> cases = {
        {1, 16, 2, KvFormat::f16,  KvFormat::f16,  300, false, false, false, "B1 f16 linear"},
        {2, 16, 2, KvFormat::f16,  KvFormat::f16,  300, false, false, false, "B2 f16 MaxQ32 linear"},
        {4, 16, 2, KvFormat::f16,  KvFormat::f16,  300, true,  false, false, "B4 f16 MaxQ32 paged"},
        {5, 16, 2, KvFormat::f16,  KvFormat::f16,  300, false, false, false, "B5 f16 MaxQ64 linear"},
        {8, 16, 2, KvFormat::f16,  KvFormat::f16,  300, true,  false, false, "B8 f16 MaxQ64 paged"},
        {5, 16, 2, KvFormat::q8_0, KvFormat::q8_0, 300, true,  false, false, "B5 q8_0 MaxQ64 paged"},
        {8, 16, 2, KvFormat::q4_0, KvFormat::q4_0, 300, true,  false, false, "B8 q4_0 MaxQ64 paged"},
        {5, 16, 2, KvFormat::f32,  KvFormat::f32,  300, true,  false, false, "B5 f32 paged"},
        {5, 16, 2, KvFormat::f16,  KvFormat::q8_0, 300, true,  false, false, "B5 mixed f16/q8 paged"},
        {2, 16, 2, KvFormat::f16,  KvFormat::f16,  310, true,  true,  false, "B2 MTP excl paged pos=310"},
        {2, 16, 2, KvFormat::f16,  KvFormat::f16,  0,   true,  true,  false, "B2 MTP excl paged pos=0"},
        {8, 16, 2, KvFormat::f16,  KvFormat::f16,  61,  true,  false, true,  "B8 tree paged cross-page64"},
        {4, 16, 2, KvFormat::q8_0, KvFormat::q8_0, 125, true,  false, true,  "B4 tree q8_0 cross-page64"},
        {6,  8, 1, KvFormat::f16,  KvFormat::f16,  300, true,  false, false, "B6 TP2 QH=8 KVH=1"},
        {6,  8, 2, KvFormat::f16,  KvFormat::f16,  300, true,  false, false, "B6 G=4 QH=8 KVH=2"},
    };

    const uint16_t kTreeMask8[8] = {
        0x0001u, 0x0003u, 0x0005u, 0x000Bu, 0x0015u, 0x002Bu, 0x006Bu, 0x00EBu
    };

    for (const auto& c : cases) {
        const int D = 512;
        const uint32_t total_toks = std::max(512u, c.pos0 + uint32_t(c.B) + 64u);
        const uint32_t num_pages = kv_pages_for_tokens(total_toks);
        const uint32_t cap = num_pages * kKvPageTokens;
        const uint32_t sess = 1u;
        const uint32_t pt_stride = num_pages;

        std::vector<int32_t> h_pt(2 * pt_stride, 0);
        for (uint32_t pg = 0; pg < num_pages; ++pg) {
            h_pt[sess * pt_stride + pg] = int32_t((pg * 5u + 3u) % num_pages);
        }

        std::vector<float> h_q(size_t(c.B) * c.QH * D);
        for (float& x : h_q) x = rng.uniform(-0.20f, 0.20f);

        const size_t k_rb = kv_head_row_bytes(c.kf, D);
        const size_t v_rb = kv_head_row_bytes(c.vf, D);
        std::vector<uint8_t> h_ck_lin(size_t(cap) * c.KVH * k_rb, 0);
        std::vector<uint8_t> h_cv_lin(size_t(cap) * c.KVH * v_rb, 0);
        std::vector<uint8_t> h_ck_pg(size_t(cap) * c.KVH * k_rb, 0);
        std::vector<uint8_t> h_cv_pg(size_t(cap) * c.KVH * v_rb, 0);
        std::vector<float> tmp(D);

        const uint32_t fill_hi = c.pos0 + uint32_t(c.B) + 4u;
        for (uint32_t pk = 0; pk < fill_hi; ++pk) {
            const uint32_t pslot = (uint32_t(h_pt[sess * pt_stride + (pk >> kKvPageShift)]) << kKvPageShift) | (pk & kKvPageMask);
            for (int kh = 0; kh < c.KVH; ++kh) {
                for (float& x : tmp) x = rng.uniform(-0.20f, 0.20f);
                cpu_encode_kv_row(tmp.data(), h_ck_lin.data() + (size_t(pk) * c.KVH + kh) * k_rb, c.kf, D);
                std::memcpy(h_ck_pg.data() + (size_t(pslot) * c.KVH + kh) * k_rb,
                            h_ck_lin.data() + (size_t(pk) * c.KVH + kh) * k_rb, k_rb);
                for (float& x : tmp) x = rng.uniform(-0.4f, 0.4f);
                cpu_encode_kv_row(tmp.data(), h_cv_lin.data() + (size_t(pk) * c.KVH + kh) * v_rb, c.vf, D);
                std::memcpy(h_cv_pg.data() + (size_t(pslot) * c.KVH + kh) * v_rb,
                            h_cv_lin.data() + (size_t(pk) * c.KVH + kh) * v_rb, v_rb);
            }
        }

        std::vector<uint32_t> h_pos(c.B);
        for (int b = 0; b < c.B; ++b) h_pos[b] = c.excl ? c.pos0 : (c.pos0 + uint32_t(b));

        DevBuf<int32_t> d_pt(h_pt.size());
        d_pt.upload(h_pt);

        Attn26BParams p{};
        p.batch = c.B;
        p.query_heads = c.QH;
        p.kv_heads = c.KVH;
        p.head_dim = D;
        p.capacity = cap;
        p.position_upper_bound = c.pos0 + uint32_t(c.B) + 64u;
        p.kv_begin = 0;
        p.window = 0;
        p.ring = false;
        p.exclusive_kv_end = c.excl;
        if (c.paged) {
            p.page_table = d_pt.ptr;
            p.page_table_stride = pt_stride;
            p.session = sess;
        }
        if (c.tree) {
            for (int b = 0; b < c.B; ++b) p.tree_mask[b] = kTreeMask8[b];
        }

        const size_t ws_b = verify_attn_26b_ws_bytes(p);
        DevBuf<float> d_q(h_q.size()), d_out(h_q.size());
        DevBuf<uint8_t> d_ck(c.paged ? h_ck_pg.size() : h_ck_lin.size());
        DevBuf<uint8_t> d_cv(c.paged ? h_cv_pg.size() : h_cv_lin.size());
        DevBuf<uint8_t> d_ws(ws_b);
        DevBuf<uint32_t> d_pos(c.excl ? 1 : c.B);
        d_q.upload(h_q);
        d_ck.upload(c.paged ? h_ck_pg : h_ck_lin);
        d_cv.upload(c.paged ? h_cv_pg : h_cv_lin);
        if (c.excl) d_pos.upload({c.pos0}); else d_pos.upload(h_pos);

        verify_attn_global_26b(d_q.ptr, d_ck.ptr, d_cv.ptr, c.kf, c.vf, d_pos.ptr,
                               d_out.ptr, d_ws.ptr, ws_b, p, nullptr);
        hip_ok(hipDeviceSynchronize(), "verify_attn_global_26b");
        auto got = d_out.download();
        auto ref = cpu_attn_ref(h_q, c.paged ? h_ck_pg : h_ck_lin, c.paged ? h_cv_pg : h_cv_lin,
                                c.kf, c.vf, h_pos, p, c.paged ? &h_pt : nullptr, nullptr, c.pos0, c.tree);

        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T4 global %s", c.tag);
        const double tol = (c.kf == KvFormat::f32 || c.B == 1) ? 1e-4 : 3e-3;
        check_tol(lbl, max_abs_diff(got, ref), tol);

        if (c.paged && !c.tree) {
            // Verify paged == linear bitwise!
            Attn26BParams p_lin = p;
            p_lin.page_table = nullptr;
            p_lin.page_table_stride = 0;
            p_lin.session = 0;
            DevBuf<uint8_t> d_ck_l(h_ck_lin.size()), d_cv_l(h_cv_lin.size());
            d_ck_l.upload(h_ck_lin); d_cv_l.upload(h_cv_lin);
            DevBuf<float> d_out_l(h_q.size());
            verify_attn_global_26b(d_q.ptr, d_ck_l.ptr, d_cv_l.ptr, c.kf, c.vf, d_pos.ptr,
                                   d_out_l.ptr, d_ws.ptr, ws_b, p_lin, nullptr);
            hip_ok(hipDeviceSynchronize(), "verify_attn_global_26b linear parity");
            std::snprintf(lbl, sizeof(lbl), "T4 global %s paged==linear", c.tag);
            check_tol(lbl, max_abs_diff(got, d_out_l.download()), 0.0);
        }

        if (c.tree) {
            DevBuf<uint16_t> d_tm(c.B);
            DevBuf<uint32_t> d_base(1);
            std::vector<uint16_t> h_tm(c.B);
            for (int b = 0; b < c.B; ++b) h_tm[b] = kTreeMask8[b];
            d_tm.upload(h_tm);
            d_base.upload({c.pos0});
            Attn26BParams p_dev = p;
            for (int b = 0; b < kMaxVerifyBatch26B; ++b) p_dev.tree_mask[b] = 0u;
            p_dev.d_tree_mask = d_tm.ptr;
            p_dev.d_tree_kv_base = d_base.ptr;
            DevBuf<float> d_out2(h_q.size());
            verify_attn_global_26b(d_q.ptr, d_ck.ptr, d_cv.ptr, c.kf, c.vf, d_pos.ptr,
                                   d_out2.ptr, d_ws.ptr, ws_b, p_dev, nullptr);
            hip_ok(hipDeviceSynchronize(), "verify_attn_global_26b dev tree");
            std::snprintf(lbl, sizeof(lbl), "T4 global %s dev_mask==host_mask", c.tag);
            check_tol(lbl, max_abs_diff(got, d_out2.download()), 0.0);
        }
    }
}

// ============================================================================
// Test 5: Fused Norms & embed_concat_26b vs CPU FP64
// ============================================================================
void test_fused_norms_and_embed() {
    Rng rng(505);

    // 5A: embed_concat_26b
    {
        const int B = 2, H = 2816, V = 32;
        const float scale = std::sqrt(float(H));
        const int blocks = H / 32;
        std::vector<uint8_t> h_emb(size_t(V) * blocks * 18);
        for (size_t v = 0; v < size_t(V); ++v) {
            for (int blk = 0; blk < blocks; ++blk) {
                uint8_t* bp = h_emb.data() + (v * blocks + blk) * 18;
                const uint16_t d = f32_to_f16_bits(rng.uniform(0.01f, 0.25f));
                bp[0] = uint8_t(d & 0xFFu);
                bp[1] = uint8_t(d >> 8);
                for (int i = 0; i < 16; ++i) bp[2 + i] = uint8_t(rng.next_u64() & 0xFFu);
            }
        }
        std::vector<uint32_t> h_tok = {7u, 23u};
        std::vector<float> h_in(B * H);
        for (float& x : h_in) x = rng.uniform(-2.0f, 2.0f);

        DevBuf<uint8_t> d_emb(h_emb.size()); d_emb.upload(h_emb);
        DevBuf<uint32_t> d_tok(B); d_tok.upload(h_tok);
        DevBuf<float> d_h(h_in.size()), d_xh(B * 2 * H);
        d_h.upload(h_in);

        embed_concat_26b(d_emb.ptr, d_tok.ptr, d_h.ptr, d_xh.ptr, B, H, scale, nullptr);
        hip_ok(hipDeviceSynchronize(), "embed_concat_26b");
        auto got = d_xh.download();

        std::vector<float> ref(B * 2 * H);
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < H; ++c) {
                const int qb = c / 32, rem = c % 32;
                const uint8_t* bp = h_emb.data() + (size_t(h_tok[b]) * blocks + qb) * 18;
                const float d = f16_bits_to_f32(uint16_t(bp[0]) | (uint16_t(bp[1]) << 8));
                const uint8_t pk = bp[2 + (rem & 15)];
                const int q = ((rem < 16) ? int(pk & 0xFu) : int(pk >> 4)) - 8;
                ref[b * 2 * H + c] = (d * float(q)) * scale;
                ref[b * 2 * H + H + c] = h_in[b * H + c];
            }
        }
        check_tol("T5A embed_concat_26b B=2 H=2816", max_abs_diff(got, ref), 1e-5);
    }

    auto cpu_rms = [](const double* x, const float* w, int cols, float eps, std::vector<double>& out) {
        out.resize(cols);
        double ss = 0.0;
        for (int c = 0; c < cols; ++c) ss += x[c] * x[c];
        const double inv = 1.0 / std::sqrt(ss / double(cols) + double(eps));
        for (int c = 0; c < cols; ++c) out[c] = x[c] * inv * (w ? double(w[c]) : 1.0);
    };

    // 5B: rms_norm_26b (1024, 2816, 320) + out_fp16
    for (int cols : {1024, 2816, 320}) {
        const int B = 4;
        std::vector<float> h_x(B * cols), h_w(cols);
        for (float& v : h_x) v = rng.uniform(-2.0f, 2.0f);
        for (float& v : h_w) v = rng.uniform(0.5f, 1.5f);
        DevBuf<float> d_x(h_x.size()), d_w(cols), d_out(h_x.size());
        DevBuf<_Float16> d_h(h_x.size());
        d_x.upload(h_x); d_w.upload(h_w);
        rms_norm_26b(d_x.ptr, d_w.ptr, d_out.ptr, d_h.ptr, B, cols, 1e-6f, nullptr);
        hip_ok(hipDeviceSynchronize(), "rms_norm_26b");
        auto got = d_out.download();
        auto got_h = d_h.download();

        std::vector<float> ref(h_x.size());
        double h_err = 0.0;
        for (int b = 0; b < B; ++b) {
            std::vector<double> xd(cols), yd;
            for (int c = 0; c < cols; ++c) xd[c] = h_x[b * cols + c];
            cpu_rms(xd.data(), h_w.data(), cols, 1e-6f, yd);
            for (int c = 0; c < cols; ++c) {
                ref[b * cols + c] = float(yd[c]);
                h_err = std::max(h_err, std::abs(double(float(got_h[b * cols + c])) - double(float(static_cast<_Float16>(ref[b * cols + c])))));
            }
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T5B rms_norm_26b cols=%d (fp32)", cols);
        check_tol(lbl, max_abs_diff(got, ref), 5e-6);
        std::snprintf(lbl, sizeof(lbl), "T5B rms_norm_26b cols=%d (fp16)", cols);
        check_tol(lbl, h_err, 2e-3);
    }

    // 5C: post_attn_norm_mtp_26b & ffn_finish_mtp_26b (cols = 1024, 320)
    for (int cols : {1024, 320}) {
        const int B = 2;
        std::vector<float> h_att(B * cols), h_res(B * cols), h_wp(cols), h_wf(cols), h_wn(cols);
        for (float& v : h_att) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_res) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_wp) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_wf) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_wn) v = rng.uniform(0.5f, 1.5f);
        const float ls = 0.42578125f;

        DevBuf<float> d_att(h_att.size()), d_res(h_res.size()), d_wp(cols), d_wf(cols), d_wn(cols), d_ls(1);
        DevBuf<float> d_res_out(h_res.size()), d_ffn_in(h_res.size()), d_next(h_res.size());
        d_att.upload(h_att); d_res.upload(h_res); d_wp.upload(h_wp); d_wf.upload(h_wf); d_wn.upload(h_wn); d_ls.upload({ls});

        post_attn_norm_mtp_26b(d_att.ptr, d_wp.ptr, d_res.ptr, d_wf.ptr, d_res_out.ptr, d_ffn_in.ptr, B, cols, 1e-6f, nullptr);
        hip_ok(hipDeviceSynchronize(), "post_attn_norm_mtp_26b");
        auto got_r = d_res_out.download();
        auto got_f = d_ffn_in.download();

        std::vector<float> ref_r(B * cols), ref_f(B * cols);
        for (int b = 0; b < B; ++b) {
            std::vector<double> ad(cols), an, rd(cols), fn;
            for (int c = 0; c < cols; ++c) ad[c] = h_att[b * cols + c];
            cpu_rms(ad.data(), h_wp.data(), cols, 1e-6f, an);
            for (int c = 0; c < cols; ++c) { rd[c] = double(h_res[b * cols + c]) + an[c]; ref_r[b * cols + c] = float(rd[c]); }
            cpu_rms(rd.data(), h_wf.data(), cols, 1e-6f, fn);
            for (int c = 0; c < cols; ++c) ref_f[b * cols + c] = float(fn[c]);
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T5C post_attn_norm_mtp cols=%d", cols);
        check_tol(lbl, std::max(max_abs_diff(got_r, ref_r), max_abs_diff(got_f, ref_f)), 5e-6);

        ffn_finish_mtp_26b(d_att.ptr, d_wp.ptr, d_res.ptr, d_ls.ptr, d_wn.ptr, d_res_out.ptr, d_next.ptr, B, cols, 1e-6f, nullptr);
        hip_ok(hipDeviceSynchronize(), "ffn_finish_mtp_26b");
        auto got_fr = d_res_out.download();
        auto got_fn = d_next.download();
        std::vector<float> ref_fr(B * cols), ref_fn(B * cols);
        for (int b = 0; b < B; ++b) {
            std::vector<double> fd(cols), fn1, outd(cols), nn;
            for (int c = 0; c < cols; ++c) fd[c] = h_att[b * cols + c];
            cpu_rms(fd.data(), h_wp.data(), cols, 1e-6f, fn1);
            for (int c = 0; c < cols; ++c) { outd[c] = (double(h_res[b * cols + c]) + fn1[c]) * double(ls); ref_fr[b * cols + c] = float(outd[c]); }
            cpu_rms(outd.data(), h_wn.data(), cols, 1e-6f, nn);
            for (int c = 0; c < cols; ++c) ref_fn[b * cols + c] = float(nn[c]);
        }
        std::snprintf(lbl, sizeof(lbl), "T5C ffn_finish_mtp cols=%d", cols);
        check_tol(lbl, std::max(max_abs_diff(got_fr, ref_fr), max_abs_diff(got_fn, ref_fn)), 5e-6);
    }

    // 5D: post_attn_norm_three_verify_26b & moe_reduce_ffn_finish_verify_26b (cols = 2816, 320)
    for (int cols : {2816, 320}) {
        const int B = 5, K = 8;
        const float r_scalar = 1.0f / std::sqrt(float(cols));
        const float ls = 0.515625f;
        std::vector<float> h_att(B * cols), h_res(B * cols), h_dense(B * cols);
        std::vector<float> h_ex(B * K * cols), h_rw(B * K);
        std::vector<float> h_wp(cols), h_wf(cols), h_wm(cols), h_wr(cols), h_p1(cols), h_p2(cols), h_pf(cols), h_wn(cols);
        for (float& v : h_att) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_res) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_dense) v = rng.uniform(-1.5f, 1.5f);
        for (float& v : h_ex) v = rng.uniform(-1.0f, 1.0f);
        for (float& v : h_rw) v = rng.uniform(0.05f, 0.25f);
        for (auto* wv : {&h_wp, &h_wf, &h_wm, &h_wr, &h_p1, &h_p2, &h_pf, &h_wn}) {
            for (float& v : *wv) v = rng.uniform(0.5f, 1.5f);
        }

        DevBuf<float> d_att(h_att.size()), d_res(h_res.size()), d_dense(h_dense.size()), d_ex(h_ex.size()), d_rw(h_rw.size());
        DevBuf<float> d_wp(cols), d_wf(cols), d_wm(cols), d_wr(cols), d_p1(cols), d_p2(cols), d_pf(cols), d_wn(cols), d_ls(1);
        DevBuf<float> d_ro(B * cols), d_di(B * cols), d_mi(B * cols), d_ri(B * cols), d_no(B * cols);
        DevBuf<_Float16> d_df16(B * cols), d_nf16(B * cols);
        d_att.upload(h_att); d_res.upload(h_res); d_dense.upload(h_dense); d_ex.upload(h_ex); d_rw.upload(h_rw);
        d_wp.upload(h_wp); d_wf.upload(h_wf); d_wm.upload(h_wm); d_wr.upload(h_wr);
        d_p1.upload(h_p1); d_p2.upload(h_p2); d_pf.upload(h_pf); d_wn.upload(h_wn); d_ls.upload({ls});

        post_attn_norm_three_verify_26b(d_att.ptr, d_res.ptr, d_wp.ptr, d_wf.ptr, d_wm.ptr, d_wr.ptr,
                                        d_ro.ptr, d_di.ptr, d_df16.ptr, d_mi.ptr, d_ri.ptr,
                                        B, cols, 1e-6f, r_scalar, nullptr);
        hip_ok(hipDeviceSynchronize(), "post_attn_norm_three_verify_26b");
        auto g_ro = d_ro.download(), g_di = d_di.download(), g_mi = d_mi.download(), g_ri = d_ri.download();

        std::vector<float> r_ro(B * cols), r_di(B * cols), r_mi(B * cols), r_ri(B * cols);
        for (int b = 0; b < B; ++b) {
            std::vector<double> ad(cols), an, rd(cols), un;
            for (int c = 0; c < cols; ++c) ad[c] = h_att[b * cols + c];
            cpu_rms(ad.data(), h_wp.data(), cols, 1e-6f, an);
            for (int c = 0; c < cols; ++c) { rd[c] = double(h_res[b * cols + c]) + an[c]; r_ro[b * cols + c] = float(rd[c]); }
            cpu_rms(rd.data(), nullptr, cols, 1e-6f, un);
            for (int c = 0; c < cols; ++c) {
                r_di[b * cols + c] = float(un[c] * double(h_wf[c]));
                r_mi[b * cols + c] = float(un[c] * double(h_wm[c]));
                r_ri[b * cols + c] = float(un[c] * double(r_scalar) * double(h_wr[c]));
            }
        }
        char lbl[128];
        std::snprintf(lbl, sizeof(lbl), "T5D post_attn_norm_three cols=%d", cols);
        double err3 = std::max({max_abs_diff(g_ro, r_ro), max_abs_diff(g_di, r_di),
                                max_abs_diff(g_mi, r_mi), max_abs_diff(g_ri, r_ri)});
        check_tol(lbl, err3, 5e-6);

        moe_reduce_ffn_finish_verify_26b(d_ex.ptr, d_rw.ptr, d_dense.ptr, d_res.ptr,
                                         d_p1.ptr, d_p2.ptr, d_pf.ptr, d_ls.ptr, d_wn.ptr,
                                         d_ro.ptr, d_no.ptr, d_nf16.ptr, B, K, cols, 1e-6f, nullptr);
        hip_ok(hipDeviceSynchronize(), "moe_reduce_ffn_finish_verify_26b");
        auto g_mro = d_ro.download(), g_mno = d_no.download();
        std::vector<float> r_mro(B * cols), r_mno(B * cols);
        for (int b = 0; b < B; ++b) {
            std::vector<double> dd(cols), md(cols, 0.0), dn, mn, comb(cols), cn, outd(cols), nn;
            for (int c = 0; c < cols; ++c) {
                dd[c] = h_dense[b * cols + c];
                for (int k = 0; k < K; ++k) md[c] += double(h_rw[b * K + k]) * double(h_ex[(b * K + k) * cols + c]);
            }
            cpu_rms(dd.data(), h_p1.data(), cols, 1e-6f, dn);
            cpu_rms(md.data(), h_p2.data(), cols, 1e-6f, mn);
            for (int c = 0; c < cols; ++c) comb[c] = dn[c] + mn[c];
            cpu_rms(comb.data(), h_pf.data(), cols, 1e-6f, cn);
            for (int c = 0; c < cols; ++c) { outd[c] = (double(h_res[b * cols + c]) + cn[c]) * double(ls); r_mro[b * cols + c] = float(outd[c]); }
            cpu_rms(outd.data(), h_wn.data(), cols, 1e-6f, nn);
            for (int c = 0; c < cols; ++c) r_mno[b * cols + c] = float(nn[c]);
        }
        std::snprintf(lbl, sizeof(lbl), "T5D moe_reduce_ffn_finish cols=%d", cols);
        check_tol(lbl, std::max(max_abs_diff(g_mro, r_mro), max_abs_diff(g_mno, r_mno)), 5e-6);
    }
}

// ============================================================================
// Test 6: compact_kv_slots_26b (30L dual-KV local ring wrap + global paged cross-page)
// ============================================================================
void test_compact_kv_slots() {
    constexpr int NUM_LAYERS = 30;
    constexpr uint32_t LOC_CAP = 1535;
    constexpr uint32_t GLOB_PAGES = 32;
    constexpr uint32_t GLOB_CAP = GLOB_PAGES * kKvPageTokens;
    constexpr uint32_t SESS = 1;
    constexpr uint32_t PT_STRIDE = GLOB_PAGES;
    constexpr uint32_t POS0 = 1532; // wraps local ring (1532..1539 % 1535) AND crosses page 23->24 (1536)!

    const KvFormat fmt = KvFormat::f16;
    const size_t loc_tb = kv_token_bytes(fmt, 8u, 256u);
    const size_t glob_tb = kv_token_bytes(fmt, 2u, 512u);

    std::vector<int32_t> h_pt(2 * PT_STRIDE, 0);
    for (uint32_t pg = 0; pg < GLOB_PAGES; ++pg) h_pt[SESS * PT_STRIDE + pg] = int32_t((pg * 7u + 5u) % GLOB_PAGES);
    DevBuf<int32_t> d_pt(h_pt.size());
    d_pt.upload(h_pt);

    std::vector<uint8_t> is_glob(NUM_LAYERS, 0);
    std::vector<void*> lk(NUM_LAYERS), lv(NUM_LAYERS);
    std::vector<std::unique_ptr<DevBuf<uint8_t>>> dk_bufs, dv_bufs;
    std::vector<std::vector<uint8_t>> hk_ref(NUM_LAYERS), hv_ref(NUM_LAYERS);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        is_glob[l] = (l % 6 == 5) ? 1u : 0u;
        const size_t bytes = is_glob[l] ? (size_t(GLOB_CAP) * glob_tb) : (size_t(LOC_CAP) * loc_tb);
        hk_ref[l].resize(bytes, 0);
        hv_ref[l].resize(bytes, 0);
        // Seed slots around POS0..POS0+7 with unique patterns
        const size_t tb = is_glob[l] ? glob_tb : loc_tb;
        for (uint32_t off = 0; off < 8u; ++off) {
            const uint32_t p = POS0 + off;
            const uint32_t slot = is_glob[l]
                ? ((uint32_t(h_pt[SESS * PT_STRIDE + (p >> kKvPageShift)]) << kKvPageShift) | (p & kKvPageMask))
                : (p % LOC_CAP);
            for (size_t i = 0; i < tb; ++i) {
                hk_ref[l][size_t(slot) * tb + i] = uint8_t((off * 31u + uint32_t(l) * 7u + uint32_t(i)) & 0xFFu);
                hv_ref[l][size_t(slot) * tb + i] = uint8_t((off * 53u + uint32_t(l) * 11u + uint32_t(i) + 13u) & 0xFFu);
            }
        }
        dk_bufs.push_back(std::make_unique<DevBuf<uint8_t>>(bytes));
        dv_bufs.push_back(std::make_unique<DevBuf<uint8_t>>(bytes));
        dk_bufs.back()->upload(hk_ref[l]);
        dv_bufs.back()->upload(hv_ref[l]);
        lk[l] = dk_bufs.back()->ptr;
        lv[l] = dv_bufs.back()->ptr;
    }

    // Overlapping sequential moves (7 moves): e.g., accepted path offsets {2,3,4,5,6,7} -> {1,2,3,4,5,6} plus 7->0
    const uint32_t src_off[7] = {2, 3, 4, 5, 6, 7, 1};
    const uint32_t dst_off[7] = {1, 2, 3, 4, 5, 6, 0};

    compact_kv_slots_26b(lk.data(), lv.data(), is_glob.data(), NUM_LAYERS, fmt, fmt,
                         LOC_CAP, GLOB_CAP, d_pt.ptr, PT_STRIDE, SESS,
                         POS0, src_off, dst_off, 7, nullptr);
    hip_ok(hipDeviceSynchronize(), "compact_kv_slots_26b");

    double mismatch = 0.0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        const size_t tb = is_glob[l] ? glob_tb : loc_tb;
        for (int m = 0; m < 7; ++m) {
            const uint32_t sp = POS0 + src_off[m], dp = POS0 + dst_off[m];
            const uint32_t ss = is_glob[l]
                ? ((uint32_t(h_pt[SESS * PT_STRIDE + (sp >> kKvPageShift)]) << kKvPageShift) | (sp & kKvPageMask))
                : (sp % LOC_CAP);
            const uint32_t ds = is_glob[l]
                ? ((uint32_t(h_pt[SESS * PT_STRIDE + (dp >> kKvPageShift)]) << kKvPageShift) | (dp & kKvPageMask))
                : (dp % LOC_CAP);
            std::memcpy(hk_ref[l].data() + size_t(ds) * tb, hk_ref[l].data() + size_t(ss) * tb, tb);
            std::memcpy(hv_ref[l].data() + size_t(ds) * tb, hv_ref[l].data() + size_t(ss) * tb, tb);
        }
        auto gk = dk_bufs[l]->download();
        auto gv = dv_bufs[l]->download();
        if (gk != hk_ref[l] || gv != hv_ref[l]) mismatch = 1.0;
    }
    check_tol("T6 compact_kv_slots_26b 30L dual ring+paged 7-move", mismatch, 0.0);
}

// ============================================================================
// Test 7: SpineTree8 GPU State Machine (Linear spine invariant, masks, min_prob, h routing, bad)
// ============================================================================
struct alignas(16) TestTop2Prob26B {
    int32_t id0 = -1, id1 = -1;
    float p0 = 0.0f, p1 = 0.0f;
    float l0 = 0.0f, l1 = 0.0f;
    uint32_t bad = 0, _pad = 0;
};

void test_spine_tree8() {
    constexpr int H = 2816;
    DevBuf<SpineTree8State26B> d_st(1);
    DevBuf<TestTop2Prob26B> d_t0(1), d_tp(2);
    DevBuf<float> d_h0(H), d_hout(2 * H), d_hnext(2 * H);

    std::vector<float> h_h0(H, 1.25f), h_hout(2 * H);
    for (int c = 0; c < H; ++c) { h_hout[c] = 10.0f + float(c); h_hout[H + c] = 20.0f + float(c); }
    d_h0.upload(h_h0);
    d_hout.upload(h_hout);

    // 7A: Full 5-depth SpineTree8 with high branch probs -> exact 8 nodes + K=5 linear spine!
    {
        const uint32_t root = 100, pos0 = 500;
        d_t0.upload({TestTop2Prob26B{101, 201, 0.65f, 0.25f, -0.43f, -1.39f, 0u, 0u}});
        mtp_spine_tree8_init_26b(d_st.ptr, d_t0.ptr, root, pos0, 0.10f, d_h0.ptr, d_hnext.ptr, H, nullptr);

        // Depth 1: slot0=101, slot1=201 -> pick spine 102 + branch from slot1 (202, p0=0.70 > 0.15)
        d_tp.upload({
            TestTop2Prob26B{102, 302, 0.75f, 0.15f, -0.29f, -1.90f, 0u, 0u},
            TestTop2Prob26B{202, 203, 0.70f, 0.20f, -0.36f, -1.61f, 0u, 0u}
        });
        mtp_spine_tree8_step_26b(d_st.ptr, d_tp.ptr, 1, false, d_hout.ptr, d_hnext.ptr, H, nullptr);
        hip_ok(hipDeviceSynchronize(), "spine8 d1");
        auto st1 = d_st.download()[0];
        auto hn1 = d_hnext.download();
        // After d1, 5 nodes exist (0,1,2,3,4) and 3 future spine depths remain -> active_batch drops to 1
        check_cond("T7A SpineTree8 d1 node_count==5 & active_batch==1", st1.node_count == 5u && st1.active_batch == 1u);
        check_cond("T7A SpineTree8 d1 branch parent==2 (slot1)", st1.parent[4] == 2 && st1.tokens[4] == 202u);
        check_cond("T7A SpineTree8 d1 h_next[0] from slot0", hn1[0] == 10.0f && hn1[H - 1] == 10.0f + float(H - 1));

        // Depths 2, 3, 4: complete K=5 spine (tokens 103, 104, 105)
        for (int depth = 2; depth <= 4; ++depth) {
            d_tp.upload({
                TestTop2Prob26B{101 + depth, 400 + depth, 0.80f, 0.15f, -0.22f, -1.90f, 0u, 0u},
                TestTop2Prob26B{999, 998, 0.50f, 0.40f, -0.69f, -0.92f, 1u, 0u} // must NOT be read when active_batch==1!
            });
            mtp_spine_tree8_step_26b(d_st.ptr, d_tp.ptr, depth, depth == 4, d_hout.ptr, d_hnext.ptr, H, nullptr);
        }
        hip_ok(hipDeviceSynchronize(), "spine8 d2..4");
        auto st = d_st.download()[0];

        bool ok = (st.node_count == 8u) && (st.any_bad == 0u) && (st.pos0 == pos0);
        // Verify exact linear spine: 0(100) -> 1(101) -> 3(102) -> 5(103) -> 6(104) -> 7(105)
        const int spine_idx[6] = {0, 1, 3, 5, 6, 7};
        uint16_t expected_mask = 0u;
        for (int k = 0; k < 6; ++k) {
            const int idx = spine_idx[k];
            expected_mask = static_cast<uint16_t>(expected_mask | (1u << idx));
            ok = ok && (st.tokens[idx] == root + uint32_t(k));
            ok = ok && (st.positions[idx] == pos0 + uint32_t(k));
            ok = ok && (st.tree_mask[idx] == expected_mask);
            ok = ok && (st.parent[idx] == (k == 0 ? -1 : spine_idx[k - 1]));
        }
        // Verify side branch 0 -> 2(201) -> 4(202)
        ok = ok && (st.tree_mask[2] == ((1u << 0) | (1u << 2)));
        ok = ok && (st.tree_mask[4] == ((1u << 0) | (1u << 2) | (1u << 4)));
        check_cond("T7A SpineTree8 full 8-node K=5 spine + masks + slot1 ignore", ok);
    }

    // 7B: High branch_min_prob=0.99 -> pure Linear K=5 (6 nodes)
    {
        d_t0.upload({TestTop2Prob26B{11, 21, 0.70f, 0.25f, -0.35f, -1.38f, 0u, 0u}});
        mtp_spine_tree8_init_26b(d_st.ptr, d_t0.ptr, 10, 200, 0.99f, d_h0.ptr, d_hnext.ptr, H, nullptr);
        for (int depth = 1; depth <= 4; ++depth) {
            d_tp.upload({TestTop2Prob26B{11 + depth, 30 + depth, 0.80f, 0.15f, -0.22f, -1.90f, 0u, 0u}, {}});
            mtp_spine_tree8_step_26b(d_st.ptr, d_tp.ptr, depth, depth == 4, d_hout.ptr, d_hnext.ptr, H, nullptr);
        }
        hip_ok(hipDeviceSynchronize(), "spine8 pure linear");
        auto st = d_st.download()[0];
        check_cond("T7B SpineTree8 min_prob=0.99 -> pure Linear K=5 (6 nodes)",
                   st.node_count == 6u && st.any_bad == 0u && st.active_batch == 1u);
    }

    // 7C: Delayed branching (d0 no branch, d1 & d2 branch) + h_next[1] routing + bad flag
    {
        d_t0.upload({TestTop2Prob26B{51, 61, 0.95f, 0.04f, -0.05f, -3.22f, 0u, 0u}});
        mtp_spine_tree8_init_26b(d_st.ptr, d_t0.ptr, 50, 300, 0.10f, d_h0.ptr, d_hnext.ptr, H, nullptr);
        // d1: adds spine 52 (idx 2) + branch 62 (idx 3, from slot0) -> node_count=4, active_batch=2!
        d_tp.upload({TestTop2Prob26B{52, 62, 0.60f, 0.30f, -0.51f, -1.20f, 0u, 0u}, {}});
        mtp_spine_tree8_step_26b(d_st.ptr, d_tp.ptr, 1, false, d_hout.ptr, d_hnext.ptr, H, nullptr);
        hip_ok(hipDeviceSynchronize(), "spine8 delayed d1");
        auto st1 = d_st.download()[0];
        check_cond("T7C SpineTree8 delayed d1 node_count==4 & active_batch==2",
                   st1.node_count == 4u && st1.active_batch == 2u && st1.parent[3] == 1);

        // d2: slot1 bad -> sets any_bad=1 cleanly
        d_tp.upload({
            TestTop2Prob26B{53, 63, 0.65f, 0.25f, -0.43f, -1.39f, 0u, 0u},
            TestTop2Prob26B{-1, -1, 0.0f, 0.0f, 0.0f, 0.0f, 1u, 0u}
        });
        mtp_spine_tree8_step_26b(d_st.ptr, d_tp.ptr, 2, false, d_hout.ptr, d_hnext.ptr, H, nullptr);
        hip_ok(hipDeviceSynchronize(), "spine8 bad flag");
        auto st2 = d_st.download()[0];
        check_cond("T7C SpineTree8 bad flag propagation", st2.any_bad == 1u && st2.node_count == 6u);
    }
}

// ============================================================================
// Microbenchmark Mode (--bench): 5-trial medians for 25L Local & 5L Global @15K
// ============================================================================
double measure_median_ms(int trials, int iters, hipStream_t stream, auto&& fn) {
    // Warmup
    for (int w = 0; w < 3; ++w) fn();
    hip_ok(hipStreamSynchronize(stream), "bench warmup");

    hipEvent_t e0{}, e1{};
    hip_ok(hipEventCreate(&e0), "eventCreate");
    hip_ok(hipEventCreate(&e1), "eventCreate");
    std::vector<double> ms_list;
    for (int t = 0; t < trials; ++t) {
        hip_ok(hipEventRecord(e0, stream), "eventRecord");
        for (int i = 0; i < iters; ++i) fn();
        hip_ok(hipEventRecord(e1, stream), "eventRecord");
        hip_ok(hipEventSynchronize(e1), "eventSync");
        float ms = 0.0f;
        hip_ok(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        ms_list.push_back(double(ms) / double(iters));
    }
    hip_ok(hipEventDestroy(e0), "eventDestroy");
    hip_ok(hipEventDestroy(e1), "eventDestroy");
    std::sort(ms_list.begin(), ms_list.end());
    return ms_list[ms_list.size() / 2];
}

void run_bench() {
    const auto arch = g4::gpu::query_gpu_arch(-1);
    std::printf("\n=== Gemma 4 26B Verify Attention Microbenchmarks (%s, 5-trial medians) ===\n",
                arch.gcn_arch_name);

    hipStream_t stream = nullptr;
    const int batches[5] = {1, 2, 5, 6, 8};

    // 1. 25L Local SWA (D=256, QH=16, KVH=8, W=1024, ring=true, cap=1535)
    for (KvFormat fmt : {KvFormat::f16, KvFormat::q8_0}) {
        const uint32_t cap = 1535;
        const size_t layer_b = size_t(cap) * kv_token_bytes(fmt, 8u, 256u);
        // Use 25 distinct layer buffers so MALL/L2 is realistically cold across 25 layers!
        DevBuf<uint8_t> d_ck(25 * layer_b), d_cv(25 * layer_b);
        d_ck.zero(); d_cv.zero();
        DevBuf<float> d_q(8 * 16 * 256), d_out(8 * 16 * 256);
        d_q.zero(); d_out.zero();
        DevBuf<uint32_t> d_pos(8);
        d_pos.upload({1400, 1401, 1402, 1403, 1404, 1405, 1406, 1407});

        for (int B : batches) {
            Attn26BParams p{};
            p.batch = B; p.query_heads = 16; p.kv_heads = 8; p.head_dim = 256;
            p.capacity = cap; p.position_upper_bound = 1408; p.window = 1024; p.ring = true;
            const size_t ws_b = verify_attn_26b_ws_bytes(p);
            DevBuf<uint8_t> d_ws(ws_b);
            const double ms = measure_median_ms(5, 10, stream, [&]() {
                for (int l = 0; l < 25; ++l) {
                    verify_attn_local_26b(d_q.ptr, d_ck.ptr + size_t(l) * layer_b,
                                          d_cv.ptr + size_t(l) * layer_b, fmt, fmt,
                                          d_pos.ptr, d_out.ptr, d_ws.ptr, ws_b, p, stream);
                }
            });
            const double kv_mb = 25.0 * 1024.0 * 2.0 * double(kv_token_bytes(fmt, 8u, 256u)) / 1e6;
            std::printf("25L Local %-4s B=%d splits=%2d : %6.3f ms  (eff BW = %5.1f GB/s)\n",
                        kv_format_name(fmt), B, verify_attn_26b_splits(p), ms, kv_mb / ms);
        }
    }

    // 2. 5L Global Dual-KV @15K (D=512, QH=16, KVH=2, P=15000, paged & linear)
    for (KvFormat fmt : {KvFormat::f16, KvFormat::q8_0}) {
        const uint32_t P = 15000;
        const uint32_t pages = kv_pages_for_tokens(P + 16);
        const uint32_t cap = pages * kKvPageTokens;
        const size_t layer_b = size_t(cap) * kv_token_bytes(fmt, 2u, 512u);
        DevBuf<uint8_t> d_ck(5 * layer_b), d_cv(5 * layer_b);
        d_ck.zero(); d_cv.zero();
        DevBuf<float> d_q(8 * 16 * 512), d_out(8 * 16 * 512);
        d_q.zero(); d_out.zero();
        DevBuf<uint32_t> d_pos(8);
        d_pos.upload({P, P + 1, P + 2, P + 3, P + 4, P + 5, P + 6, P + 7});
        std::vector<int32_t> h_pt(pages);
        std::iota(h_pt.begin(), h_pt.end(), 0);
        DevBuf<int32_t> d_pt(pages);
        d_pt.upload(h_pt);

        for (int B : batches) {
            Attn26BParams p{};
            p.batch = B; p.query_heads = 16; p.kv_heads = 2; p.head_dim = 512;
            p.capacity = cap; p.position_upper_bound = P + 8; p.window = 0; p.ring = false;
            p.page_table = d_pt.ptr; p.page_table_stride = pages; p.session = 0;
            const size_t ws_b = verify_attn_26b_ws_bytes(p);
            DevBuf<uint8_t> d_ws(ws_b);
            const double ms = measure_median_ms(5, 10, stream, [&]() {
                for (int l = 0; l < 5; ++l) {
                    verify_attn_global_26b(d_q.ptr, d_ck.ptr + size_t(l) * layer_b,
                                           d_cv.ptr + size_t(l) * layer_b, fmt, fmt,
                                           d_pos.ptr, d_out.ptr, d_ws.ptr, ws_b, p, stream);
                }
            });
            const double kv_mb = 5.0 * double(P) * 2.0 * double(kv_token_bytes(fmt, 2u, 512u)) / 1e6;
            std::printf("5L Global 15K %-4s B=%d splits=%2d : %6.3f ms  (eff BW = %5.1f GB/s)\n",
                        kv_format_name(fmt), B, verify_attn_26b_splits(p), ms, kv_mb / ms);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }

    const auto arch = g4::gpu::query_gpu_arch(-1);
    std::printf("Running gemma4_26b_verify_attn_test on %s (wmma_arch=%d)\n",
                arch.gcn_arch_name, int(arch.wmma_arch));

    test_rope_and_mtp_q();
    test_qkv_kvstore();
    test_verify_attn_local();
    test_verify_attn_global();
    test_fused_norms_and_embed();
    test_compact_kv_slots();
    test_spine_tree8();

    if (do_bench && g_failures == 0) {
        run_bench();
    }

    if (g_failures > 0) {
        std::fprintf(stderr, "FAILED with %d errors.\n", g_failures);
        return 1;
    }
    std::printf("ALL gemma4_26b_verify_attn tests PASSED!\n");
    return 0;
}
