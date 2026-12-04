// Unit, exactness, and quantization-quality test for the standalone Qwen4-35B-A3B
// Opt-In 256-Dim FWHT Hadamard Rotation + 64-Token Paged BMS KV Transform Library.
//
// Modes:
//   --cpu-only : Runs strictly on CPU (zero HIP runtime calls). Validates:
//                  1) Opt-in configuration defaults and metadata sizing.
//                  2) Exact H_256 orthogonality, involutivity, symmetry, and
//                     inner-product preservation.
//                  3) Page-level algebraic BMS + Hadamard restoration exactness
//                     (bias_p + W_p * mu_v) vs naive per-token restoration and
//                     FP16 exactness theorem across sealed + unsealed pages.
//                  4) Realistic Qwen4 partial-RoPE (64/256) outlier + NoPE
//                     channel-mean A/B benchmark (16 pages x 64 tokens = 1024)
//                     across Q8_0 (K8V8), K8V4, and Q4_0 (K4V4) for
//                     None / Hadamard / Bms / HadamardBms.
//   (default)  : Runs all CPU checks + full GPU kernel parity for
//                fwht_256_wave32 (contiguous & strided), kv_page_seal_bms_kernel
//                (from-f32, from-f16, in-place, decode-if-full),
//                kv_append_unsealed_transform_kernel (prefill & decode), and
//                kv_attn_reference_transform_kernel against CPU references.

#include "qwen4_35b_kv_transform.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace g4;
using namespace g4::qwen4;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

void hip_ok(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        std::cerr << "[FAIL] HIP " << ctx << ": " << hipGetErrorString(e) << "\n";
        std::exit(1);
    }
}

// ============================================================================
// Deterministic PRNG (SplitMix64 + Box-Muller Normal)
// ============================================================================

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    double uniform01() noexcept {
        // Strictly in (0, 1) to stay safe for log().
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    float normal(float mean = 0.0f, float stddev = 1.0f) noexcept {
        const double u1 = uniform01();
        const double u2 = uniform01();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 6.28318530717958647692 * u2;
        return mean + stddev * static_cast<float>(r * std::cos(theta));
    }
};

// Partial IMRoPE on dims 0..63 matching qwen4_35b_attn.hip (pairs (lane, lane + 32)).
void apply_partial_imrope64_cpu(float v[kKvTransformHeadDim], uint32_t pos) noexcept {
    constexpr float kFreqBase = 10000000.0f;
    const float log2_theta_scale = (-2.0f / float(kKvTransformRopeDims)) * std::log2(kFreqBase);
    for (int lane = 0; lane < 32; ++lane) {
        const float theta = float(pos) * std::exp2(float(lane) * log2_theta_scale);
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = v[lane];
        const float x1 = v[lane + 32];
        v[lane]      = x0 * c - x1 * s;
        v[lane + 32] = x0 * s + x1 * c;
    }
}

// ============================================================================
// CPU Reference Simulation of Paged KV + BMS + FWHT + Attention
// ============================================================================

struct CpuKvState {
    KvTransformMode mode{};
    uint32_t num_kv_heads = kKvTransformNumKvHeads;
    uint32_t max_phys_pages = 0;
    std::vector<int32_t> page_table;
    std::vector<unsigned char> cache_k;
    std::vector<unsigned char> cache_v;
    std::vector<uint16_t> mu_k;
    std::vector<uint16_t> mu_v;
    std::vector<uint8_t> sealed;

    void init(KvTransformMode m, uint32_t n_pages, uint32_t n_kv_heads, std::vector<int32_t> pt) {
        mode = m;
        num_kv_heads = n_kv_heads;
        max_phys_pages = n_pages;
        page_table = std::move(pt);
        const size_t total_slots = size_t(n_pages) * kKvTransformPageTokens;
        cache_k.assign(total_slots * n_kv_heads * kv_head_row_bytes(m.k_fmt, kKvTransformHeadDim), 0);
        cache_v.assign(total_slots * n_kv_heads * kv_head_row_bytes(m.v_fmt, kKvTransformHeadDim), 0);
        mu_k.assign(size_t(n_pages) * n_kv_heads * kKvTransformHeadDim, 0);
        mu_v.assign(size_t(n_pages) * n_kv_heads * kKvTransformHeadDim, 0);
        sealed.assign(size_t(n_pages) * n_kv_heads, 0);
    }

    uint32_t phys_page(uint32_t lp) const noexcept {
        return page_table.empty() ? lp : static_cast<uint32_t>(page_table[lp]);
    }

    unsigned char* k_row(uint32_t slot, uint32_t kh) noexcept {
        const size_t rb = kv_head_row_bytes(mode.k_fmt, kKvTransformHeadDim);
        return cache_k.data() + (size_t(slot) * num_kv_heads + kh) * rb;
    }
    const unsigned char* k_row(uint32_t slot, uint32_t kh) const noexcept {
        const size_t rb = kv_head_row_bytes(mode.k_fmt, kKvTransformHeadDim);
        return cache_k.data() + (size_t(slot) * num_kv_heads + kh) * rb;
    }
    unsigned char* v_row(uint32_t slot, uint32_t kh) noexcept {
        const size_t rb = kv_head_row_bytes(mode.v_fmt, kKvTransformHeadDim);
        return cache_v.data() + (size_t(slot) * num_kv_heads + kh) * rb;
    }
    const unsigned char* v_row(uint32_t slot, uint32_t kh) const noexcept {
        const size_t rb = kv_head_row_bytes(mode.v_fmt, kKvTransformHeadDim);
        return cache_v.data() + (size_t(slot) * num_kv_heads + kh) * rb;
    }
};

// Populate CPU KV cache from raw FP32 K/V [seq_len, num_kv_heads, 256]:
// - Complete 64-token pages are sealed (when mode.has_bms() is true).
// - Trailing < 64-token partial page is appended unsealed (sealed = 0).
void cpu_populate_kv_cache(
    const std::vector<float>& k_raw,
    const std::vector<float>& v_raw,
    uint32_t seq_len,
    CpuKvState& st) {
    const uint32_t full_pages = seq_len >> kKvTransformPageShift;
    const uint32_t tail_start = full_pages << kKvTransformPageShift;
    const uint32_t nkh = st.num_kv_heads;

    // 1. Seal all complete 64-token pages.
    for (uint32_t lp = 0u; lp < full_pages; ++lp) {
        const uint32_t pp = st.phys_page(lp);
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            std::array<std::array<float, kKvTransformHeadDim>, kKvTransformPageTokens> kt{};
            std::array<std::array<float, kKvTransformHeadDim>, kKvTransformPageTokens> vt{};
            std::array<double, kKvTransformHeadDim> sum_k{};
            std::array<double, kKvTransformHeadDim> sum_v{};
            sum_k.fill(0.0);
            sum_v.fill(0.0);

            for (uint32_t j = 0u; j < kKvTransformPageTokens; ++j) {
                const uint32_t pos = (lp << kKvTransformPageShift) + j;
                const size_t off = (size_t(pos) * nkh + kh) * kKvTransformHeadDim;
                std::memcpy(kt[j].data(), k_raw.data() + off, kKvTransformHeadDim * sizeof(float));
                std::memcpy(vt[j].data(), v_raw.data() + off, kKvTransformHeadDim * sizeof(float));
                if (st.mode.has_hadamard()) {
                    fwht_256_cpu(kt[j].data());
                    fwht_256_cpu(vt[j].data());
                }
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    sum_k[d] += kt[j][d];
                    sum_v[d] += vt[j][d];
                }
            }

            const size_t meta_idx = size_t(pp) * nkh + kh;
            std::array<float, kKvTransformHeadDim> mk{};
            std::array<float, kKvTransformHeadDim> mv{};
            if (st.mode.has_bms()) {
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    const uint16_t hk = kv_host_f32_to_fp16(static_cast<float>(sum_k[d] / 64.0));
                    const uint16_t hv = kv_host_f32_to_fp16(static_cast<float>(sum_v[d] / 64.0));
                    st.mu_k[meta_idx * kKvTransformHeadDim + d] = hk;
                    st.mu_v[meta_idx * kKvTransformHeadDim + d] = hv;
                    mk[d] = kv_host_fp16_to_f32(hk);
                    mv[d] = kv_host_fp16_to_f32(hv);
                }
                st.sealed[meta_idx] = 1u;
            } else {
                mk.fill(0.0f);
                mv.fill(0.0f);
                st.sealed[meta_idx] = 0u;
            }

            for (uint32_t j = 0u; j < kKvTransformPageTokens; ++j) {
                if (st.mode.has_bms()) {
                    for (int d = 0; d < kKvTransformHeadDim; ++d) {
                        kt[j][d] -= mk[d];
                        vt[j][d] -= mv[d];
                    }
                }
                const uint32_t slot = (pp << kKvTransformPageShift) | j;
                kv_host_quantize_row_d256(st.mode.k_fmt, kt[j].data(), st.k_row(slot, kh));
                kv_host_quantize_row_d256(st.mode.v_fmt, vt[j].data(), st.v_row(slot, kh));
            }
        }
    }

    // 2. Append trailing unsealed tokens.
    for (uint32_t pos = tail_start; pos < seq_len; ++pos) {
        const uint32_t lp = pos >> kKvTransformPageShift;
        const uint32_t pp = st.phys_page(lp);
        const uint32_t slot = (pp << kKvTransformPageShift) | (pos & kKvTransformPageMask);
        for (uint32_t kh = 0u; kh < nkh; ++kh) {
            const size_t off = (size_t(pos) * nkh + kh) * kKvTransformHeadDim;
            std::array<float, kKvTransformHeadDim> kv{};
            std::array<float, kKvTransformHeadDim> vv{};
            std::memcpy(kv.data(), k_raw.data() + off, kKvTransformHeadDim * sizeof(float));
            std::memcpy(vv.data(), v_raw.data() + off, kKvTransformHeadDim * sizeof(float));
            if (st.mode.has_hadamard()) {
                fwht_256_cpu(kv.data());
                fwht_256_cpu(vv.data());
            }
            kv_host_quantize_row_d256(st.mode.k_fmt, kv.data(), st.k_row(slot, kh));
            kv_host_quantize_row_d256(st.mode.v_fmt, vv.data(), st.v_row(slot, kh));
            st.sealed[size_t(pp) * nkh + kh] = 0u;
        }
    }
}

struct AttnResult {
    std::vector<float> out;   // [num_heads, 256]
    std::vector<double> probs; // [num_heads, seq_len]
};

// Exact FP32 reference attention directly on raw K/V.
AttnResult cpu_attn_fp32_baseline(
    const std::vector<float>& q_in,
    const std::vector<float>& k_raw,
    const std::vector<float>& v_raw,
    uint32_t seq_len,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    float attn_scale) {
    AttnResult res;
    res.out.assign(size_t(num_heads) * kKvTransformHeadDim, 0.0f);
    res.probs.assign(size_t(num_heads) * seq_len, 0.0);
    const uint32_t gqa = num_heads / num_kv_heads;

    for (uint32_t qh = 0u; qh < num_heads; ++qh) {
        const uint32_t kh = qh / gqa;
        const float* qp = q_in.data() + size_t(qh) * kKvTransformHeadDim;
        std::vector<double> scores(seq_len, 0.0);
        double max_s = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const float* kp = k_raw.data() + (size_t(t) * num_kv_heads + kh) * kKvTransformHeadDim;
            double dot = 0.0;
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                dot += double(qp[d]) * double(kp[d]);
            }
            scores[t] = dot * double(attn_scale);
            max_s = std::max(max_s, scores[t]);
        }
        double denom = 0.0;
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double w = std::exp(scores[t] - max_s);
            res.probs[size_t(qh) * seq_len + t] = w;
            denom += w;
        }
        std::array<double, kKvTransformHeadDim> acc{};
        acc.fill(0.0);
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double p = res.probs[size_t(qh) * seq_len + t] / denom;
            res.probs[size_t(qh) * seq_len + t] = p;
            const float* vp = v_raw.data() + (size_t(t) * num_kv_heads + kh) * kKvTransformHeadDim;
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                acc[d] += p * double(vp[d]);
            }
        }
        for (int d = 0; d < kKvTransformHeadDim; ++d) {
            res.out[size_t(qh) * kKvTransformHeadDim + d] = static_cast<float>(acc[d]);
        }
    }
    return res;
}

// Naive per-token restoration (dequantizes delta + mu for every token individually).
AttnResult cpu_attn_naive_restore(
    const std::vector<float>& q_in,
    const CpuKvState& st,
    uint32_t seq_len,
    uint32_t num_heads,
    float attn_scale) {
    AttnResult res;
    res.out.assign(size_t(num_heads) * kKvTransformHeadDim, 0.0f);
    res.probs.assign(size_t(num_heads) * seq_len, 0.0);
    const uint32_t gqa = num_heads / st.num_kv_heads;

    for (uint32_t qh = 0u; qh < num_heads; ++qh) {
        const uint32_t kh = qh / gqa;
        std::array<float, kKvTransformHeadDim> qr{};
        std::memcpy(qr.data(), q_in.data() + size_t(qh) * kKvTransformHeadDim,
                    kKvTransformHeadDim * sizeof(float));
        if (st.mode.has_hadamard()) {
            fwht_256_cpu(qr.data());
        }

        std::vector<double> scores(seq_len, 0.0);
        double max_s = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const uint32_t lp = t >> kKvTransformPageShift;
            const uint32_t pp = st.phys_page(lp);
            const uint32_t slot = (pp << kKvTransformPageShift) | (t & kKvTransformPageMask);
            const size_t meta_idx = size_t(pp) * st.num_kv_heads + kh;
            const bool is_sealed = st.mode.has_bms() && (st.sealed[meta_idx] != 0u);

            std::array<float, kKvTransformHeadDim> k_tok{};
            kv_host_dequantize_row_d256(st.mode.k_fmt, st.k_row(slot, kh), k_tok.data());
            if (is_sealed) {
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    k_tok[d] += kv_host_fp16_to_f32(st.mu_k[meta_idx * kKvTransformHeadDim + d]);
                }
            }
            double dot = 0.0;
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                dot += double(qr[d]) * double(k_tok[d]);
            }
            scores[t] = dot * double(attn_scale);
            max_s = std::max(max_s, scores[t]);
        }

        double denom = 0.0;
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double w = std::exp(scores[t] - max_s);
            res.probs[size_t(qh) * seq_len + t] = w;
            denom += w;
        }

        std::array<float, kKvTransformHeadDim> acc{};
        acc.fill(0.0f);
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double p = res.probs[size_t(qh) * seq_len + t] / denom;
            res.probs[size_t(qh) * seq_len + t] = p;
            const uint32_t lp = t >> kKvTransformPageShift;
            const uint32_t pp = st.phys_page(lp);
            const uint32_t slot = (pp << kKvTransformPageShift) | (t & kKvTransformPageMask);
            const size_t meta_idx = size_t(pp) * st.num_kv_heads + kh;
            const bool is_sealed = st.mode.has_bms() && (st.sealed[meta_idx] != 0u);

            std::array<float, kKvTransformHeadDim> v_tok{};
            kv_host_dequantize_row_d256(st.mode.v_fmt, st.v_row(slot, kh), v_tok.data());
            if (is_sealed) {
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    v_tok[d] += kv_host_fp16_to_f32(st.mu_v[meta_idx * kKvTransformHeadDim + d]);
                }
            }
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                acc[d] += static_cast<float>(p) * v_tok[d];
            }
        }

        if (st.mode.has_hadamard()) {
            fwht_256_cpu(acc.data());
        }
        std::memcpy(res.out.data() + size_t(qh) * kKvTransformHeadDim, acc.data(),
                    kKvTransformHeadDim * sizeof(float));
    }
    return res;
}

// Page-level algebraic restoration (exact CPU twin of kv_attn_reference_transform_kernel):
// - Computes bias_p = dot(q_rot_scaled, mu_k) ONCE per sealed page.
// - Tracks online-softmax-rescaled W_p and applies ONE acc += W_p * mu_v at page end.
// - Applies ONE inverse FWHT at output end.
AttnResult cpu_attn_page_algebraic_restore(
    const std::vector<float>& q_in,
    const CpuKvState& st,
    uint32_t seq_len,
    uint32_t num_heads,
    float attn_scale) {
    AttnResult res;
    res.out.assign(size_t(num_heads) * kKvTransformHeadDim, 0.0f);
    res.probs.assign(size_t(num_heads) * seq_len, 0.0);
    const uint32_t gqa = num_heads / st.num_kv_heads;
    const uint32_t num_pages = kv_pages_for_tokens(seq_len);

    for (uint32_t qh = 0u; qh < num_heads; ++qh) {
        const uint32_t kh = qh / gqa;
        std::array<float, kKvTransformHeadDim> qs{};
        std::memcpy(qs.data(), q_in.data() + size_t(qh) * kKvTransformHeadDim,
                    kKvTransformHeadDim * sizeof(float));
        if (st.mode.has_hadamard()) {
            fwht_256_cpu(qs.data());
        }
        for (int d = 0; d < kKvTransformHeadDim; ++d) {
            qs[d] *= attn_scale;
        }

        float m = -std::numeric_limits<float>::infinity();
        float l = 0.0f;
        std::array<float, kKvTransformHeadDim> acc{};
        acc.fill(0.0f);
        std::vector<double> raw_scores(seq_len, 0.0);

        for (uint32_t lp = 0u; lp < num_pages; ++lp) {
            const uint32_t page_start = lp << kKvTransformPageShift;
            const uint32_t n_tok = std::min(kKvTransformPageTokens, seq_len - page_start);
            const uint32_t pp = st.phys_page(lp);
            const size_t meta_idx = size_t(pp) * st.num_kv_heads + kh;
            const bool is_sealed = st.mode.has_bms() && (st.sealed[meta_idx] != 0u);

            float bias_p = 0.0f;
            if (is_sealed) {
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    const float mk = kv_host_fp16_to_f32(st.mu_k[meta_idx * kKvTransformHeadDim + d]);
                    bias_p += qs[d] * mk;
                }
            }

            float w_page = 0.0f;
            for (uint32_t j = 0u; j < n_tok; ++j) {
                const uint32_t slot = (pp << kKvTransformPageShift) | j;
                std::array<float, kKvTransformHeadDim> dk{};
                kv_host_dequantize_row_d256(st.mode.k_fmt, st.k_row(slot, kh), dk.data());
                float dot = 0.0f;
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    dot += qs[d] * dk[d];
                }
                const float score = bias_p + dot;
                raw_scores[page_start + j] = double(score);

                const float m_new = std::max(m, score);
                const float alpha = (l > 0.0f) ? std::exp(m - m_new) : 0.0f;
                const float p = std::exp(score - m_new);
                m = m_new;
                l = l * alpha + p;
                w_page = w_page * alpha + p;

                std::array<float, kKvTransformHeadDim> dv{};
                kv_host_dequantize_row_d256(st.mode.v_fmt, st.v_row(slot, kh), dv.data());
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    acc[d] = acc[d] * alpha + p * dv[d];
                }
            }

            if (is_sealed) {
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    const float mv = kv_host_fp16_to_f32(st.mu_v[meta_idx * kKvTransformHeadDim + d]);
                    acc[d] += w_page * mv;
                }
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = 0; d < kKvTransformHeadDim; ++d) {
            acc[d] *= inv_l;
        }
        if (st.mode.has_hadamard()) {
            fwht_256_cpu(acc.data());
        }
        std::memcpy(res.out.data() + size_t(qh) * kKvTransformHeadDim, acc.data(),
                    kKvTransformHeadDim * sizeof(float));

        // Exact softmax distribution from algebraic page scores.
        double max_s = -std::numeric_limits<double>::infinity();
        for (uint32_t t = 0u; t < seq_len; ++t) max_s = std::max(max_s, raw_scores[t]);
        double denom = 0.0;
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double w = std::exp(raw_scores[t] - max_s);
            res.probs[size_t(qh) * seq_len + t] = w;
            denom += w;
        }
        for (uint32_t t = 0u; t < seq_len; ++t) {
            res.probs[size_t(qh) * seq_len + t] /= denom;
        }
    }
    return res;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

struct QualityMetrics {
    double mse = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    double mean_kld = 0.0;
};

QualityMetrics compute_quality_metrics(
    const AttnResult& ref,
    const AttnResult& cand,
    uint32_t num_heads,
    uint32_t seq_len) noexcept {
    QualityMetrics m{};
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < ref.out.size(); ++i) {
        const double diff = double(cand.out[i]) - double(ref.out[i]);
        err_sq += diff * diff;
        ref_sq += double(ref.out[i]) * double(ref.out[i]);
        m.max_abs = std::max(m.max_abs, std::fabs(diff));
    }
    m.mse = err_sq / double(ref.out.size());
    m.rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));

    double total_kld = 0.0;
    constexpr double kEps = 1e-15;
    for (uint32_t qh = 0u; qh < num_heads; ++qh) {
        double kld = 0.0;
        for (uint32_t t = 0u; t < seq_len; ++t) {
            const double p = ref.probs[size_t(qh) * seq_len + t];
            const double q = std::max(cand.probs[size_t(qh) * seq_len + t], kEps);
            if (p > kEps) {
                kld += p * std::log(p / q);
            }
        }
        total_kld += std::max(0.0, kld);
    }
    m.mean_kld = total_kld / double(num_heads);
    return m;
}

// ============================================================================
// CPU Test 0: Opt-In Defaults & Metadata Geometry
// ============================================================================

void test_opt_in_config_and_meta() {
    KvTransformMode def{};
    check(def.flags == KvTransformFlags::None, "default KvTransformMode::flags must be None");
    check(def.is_identity(), "default KvTransformMode must be identity");
    check(!def.has_hadamard() && !def.has_bms(), "default flags must have Hadamard=false, Bms=false");
    check(def.k_fmt == KvFormat::f16 && def.v_fmt == KvFormat::f16, "default formats must be f16");

    KvTransformFlags parsed = KvTransformFlags::HadamardBms;
    check(parse_kv_transform_flags("none", parsed) && parsed == KvTransformFlags::None, "parse none");
    check(parse_kv_transform_flags("hadamard", parsed) && parsed == KvTransformFlags::Hadamard, "parse hadamard");
    check(parse_kv_transform_flags("bms", parsed) && parsed == KvTransformFlags::Bms, "parse bms");
    check(parse_kv_transform_flags("hadamard_bms", parsed) && parsed == KvTransformFlags::HadamardBms, "parse hadamard_bms");
    check(!parse_kv_transform_flags("invalid_mode", parsed), "parse invalid rejected");

    check(kv_bms_page_meta_mu_bytes(1, 1) == 512u, "mu_k/mu_v must be 512 B per (page, kv_head)");
    check(kv_bms_page_meta_total_bytes(16, 2) == 16u * 2u * (512u + 512u + 1u), "meta total bytes");

    std::cout << "[PASS] CPU-0: Opt-in KvTransformMode defaults & BMS metadata geometry\n";
}

// ============================================================================
// CPU Test 1: H_256 Orthogonality, Involutivity, Symmetry & Inner Product
// ============================================================================

void test_cpu_fwht_256_orthogonality() {
    Rng rng(0x123456789abcdef0ull);
    float max_unit_inv_err = 0.0f;
    float max_unit_ip_err  = 0.0f;
    float max_unit_norm_err = 0.0f;
    float max_rel_inv_err  = 0.0f;
    float max_rel_ip_err   = 0.0f;

    // 1) Unit-scale vectors: strict absolute tolerances (< 1e-6 inv, < 1e-5 inner product).
    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, kKvTransformHeadDim> x{}, y{}, hx{}, hy{}, hhx{};
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            x[i] = rng.normal(0.0f, 0.25f);
            y[i] = rng.normal(0.0f, 0.25f);
        }
        hx = x;
        hy = y;
        fwht_256_cpu(hx.data());
        fwht_256_cpu(hy.data());
        hhx = hx;
        fwht_256_cpu(hhx.data());

        double ip_orig = 0.0, ip_rot = 0.0, n_orig = 0.0, n_rot = 0.0;
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            max_unit_inv_err = std::max(max_unit_inv_err, std::fabs(hhx[i] - x[i]));
            ip_orig += double(x[i]) * double(y[i]);
            ip_rot  += double(hx[i]) * double(hy[i]);
            n_orig  += double(x[i]) * double(x[i]);
            n_rot   += double(hx[i]) * double(hx[i]);
        }
        max_unit_ip_err = std::max(max_unit_ip_err, static_cast<float>(std::fabs(ip_rot - ip_orig)));
        max_unit_norm_err = std::max(max_unit_norm_err, static_cast<float>(std::fabs(std::sqrt(n_rot) - std::sqrt(n_orig))));
    }

    // 2) Heavy-outlier vectors: relative tolerances (< 1e-6 inv, < 1e-5 inner product).
    for (int trial = 0; trial < 100; ++trial) {
        std::array<float, kKvTransformHeadDim> x{}, y{}, hx{}, hy{}, hhx{};
        float x_inf = 1.0f;
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            x[i] = rng.normal(0.0f, 2.5f);
            y[i] = rng.normal(0.0f, 2.5f);
            if ((i & 31) == 7) x[i] += 35.0f;
            x_inf = std::max(x_inf, std::fabs(x[i]));
        }
        hx = x;
        hy = y;
        fwht_256_cpu(hx.data());
        fwht_256_cpu(hy.data());
        hhx = hx;
        fwht_256_cpu(hhx.data());

        double ip_orig = 0.0, ip_rot = 0.0, nx = 0.0, ny = 0.0;
        for (int i = 0; i < kKvTransformHeadDim; ++i) {
            max_rel_inv_err = std::max(max_rel_inv_err, std::fabs(hhx[i] - x[i]) / x_inf);
            ip_orig += double(x[i]) * double(y[i]);
            ip_rot  += double(hx[i]) * double(hy[i]);
            nx += double(x[i]) * double(x[i]);
            ny += double(y[i]) * double(y[i]);
        }
        const double denom = std::max(1.0, std::sqrt(nx * ny));
        max_rel_ip_err = std::max(max_rel_ip_err, static_cast<float>(std::fabs(ip_rot - ip_orig) / denom));
    }

    // 3) Symmetry H_ij == H_ji on unit basis vectors.
    std::array<float, kKvTransformHeadDim> ei{}, ej{};
    float max_sym_err = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int idx_i = i * 7;
        const int idx_j = 255 - i * 5;
        ei.fill(0.0f); ei[idx_i] = 1.0f;
        ej.fill(0.0f); ej[idx_j] = 1.0f;
        fwht_256_cpu(ei.data());
        fwht_256_cpu(ej.data());
        max_sym_err = std::max(max_sym_err, std::fabs(ei[idx_j] - ej[idx_i]));
    }

    check(max_unit_inv_err < 1e-6f,
          "||H(H(x)) - x||_inf exceeded 1e-6 on unit vectors: " + std::to_string(max_unit_inv_err));
    check(max_unit_ip_err < 1e-5f,
          "|<Hx,Hy> - <x,y>| exceeded 1e-5 on unit vectors: " + std::to_string(max_unit_ip_err));
    check(max_unit_norm_err < 1e-5f,
          "norm preservation error: " + std::to_string(max_unit_norm_err));
    check(max_rel_inv_err < 1e-6f,
          "relative ||H(H(x)) - x||_inf exceeded 1e-6 on outlier vectors: " + std::to_string(max_rel_inv_err));
    check(max_rel_ip_err < 1e-5f,
          "relative |<Hx,Hy> - <x,y>| exceeded 1e-5 on outlier vectors: " + std::to_string(max_rel_ip_err));
    check(max_sym_err == 0.0f, "H_256 must be symmetric");

    std::cout << "[PASS] CPU-1: H_256 orthogonality (unit_inv_err=" << max_unit_inv_err
              << ", unit_ip_err=" << max_unit_ip_err
              << ", outlier_rel_inv=" << max_rel_inv_err
              << ", norm_err=" << max_unit_norm_err << ")\n";
}

// ============================================================================
// CPU Test 2: Page-Level Algebraic Restoration Exactness & FP16 Exactness
// ============================================================================

void test_cpu_algebraic_restoration_and_f16_exactness() {
    constexpr uint32_t kSeqLen = 213u; // 3 full sealed pages (192) + 21 unsealed tail tokens
    constexpr uint32_t kPages = kv_pages_for_tokens(kSeqLen); // 4
    constexpr uint32_t kNumHeads = kKvTransformNumHeads;
    constexpr uint32_t kNumKvHeads = kKvTransformNumKvHeads;

    Rng rng(0xfeedfacecafe0001ull);
    std::vector<float> q(size_t(kNumHeads) * kKvTransformHeadDim);
    std::vector<float> k(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim);
    std::vector<float> v(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim);
    for (float& x : q) x = rng.normal(0.0f, 0.8f);
    for (uint32_t t = 0u; t < kSeqLen; ++t) {
        for (uint32_t kh = 0u; kh < kNumKvHeads; ++kh) {
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                const float dc = (d >= 64) ? (2.0f * std::sin(float(d) * 0.17f + float(kh))) : 0.0f;
                k[(size_t(t) * kNumKvHeads + kh) * kKvTransformHeadDim + d] = dc + rng.normal(0.0f, 0.7f);
                v[(size_t(t) * kNumKvHeads + kh) * kKvTransformHeadDim + d] = 1.5f * std::cos(float(d) * 0.11f) + rng.normal(0.0f, 0.6f);
            }
        }
    }

    // Non-trivial permuted physical page table.
    const std::vector<int32_t> pt = {3, 1, 0, 2};

    const AttnResult fp32_base = cpu_attn_fp32_baseline(
        q, k, v, kSeqLen, kNumHeads, kNumKvHeads, kKvTransformAttnScale);

    const KvTransformFlags all_flags[4] = {
        KvTransformFlags::None,
        KvTransformFlags::Hadamard,
        KvTransformFlags::Bms,
        KvTransformFlags::HadamardBms,
    };

    // 2A: Exact algebraic equivalence (page-level bias_p + W_p * mu_v vs naive per-token restoration)
    //     in FP32, F16, Q8_0, K8V4, and Q4_0!
    const std::array<std::pair<KvFormat, KvFormat>, 5> fmt_pairs = {{
        {KvFormat::f32,  KvFormat::f32},
        {KvFormat::f16,  KvFormat::f16},
        {KvFormat::q8_0, KvFormat::q8_0},
        {KvFormat::q8_0, KvFormat::q4_0},
        {KvFormat::q4_0, KvFormat::q4_0},
    }};

    float worst_alg_vs_naive = 0.0f;
    float worst_f16_vs_fp32  = 0.0f;

    for (const auto& fp : fmt_pairs) {
        for (KvTransformFlags fl : all_flags) {
            CpuKvState st;
            st.init(KvTransformMode{fl, fp.first, fp.second}, kPages, kNumKvHeads, pt);
            cpu_populate_kv_cache(k, v, kSeqLen, st);

            const AttnResult naive = cpu_attn_naive_restore(q, st, kSeqLen, kNumHeads, kKvTransformAttnScale);
            const AttnResult page  = cpu_attn_page_algebraic_restore(q, st, kSeqLen, kNumHeads, kKvTransformAttnScale);
            const float diff_alg = max_abs_diff(naive.out, page.out);
            worst_alg_vs_naive = std::max(worst_alg_vs_naive, diff_alg);
            check(diff_alg < 1e-5f,
                  std::string("Page-level algebraic restoration differed from naive for ") +
                  kv_format_name(fp.first) + "/" + kv_format_name(fp.second) + " " +
                  kv_transform_flags_name(fl) + ": " + std::to_string(diff_alg));

            if (fp.first == KvFormat::f16 && fp.second == KvFormat::f16) {
                const float diff_base = max_abs_diff(fp32_base.out, page.out);
                worst_f16_vs_fp32 = std::max(worst_f16_vs_fp32, diff_base);
                check(diff_base < 2e-3f,
                      std::string("F16 exactness theorem violated for ") +
                      kv_transform_flags_name(fl) + ": " + std::to_string(diff_base));
            }
        }
    }

    std::cout << "[PASS] CPU-2: Algebraic restoration exactness (max_alg_vs_naive="
              << worst_alg_vs_naive << ", max_f16_vs_fp32=" << worst_f16_vs_fp32 << ")\n";
}

// ============================================================================
// CPU Test 3: Realistic Qwen4 Partial-RoPE (64/256) Outlier + NoPE Mean A/B
// ============================================================================

void test_cpu_qwen4_realistic_quant_ab() {
    constexpr uint32_t kNumPages   = 16u;
    constexpr uint32_t kSeqLen     = kNumPages * kKvTransformPageTokens; // 1024 tokens
    constexpr uint32_t kNumHeads   = kKvTransformNumHeads;               // 16
    constexpr uint32_t kNumKvHeads = kKvTransformNumKvHeads;             // 2

    Rng rng(0x20261204deadbeefull);

    // Synthesize realistic Qwen4-35B-A3B full-attention K, V, Q:
    //   - K dims 0..63: partial IMRoPE-rotated (with channel outliers before RoPE)
    //   - K dims 64..255 (NoPE): strong persistent per-channel DC bias (varying smoothly
    //     across pages) + massive outlier channels (e.g., 10x-20x typical std),
    //     reflecting observed Transformer / Qwen4 NoPE K/V distributions.
    //   - V dims 0..255: strong per-channel DC bias + heavy-tailed channel outliers
    //     + per-token semantic signal.
    std::vector<float> k_chan_dc(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.0f);
    std::vector<float> v_chan_dc(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.0f);
    std::vector<float> k_chan_std(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.35f);
    std::vector<float> v_chan_std(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.30f);

    for (uint32_t kh = 0u; kh < kNumKvHeads; ++kh) {
        for (int d = 0; d < kKvTransformHeadDim; ++d) {
            const size_t idx = size_t(kh) * kKvTransformHeadDim + d;
            // Persistent channel DC bias: very strong in NoPE K (64..255) and across V.
            if (d >= kKvTransformRopeDims) {
                k_chan_dc[idx] = rng.normal(0.0f, 1.8f);
                // Sparse massive NoPE outlier channels (~2 per 32-element quant block).
                if ((d % 32) == 3 || (d % 32) == 19) {
                    k_chan_dc[idx] = ((d & 1) ? 1.0f : -1.0f) * (10.0f + std::fabs(rng.normal(0.0f, 3.0f)));
                    k_chan_std[idx] = 0.8f;
                }
            } else {
                // Pre-RoPE channel offsets + occasional RoPE-band outlier.
                k_chan_dc[idx] = rng.normal(0.0f, 0.6f);
                if ((d % 16) == 5) {
                    k_chan_std[idx] = 2.8f;
                }
            }

            v_chan_dc[idx] = rng.normal(0.0f, 1.4f);
            if ((d % 32) == 7 || (d % 32) == 23) {
                v_chan_dc[idx] = ((d & 2) ? 1.0f : -1.0f) * (9.5f + std::fabs(rng.normal(0.0f, 2.5f)));
                v_chan_std[idx] = 0.7f;
            } else if ((d % 32) == 13) {
                // Heavy zero-mean dynamic outlier channel in V (tests Hadamard spreading!).
                v_chan_std[idx] = 3.2f;
            }
        }
    }

    std::vector<float> k_raw(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim, 0.0f);
    std::vector<float> v_raw(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim, 0.0f);

    for (uint32_t p = 0u; p < kNumPages; ++p) {
        // Mild page-local semantic drift (captures why 64-token page BMS beats static global mean).
        std::vector<float> page_drift_k(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.0f);
        std::vector<float> page_drift_v(size_t(kNumKvHeads) * kKvTransformHeadDim, 0.0f);
        for (size_t i = 0; i < page_drift_k.size(); ++i) {
            page_drift_k[i] = rng.normal(0.0f, 0.45f);
            page_drift_v[i] = rng.normal(0.0f, 0.40f);
        }

        for (uint32_t j = 0u; j < kKvTransformPageTokens; ++j) {
            const uint32_t pos = p * kKvTransformPageTokens + j;
            for (uint32_t kh = 0u; kh < kNumKvHeads; ++kh) {
                float* kp = k_raw.data() + (size_t(pos) * kNumKvHeads + kh) * kKvTransformHeadDim;
                float* vp = v_raw.data() + (size_t(pos) * kNumKvHeads + kh) * kKvTransformHeadDim;
                for (int d = 0; d < kKvTransformHeadDim; ++d) {
                    const size_t idx = size_t(kh) * kKvTransformHeadDim + d;
                    kp[d] = k_chan_dc[idx] + page_drift_k[idx] + rng.normal(0.0f, k_chan_std[idx]);
                    vp[d] = v_chan_dc[idx] + page_drift_v[idx] + rng.normal(0.0f, v_chan_std[idx]);
                }
                apply_partial_imrope64_cpu(kp, pos);
            }
        }
    }

    // Generate realistic queries aligned with late-context decode position (pos = kSeqLen).
    std::vector<float> q_raw(size_t(kNumHeads) * kKvTransformHeadDim, 0.0f);
    for (uint32_t qh = 0u; qh < kNumHeads; ++qh) {
        float* qp = q_raw.data() + size_t(qh) * kKvTransformHeadDim;
        for (int d = 0; d < kKvTransformHeadDim; ++d) {
            qp[d] = rng.normal(0.0f, 0.45f);
        }
        apply_partial_imrope64_cpu(qp, kSeqLen);
    }

    const AttnResult fp32_ref = cpu_attn_fp32_baseline(
        q_raw, k_raw, v_raw, kSeqLen, kNumHeads, kNumKvHeads, kKvTransformAttnScale);

    struct QuantSuite {
        const char* name;
        KvFormat k_fmt;
        KvFormat v_fmt;
    };
    const QuantSuite suites[3] = {
        {"Q8_0 (K8V8)", KvFormat::q8_0, KvFormat::q8_0},
        {"K8V4 (K8V4)", KvFormat::q8_0, KvFormat::q4_0},
        {"Q4_0 (K4V4)", KvFormat::q4_0, KvFormat::q4_0},
    };
    const KvTransformFlags flags[4] = {
        KvTransformFlags::None,
        KvTransformFlags::Hadamard,
        KvTransformFlags::Bms,
        KvTransformFlags::HadamardBms,
    };

    std::cout << "\n=== CPU-3: Realistic Qwen4 Partial-RoPE (64/256) Outlier + NoPE Mean A/B (1024 tok, 16x64 pages) ===\n";
    std::cout << std::left << std::setw(13) << "Quant"
              << std::setw(14) << "Transform"
              << std::right << std::setw(13) << "MSE"
              << std::setw(11) << "RelL2"
              << std::setw(13) << "SoftmaxKLD"
              << std::setw(12) << "MSE_Gain"
              << std::setw(12) << "KLD_Gain" << "\n";
    std::cout << std::string(88, '-') << "\n";

    for (const auto& suite : suites) {
        QualityMetrics results[4]{};
        for (int fi = 0; fi < 4; ++fi) {
            CpuKvState st;
            st.init(KvTransformMode{flags[fi], suite.k_fmt, suite.v_fmt}, kNumPages, kNumKvHeads, {});
            cpu_populate_kv_cache(k_raw, v_raw, kSeqLen, st);
            const AttnResult cand = cpu_attn_page_algebraic_restore(
                q_raw, st, kSeqLen, kNumHeads, kKvTransformAttnScale);
            results[fi] = compute_quality_metrics(fp32_ref, cand, kNumHeads, kSeqLen);
        }

        const double base_mse = results[0].mse;
        const double base_kld = results[0].mean_kld;
        for (int fi = 0; fi < 4; ++fi) {
            const double mse_gain = base_mse / std::max(results[fi].mse, 1e-30);
            const double kld_gain = base_kld / std::max(results[fi].mean_kld, 1e-30);
            std::cout << std::left << std::setw(13) << suite.name
                      << std::setw(14) << kv_transform_flags_name(flags[fi])
                      << std::right << std::scientific << std::setprecision(3)
                      << std::setw(13) << results[fi].mse
                      << std::fixed << std::setprecision(4)
                      << std::setw(11) << results[fi].rel_l2
                      << std::scientific << std::setprecision(3)
                      << std::setw(13) << results[fi].mean_kld
                      << std::fixed << std::setprecision(2)
                      << std::setw(11) << mse_gain << "x"
                      << std::setw(11) << kld_gain << "x\n";
        }
        std::cout << std::string(88, '-') << "\n";

        const double hb_mse_gain = base_mse / std::max(results[3].mse, 1e-30);
        const double hb_kld_gain = base_kld / std::max(results[3].mean_kld, 1e-30);
        // Assert strong reduction on K8V4 and Q4_0 (>= 3x MSE and >= 3x KLD).
        if (suite.v_fmt == KvFormat::q4_0) {
            check(hb_mse_gain >= 3.0,
                  std::string(suite.name) + ": HadamardBms MSE gain < 3x (" + std::to_string(hb_mse_gain) + "x)");
            check(hb_kld_gain >= 3.0,
                  std::string(suite.name) + ": HadamardBms KLD gain < 3x (" + std::to_string(hb_kld_gain) + "x)");
        } else {
            // Even on Q8_0 (K8V8), HadamardBms must strictly improve both MSE and KLD.
            check(hb_mse_gain > 1.5 && hb_kld_gain > 1.5,
                  std::string(suite.name) + ": HadamardBms did not strongly improve Q8_0");
        }
    }

    std::cout << "[PASS] CPU-3: Realistic Qwen4 partial-RoPE + NoPE outlier A/B verified (>= 3x MSE & KLD gain on K8V4 & Q4_0)\n";
}

// ============================================================================
// GPU Verification Suite (Skipped in --cpu-only Mode)
// ============================================================================

struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    void alloc(size_t n) {
        free();
        bytes = std::max<size_t>(n, 16u);
        hip_ok(hipMalloc(&ptr, bytes), "hipMalloc");
        hip_ok(hipMemset(ptr, 0, bytes), "hipMemset");
    }
    void free() {
        if (ptr) {
            (void)hipFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~GpuBuf() { free(); }
};

void test_gpu_fwht_256_layouts() {
    constexpr uint32_t kNumVecs = 64u;
    Rng rng(0xabcddcba11223344ull);
    std::vector<float> h_in(size_t(kNumVecs) * kKvTransformHeadDim);
    for (float& x : h_in) x = rng.normal(0.0f, 3.0f);

    std::vector<float> h_ref = h_in;
    for (uint32_t i = 0u; i < kNumVecs; ++i) {
        fwht_256_cpu(h_ref.data() + size_t(i) * kKvTransformHeadDim);
    }

    GpuBuf d_in, d_out, d_inv;
    d_in.alloc(h_in.size() * sizeof(float));
    d_out.alloc(h_in.size() * sizeof(float));
    d_inv.alloc(h_in.size() * sizeof(float));
    hip_ok(hipMemcpy(d_in.ptr, h_in.data(), h_in.size() * sizeof(float), hipMemcpyHostToDevice), "H2D fwht");

    for (bool strided : {false, true}) {
        kv_transform_fwht_256_run_gpu(
            static_cast<const float*>(d_in.ptr),
            static_cast<float*>(d_out.ptr),
            kNumVecs, strided, nullptr);
        kv_transform_fwht_256_run_gpu(
            static_cast<const float*>(d_out.ptr),
            static_cast<float*>(d_inv.ptr),
            kNumVecs, strided, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync fwht");

        std::vector<float> h_out(h_in.size()), h_inv(h_in.size());
        hip_ok(hipMemcpy(h_out.data(), d_out.ptr, h_out.size() * sizeof(float), hipMemcpyDeviceToHost), "D2H fwht");
        hip_ok(hipMemcpy(h_inv.data(), d_inv.ptr, h_inv.size() * sizeof(float), hipMemcpyDeviceToHost), "D2H fwht inv");

        const float err_ref = max_abs_diff(h_out, h_ref);
        const float err_inv = max_abs_diff(h_inv, h_in);
        check(err_ref < 1e-5f,
              std::string("GPU FWHT ") + (strided ? "strided" : "contiguous") +
              " vs CPU ref exceeded 1e-5: " + std::to_string(err_ref));
        check(err_inv < 1e-5f,
              std::string("GPU FWHT ") + (strided ? "strided" : "contiguous") +
              " involutivity exceeded 1e-5: " + std::to_string(err_inv));
    }

    std::cout << "[PASS] GPU-1: fwht_256_wave32 contiguous & strided exact parity\n";
}

void test_gpu_seal_append_and_attn_parity() {
    constexpr uint32_t kSeqLen     = 213u; // 3 full pages (192) + 21 unsealed tail
    constexpr uint32_t kFullPages  = kSeqLen >> kKvTransformPageShift; // 3
    constexpr uint32_t kTotalPages = kv_pages_for_tokens(kSeqLen);     // 4
    constexpr uint32_t kNumHeads   = kKvTransformNumHeads;
    constexpr uint32_t kNumKvHeads = kKvTransformNumKvHeads;

    Rng rng(0x777788889999aaaaull);
    std::vector<float> h_q(size_t(kNumHeads) * kKvTransformHeadDim);
    std::vector<float> h_k(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim);
    std::vector<float> h_v(size_t(kSeqLen) * kNumKvHeads * kKvTransformHeadDim);
    for (float& x : h_q) x = rng.normal(0.0f, 0.7f);
    for (uint32_t t = 0u; t < kSeqLen; ++t) {
        for (uint32_t kh = 0u; kh < kNumKvHeads; ++kh) {
            for (int d = 0; d < kKvTransformHeadDim; ++d) {
                const float dc = (d >= 64) ? (3.0f * std::sin(float(d) * 0.23f + float(kh))) : 0.0f;
                h_k[(size_t(t) * kNumKvHeads + kh) * kKvTransformHeadDim + d] = dc + rng.normal(0.0f, 0.8f);
                h_v[(size_t(t) * kNumKvHeads + kh) * kKvTransformHeadDim + d] = 2.0f * std::cos(float(d) * 0.13f) + rng.normal(0.0f, 0.7f);
            }
        }
    }

    const std::vector<int32_t> h_pt = {2, 0, 3, 1};
    const AttnResult fp32_base = cpu_attn_fp32_baseline(
        h_q, h_k, h_v, kSeqLen, kNumHeads, kNumKvHeads, kKvTransformAttnScale);

    GpuBuf d_q, d_k_raw, d_v_raw, d_pt, d_out;
    d_q.alloc(h_q.size() * sizeof(float));
    d_k_raw.alloc(h_k.size() * sizeof(float));
    d_v_raw.alloc(h_v.size() * sizeof(float));
    d_pt.alloc(h_pt.size() * sizeof(int32_t));
    d_out.alloc(h_q.size() * sizeof(float));
    hip_ok(hipMemcpy(d_q.ptr, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice), "H2D q");
    hip_ok(hipMemcpy(d_k_raw.ptr, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice), "H2D k");
    hip_ok(hipMemcpy(d_v_raw.ptr, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice), "H2D v");
    hip_ok(hipMemcpy(d_pt.ptr, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice), "H2D pt");

    const std::array<std::pair<KvFormat, KvFormat>, 4> fmt_pairs = {{
        {KvFormat::f16,  KvFormat::f16},
        {KvFormat::q8_0, KvFormat::q8_0},
        {KvFormat::q8_0, KvFormat::q4_0},
        {KvFormat::q4_0, KvFormat::q4_0},
    }};
    const KvTransformFlags all_flags[4] = {
        KvTransformFlags::None,
        KvTransformFlags::Hadamard,
        KvTransformFlags::Bms,
        KvTransformFlags::HadamardBms,
    };

    float worst_gpu_vs_cpu = 0.0f;

    for (const auto& fp : fmt_pairs) {
        for (KvTransformFlags fl : all_flags) {
            const KvTransformMode mode{fl, fp.first, fp.second};
            CpuKvState cpu_st;
            cpu_st.init(mode, kTotalPages, kNumKvHeads, h_pt);
            cpu_populate_kv_cache(h_k, h_v, kSeqLen, cpu_st);
            const AttnResult cpu_res = cpu_attn_page_algebraic_restore(
                h_q, cpu_st, kSeqLen, kNumHeads, kKvTransformAttnScale);

            GpuBuf d_ck, d_cv, d_muk, d_muv, d_sealed;
            d_ck.alloc(cpu_st.cache_k.size());
            d_cv.alloc(cpu_st.cache_v.size());
            d_muk.alloc(cpu_st.mu_k.size() * sizeof(uint16_t));
            d_muv.alloc(cpu_st.mu_v.size() * sizeof(uint16_t));
            d_sealed.alloc(cpu_st.sealed.size());

            KvTransformCacheView kv_view{};
            kv_view.cache_k = d_ck.ptr;
            kv_view.cache_v = d_cv.ptr;
            kv_view.k_fmt = fp.first;
            kv_view.v_fmt = fp.second;
            kv_view.page_table = static_cast<const int32_t*>(d_pt.ptr);
            kv_view.page_table_stride = kTotalPages;
            kv_view.session_id = 0u;
            kv_view.num_kv_heads = kNumKvHeads;

            KvBmsMetaView meta_view{};
            meta_view.mu_k = static_cast<uint16_t*>(d_muk.ptr);
            meta_view.mu_v = static_cast<uint16_t*>(d_muv.ptr);
            meta_view.sealed = static_cast<uint8_t*>(d_sealed.ptr);
            meta_view.num_kv_heads = kNumKvHeads;
            meta_view.max_physical_pages = kTotalPages;

            // 1) Seal complete pages directly from FP32 buffer.
            kv_page_seal_bms_from_f32(
                static_cast<const float*>(d_k_raw.ptr),
                static_cast<const float*>(d_v_raw.ptr),
                kv_view, meta_view, mode, 0u, kFullPages, nullptr);

            // 2) Append trailing unsealed tokens.
            const uint32_t tail_start = kFullPages << kKvTransformPageShift;
            const uint32_t tail_tokens = kSeqLen - tail_start;
            const size_t tail_off = size_t(tail_start) * kNumKvHeads * kKvTransformHeadDim;
            kv_append_unsealed_transform_prefill(
                static_cast<const float*>(d_k_raw.ptr) + tail_off,
                static_cast<const float*>(d_v_raw.ptr) + tail_off,
                kv_view, meta_view, mode, tail_start, tail_tokens, nullptr);

            // 3) Run reference attention kernel.
            kv_attn_reference_transform(
                static_cast<const float*>(d_q.ptr),
                kv_view, meta_view, mode, kSeqLen,
                static_cast<float*>(d_out.ptr),
                int(kNumHeads), kKvTransformAttnScale, nullptr);
            hip_ok(hipDeviceSynchronize(), "sync attn ref");

            std::vector<float> h_gpu_out(h_q.size());
            hip_ok(hipMemcpy(h_gpu_out.data(), d_out.ptr, h_gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost), "D2H out");

            const float diff = max_abs_diff(h_gpu_out, cpu_res.out);
            worst_gpu_vs_cpu = std::max(worst_gpu_vs_cpu, diff);
            check(diff < 1e-3f,
                  std::string("GPU vs CPU parity failed for ") +
                  kv_format_name(fp.first) + "/" + kv_format_name(fp.second) + " " +
                  kv_transform_flags_name(fl) + ": " + std::to_string(diff));

            if (fp.first == KvFormat::f16 && fp.second == KvFormat::f16) {
                const float diff_base = max_abs_diff(h_gpu_out, fp32_base.out);
                check(diff_base < 2e-3f,
                      std::string("GPU F16 exactness theorem violated for ") +
                      kv_transform_flags_name(fl) + ": " + std::to_string(diff_base));
            }
        }
    }

    // 4) Validate decode step-by-step unsealed append + automatic seal at (pos & 63) == 63.
    {
        constexpr uint32_t kDecTokens = 70u; // crosses 1 page boundary at pos=63, leaves 6 unsealed
        constexpr uint32_t kDecPages = kv_pages_for_tokens(kDecTokens);
        const KvTransformMode mode = KvTransformMode::f16(KvTransformFlags::HadamardBms);

        GpuBuf d_ck, d_cv, d_muk, d_muv, d_sealed, d_pos;
        d_ck.alloc(size_t(kDecPages) * kKvTransformPageTokens * kNumKvHeads * kv_head_row_bytes(KvFormat::f16, 256));
        d_cv.alloc(size_t(kDecPages) * kKvTransformPageTokens * kNumKvHeads * kv_head_row_bytes(KvFormat::f16, 256));
        d_muk.alloc(kv_bms_page_meta_mu_bytes(kDecPages, kNumKvHeads));
        d_muv.alloc(kv_bms_page_meta_mu_bytes(kDecPages, kNumKvHeads));
        d_sealed.alloc(kv_bms_page_meta_sealed_bytes(kDecPages, kNumKvHeads));
        d_pos.alloc(sizeof(uint32_t));

        KvTransformCacheView kv_view{};
        kv_view.cache_k = d_ck.ptr;
        kv_view.cache_v = d_cv.ptr;
        kv_view.k_fmt = KvFormat::f16;
        kv_view.v_fmt = KvFormat::f16;
        kv_view.num_kv_heads = kNumKvHeads;

        KvBmsMetaView meta_view{};
        meta_view.mu_k = static_cast<uint16_t*>(d_muk.ptr);
        meta_view.mu_v = static_cast<uint16_t*>(d_muv.ptr);
        meta_view.sealed = static_cast<uint8_t*>(d_sealed.ptr);
        meta_view.num_kv_heads = kNumKvHeads;
        meta_view.max_physical_pages = kDecPages;

        for (uint32_t pos = 0u; pos < kDecTokens; ++pos) {
            hip_ok(hipMemcpy(d_pos.ptr, &pos, sizeof(uint32_t), hipMemcpyHostToDevice), "H2D pos");
            const size_t tok_off = size_t(pos) * kNumKvHeads * kKvTransformHeadDim;
            kv_append_unsealed_transform_decode(
                static_cast<const float*>(d_k_raw.ptr) + tok_off,
                static_cast<const float*>(d_v_raw.ptr) + tok_off,
                kv_view, meta_view, mode, static_cast<const uint32_t*>(d_pos.ptr), nullptr);
            kv_page_seal_bms_decode_if_full(
                kv_view, meta_view, mode, static_cast<const uint32_t*>(d_pos.ptr), nullptr);
        }
        kv_attn_reference_transform(
            static_cast<const float*>(d_q.ptr),
            kv_view, meta_view, mode, kDecTokens,
            static_cast<float*>(d_out.ptr),
            int(kNumHeads), kKvTransformAttnScale, nullptr);
        hip_ok(hipDeviceSynchronize(), "sync decode seal");

        std::vector<uint8_t> h_sealed(kDecPages * kNumKvHeads);
        hip_ok(hipMemcpy(h_sealed.data(), d_sealed.ptr, h_sealed.size(), hipMemcpyDeviceToHost), "D2H sealed");
        check(h_sealed[0] == 1u && h_sealed[1] == 1u, "Decode page 0 must be sealed at pos=63");
        check(h_sealed[2] == 0u && h_sealed[3] == 0u, "Decode page 1 must remain unsealed at pos=69");

        std::vector<float> h_gpu_out(h_q.size());
        hip_ok(hipMemcpy(h_gpu_out.data(), d_out.ptr, h_gpu_out.size() * sizeof(float), hipMemcpyDeviceToHost), "D2H dec out");
        const AttnResult cpu_dec_base = cpu_attn_fp32_baseline(
            h_q, h_k, h_v, kDecTokens, kNumHeads, kNumKvHeads, kKvTransformAttnScale);
        const float diff = max_abs_diff(h_gpu_out, cpu_dec_base.out);
        check(diff < 2e-3f, "Decode auto-seal F16 exactness failed: " + std::to_string(diff));
    }

    std::cout << "[PASS] GPU-2: Page-seal, unsealed append, decode auto-seal & attn parity (max_diff="
              << worst_gpu_vs_cpu << ")\n";
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--cpu-only") {
            cpu_only = true;
        }
    }

    test_opt_in_config_and_meta();
    test_cpu_fwht_256_orthogonality();
    test_cpu_algebraic_restoration_and_f16_exactness();
    test_cpu_qwen4_realistic_quant_ab();

    if (cpu_only) {
        std::cout << "\nALL CPU-ONLY QWEN4 KV TRANSFORM TESTS PASSED.\n";
        return 0;
    }

    test_gpu_fwht_256_layouts();
    test_gpu_seal_append_and_attn_parity();

    std::cout << "\nALL CPU + GPU QWEN4 KV TRANSFORM TESTS PASSED.\n";
    return 0;
}
