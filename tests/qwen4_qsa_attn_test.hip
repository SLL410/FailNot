#include "qwen4_35b_attn.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace g4;
using namespace g4::qwen4;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

#define CHECK_HIP(expr) hip_ok((expr), #expr)

#define CHECK_TRUE(cond, fmt, ...)                                                   \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                             \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    float uniform(float lo = -1.0f, float hi = 1.0f) {
        const float u = float((next_u64() >> 40) & 0xFFFFFFu) / float(0x1000000u);
        return lo + (hi - lo) * u;
    }
};

// Exact IEEE FP16 round-to-nearest-even via HIP host helper.
inline uint16_t f32_to_f16_bits(float x) {
    __half h = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

inline float f32_round_f16(float x) {
    return f16_bits_to_f32(f32_to_f16_bits(x));
}

// ============================================================================
// Exact CPU Reference Matching vendor/llama.cpp/src/models/qwen4exp.cpp & rope.cu
// ============================================================================

void cpu_rms_norm(const float* x, const float* w, float* out, int dim, float eps = kQsaRmsEps) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(float(ss / double(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// Exact mirror of vendor/llama.cpp/ggml/src/ggml-cuda/rope.cu:261-301 for LLAMA_ROPE_TYPE_IMROPE
// with text-only 1D position (pos_t == pos_h == pos_w == pos_e == pos).
void cpu_imrope_llama_ref(float* vec, int head_dim, uint32_t pos) {
    const int n_dims = kQsaRopeDims; // 64
    const float theta_scale = std::pow(kQsaRopeFreqBase, -2.0f / float(n_dims));
    const int sections[4] = {11, 11, 10, 0};
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3]; // 32
    const int32_t pos4[4] = {int32_t(pos), int32_t(pos), int32_t(pos), int32_t(pos)};

    for (int i0 = 0; i0 < n_dims; i0 += 2) {
        const int pair = i0 / 2;
        const int sector = pair % sect_dims;
        int32_t p_sel = 0;
        if (sector % 3 == 1 && sector < 3 * sections[1]) {
            p_sel = pos4[1];
        } else if (sector % 3 == 2 && sector < 3 * sections[2]) {
            p_sel = pos4[2];
        } else if (sector % 3 == 0 && sector < 3 * sections[0]) {
            p_sel = pos4[0];
        } else {
            p_sel = pos4[3];
        }
        const float theta = float(p_sel) * std::pow(theta_scale, float(pair));
        const float c = std::cos(theta);
        const float s = std::sin(theta);
        const float x0 = vec[pair];
        const float x1 = vec[pair + n_dims / 2]; // NeoX half-split: (pair, pair + 32)
        vec[pair]              = x0 * c - x1 * s;
        vec[pair + n_dims / 2] = x0 * s + x1 * c;
    }
    // Channels 64..head_dim-1 untouched.
    (void)head_dim;
}

// Quantize & dequantize a single 256-dim head row matching KvFormat exactly.
void cpu_quant_roundtrip_d256(const float* in, float* out, KvFormat fmt) {
    if (fmt == KvFormat::f32) {
        std::memcpy(out, in, size_t(kQsaHeadDim) * sizeof(float));
        return;
    }
    if (fmt == KvFormat::f16) {
        for (int d = 0; d < kQsaHeadDim; ++d) {
            out[d] = f32_round_f16(in[d]);
        }
        return;
    }
    for (int blk = 0; blk < kQsaHeadDim / 32; ++blk) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(in[blk * 32 + i]));
        }
        if (fmt == KvFormat::q8_0) {
            const float rs = f32_round_f16(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = int(std::nearbyint(in[blk * 32 + i] * inv));
                q = std::clamp(q, -127, 127);
                out[blk * 32 + i] = float(q) * rs;
            }
        } else { // q4_0
            const float rs = f32_round_f16(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = int(std::nearbyint(in[blk * 32 + i] * inv));
                q = std::clamp(q, -7, 7);
                out[blk * 32 + i] = float(q) * rs;
            }
        }
    }
}

struct CpuRefModel {
    int seq_len = 0;
    std::vector<float> q_norm_w;     // [256]
    std::vector<float> k_norm_w;     // [256]
    std::vector<float> idx_q_norm_w; // [128]
    std::vector<float> idx_k_norm_w; // [128]

    std::vector<float> q_gate_raw;   // [T, 8192]
    std::vector<float> k_raw_in;     // [T, 512]
    std::vector<float> v_in;         // [T, 512]
    std::vector<float> idx_q_raw;    // [T, 512]
    std::vector<float> idx_k_raw;    // [T, 128]

    // Computed prepped tensors:
    std::vector<float> q_prepped;     // [T, 4096]
    std::vector<float> gate_prepped;  // [T, 4096]
    std::vector<float> k_prepped;     // [T, 512]
    std::vector<float> idx_q_prepped; // [T, 512]
    std::vector<float> k_pooled_f16;  // [n_blocks, 128] (rounded through FP16)

    void generate(int T, uint64_t seed) {
        seq_len = T;
        Rng rng(seed);
        q_norm_w.resize(kQsaHeadDim);
        k_norm_w.resize(kQsaHeadDim);
        idx_q_norm_w.resize(kQsaIdxHeadDim);
        idx_k_norm_w.resize(kQsaIdxHeadDim);
        for (float& x : q_norm_w)     x = rng.uniform(0.5f, 1.5f);
        for (float& x : k_norm_w)     x = rng.uniform(0.5f, 1.5f);
        for (float& x : idx_q_norm_w) x = rng.uniform(0.5f, 1.5f);
        for (float& x : idx_k_norm_w) x = rng.uniform(0.5f, 1.5f);

        q_gate_raw.resize(size_t(T) * kQsaNumHeads * 2 * kQsaHeadDim);
        k_raw_in.resize(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        v_in.resize(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        idx_q_raw.resize(size_t(T) * kQsaIdxNumHeads * kQsaIdxHeadDim);
        idx_k_raw.resize(size_t(T) * kQsaIdxHeadDim);

        for (float& x : q_gate_raw) x = rng.uniform(-1.0f, 1.0f);
        for (float& x : k_raw_in)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : v_in)       x = rng.uniform(-1.0f, 1.0f);
        for (float& x : idx_q_raw)  x = rng.uniform(-1.0f, 1.0f);
        for (float& x : idx_k_raw)  x = rng.uniform(-1.0f, 1.0f);

        compute_prepped();
    }

    void compute_prepped() {
        const int T = seq_len;
        q_prepped.resize(size_t(T) * kQsaNumHeads * kQsaHeadDim);
        gate_prepped.resize(size_t(T) * kQsaNumHeads * kQsaHeadDim);
        k_prepped.resize(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        idx_q_prepped.resize(size_t(T) * kQsaIdxNumHeads * kQsaIdxHeadDim);

        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < kQsaNumHeads; ++h) {
                const float* src = q_gate_raw.data() + (size_t(t) * kQsaNumHeads + h) * (2 * kQsaHeadDim);
                float* qd = q_prepped.data() + (size_t(t) * kQsaNumHeads + h) * kQsaHeadDim;
                float* gd = gate_prepped.data() + (size_t(t) * kQsaNumHeads + h) * kQsaHeadDim;
                cpu_rms_norm(src, q_norm_w.data(), qd, kQsaHeadDim);
                cpu_imrope_llama_ref(qd, kQsaHeadDim, uint32_t(t));
                std::memcpy(gd, src + kQsaHeadDim, size_t(kQsaHeadDim) * sizeof(float));
            }
            for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
                const float* src = k_raw_in.data() + (size_t(t) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                float* kd = k_prepped.data() + (size_t(t) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                cpu_rms_norm(src, k_norm_w.data(), kd, kQsaHeadDim);
                cpu_imrope_llama_ref(kd, kQsaHeadDim, uint32_t(t));
            }
            for (int ih = 0; ih < kQsaIdxNumHeads; ++ih) {
                const float* src = idx_q_raw.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim;
                float* iqd = idx_q_prepped.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim;
                cpu_rms_norm(src, idx_q_norm_w.data(), iqd, kQsaIdxHeadDim);
                cpu_imrope_llama_ref(iqd, kQsaIdxHeadDim, uint32_t(t));
            }
        }

        const int n_blocks = T / kQsaCompressRatio;
        k_pooled_f16.resize(size_t(n_blocks) * kQsaIdxHeadDim);
        std::vector<float> tmp(kQsaIdxHeadDim);
        for (int b = 0; b < n_blocks; ++b) {
            for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                const float k0 = idx_k_raw[size_t(4 * b + 0) * kQsaIdxHeadDim + d];
                const float k1 = idx_k_raw[size_t(4 * b + 1) * kQsaIdxHeadDim + d];
                const float k2 = idx_k_raw[size_t(4 * b + 2) * kQsaIdxHeadDim + d];
                const float k3 = idx_k_raw[size_t(4 * b + 3) * kQsaIdxHeadDim + d];
                tmp[d] = 0.25f * (((k0 + k1) + k2) + k3);
            }
            float* dst = k_pooled_f16.data() + size_t(b) * kQsaIdxHeadDim;
            cpu_rms_norm(tmp.data(), idx_k_norm_w.data(), dst, kQsaIdxHeadDim);
            cpu_imrope_llama_ref(dst, kQsaIdxHeadDim, uint32_t(4 * b));
            for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                dst[d] = f32_round_f16(dst[d]);
            }
        }
    }

    std::vector<float> cpu_indexer_scores_at(int pos) const {
        const int n_vis = (pos + 1) / kQsaCompressRatio;
        std::vector<float> scores(size_t(n_vis), 0.0f);
        const float* iq = idx_q_prepped.data() + size_t(pos) * kQsaIdxNumHeads * kQsaIdxHeadDim;
        for (int b = 0; b < n_vis; ++b) {
            const float* kp = k_pooled_f16.data() + size_t(b) * kQsaIdxHeadDim;
            float sc = 0.0f;
            for (int h = 0; h < kQsaIdxNumHeads; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                    dot += iq[h * kQsaIdxHeadDim + d] * kp[d];
                }
                if (dot > 0.0f) {
                    sc += dot * kQsaInvSqrtIdxDim;
                }
            }
            scores[size_t(b)] = sc;
        }
        return scores;
    }

    std::vector<int32_t> cpu_top512_at(int pos) const {
        const int n_vis = (pos + 1) / kQsaCompressRatio;
        if (n_vis <= kQsaTopKBlocks) {
            std::vector<int32_t> all(static_cast<size_t>(n_vis));
            std::iota(all.begin(), all.end(), 0);
            return all;
        }
        const auto scores = cpu_indexer_scores_at(pos);
        std::vector<int32_t> idx(static_cast<size_t>(n_vis));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kQsaTopKBlocks, idx.end(),
                          [&](int32_t a, int32_t b) {
                              if (scores[size_t(a)] != scores[size_t(b)]) {
                                  return scores[size_t(a)] > scores[size_t(b)];
                              }
                              return a < b;
                          });
        idx.resize(kQsaTopKBlocks);
        return idx;
    }

    // Exact CPU attention reference for token `pos` using KV quantized to (k_fmt, v_fmt).
    std::vector<float> cpu_qsa_attn_at(int pos, KvFormat k_fmt, KvFormat v_fmt,
                                       const std::vector<int32_t>* override_blocks = nullptr) const {
        const int seq = pos + 1;
        const int n_vis = seq / kQsaCompressRatio;
        const int n_tail = seq % kQsaCompressRatio;

        std::vector<int> attended;
        if (n_vis <= kQsaTopKBlocks && !override_blocks) {
            attended.resize(size_t(seq));
            std::iota(attended.begin(), attended.end(), 0);
        } else {
            const std::vector<int32_t> sel = override_blocks ? *override_blocks : cpu_top512_at(pos);
            attended.reserve(sel.size() * 4 + size_t(n_tail));
            for (int32_t b : sel) {
                for (int r = 0; r < 4; ++r) attended.push_back(4 * b + r);
            }
            for (int r = 0; r < n_tail; ++r) {
                attended.push_back(4 * n_vis + r);
            }
        }

        // Cache quantized K/V for attended tokens.
        std::vector<float> out(kQsaNumHeads * kQsaHeadDim, 0.0f);
        const float* q_row = q_prepped.data() + size_t(pos) * kQsaNumHeads * kQsaHeadDim;
        const float* g_row = gate_prepped.data() + size_t(pos) * kQsaNumHeads * kQsaHeadDim;

        std::vector<float> kq(kQsaHeadDim), vq(kQsaHeadDim);
        for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
            // Pre-quantize K and V for this KV head across attended positions.
            std::vector<float> k_att(attended.size() * kQsaHeadDim);
            std::vector<float> v_att(attended.size() * kQsaHeadDim);
            for (size_t i = 0; i < attended.size(); ++i) {
                const int p = attended[i];
                cpu_quant_roundtrip_d256(
                    k_prepped.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim,
                    k_att.data() + i * kQsaHeadDim, k_fmt);
                cpu_quant_roundtrip_d256(
                    v_in.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim,
                    v_att.data() + i * kQsaHeadDim, v_fmt);
            }

            for (int g = 0; g < kQsaGqaRatio; ++g) {
                const int qh = kh * kQsaGqaRatio + g;
                const float* qh_ptr = q_row + size_t(qh) * kQsaHeadDim;
                const float* gh_ptr = g_row + size_t(qh) * kQsaHeadDim;

                std::vector<double> logits(attended.size());
                double m = -1e300;
                for (size_t i = 0; i < attended.size(); ++i) {
                    double dot = 0.0;
                    const float* kp = k_att.data() + i * kQsaHeadDim;
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        dot += double(qh_ptr[d]) * double(kp[d]);
                    }
                    logits[i] = dot * double(kQsaAttnScale);
                    if (logits[i] > m) m = logits[i];
                }
                double l = 0.0;
                std::vector<double> acc(kQsaHeadDim, 0.0);
                for (size_t i = 0; i < attended.size(); ++i) {
                    const double p = std::exp(logits[i] - m);
                    l += p;
                    const float* vp = v_att.data() + i * kQsaHeadDim;
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        acc[d] += p * double(vp[d]);
                    }
                }
                float* oh = out.data() + size_t(qh) * kQsaHeadDim;
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    const double sig = 1.0 / (1.0 + std::exp(-double(gh_ptr[d])));
                    oh[d] = float((acc[d] / l) * sig);
                }
            }
        }
        return out;
    }
};

struct ErrorStats {
    float max_abs = 0.0f;
    float rel_l2  = 0.0f;
};

ErrorStats compare_vecs(const float* a, const float* b, size_t n) {
    double max_abs = 0.0;
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        CHECK_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]),
                   "non-finite value at idx %zu (a=%g, b=%g)", i, double(a[i]), double(b[i]));
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > max_abs) max_abs = d;
        err2 += d * d;
        ref2 += double(b[i]) * double(b[i]);
    }
    const double rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    return {float(max_abs), float(rel)};
}

// ============================================================================
// Test 1: Exact IMRoPE(64) on head_dim=256 and idx_dim=128 + Q/gate + k_pooled
// ============================================================================

void test_imrope_and_prep() {
    std::printf("[Test 1] Exact IMRoPE(64, sections=[11,11,10,0], base=1e7) & Q/gate/K/idx prep...\n");
    constexpr int T = 16;
    CpuRefModel ref;
    ref.generate(T, 1001ULL);

    // Upload inputs.
    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_qw = nullptr, *d_kw = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_iqw = nullptr, *d_ikw = nullptr;
    float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr;
    void *d_ck = nullptr, *d_cv = nullptr;
    uint16_t *d_kp = nullptr;
    float *d_tail = nullptr;

    CHECK_HIP(hipMalloc(&d_qg,    ref.q_gate_raw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k,     ref.k_raw_in.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v,     ref.v_in.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qw,    kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw,    kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq,    ref.idx_q_raw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik,    ref.idx_k_raw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw,   kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw,   kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qout,  ref.q_prepped.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gout,  ref.gate_prepped.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqout, ref.idx_q_prepped.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ck,    size_t(T) * kv_token_bytes(KvFormat::f32, kQsaNumKvHeads, kQsaHeadDim)));
    CHECK_HIP(hipMalloc(&d_cv,    size_t(T) * kv_token_bytes(KvFormat::f32, kQsaNumKvHeads, kQsaHeadDim)));
    CHECK_HIP(hipMalloc(&d_kp,    size_t(T / 4) * kQsaIdxHeadDim * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_tail,  qsa_idx_tail_bytes()));

    CHECK_HIP(hipMemcpy(d_qg,  ref.q_gate_raw.data(),   ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k,   ref.k_raw_in.data(),     ref.k_raw_in.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v,   ref.v_in.data(),         ref.v_in.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iq,  ref.idx_q_raw.data(),    ref.idx_q_raw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ik,  ref.idx_k_raw.data(),    ref.idx_k_raw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));

    QsaKvCacheView kv{d_ck, d_cv, KvFormat::f32, KvFormat::f32, nullptr, 0, 0, uint32_t(T)};
    QsaIndexerCacheView ic{d_kp, d_tail, nullptr, nullptr, 0, 0, uint32_t(T / 4)};

    qsa_qkv_prep_and_store_prefill(
        d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
        d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, 0u, T);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> h_q(ref.q_prepped.size());
    std::vector<float> h_g(ref.gate_prepped.size());
    std::vector<float> h_k(ref.k_prepped.size());
    std::vector<float> h_iq(ref.idx_q_prepped.size());
    std::vector<uint16_t> h_kp_bits(ref.k_pooled_f16.size());
    CHECK_HIP(hipMemcpy(h_q.data(),  d_qout,  h_q.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_g.data(),  d_gout,  h_g.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_k.data(),  d_ck,    h_k.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_iq.data(), d_iqout, h_iq.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_kp_bits.data(), d_kp, h_kp_bits.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    std::vector<float> h_kp(h_kp_bits.size());
    for (size_t i = 0; i < h_kp_bits.size(); ++i) h_kp[i] = f16_bits_to_f32(h_kp_bits[i]);

    const auto eq  = compare_vecs(h_q.data(),  ref.q_prepped.data(),     h_q.size());
    const auto eg  = compare_vecs(h_g.data(),  ref.gate_prepped.data(),  h_g.size());
    const auto ek  = compare_vecs(h_k.data(),  ref.k_prepped.data(),     h_k.size());
    const auto eiq = compare_vecs(h_iq.data(), ref.idx_q_prepped.data(), h_iq.size());
    const auto ekp = compare_vecs(h_kp.data(), ref.k_pooled_f16.data(),  h_kp.size());

    // Explicitly verify dims 64..255 (Q, K) and 64..127 (idx_q, k_pooled) were NOT rotated!
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < kQsaNumHeads; ++h) {
            std::vector<float> norm_only(kQsaHeadDim);
            cpu_rms_norm(ref.q_gate_raw.data() + (size_t(t) * kQsaNumHeads + h) * 512,
                         ref.q_norm_w.data(), norm_only.data(), kQsaHeadDim);
            const float* gpu_qh = h_q.data() + (size_t(t) * kQsaNumHeads + h) * kQsaHeadDim;
            for (int d = 64; d < kQsaHeadDim; ++d) {
                CHECK_TRUE(std::fabs(gpu_qh[d] - norm_only[d]) < 1e-5f,
                           "Q dim %d >= 64 was unexpectedly modified!", d);
            }
        }
        for (int ih = 0; ih < kQsaIdxNumHeads; ++ih) {
            std::vector<float> norm_only(kQsaIdxHeadDim);
            cpu_rms_norm(ref.idx_q_raw.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim,
                         ref.idx_q_norm_w.data(), norm_only.data(), kQsaIdxHeadDim);
            const float* gpu_iqh = h_iq.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim;
            for (int d = 64; d < kQsaIdxHeadDim; ++d) {
                CHECK_TRUE(std::fabs(gpu_iqh[d] - norm_only[d]) < 1e-5f,
                           "idx_q dim %d >= 64 was unexpectedly modified!", d);
            }
        }
    }

    CHECK_TRUE(eq.max_abs  < 2e-6f, "Q IMRoPE max_abs=%g", double(eq.max_abs));
    CHECK_TRUE(eg.max_abs == 0.0f,  "gate split max_abs=%g", double(eg.max_abs));
    CHECK_TRUE(ek.max_abs  < 2e-6f, "K IMRoPE max_abs=%g", double(ek.max_abs));
    CHECK_TRUE(eiq.max_abs < 2e-6f, "idx_q IMRoPE max_abs=%g", double(eiq.max_abs));
    CHECK_TRUE(ekp.max_abs < 2e-3f, "k_pooled IMRoPE max_abs=%g", double(ekp.max_abs));

    std::printf("  PASS: Q=%.2e gate=%.2e K=%.2e idx_q=%.2e k_pooled(fp16)=%.2e\n",
                double(eq.max_abs), double(eg.max_abs), double(ek.max_abs),
                double(eiq.max_abs), double(ekp.max_abs));

    CHECK_HIP(hipFree(d_qg));   CHECK_HIP(hipFree(d_k));    CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_qw));   CHECK_HIP(hipFree(d_kw));   CHECK_HIP(hipFree(d_iq));
    CHECK_HIP(hipFree(d_ik));   CHECK_HIP(hipFree(d_iqw));  CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_qout)); CHECK_HIP(hipFree(d_gout)); CHECK_HIP(hipFree(d_iqout));
    CHECK_HIP(hipFree(d_ck));   CHECK_HIP(hipFree(d_cv));   CHECK_HIP(hipFree(d_kp));
    CHECK_HIP(hipFree(d_tail));
}

// ============================================================================
// Test 2: Short Context (T = 1..64) Decode vs Prefill Across f16, q8_0, q4_0
//         with Scrambled Multi-Session Paged KV Cache
// ============================================================================

void test_short_context_formats() {
    std::printf("[Test 2] Short context (T=1..64) decode vs prefill across f16/q8_0/q4_0 (paged)...\n");
    constexpr int T = 64;
    constexpr uint32_t kNumSessions = 4;
    constexpr uint32_t kPagesPerSess = 4;
    constexpr uint32_t kSessionId = 2; // test non-zero session row!
    constexpr uint32_t kPhysPages = 16;

    // Scrambled physical page table for session 2: logical 0 -> phys 11, 1 -> phys 5, ...
    std::vector<int32_t> h_pt(kNumSessions * kPagesPerSess, 0);
    h_pt[kSessionId * kPagesPerSess + 0] = 11;
    h_pt[kSessionId * kPagesPerSess + 1] = 5;
    h_pt[kSessionId * kPagesPerSess + 2] = 14;
    h_pt[kSessionId * kPagesPerSess + 3] = 2;

    int32_t* d_pt = nullptr;
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    CpuRefModel ref;
    ref.generate(T, 2002ULL);

    const KvFormat fmts[3] = {KvFormat::f16, KvFormat::q8_0, KvFormat::q4_0};
    for (KvFormat fmt : fmts) {
        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qw = nullptr, *d_kw = nullptr;
        float *d_qout = nullptr, *d_gout = nullptr, *d_prefill_out = nullptr, *d_dec_out = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
        uint32_t* d_pos = nullptr;

        const size_t kv_bytes = size_t(kPhysPages) * qsa_kv_page_bytes(fmt);
        const size_t ws_bytes = qsa_decode_attn_workspace_bytes(16);

        CHECK_HIP(hipMalloc(&d_qg, ref.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,  ref.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,  ref.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw, kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw, kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qout, ref.q_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gout, ref.gate_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_prefill_out, size_t(T) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_dec_out, size_t(kQsaNumHeads * kQsaHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ck, kv_bytes));
        CHECK_HIP(hipMalloc(&d_cv, kv_bytes));
        CHECK_HIP(hipMalloc(&d_ws, ws_bytes));
        CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));

        CHECK_HIP(hipMemcpy(d_qg, ref.q_gate_raw.data(), ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,  ref.k_raw_in.data(),   ref.k_raw_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,  ref.v_in.data(),       ref.v_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw, ref.q_norm_w.data(),   kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw, ref.k_norm_w.data(),   kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));

        QsaKvCacheView kv{d_ck, d_cv, fmt, fmt, d_pt, kPagesPerSess, kSessionId, 0};
        QsaIndexerCacheView empty_ic{};

        // Prefill all 64 tokens at once.
        qsa_qkv_prep_and_store_prefill(
            d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0u, T);
        qsa_prefill_attn(d_qout, d_gout, nullptr, kv, empty_ic, 0u, T, d_prefill_out, nullptr, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_prefill(size_t(T) * kQsaNumHeads * kQsaHeadDim);
        CHECK_HIP(hipMemcpy(h_prefill.data(), d_prefill_out, h_prefill.size() * sizeof(float), hipMemcpyDeviceToHost));

        // Compare prefill & decode (splits=1 and splits=16) against exact CPU reference at key positions.
        // Also verify GPU-written KV bytes directly against CPU quant roundtrip AND compute exact
        // CPU attention on the exact GPU-written KV bytes (eliminating 1-ULP .5-tie quant flips).
        std::vector<unsigned char> h_ck(kv_bytes), h_cv(kv_bytes);
        CHECK_HIP(hipMemcpy(h_ck.data(), d_ck, kv_bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_cv.data(), d_cv, kv_bytes, hipMemcpyDeviceToHost));

        auto dequant_gpu_row = [&](const std::vector<unsigned char>& buf, int p, int kh, float* out) {
            const uint32_t phys_page = uint32_t(h_pt[kSessionId * kPagesPerSess + (uint32_t(p) >> 6)]);
            const uint32_t slot = (phys_page << 6) | (uint32_t(p) & 63u);
            const size_t rb = kv_head_row_bytes(fmt, uint32_t(kQsaHeadDim));
            const unsigned char* row = buf.data() + (size_t(slot) * kQsaNumKvHeads + size_t(kh)) * rb;
            if (fmt == KvFormat::f16) {
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    uint16_t bits;
                    std::memcpy(&bits, row + size_t(d) * 2, 2);
                    out[d] = f16_bits_to_f32(bits);
                }
            } else if (fmt == KvFormat::q8_0) {
                for (int blk = 0; blk < 8; ++blk) {
                    uint16_t sbits;
                    std::memcpy(&sbits, row + kQsaHeadDim + size_t(blk) * 2, 2);
                    const float s = f16_bits_to_f32(sbits);
                    for (int i = 0; i < 32; ++i) {
                        out[blk * 32 + i] = float(reinterpret_cast<const int8_t*>(row)[blk * 32 + i]) * s;
                    }
                }
            } else if (fmt == KvFormat::q4_0) {
                for (int blk = 0; blk < 8; ++blk) {
                    uint16_t sbits;
                    std::memcpy(&sbits, row + (kQsaHeadDim >> 1) + size_t(blk) * 2, 2);
                    const float s = f16_bits_to_f32(sbits);
                    for (int i = 0; i < 32; ++i) {
                        const uint8_t b = row[(blk << 4) + (i >> 1)];
                        const int q = ((i & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
                        out[blk * 32 + i] = float(q) * s;
                    }
                }
            }
        };

        // Verify stored KV cache bytes match CPU quant roundtrip within at most 1 quant step on .5 ties.
        std::vector<float> gpu_kv_k(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        std::vector<float> gpu_kv_v(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        int quant_tie_diffs = 0;
        for (int p = 0; p < T; ++p) {
            for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
                float* gk = gpu_kv_k.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                float* gv = gpu_kv_v.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                dequant_gpu_row(h_ck, p, kh, gk);
                dequant_gpu_row(h_cv, p, kh, gv);
                float ck_ref[kQsaHeadDim], cv_ref[kQsaHeadDim];
                cpu_quant_roundtrip_d256(ref.k_prepped.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim, ck_ref, fmt);
                cpu_quant_roundtrip_d256(ref.v_in.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim, cv_ref, fmt);
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    if (std::fabs(gk[d] - ck_ref[d]) > 1e-5f) ++quant_tie_diffs;
                    if (std::fabs(gv[d] - cv_ref[d]) > 1e-5f) ++quant_tie_diffs;
                }
            }
        }
        // Only rare half-way rounding ties should ever differ across 65,536 elements.
        CHECK_TRUE(quant_tie_diffs < 64, "fmt=%s unexpected quant_tie_diffs=%d", kv_format_name(fmt), quant_tie_diffs);

        const int check_positions[] = {0, 1, 2, 3, 4, 7, 15, 31, 62, 63};
        float worst_vs_cpu_exact_kv = 0.0f;
        float worst_vs_cpu_ref = 0.0f;
        float worst_dec_vs_pre = 0.0f;
        for (int p : check_positions) {
            const auto cpu_out = ref.cpu_qsa_attn_at(p, fmt, fmt);
            // Also compute CPU FP64 attention on exact GPU-stored KV bytes:
            std::vector<float> cpu_exact_kv(kQsaNumHeads * kQsaHeadDim, 0.0f);
            const float* q_row = ref.q_prepped.data() + size_t(p) * kQsaNumHeads * kQsaHeadDim;
            const float* g_row = ref.gate_prepped.data() + size_t(p) * kQsaNumHeads * kQsaHeadDim;
            for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
                for (int g = 0; g < kQsaGqaRatio; ++g) {
                    const int qh = kh * kQsaGqaRatio + g;
                    const float* qh_ptr = q_row + size_t(qh) * kQsaHeadDim;
                    const float* gh_ptr = g_row + size_t(qh) * kQsaHeadDim;
                    std::vector<double> logits(size_t(p + 1));
                    double mx = -1e300;
                    for (int j = 0; j <= p; ++j) {
                        const float* kp = gpu_kv_k.data() + (size_t(j) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                        double dot = 0.0;
                        for (int d = 0; d < kQsaHeadDim; ++d) dot += double(qh_ptr[d]) * double(kp[d]);
                        logits[size_t(j)] = dot * double(kQsaAttnScale);
                        if (logits[size_t(j)] > mx) mx = logits[size_t(j)];
                    }
                    double l = 0.0;
                    std::vector<double> acc(kQsaHeadDim, 0.0);
                    for (int j = 0; j <= p; ++j) {
                        const double pr = std::exp(logits[size_t(j)] - mx);
                        l += pr;
                        const float* vp = gpu_kv_v.data() + (size_t(j) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                        for (int d = 0; d < kQsaHeadDim; ++d) acc[d] += pr * double(vp[d]);
                    }
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        const double sig = 1.0 / (1.0 + std::exp(-double(gh_ptr[d])));
                        cpu_exact_kv[size_t(qh) * kQsaHeadDim + d] = float((acc[d] / l) * sig);
                    }
                }
            }

            const float* pre_p = h_prefill.data() + size_t(p) * kQsaNumHeads * kQsaHeadDim;
            worst_vs_cpu_exact_kv = std::max(worst_vs_cpu_exact_kv, compare_vecs(pre_p, cpu_exact_kv.data(), cpu_exact_kv.size()).max_abs);
            worst_vs_cpu_ref = std::max(worst_vs_cpu_ref, compare_vecs(pre_p, cpu_out.data(), cpu_out.size()).max_abs);

            // Check splits=1 AND splits=16 decode!
            uint32_t up = uint32_t(p);
            CHECK_HIP(hipMemcpy(d_pos, &up, sizeof(uint32_t), hipMemcpyHostToDevice));
            for (int sp : {1, 16}) {
                qsa_decode_attn(
                    d_qout + size_t(p) * kQsaNumHeads * kQsaHeadDim,
                    d_gout + size_t(p) * kQsaNumHeads * kQsaHeadDim,
                    kv, d_pos, nullptr, nullptr, d_dec_out, d_ws, ws_bytes, sp);
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<float> h_dec(kQsaNumHeads * kQsaHeadDim);
                CHECK_HIP(hipMemcpy(h_dec.data(), d_dec_out, h_dec.size() * sizeof(float), hipMemcpyDeviceToHost));
                worst_dec_vs_pre = std::max(worst_dec_vs_pre, compare_vecs(h_dec.data(), pre_p, h_dec.size()).max_abs);
                worst_vs_cpu_exact_kv = std::max(worst_vs_cpu_exact_kv, compare_vecs(h_dec.data(), cpu_exact_kv.data(), cpu_exact_kv.size()).max_abs);
            }
        }
        const float quant_ref_tol = (fmt == KvFormat::f16) ? 1e-4f : (fmt == KvFormat::q8_0 ? 2e-3f : 2e-2f);
        CHECK_TRUE(worst_vs_cpu_exact_kv < 2e-5f, "fmt=%s worst_vs_cpu_exact_kv=%g", kv_format_name(fmt), double(worst_vs_cpu_exact_kv));
        CHECK_TRUE(worst_vs_cpu_ref < quant_ref_tol, "fmt=%s worst_vs_cpu_ref=%g", kv_format_name(fmt), double(worst_vs_cpu_ref));
        CHECK_TRUE(worst_dec_vs_pre < 5e-6f, "fmt=%s worst_dec_vs_pre=%g", kv_format_name(fmt), double(worst_dec_vs_pre));
        std::printf("  PASS [%s paged]: exact_kv=%.2e, vs_cpu_quant=%.2e (ties=%d/65536), decode_vs_prefill=%.2e\n",
                    kv_format_name(fmt), double(worst_vs_cpu_exact_kv), double(worst_vs_cpu_ref),
                    quant_tie_diffs, double(worst_dec_vs_pre));

        CHECK_HIP(hipFree(d_qg));          CHECK_HIP(hipFree(d_k));
        CHECK_HIP(hipFree(d_v));           CHECK_HIP(hipFree(d_qw));
        CHECK_HIP(hipFree(d_kw));          CHECK_HIP(hipFree(d_qout));
        CHECK_HIP(hipFree(d_gout));        CHECK_HIP(hipFree(d_prefill_out));
        CHECK_HIP(hipFree(d_dec_out));     CHECK_HIP(hipFree(d_ck));
        CHECK_HIP(hipFree(d_cv));          CHECK_HIP(hipFree(d_ws));
        CHECK_HIP(hipFree(d_pos));
    }
    CHECK_HIP(hipFree(d_pt));
}

// ============================================================================
// Test 3: QSA 2,052 (513 blocks -> real eviction) & 2,055 (513 blocks + 3 tail)
//         Sequential T=1 Decode AND Chunked Prefill (chunk = 1, 3, 4, 7, 64, 512)
//         Across Scrambled Paged KV + Compact Indexer Cache + f16/q8_0/q4_0
// ============================================================================

void run_qsa_boundary_pipeline(
    const CpuRefModel& ref,
    KvFormat fmt,
    int chunk_size,
    bool use_decode_api,
    const std::vector<float>& cpu_out_2051,
    const std::vector<float>& cpu_out_2054,
    const std::vector<int32_t>& cpu_sel_2051,
    const std::vector<int32_t>& cpu_sel_2054,
    float& out_err_2051,
    float& out_err_2054) {
    const int T = ref.seq_len; // 2055
    const uint32_t n_pages = kv_pages_for_tokens(uint32_t(T)); // 33 pages (2112 tokens)
    const uint32_t n_phys_pages = n_pages + 7u;

    // Scrambled physical page table for session 1 (stride = n_pages).
    std::vector<int32_t> h_pt(2 * n_pages, 0);
    for (uint32_t lp = 0; lp < n_pages; ++lp) {
        // Bijective scramble in [0 .. n_phys_pages - 1].
        h_pt[n_pages + lp] = int32_t((lp * 17u + 5u) % n_phys_pages);
    }

    int32_t* d_pt = nullptr;
    void *d_ck = nullptr, *d_cv = nullptr;
    uint16_t* d_kp = nullptr;
    float* d_tail = nullptr;
    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;

    CHECK_HIP(hipMalloc(&d_pt,  h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_ck,  size_t(n_phys_pages) * qsa_kv_page_bytes(fmt)));
    CHECK_HIP(hipMalloc(&d_cv,  size_t(n_phys_pages) * qsa_kv_page_bytes(fmt)));
    CHECK_HIP(hipMalloc(&d_kp,  size_t(n_phys_pages) * qsa_idx_pooled_page_bytes()));
    CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
    CHECK_HIP(hipMalloc(&d_qw,  kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw,  kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, kQsaIdxHeadDim * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));

    QsaKvCacheView kv{d_ck, d_cv, fmt, fmt, d_pt, n_pages, 1u, 0u};
    QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, n_pages, 1u, 0u};

    const int max_c = std::min(chunk_size, T);
    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr, *d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_qg,    size_t(max_c) * kQsaNumHeads * 2 * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k,     size_t(max_c) * kQsaNumKvHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v,     size_t(max_c) * kQsaNumKvHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq,    size_t(max_c) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik,    size_t(max_c) * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qout,  size_t(max_c) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gout,  size_t(max_c) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqout, size_t(max_c) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out,   size_t(max_c) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));

    const uint32_t max_blocks = qsa_completed_blocks(uint32_t(T)); // 513
    const size_t ws_bytes = use_decode_api
        ? qsa_decode_workspace_bytes(max_blocks, 16)
        : qsa_prefill_workspace_bytes(max_c, max_blocks);
    void* d_ws = nullptr;
    CHECK_HIP(hipMalloc(&d_ws, std::max<size_t>(ws_bytes, 256)));
    uint32_t* d_pos = nullptr;
    CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));

    std::vector<float> got_2051(kQsaNumHeads * kQsaHeadDim, 0.0f);
    std::vector<float> got_2054(kQsaNumHeads * kQsaHeadDim, 0.0f);
    bool have_2051 = false, have_2054 = false;

    for (int start = 0; start < T; start += chunk_size) {
        const int c = std::min(chunk_size, T - start);
        CHECK_HIP(hipMemcpy(d_qg, ref.q_gate_raw.data() + size_t(start) * 8192, size_t(c) * 8192 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,  ref.k_raw_in.data()   + size_t(start) * 512,  size_t(c) * 512  * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,  ref.v_in.data()       + size_t(start) * 512,  size_t(c) * 512  * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq, ref.idx_q_raw.data()  + size_t(start) * 512,  size_t(c) * 512  * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik, ref.idx_k_raw.data()  + size_t(start) * 128,  size_t(c) * 128  * sizeof(float), hipMemcpyHostToDevice));

        if (use_decode_api) {
            CHECK_TRUE(c == 1, "use_decode_api requires chunk_size == 1");
            const uint32_t up = uint32_t(start);
            CHECK_HIP(hipMemcpy(d_pos, &up, sizeof(uint32_t), hipMemcpyHostToDevice));
            qsa_qkv_prep_and_store_decode(
                d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
                d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, d_pos);

            // Run attention on boundary positions (and a few earlier positions for coverage).
            if (start == 0 || start == 2047 || start == 2048 || start == 2051 || start == 2054) {
                qsa_decode_select_and_attn(
                    d_qout, d_gout, d_iqout, kv, ic, d_pos, max_blocks, d_out, d_ws, ws_bytes, 16);
                CHECK_HIP(hipDeviceSynchronize());
                if (start == 2051 || start == 2054) {
                    // Verify exact selected 512-block set from workspace!
                    const size_t scores_bytes = qsa_align_up(size_t(max_blocks) * sizeof(float));
                    const size_t sel_bytes    = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
                    std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
                    uint32_t gpu_cnt = 0;
                    CHECK_HIP(hipMemcpy(gpu_sel.data(), static_cast<unsigned char*>(d_ws) + scores_bytes,
                                        kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(&gpu_cnt, static_cast<unsigned char*>(d_ws) + scores_bytes + sel_bytes,
                                        sizeof(uint32_t), hipMemcpyDeviceToHost));
                    CHECK_TRUE(gpu_cnt == uint32_t(kQsaTopKBlocks), "pos=%d gpu_cnt=%u != 512", start, gpu_cnt);
                    const auto& ref_sel = (start == 2051) ? cpu_sel_2051 : cpu_sel_2054;
                    std::set<int32_t> s_gpu(gpu_sel.begin(), gpu_sel.end());
                    std::set<int32_t> s_ref(ref_sel.begin(), ref_sel.end());
                    CHECK_TRUE(s_gpu.size() == kQsaTopKBlocks, "duplicate blocks in gpu_sel at pos=%d", start);
                    CHECK_TRUE(s_gpu == s_ref, "selected 512-block set mismatch at pos=%d (decode)", start);

                    auto& dst = (start == 2051) ? got_2051 : got_2054;
                    CHECK_HIP(hipMemcpy(dst.data(), d_out, dst.size() * sizeof(float), hipMemcpyDeviceToHost));
                    if (start == 2051) have_2051 = true; else have_2054 = true;
                }
            }
        } else {
            qsa_qkv_prep_and_store_prefill(
                d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
                d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, uint32_t(start), c);

            const bool contains_target =
                (start <= 2051 && 2051 < start + c) || (start <= 2054 && 2054 < start + c);
            if (contains_target) {
                qsa_prefill_attn(d_qout, d_gout, d_iqout, kv, ic, uint32_t(start), c, d_out, d_ws, ws_bytes);
                CHECK_HIP(hipDeviceSynchronize());

                const uint32_t max_vis = (uint32_t(start) + uint32_t(c)) >> 2;
                const size_t scores_bytes = qsa_align_up(size_t(c) * size_t(max_vis) * sizeof(float));
                const size_t sel_bytes    = qsa_align_up(size_t(c) * size_t(kQsaTopKBlocks) * sizeof(int32_t));

                for (int target : {2051, 2054}) {
                    if (start <= target && target < start + c) {
                        const int lt = target - start;
                        std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
                        uint32_t gpu_cnt = 0;
                        CHECK_HIP(hipMemcpy(
                            gpu_sel.data(),
                            static_cast<unsigned char*>(d_ws) + scores_bytes + size_t(lt) * kQsaTopKBlocks * sizeof(int32_t),
                            kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                        CHECK_HIP(hipMemcpy(
                            &gpu_cnt,
                            static_cast<unsigned char*>(d_ws) + scores_bytes + sel_bytes + size_t(lt) * sizeof(uint32_t),
                            sizeof(uint32_t), hipMemcpyDeviceToHost));
                        CHECK_TRUE(gpu_cnt == uint32_t(kQsaTopKBlocks),
                                   "chunk=%d pos=%d gpu_cnt=%u != 512", chunk_size, target, gpu_cnt);
                        const auto& ref_sel = (target == 2051) ? cpu_sel_2051 : cpu_sel_2054;
                        std::set<int32_t> s_gpu(gpu_sel.begin(), gpu_sel.end());
                        std::set<int32_t> s_ref(ref_sel.begin(), ref_sel.end());
                        CHECK_TRUE(s_gpu.size() == kQsaTopKBlocks,
                                   "duplicate blocks in prefill gpu_sel chunk=%d pos=%d", chunk_size, target);
                        CHECK_TRUE(s_gpu == s_ref,
                                   "selected 512-block set mismatch chunk=%d pos=%d", chunk_size, target);

                        auto& dst = (target == 2051) ? got_2051 : got_2054;
                        CHECK_HIP(hipMemcpy(dst.data(), d_out + size_t(lt) * kQsaNumHeads * kQsaHeadDim,
                                            dst.size() * sizeof(float), hipMemcpyDeviceToHost));
                        if (target == 2051) have_2051 = true; else have_2054 = true;
                    }
                }
            }
        }
    }

    CHECK_TRUE(have_2051 && have_2054, "missing boundary outputs");
    out_err_2051 = compare_vecs(got_2051.data(), cpu_out_2051.data(), cpu_out_2051.size()).max_abs;
    out_err_2054 = compare_vecs(got_2054.data(), cpu_out_2054.data(), cpu_out_2054.size()).max_abs;

    CHECK_HIP(hipFree(d_pt));  CHECK_HIP(hipFree(d_ck));    CHECK_HIP(hipFree(d_cv));
    CHECK_HIP(hipFree(d_kp));  CHECK_HIP(hipFree(d_tail));  CHECK_HIP(hipFree(d_qw));
    CHECK_HIP(hipFree(d_kw));  CHECK_HIP(hipFree(d_iqw));   CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_qg));  CHECK_HIP(hipFree(d_k));     CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_iq));  CHECK_HIP(hipFree(d_ik));    CHECK_HIP(hipFree(d_qout));
    CHECK_HIP(hipFree(d_gout));CHECK_HIP(hipFree(d_iqout)); CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_ws));  CHECK_HIP(hipFree(d_pos));
}

void test_qsa_2052_and_2055_boundaries() {
    std::printf("[Test 3] QSA 2,052 (513 blocks -> real eviction) & 2,055 (+3 tail) boundaries...\n");
    constexpr int T = 2055; // pos 0..2054; pos=2051 => 2052 tokens (513 blocks, 0 tail); pos=2054 => 2055 tokens (513 blocks, 3 tail)
    CpuRefModel ref;
    ref.generate(T, 3003ULL);

    // With deterministic smaller-index tie-breaking (a < b wins on equal scores),
    // the evicted block is the one with minimal score and LARGEST index among ties.
    const auto scores_2051 = ref.cpu_indexer_scores_at(2051);
    const auto scores_2054 = ref.cpu_indexer_scores_at(2054);
    auto find_evicted_block = [](const std::vector<float>& s) {
        int worst = 0;
        for (int i = 1; i < int(s.size()); ++i) {
            if (s[size_t(i)] < s[size_t(worst)] ||
                (s[size_t(i)] == s[size_t(worst)] && i > worst)) {
                worst = i;
            }
        }
        return worst;
    };
    const int evicted_2051 = find_evicted_block(scores_2051);
    const int evicted_2054 = find_evicted_block(scores_2054);

    auto check_margin = [](const std::vector<float>& s) {
        std::vector<float> sorted = s;
        std::sort(sorted.begin(), sorted.end());
        return sorted[1] - sorted[0];
    };
    std::printf("  Info: 513 blocks at pos=2051 -> evicted block=%d (score=%.4f, margin=%.4f); "
                "pos=2054 -> evicted block=%d (score=%.4f, margin=%.4f)\n",
                evicted_2051, double(scores_2051[size_t(evicted_2051)]), double(check_margin(scores_2051)),
                evicted_2054, double(scores_2054[size_t(evicted_2054)]), double(check_margin(scores_2054)));

    const auto sel_2051 = ref.cpu_top512_at(2051);
    const auto sel_2054 = ref.cpu_top512_at(2054);
    CHECK_TRUE(sel_2051.size() == kQsaTopKBlocks && sel_2054.size() == kQsaTopKBlocks, "expected 512 blocks");
    CHECK_TRUE(std::find(sel_2051.begin(), sel_2051.end(), evicted_2051) == sel_2051.end(), "evicted block still present!");

    // Check sequential T=1 decode AND all requested chunk sizes {1, 3, 4, 7, 64, 512} for f16,
    // plus q8_0 and q4_0 paged KV checks!
    const auto cpu_f16_2051 = ref.cpu_qsa_attn_at(2051, KvFormat::f16, KvFormat::f16);
    const auto cpu_f16_2054 = ref.cpu_qsa_attn_at(2054, KvFormat::f16, KvFormat::f16);

    // 1. Sequential T=1 decode API
    float e2051 = 0.0f, e2054 = 0.0f;
    run_qsa_boundary_pipeline(ref, KvFormat::f16, 1, true, cpu_f16_2051, cpu_f16_2054, sel_2051, sel_2054, e2051, e2054);
    CHECK_TRUE(e2051 < 2e-5f && e2054 < 2e-5f, "T=1 decode f16 err=(%g, %g)", double(e2051), double(e2054));
    std::printf("  PASS [T=1 decode f16]:   pos=2051(2052 tok) err=%.2e, pos=2054(2055 tok) err=%.2e (exact 512-set match)\n",
                double(e2051), double(e2054));

    // 2. Chunked prefill across chunk = {1, 3, 4, 7, 64, 512}
    for (int chunk : {1, 3, 4, 7, 64, 512}) {
        run_qsa_boundary_pipeline(ref, KvFormat::f16, chunk, false, cpu_f16_2051, cpu_f16_2054, sel_2051, sel_2054, e2051, e2054);
        CHECK_TRUE(e2051 < 2e-5f && e2054 < 2e-5f, "chunk=%d f16 err=(%g, %g)", chunk, double(e2051), double(e2054));
        std::printf("  PASS [prefill chunk=%3d]: pos=2051(2052 tok) err=%.2e, pos=2054(2055 tok) err=%.2e (exact 512-set match)\n",
                    chunk, double(e2051), double(e2054));
    }

    // 3. Verify q8_0 and q4_0 paged KV at 2,052 & 2,055 boundaries (decode + chunk=64 prefill)
    for (KvFormat fmt : {KvFormat::q8_0, KvFormat::q4_0}) {
        const auto cpu_q_2051 = ref.cpu_qsa_attn_at(2051, fmt, fmt);
        const auto cpu_q_2054 = ref.cpu_qsa_attn_at(2054, fmt, fmt);
        const float q_tol = (fmt == KvFormat::q8_0) ? 2e-3f : 2e-2f;
        run_qsa_boundary_pipeline(ref, fmt, 1, true, cpu_q_2051, cpu_q_2054, sel_2051, sel_2054, e2051, e2054);
        CHECK_TRUE(e2051 < q_tol && e2054 < q_tol, "decode %s err=(%g, %g)", kv_format_name(fmt), double(e2051), double(e2054));
        float p2051 = 0.0f, p2054 = 0.0f;
        run_qsa_boundary_pipeline(ref, fmt, 64, false, cpu_q_2051, cpu_q_2054, sel_2051, sel_2054, p2051, p2054);
        CHECK_TRUE(p2051 < q_tol && p2054 < q_tol, "prefill %s err=(%g, %g)", kv_format_name(fmt), double(p2051), double(p2054));
        std::printf("  PASS [%s paged 2052/2055]: decode=(%.2e, %.2e) prefill64=(%.2e, %.2e)\n",
                    kv_format_name(fmt), double(e2051), double(e2054), double(p2051), double(p2054));
    }

    // 4. Verify explicitly that block 512 (the current completed block at pos=2051) IS evicted if it has the lowest score,
    //    while the 3 tail tokens {2052, 2053, 2054} at pos=2054 are STILL unconditionally attended!
    CpuRefModel ref_evict512 = ref;
    for (int t = 2048; t < 2052; ++t) {
        for (int d = 0; d < kQsaIdxHeadDim; ++d) {
            ref_evict512.idx_k_raw[size_t(t) * kQsaIdxHeadDim + d] = 0.0f; // zero vector -> score[512] == 0.0f!
        }
    }
    // Push all blocks 0..511 to strictly positive scores at pos=2051 and 2054.
    for (int t = 0; t < 2048; ++t) {
        ref_evict512.idx_k_raw[size_t(t) * kQsaIdxHeadDim + 64] = 5.0f; // unrotated dim 64
    }
    for (int pos_q : {2051, 2054}) {
        for (int h = 0; h < kQsaIdxNumHeads; ++h) {
            ref_evict512.idx_q_raw[size_t(pos_q) * 512 + h * 128 + 64] = 5.0f;
        }
    }
    ref_evict512.compute_prepped();
    const auto sel512_2051 = ref_evict512.cpu_top512_at(2051);
    const auto sel512_2054 = ref_evict512.cpu_top512_at(2054);
    CHECK_TRUE(std::find(sel512_2051.begin(), sel512_2051.end(), 512) == sel512_2051.end(),
               "expected block 512 to be evicted at pos=2051");
    CHECK_TRUE(std::find(sel512_2054.begin(), sel512_2054.end(), 512) == sel512_2054.end(),
               "expected block 512 to be evicted at pos=2054");
    const auto c512_2051 = ref_evict512.cpu_qsa_attn_at(2051, KvFormat::f16, KvFormat::f16);
    const auto c512_2054 = ref_evict512.cpu_qsa_attn_at(2054, KvFormat::f16, KvFormat::f16);
    run_qsa_boundary_pipeline(ref_evict512, KvFormat::f16, 64, false, c512_2051, c512_2054, sel512_2051, sel512_2054, e2051, e2054);
    CHECK_TRUE(e2051 < 2e-5f && e2054 < 2e-5f, "evict-block-512 err=(%g, %g)", double(e2051), double(e2054));
    std::printf("  PASS [explicit block-512 eviction + tail-3 kept]: err=(%.2e, %.2e)\n",
                double(e2051), double(e2054));
}

// ============================================================================
// Test 4: Radix Top-512 Stress (Ties, All-Zero, 50,000 Blocks = 200k Context) +
//         Optional Raw Buffer Tail Rebuild + Long-Context Decode Latency Check
// ============================================================================

void test_radix_topk_stress_and_long_context_perf() {
    std::printf("[Test 4] Radix Top-512 tie-breaking stress & 200k-context (50,000 blocks) timing...\n");

    auto check_case = [](const char* name, const std::vector<float>& scores) {
        const uint32_t N = uint32_t(scores.size());
        const uint32_t pos = N * 4u - 1u; // (pos + 1) / 4 == N

        float* d_sc = nullptr;
        uint32_t* d_pos = nullptr;
        int32_t* d_sel = nullptr;
        uint32_t* d_cnt = nullptr;
        void* d_rscratch = nullptr;
        CHECK_HIP(hipMalloc(&d_sc,  N * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sel, kQsaTopKBlocks * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_cnt, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_rscratch, qsa_radix_scratch_bytes()));
        CHECK_HIP(hipMemcpy(d_sc,  scores.data(), N * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));

        std::vector<int32_t> ref_idx(N);
        std::iota(ref_idx.begin(), ref_idx.end(), 0);
        std::partial_sort(ref_idx.begin(), ref_idx.begin() + kQsaTopKBlocks, ref_idx.end(),
                          [&](int32_t a, int32_t b) {
                              const float va = (scores[size_t(a)] == 0.0f) ? 0.0f : scores[size_t(a)];
                              const float vb = (scores[size_t(b)] == 0.0f) ? 0.0f : scores[size_t(b)];
                              if (va != vb) return va > vb;
                              return a < b;
                          });
        ref_idx.resize(kQsaTopKBlocks);
        std::set<int32_t> s_ref(ref_idx.begin(), ref_idx.end());

        // Verify BOTH 1-CTA fallback and 64-CTA parallel radix selector!
        for (int mode = 0; mode < 2; ++mode) {
            CHECK_HIP(hipMemset(d_sel, 0xFF, kQsaTopKBlocks * sizeof(int32_t)));
            if (mode == 0) {
                qsa_top512_select_decode(d_sc, d_pos, d_sel, d_cnt);
            } else {
                qsa_top512_select_decode(d_sc, d_pos, d_sel, d_cnt, nullptr, d_rscratch, qsa_radix_scratch_bytes());
            }
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
            uint32_t gpu_cnt = 0;
            CHECK_HIP(hipMemcpy(gpu_sel.data(), d_sel, kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(&gpu_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost));
            CHECK_TRUE(gpu_cnt == uint32_t(kQsaTopKBlocks), "%s (mode=%d): cnt=%u", name, mode, gpu_cnt);

            std::set<int32_t> s_gpu(gpu_sel.begin(), gpu_sel.end());
            CHECK_TRUE(s_gpu.size() == kQsaTopKBlocks, "%s (mode=%d): duplicate indices", name, mode);
            CHECK_TRUE(s_gpu == s_ref, "%s (mode=%d): top-512 set mismatch!", name, mode);
        }

        CHECK_HIP(hipFree(d_sc));
        CHECK_HIP(hipFree(d_pos));
        CHECK_HIP(hipFree(d_sel));
        CHECK_HIP(hipFree(d_cnt));
        CHECK_HIP(hipFree(d_rscratch));
    };

    // Case A: 513 all-zero scores (smaller-index tie-break must pick 0..511, evict 512)
    check_case("all_zero_513", std::vector<float>(513, 0.0f));

    // Case B: 513 scores with -0.0f and +0.0f mixed + 100 higher ties
    {
        std::vector<float> s(513, 0.0f);
        for (int i = 0; i < 513; ++i) s[size_t(i)] = (i & 1) ? -0.0f : 0.0f;
        for (int i = 10; i < 110; ++i) s[size_t(i)] = 2.5f;
        check_case("mixed_ties_513", s);
    }

    // Case C: 513 strictly ascending (evicts block 0)
    {
        std::vector<float> s(513);
        for (int i = 0; i < 513; ++i) s[size_t(i)] = float(i) * 0.01f;
        check_case("ascending_513", s);
    }

    // Case D: 50,000 blocks (200k context) with 60% ReLU zeros + 40% random positives
    std::vector<float> s50k(50000, 0.0f);
    {
        Rng rng(4004ULL);
        for (int i = 0; i < 50000; ++i) {
            const float v = rng.uniform(-1.5f, 1.0f);
            s50k[size_t(i)] = (v > 0.0f) ? v : 0.0f;
        }
        check_case("sparse_50000_blocks_200k", s50k);
    }

    // Quick latency sanity check at 200k context (50,000 blocks = 12.8 MiB FP16 k_pooled)
    {
        constexpr uint32_t kBlocks = 50000;
        constexpr uint32_t kPos = kBlocks * 4u - 1u; // 199,999
        uint16_t* d_kp = nullptr;
        float* d_iq = nullptr;
        float* d_sc = nullptr;
        int32_t* d_sel = nullptr;
        uint32_t* d_cnt = nullptr;
        uint32_t* d_pos = nullptr;
        void* d_rscratch = nullptr;

        CHECK_HIP(hipMalloc(&d_kp,  size_t(kBlocks) * kQsaIdxHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_iq,  kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_sc,  size_t(kBlocks) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_sel, kQsaTopKBlocks * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_cnt, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_rscratch, qsa_radix_scratch_bytes()));

        CHECK_HIP(hipMemset(d_kp, 0x3C, size_t(kBlocks) * kQsaIdxHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(d_sc, s50k.data(), size_t(kBlocks) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos, &kPos, sizeof(uint32_t), hipMemcpyHostToDevice));
        std::vector<float> h_iq(kQsaIdxNumHeads * kQsaIdxHeadDim, 0.1f);
        CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));

        QsaIndexerCacheView ic{d_kp, nullptr, nullptr, nullptr, 0, 0, kBlocks};

        // Warmup
        qsa_indexer_score_decode(d_iq, ic, d_pos, d_sc, false);
        qsa_top512_select_decode(d_sc, d_pos, d_sel, d_cnt, nullptr, d_rscratch, qsa_radix_scratch_bytes());
        CHECK_HIP(hipDeviceSynchronize());

        hipEvent_t e0, e1, e2, e3;
        CHECK_HIP(hipEventCreate(&e0));
        CHECK_HIP(hipEventCreate(&e1));
        CHECK_HIP(hipEventCreate(&e2));
        CHECK_HIP(hipEventCreate(&e3));

        constexpr int kIters = 20;
        CHECK_HIP(hipEventRecord(e0));
        for (int it = 0; it < kIters; ++it) {
            qsa_indexer_score_decode(d_iq, ic, d_pos, d_sc, false);
        }
        CHECK_HIP(hipEventRecord(e1));
        // Re-upload sparse distribution before timing radix select
        CHECK_HIP(hipMemcpy(d_sc, s50k.data(), size_t(kBlocks) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipEventRecord(e2));
        for (int it = 0; it < kIters; ++it) {
            qsa_top512_select_decode(d_sc, d_pos, d_sel, d_cnt, nullptr, d_rscratch, qsa_radix_scratch_bytes());
        }
        CHECK_HIP(hipEventRecord(e3));
        CHECK_HIP(hipEventSynchronize(e3));

        float ms_score = 0.0f, ms_sel = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms_score, e0, e1));
        CHECK_HIP(hipEventElapsedTime(&ms_sel, e2, e3));
        std::printf("  PASS [50,000 blocks / 200k ctx]: all tie/stress cases exact (1-CTA + 64-CTA); "
                    "avg indexer_score=%.2f us, top512_select_64cta=%.2f us\n",
                    double(ms_score * 1000.0f / kIters),
                    double(ms_sel * 1000.0f / kIters));

        CHECK_HIP(hipEventDestroy(e0));
        CHECK_HIP(hipEventDestroy(e1));
        CHECK_HIP(hipEventDestroy(e2));
        CHECK_HIP(hipEventDestroy(e3));
        CHECK_HIP(hipFree(d_kp));       CHECK_HIP(hipFree(d_iq));
        CHECK_HIP(hipFree(d_sc));       CHECK_HIP(hipFree(d_sel));
        CHECK_HIP(hipFree(d_cnt));      CHECK_HIP(hipFree(d_pos));
        CHECK_HIP(hipFree(d_rscratch));
    }

    // Verify optional k_raw_optional + qsa_indexer_rebuild_tail for mid-block prefix truncation
    {
        constexpr int T = 11; // 2 blocks + 3 tail
        CpuRefModel ref;
        ref.generate(T, 5005ULL);

        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qout = nullptr, *d_iqout = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr;
        uint16_t *d_kp = nullptr, *d_kraw_opt = nullptr;
        float *d_tail = nullptr;

        CHECK_HIP(hipMalloc(&d_qg, ref.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,  ref.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,  ref.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw, kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw, kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq, ref.idx_q_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik, ref.idx_k_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qout, ref.q_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqout, ref.idx_q_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ck, size_t(T) * kv_token_bytes(KvFormat::f16, kQsaNumKvHeads, kQsaHeadDim)));
        CHECK_HIP(hipMalloc(&d_cv, size_t(T) * kv_token_bytes(KvFormat::f16, kQsaNumKvHeads, kQsaHeadDim)));
        CHECK_HIP(hipMalloc(&d_kp, size_t(4) * kQsaIdxHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_kraw_opt, size_t(T) * kQsaIdxHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));

        CHECK_HIP(hipMemcpy(d_qg,  ref.q_gate_raw.data(), ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   ref.k_raw_in.data(),   ref.k_raw_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   ref.v_in.data(),       ref.v_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),   kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),   kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  ref.idx_q_raw.data(),  ref.idx_q_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  ref.idx_k_raw.data(),  ref.idx_k_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));

        QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, nullptr, 0, 0, uint32_t(T)};
        QsaIndexerCacheView ic{d_kp, d_tail, d_kraw_opt, nullptr, 0, 0, 4};

        qsa_qkv_prep_and_store_prefill(
            d_qg, d_k, d_v, d_qw, d_kw, d_qout, nullptr, kv,
            d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, 0u, T);
        // Truncate back to seq_len = 6 (block 0 complete, tail = {pos 4, pos 5})!
        CHECK_HIP(hipMemset(d_tail, 0, qsa_idx_tail_bytes()));
        qsa_indexer_rebuild_tail(ic, 6u);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_tail(2 * kQsaIdxHeadDim);
        CHECK_HIP(hipMemcpy(h_tail.data(), d_tail, h_tail.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int r = 0; r < 2; ++r) {
            for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                const float exp_v = f32_round_f16(ref.idx_k_raw[size_t(4 + r) * kQsaIdxHeadDim + d]);
                CHECK_TRUE(std::fabs(h_tail[size_t(r) * kQsaIdxHeadDim + d] - exp_v) == 0.0f,
                           "rebuild_tail mismatch at r=%d d=%d", r, d);
            }
        }
        std::printf("  PASS [optional k_raw_optional + rebuild_tail prefix truncation]\n");

        CHECK_HIP(hipFree(d_qg));      CHECK_HIP(hipFree(d_k));    CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_qw));      CHECK_HIP(hipFree(d_kw));   CHECK_HIP(hipFree(d_iq));
        CHECK_HIP(hipFree(d_ik));      CHECK_HIP(hipFree(d_iqw));  CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qout));    CHECK_HIP(hipFree(d_iqout));CHECK_HIP(hipFree(d_ck));
        CHECK_HIP(hipFree(d_cv));      CHECK_HIP(hipFree(d_kp));   CHECK_HIP(hipFree(d_kraw_opt));
        CHECK_HIP(hipFree(d_tail));
    }
}

// ============================================================================
// Test 5: HIP-Graph Capture + Replay Across Dense (2047) -> Evict (2051) ->
//         Tail (2054) Transitions + 200k-Context Graph Replay Timing
// ============================================================================

void test_hip_graph_capture_and_timing() {
    std::printf("[Test 5] HIP-Graph capture/replay across 2048/2052/2055 boundary + 200k graph timing...\n");
    constexpr uint32_t kBlocks = 50000;
    constexpr uint32_t kPos = kBlocks * 4u - 1u;

    std::vector<float> s50k(kBlocks, 0.0f);
    Rng rng(6006ULL);
    for (uint32_t i = 0; i < kBlocks; ++i) {
        const float v = rng.uniform(-1.5f, 1.0f);
        s50k[i] = (v > 0.0f) ? v : 0.0f;
    }

    uint16_t* d_kp = nullptr;
    float *d_iq = nullptr, *d_sc = nullptr;
    int32_t* d_sel = nullptr;
    uint32_t *d_cnt = nullptr, *d_pos = nullptr;
    void* d_rscratch = nullptr;

    CHECK_HIP(hipMalloc(&d_kp,  size_t(kBlocks) * kQsaIdxHeadDim * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_iq,  kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sc,  size_t(kBlocks) * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sel, kQsaTopKBlocks * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_cnt, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_rscratch, qsa_radix_scratch_bytes()));

    CHECK_HIP(hipMemset(d_kp, 0x3C, size_t(kBlocks) * kQsaIdxHeadDim * sizeof(uint16_t)));
    CHECK_HIP(hipMemcpy(d_sc, s50k.data(), size_t(kBlocks) * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pos, &kPos, sizeof(uint32_t), hipMemcpyHostToDevice));
    std::vector<float> h_iq(kQsaIdxNumHeads * kQsaIdxHeadDim, 0.1f);
    CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));

    QsaIndexerCacheView ic{d_kp, nullptr, nullptr, nullptr, 0, 0, kBlocks};

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    // Capture top512_select (64-CTA) in a HIP Graph and verify dynamic pos transition 2047 -> 50000*4-1!
    hipGraph_t g_sel = nullptr;
    hipGraphExec_t exec_sel = nullptr;
    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    qsa_top512_select_decode(d_sc, d_pos, d_sel, d_cnt, stream, d_rscratch, qsa_radix_scratch_bytes());
    CHECK_HIP(hipStreamEndCapture(stream, &g_sel));
    CHECK_HIP(hipGraphInstantiate(&exec_sel, g_sel, nullptr, nullptr, 0));

    // Replay at pos = 2047 (512 blocks -> dense bypass: count == 512 without touching scores)
    uint32_t p_short = 2047u;
    CHECK_HIP(hipMemcpyAsync(d_pos, &p_short, sizeof(uint32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipGraphLaunch(exec_sel, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    uint32_t cnt_short = 0;
    CHECK_HIP(hipMemcpy(&cnt_short, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost));
    CHECK_TRUE(cnt_short == 512u, "graph bypass count=%u != 512", cnt_short);

    // Replay at pos = 199,999 (50,000 blocks -> full 64-CTA radix select) without re-capturing!
    CHECK_HIP(hipMemcpyAsync(d_pos, &kPos, sizeof(uint32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipGraphLaunch(exec_sel, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    // Verify graph output matches exact CPU top-512!
    std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
    uint32_t gpu_cnt = 0;
    CHECK_HIP(hipMemcpy(gpu_sel.data(), d_sel, kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&gpu_cnt, d_cnt, sizeof(uint32_t), hipMemcpyDeviceToHost));
    CHECK_TRUE(gpu_cnt == uint32_t(kQsaTopKBlocks), "graph 50k cnt=%u", gpu_cnt);

    std::vector<int32_t> ref_idx(kBlocks);
    std::iota(ref_idx.begin(), ref_idx.end(), 0);
    std::partial_sort(ref_idx.begin(), ref_idx.begin() + kQsaTopKBlocks, ref_idx.end(),
                      [&](int32_t a, int32_t b) {
                          if (s50k[size_t(a)] != s50k[size_t(b)]) return s50k[size_t(a)] > s50k[size_t(b)];
                          return a < b;
                      });
    ref_idx.resize(kQsaTopKBlocks);
    CHECK_TRUE(std::set<int32_t>(gpu_sel.begin(), gpu_sel.end()) ==
               std::set<int32_t>(ref_idx.begin(), ref_idx.end()),
               "HIP Graph replay top-512 set mismatch!");

    // Time HIP-Graph replay of indexer_score + top512_select at 50,000 blocks (200k ctx)
    hipGraph_t g_score = nullptr;
    hipGraphExec_t exec_score = nullptr;
    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    qsa_indexer_score_decode(d_iq, ic, d_pos, d_sc, false, stream);
    CHECK_HIP(hipStreamEndCapture(stream, &g_score));
    CHECK_HIP(hipGraphInstantiate(&exec_score, g_score, nullptr, nullptr, 0));

    hipEvent_t e0, e1, e2, e3;
    CHECK_HIP(hipEventCreate(&e0)); CHECK_HIP(hipEventCreate(&e1));
    CHECK_HIP(hipEventCreate(&e2)); CHECK_HIP(hipEventCreate(&e3));
    constexpr int kIters = 50;

    CHECK_HIP(hipGraphLaunch(exec_score, stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) CHECK_HIP(hipGraphLaunch(exec_score, stream));
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipMemcpyAsync(d_sc, s50k.data(), size_t(kBlocks) * sizeof(float), hipMemcpyHostToDevice, stream));
    CHECK_HIP(hipGraphLaunch(exec_sel, stream));
    CHECK_HIP(hipEventRecord(e2, stream));
    for (int it = 0; it < kIters; ++it) CHECK_HIP(hipGraphLaunch(exec_sel, stream));
    CHECK_HIP(hipEventRecord(e3, stream));
    CHECK_HIP(hipEventSynchronize(e3));

    float ms_score = 0.0f, ms_sel = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&ms_score, e0, e1));
    CHECK_HIP(hipEventElapsedTime(&ms_sel, e2, e3));
    std::printf("  PASS [HIP Graph 200k ctx]: dynamic pos switch verified; "
                "graph indexer_score=%.2f us, graph top512_select_64cta=%.2f us\n",
                double(ms_score * 1000.0f / kIters),
                double(ms_sel * 1000.0f / kIters));

    CHECK_HIP(hipEventDestroy(e0)); CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipEventDestroy(e2)); CHECK_HIP(hipEventDestroy(e3));
    CHECK_HIP(hipGraphExecDestroy(exec_score)); CHECK_HIP(hipGraphDestroy(g_score));
    CHECK_HIP(hipGraphExecDestroy(exec_sel));   CHECK_HIP(hipGraphDestroy(g_sel));
    CHECK_HIP(hipStreamDestroy(stream));
    CHECK_HIP(hipFree(d_kp));       CHECK_HIP(hipFree(d_iq));
    CHECK_HIP(hipFree(d_sc));       CHECK_HIP(hipFree(d_sel));
    CHECK_HIP(hipFree(d_cnt));      CHECK_HIP(hipFree(d_pos));
    CHECK_HIP(hipFree(d_rscratch));
}

// ============================================================================
// Test 6: Fused BF16 Indexer q_proj + k_proj Parity & Fused BlockQ8_1 Emit Parity
// ============================================================================

inline uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    // Round to nearest even BF16
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void verify_q8_1_parity(
    const char* label,
    const std::vector<g4::quant::BlockQ8_1>& got,
    const std::vector<g4::quant::BlockQ8_1>& ref) {
    CHECK_TRUE(got.size() == ref.size(), "%s: BlockQ8_1 size mismatch", label);
    int qs_diffs = 0;
    float max_d_err = 0.0f;
    float max_s_err = 0.0f;
    for (size_t b = 0; b < got.size(); ++b) {
        const float gd = f16_bits_to_f32(got[b].d);
        const float rd = f16_bits_to_f32(ref[b].d);
        const float gs = f16_bits_to_f32(got[b].s);
        const float rs = f16_bits_to_f32(ref[b].s);
        max_d_err = std::max(max_d_err, std::fabs(gd - rd));
        max_s_err = std::max(max_s_err, std::fabs(gs - rs));
        for (int i = 0; i < 32; ++i) {
            const int diff = std::abs(int(got[b].qs[i]) - int(ref[b].qs[i]));
            CHECK_TRUE(diff <= 1, "%s: block %zu elem %d qs diff=%d (got=%d ref=%d)",
                       label, b, i, diff, int(got[b].qs[i]), int(ref[b].qs[i]));
            if (diff != 0) ++qs_diffs;
        }
    }
    CHECK_TRUE(max_d_err <= 1e-6f && max_s_err <= 1e-3f && qs_diffs <= 4,
               "%s: q8_1 parity failed (max_d=%.2e max_s=%.2e qs_diffs=%d)",
               label, double(max_d_err), double(max_s_err), qs_diffs);
}

void test_bf16_idx_qk_and_q8_1_emit_parity() {
    std::printf("[Test 6] Fused BF16 idx q_proj+k_proj parity & fused BlockQ8_1 emit parity...\n");
    Rng rng(7007ULL);

    // 6A. qsa_idx_qk_proj_bf16_decode parity for batch = 1 and batch = 4 (+ HIP Graph replay)
    {
        constexpr int kCols = 2048;
        constexpr int kQRows = 512;
        constexpr int kKRows = 128;
        constexpr int kBatch = 4;

        std::vector<uint16_t> h_wq(size_t(kQRows) * kCols);
        std::vector<uint16_t> h_wk(size_t(kKRows) * kCols);
        std::vector<float> h_x(size_t(kBatch) * kCols);
        for (auto& v : h_wq) v = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_wk) v = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_x)  v = rng.uniform(-1.0f, 1.0f);

        std::vector<float> ref_yq(size_t(kBatch) * kQRows, 0.0f);
        std::vector<float> ref_yk(size_t(kBatch) * kKRows, 0.0f);
        for (int b = 0; b < kBatch; ++b) {
            for (int r = 0; r < kQRows; ++r) {
                double s = 0.0;
                for (int c = 0; c < kCols; ++c) {
                    s += double(bf16_bits_to_f32(h_wq[size_t(r) * kCols + c])) * double(h_x[size_t(b) * kCols + c]);
                }
                ref_yq[size_t(b) * kQRows + r] = float(s);
            }
            for (int r = 0; r < kKRows; ++r) {
                double s = 0.0;
                for (int c = 0; c < kCols; ++c) {
                    s += double(bf16_bits_to_f32(h_wk[size_t(r) * kCols + c])) * double(h_x[size_t(b) * kCols + c]);
                }
                ref_yk[size_t(b) * kKRows + r] = float(s);
            }
        }

        uint16_t *d_wq = nullptr, *d_wk = nullptr;
        float *d_x = nullptr, *d_yq = nullptr, *d_yk = nullptr;
        CHECK_HIP(hipMalloc(&d_wq, h_wq.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_wk, h_wk.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_x,  h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yq, ref_yq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk, ref_yk.size() * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_wq, h_wq.data(), h_wq.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wk, h_wk.data(), h_wk.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(float), hipMemcpyHostToDevice));

        g4::quant::TensorRef rq{d_wq, g4::quant::GgmlType::BF16, kQRows, kCols, 1};
        g4::quant::TensorRef rk{d_wk, g4::quant::GgmlType::BF16, kKRows, kCols, 1};

        // Test batch=1 via TensorRef overload + HIP Graph
        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));
        hipGraph_t g = nullptr;
        hipGraphExec_t exec = nullptr;
        CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        qsa_idx_qk_proj_bf16_decode(rq, rk, d_x, d_yq, d_yk, 1, stream);
        CHECK_HIP(hipStreamEndCapture(stream, &g));
        CHECK_HIP(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CHECK_HIP(hipGraphLaunch(exec, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> got_yq1(kQRows), got_yk1(kKRows);
        CHECK_HIP(hipMemcpy(got_yq1.data(), d_yq, kQRows * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_yk1.data(), d_yk, kKRows * sizeof(float), hipMemcpyDeviceToHost));
        const auto eq1 = compare_vecs(got_yq1.data(), ref_yq.data(), kQRows);
        const auto ek1 = compare_vecs(got_yk1.data(), ref_yk.data(), kKRows);
        CHECK_TRUE(eq1.max_abs < 5e-5f && ek1.max_abs < 5e-5f,
                   "BF16 idx qk B=1 err=(%g, %g)", double(eq1.max_abs), double(ek1.max_abs));

        // Test batch=4 eager
        qsa_idx_qk_proj_bf16_decode(d_wq, d_wk, d_x, d_yq, d_yk, kBatch, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<float> got_yq4(ref_yq.size()), got_yk4(ref_yk.size());
        CHECK_HIP(hipMemcpy(got_yq4.data(), d_yq, ref_yq.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_yk4.data(), d_yk, ref_yk.size() * sizeof(float), hipMemcpyDeviceToHost));
        const auto eq4 = compare_vecs(got_yq4.data(), ref_yq.data(), ref_yq.size());
        const auto ek4 = compare_vecs(got_yk4.data(), ref_yk.data(), ref_yk.size());
        CHECK_TRUE(eq4.max_abs < 5e-5f && ek4.max_abs < 5e-5f,
                   "BF16 idx qk B=4 err=(%g, %g)", double(eq4.max_abs), double(ek4.max_abs));
        std::printf("  PASS [qsa_idx_qk_proj_bf16_decode]: B=1(graph) err=(%.2e, %.2e), B=4 err=(%.2e, %.2e)\n",
                    double(eq1.max_abs), double(ek1.max_abs), double(eq4.max_abs), double(ek4.max_abs));

        CHECK_HIP(hipGraphExecDestroy(exec)); CHECK_HIP(hipGraphDestroy(g));
        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_wq)); CHECK_HIP(hipFree(d_wk));
        CHECK_HIP(hipFree(d_x));  CHECK_HIP(hipFree(d_yq)); CHECK_HIP(hipFree(d_yk));
    }

    // 6B. out_q8_opt parity on qsa_decode_attn (splits=1, splits=16) and
    //     qsa_decode_select_and_attn (short pos=63 & sparse pos=2054) vs quant_q8_1_vec!
    {
        constexpr int T = 2055;
        CpuRefModel ref;
        ref.generate(T, 8008ULL);

        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr, *d_out = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
        uint16_t* d_kp = nullptr;
        float* d_tail = nullptr;
        uint32_t* d_pos = nullptr;
        g4::quant::BlockQ8_1 *d_q8_fused = nullptr, *d_q8_ref = nullptr;

        const uint32_t max_blocks = qsa_completed_blocks(uint32_t(T));
        const size_t ws_bytes = qsa_decode_workspace_bytes(max_blocks, 16);
        constexpr size_t kQ8Blocks = (kQsaNumHeads * kQsaHeadDim) / 32;

        CHECK_HIP(hipMalloc(&d_qg,    ref.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,     ref.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,     ref.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw,    kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw,    kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,    ref.idx_q_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik,    ref.idx_k_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw,   kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw,   kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qout,  ref.q_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gout,  ref.gate_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqout, ref.idx_q_prepped.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out,   size_t(kQsaNumHeads * kQsaHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ck,    size_t(T) * kv_token_bytes(KvFormat::f16, kQsaNumKvHeads, kQsaHeadDim)));
        CHECK_HIP(hipMalloc(&d_cv,    size_t(T) * kv_token_bytes(KvFormat::f16, kQsaNumKvHeads, kQsaHeadDim)));
        CHECK_HIP(hipMalloc(&d_kp,    size_t(max_blocks) * kQsaIdxHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_tail,  qsa_idx_tail_bytes()));
        CHECK_HIP(hipMalloc(&d_ws,    ws_bytes));
        CHECK_HIP(hipMalloc(&d_pos,   sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_q8_fused, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_q8_ref,   kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));

        CHECK_HIP(hipMemcpy(d_qg,  ref.q_gate_raw.data(),   ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   ref.k_raw_in.data(),     ref.k_raw_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   ref.v_in.data(),         ref.v_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  ref.idx_q_raw.data(),    ref.idx_q_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  ref.idx_k_raw.data(),    ref.idx_k_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));

        QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, nullptr, 0, 0, uint32_t(T)};
        QsaIndexerCacheView ic{d_kp, d_tail, nullptr, nullptr, 0, 0, max_blocks};
        qsa_qkv_prep_and_store_prefill(
            d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
            d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, 0u, T);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<g4::quant::BlockQ8_1> h_fused(kQ8Blocks), h_ref(kQ8Blocks);
        auto check_q8 = [&](const char* tag, uint32_t pos_val, int mode) {
            CHECK_HIP(hipMemcpy(d_pos, &pos_val, sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemset(d_q8_fused, 0, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
            const float* qp = d_qout + size_t(pos_val) * 4096;
            const float* gp = d_gout + size_t(pos_val) * 4096;
            const float* iqp = d_iqout + size_t(pos_val) * 512;
            if (mode == 0) {
                qsa_decode_attn(qp, gp, kv, d_pos, nullptr, nullptr, d_out, nullptr, 0, 1, nullptr, d_q8_fused);
            } else if (mode == 1) {
                qsa_decode_attn(qp, gp, kv, d_pos, nullptr, nullptr, d_out, d_ws, ws_bytes, 16, nullptr, d_q8_fused);
            } else {
                qsa_decode_select_and_attn(qp, gp, iqp, kv, ic, d_pos, max_blocks, d_out, d_ws, ws_bytes, 16, nullptr, d_q8_fused);
            }
            g4::quant::quant_q8_1_vec(d_out, d_q8_ref, 1, 4096, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(h_fused.data(), d_q8_fused, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_ref.data(),   d_q8_ref,   kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
            verify_q8_1_parity(tag, h_fused, h_ref);
        };

        check_q8("decode_attn splits=1 pos=63",           63u,   0);
        check_q8("decode_attn splits=16 pos=63",          63u,   1);
        check_q8("decode_attn splits=16 pos=1023",        1023u, 1);
        check_q8("select_and_attn short pos=63",          63u,   2);
        check_q8("select_and_attn mid pos=1023",          1023u, 2);
        check_q8("select_and_attn sparse pos=2054",       2054u, 2);
        std::printf("  PASS [out_q8_opt BlockQ8_1 emit]: exact parity vs quant_q8_1_vec across splits=1/16, short/mid/sparse!\n");

        CHECK_HIP(hipFree(d_qg));      CHECK_HIP(hipFree(d_k));       CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_qw));      CHECK_HIP(hipFree(d_kw));      CHECK_HIP(hipFree(d_iq));
        CHECK_HIP(hipFree(d_ik));      CHECK_HIP(hipFree(d_iqw));     CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qout));    CHECK_HIP(hipFree(d_gout));    CHECK_HIP(hipFree(d_iqout));
        CHECK_HIP(hipFree(d_out));     CHECK_HIP(hipFree(d_ck));      CHECK_HIP(hipFree(d_cv));
        CHECK_HIP(hipFree(d_kp));      CHECK_HIP(hipFree(d_tail));    CHECK_HIP(hipFree(d_ws));
        CHECK_HIP(hipFree(d_pos));     CHECK_HIP(hipFree(d_q8_fused));CHECK_HIP(hipFree(d_q8_ref));
    }
}

// ============================================================================
// Test 7: 5-Trial Decode & Prefill Performance Report
// ============================================================================

template <typename Fn>
void run_5trial_bench(const char* name, hipStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CHECK_HIP(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    double trials[5];
    for (int t = 0; t < 5; ++t) {
        CHECK_HIP(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_HIP(hipEventRecord(e1, stream));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        trials[t] = double(ms) * 1000.0 / double(iters);
    }
    double sorted[5];
    std::copy(trials, trials + 5, sorted);
    std::sort(sorted, sorted + 5);
    std::printf("  %-44s: med=%7.2f us | [%6.2f, %6.2f, %6.2f, %6.2f, %6.2f]\n",
                name, sorted[2], trials[0], trials[1], trials[2], trials[3], trials[4]);
    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
}

void test_5trial_perf_suite() {
    std::printf("[Test 7] 5-Trial QSA Decode & Prefill Benchmark Suite (f16 paged KV)...\n");
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    // 7A. Fused BF16 idx q_proj + k_proj vs 2x separate quant_gemv_decode
    {
        uint16_t *d_wq = nullptr, *d_wk = nullptr;
        float *d_x = nullptr, *d_yq = nullptr, *d_yk = nullptr;
        CHECK_HIP(hipMalloc(&d_wq, 512 * 2048 * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_wk, 128 * 2048 * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_x,  2048 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yq, 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk, 128 * sizeof(float)));
        CHECK_HIP(hipMemset(d_wq, 0x3C, 512 * 2048 * sizeof(uint16_t)));
        CHECK_HIP(hipMemset(d_wk, 0x3C, 128 * 2048 * sizeof(uint16_t)));
        CHECK_HIP(hipMemset(d_x,  0,    2048 * sizeof(float)));
        g4::quant::TensorRef rq{d_wq, g4::quant::GgmlType::BF16, 512, 2048, 1};
        g4::quant::TensorRef rk{d_wk, g4::quant::GgmlType::BF16, 128, 2048, 1};

        run_5trial_bench("BF16 idx q+k (2x quant_gemv_decode eager)", stream, 10, 50, [&]() {
            g4::quant::quant_gemv_decode(rq, d_x, d_yq, 1, stream, false);
            g4::quant::quant_gemv_decode(rk, d_x, d_yk, 1, stream, false);
        });
        run_5trial_bench("BF16 idx q+k (qsa_idx_qk_proj_bf16 eager)", stream, 10, 50, [&]() {
            qsa_idx_qk_proj_bf16_decode(rq, rk, d_x, d_yq, d_yk, 1, stream);
        });

        CHECK_HIP(hipFree(d_wq)); CHECK_HIP(hipFree(d_wk));
        CHECK_HIP(hipFree(d_x));  CHECK_HIP(hipFree(d_yq)); CHECK_HIP(hipFree(d_yk));
    }

    // 7B. Decode QSA: pos=63, 511, 2047, 199999 (eager + fused out_q8_opt)
    {
        constexpr uint32_t kMaxTokens = 200000;
        constexpr uint32_t kMaxBlocks = kMaxTokens / 4;
        constexpr uint32_t kPages = kv_pages_for_tokens(kMaxTokens);
        std::vector<int32_t> h_pt(kPages);
        std::iota(h_pt.begin(), h_pt.end(), 0);

        int32_t* d_pt = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
        uint16_t* d_kp = nullptr;
        float *d_tail = nullptr, *d_q = nullptr, *d_g = nullptr, *d_iq = nullptr, *d_out = nullptr;
        uint32_t* d_pos = nullptr;
        g4::quant::BlockQ8_1* d_q8 = nullptr;
        const size_t ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 16);

        CHECK_HIP(hipMalloc(&d_pt,   kPages * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&d_ck,   size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_cv,   size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_kp,   size_t(kPages) * qsa_idx_pooled_page_bytes()));
        CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
        CHECK_HIP(hipMalloc(&d_ws,   ws_bytes));
        CHECK_HIP(hipMalloc(&d_q,    4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_g,    4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,   512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out,  4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_q8,   (4096 / 32) * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_pos,  sizeof(uint32_t)));
        CHECK_HIP(hipMemset(d_ck, 0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMemset(d_cv, 0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMemset(d_kp, 0x3C, size_t(kPages) * qsa_idx_pooled_page_bytes()));
        CHECK_HIP(hipMemset(d_q,  0, 4096 * sizeof(float)));
        CHECK_HIP(hipMemset(d_g,  0, 4096 * sizeof(float)));
        CHECK_HIP(hipMemset(d_iq, 0, 512 * sizeof(float)));

        QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPages, 0, 0};
        QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, kPages, 0, 0};

        for (uint32_t p : {63u, 511u, 2047u}) {
            CHECK_HIP(hipMemcpy(d_pos, &p, sizeof(uint32_t), hipMemcpyHostToDevice));
            char label[128];
            std::snprintf(label, sizeof(label), "decode attn+q8 (splits=16)   pos=%u", p);
            run_5trial_bench(label, stream, 10, 50, [&]() {
                qsa_decode_attn(d_q, d_g, kv, d_pos, nullptr, nullptr, d_out, d_ws, ws_bytes, 16, stream, d_q8);
            });
            std::snprintf(label, sizeof(label), "decode select+attn+q8 (coop) pos=%u", p);
            run_5trial_bench(label, stream, 10, 50, [&]() {
                qsa_decode_select_and_attn(d_q, d_g, d_iq, kv, ic, d_pos, kMaxBlocks, d_out, d_ws, ws_bytes, 16, stream, d_q8);
            });
        }
        {
            const uint32_t p200k = 199999u;
            CHECK_HIP(hipMemcpy(d_pos, &p200k, sizeof(uint32_t), hipMemcpyHostToDevice));
            run_5trial_bench("decode select+attn+q8 (coop) pos=199999", stream, 10, 50, [&]() {
                qsa_decode_select_and_attn(d_q, d_g, d_iq, kv, ic, d_pos, kMaxBlocks, d_out, d_ws, ws_bytes, 16, stream, d_q8);
            });
        }

        CHECK_HIP(hipFree(d_pt));  CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
        CHECK_HIP(hipFree(d_kp));  CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_ws));
        CHECK_HIP(hipFree(d_q));   CHECK_HIP(hipFree(d_g));  CHECK_HIP(hipFree(d_iq));
        CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_q8)); CHECK_HIP(hipFree(d_pos));
    }

    // 7C. Prefill QSA: T=512 (pos 0..511, 1536..2047, 2048..2559) & T=2048 (pos 0..2047)
    {
        constexpr uint32_t kMaxTokens = 4096;
        constexpr uint32_t kPages = kv_pages_for_tokens(kMaxTokens);
        std::vector<int32_t> h_pt(kPages);
        std::iota(h_pt.begin(), h_pt.end(), 0);

        int32_t* d_pt = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
        uint16_t* d_kp = nullptr;
        float *d_tail = nullptr, *d_q = nullptr, *d_g = nullptr, *d_iq = nullptr, *d_out = nullptr;
        const size_t ws_bytes = qsa_prefill_workspace_bytes(512, kMaxTokens / 4);

        CHECK_HIP(hipMalloc(&d_pt,   kPages * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&d_ck,   size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_cv,   size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_kp,   size_t(kPages) * qsa_idx_pooled_page_bytes()));
        CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
        CHECK_HIP(hipMalloc(&d_ws,   ws_bytes));
        CHECK_HIP(hipMalloc(&d_q,    2048 * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_g,    2048 * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,   2048 * 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out,  2048 * 4096 * sizeof(float)));
        CHECK_HIP(hipMemset(d_ck, 0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMemset(d_cv, 0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMemset(d_kp, 0x3C, size_t(kPages) * qsa_idx_pooled_page_bytes()));
        CHECK_HIP(hipMemset(d_q,  0, 2048 * 4096 * sizeof(float)));
        CHECK_HIP(hipMemset(d_g,  0, 2048 * 4096 * sizeof(float)));
        CHECK_HIP(hipMemset(d_iq, 0, 2048 * 512 * sizeof(float)));

        QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPages, 0, 0};
        QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, kPages, 0, 0};

        run_5trial_bench("prefill T=512  pos=0..511 (dense WMMA)", stream, 3, 10, [&]() {
            qsa_prefill_attn(d_q, d_g, d_iq, kv, ic, 0u, 512, d_out, d_ws, ws_bytes, stream);
        });
        run_5trial_bench("prefill T=512  pos=1536..2047 (dense WMMA)", stream, 3, 10, [&]() {
            qsa_prefill_attn(d_q, d_g, d_iq, kv, ic, 1536u, 512, d_out, d_ws, ws_bytes, stream);
        });
        run_5trial_bench("prefill T=512  pos=2048..2559 (sparse QSA)", stream, 3, 5, [&]() {
            qsa_prefill_attn(d_q, d_g, d_iq, kv, ic, 2048u, 512, d_out, d_ws, ws_bytes, stream);
        });
        run_5trial_bench("prefill T=2048 pos=0..2047 (dense WMMA)", stream, 2, 5, [&]() {
            qsa_prefill_attn(d_q, d_g, d_iq, kv, ic, 0u, 2048, d_out, d_ws, ws_bytes, stream);
        });

        CHECK_HIP(hipFree(d_pt));  CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
        CHECK_HIP(hipFree(d_kp));  CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_ws));
        CHECK_HIP(hipFree(d_q));   CHECK_HIP(hipFree(d_g));  CHECK_HIP(hipFree(d_iq));
        CHECK_HIP(hipFree(d_out));
    }

    CHECK_HIP(hipStreamDestroy(stream));
}

// ============================================================================
// Test 8: Phase 5A Fused Kernels Parity
//   8A. qsa_qkv_and_idx_decode_q8_0_bf16 exact parity vs separate QKV + idx
//   8B. qsa_prep_select_and_attn_decode parity across f16/q8_0/q4_0 paged KV,
//       2052/2055 exact eviction, out_q8_opt bit-exact parity, 200k 50k-block
//       radix parity, and HIP-Graph replay across dynamic positions!
// ============================================================================

inline void cpu_quantize_row_q8_0(const float* src, int cols, g4::quant::BlockQ8_0* dst) {
    const int nb = cols / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(src[b * 32 + i]));
        }
        const float d = amax / 127.0f;
        const uint16_t d_bits = f32_to_f16_bits(d);
        const float rd = f16_bits_to_f32(d_bits);
        const float id = (rd > 0.0f) ? (1.0f / rd) : 0.0f;
        dst[b].d = d_bits;
        for (int i = 0; i < 32; ++i) {
            int q = int(std::nearbyint(src[b * 32 + i] * id));
            q = std::clamp(q, -127, 127);
            dst[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

void verify_q8_1_bit_exact(
    const char* label,
    const std::vector<g4::quant::BlockQ8_1>& got,
    const std::vector<g4::quant::BlockQ8_1>& ref) {
    CHECK_TRUE(got.size() == ref.size(), "%s: BlockQ8_1 size mismatch", label);
    for (size_t b = 0; b < got.size(); ++b) {
        CHECK_TRUE(std::memcmp(&got[b], &ref[b], sizeof(g4::quant::BlockQ8_1)) == 0,
                   "%s: BlockQ8_1 bit mismatch at block %zu (d=%04x/%04x s=%04x/%04x)",
                   label, b, got[b].d, ref[b].d, got[b].s, ref[b].s);
    }
}

void test_phase5a_fused_parity() {
    std::printf("[Test 8] Phase 5A fused QKV+idx & prep+select+attn parity (f16/q8_0/q4_0, 2052/2055, 200k, HIP Graph)...\n");

    // 8A. Heterogeneous-CTA qsa_qkv_and_idx_decode_q8_0_bf16 vs separate QKV + idx
    {
        Rng rng(9001ULL);
        constexpr int kCols = 2048;
        constexpr int kRowsQ = 8192;
        constexpr int kRowsK = 512;
        constexpr int kRowsV = 512;
        constexpr int kIdxQRows = 512;
        constexpr int kIdxKRows = 128;
        constexpr int kBatch = 4;
        constexpr int kNb = kCols / 32;

        std::vector<g4::quant::BlockQ8_0> h_wq(size_t(kRowsQ) * kNb);
        std::vector<g4::quant::BlockQ8_0> h_wk(size_t(kRowsK) * kNb);
        std::vector<g4::quant::BlockQ8_0> h_wv(size_t(kRowsV) * kNb);
        std::vector<float> tmp_row(kCols);
        auto fill_q8_0 = [&](std::vector<g4::quant::BlockQ8_0>& dst, int rows) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < kCols; ++c) tmp_row[size_t(c)] = rng.uniform(-0.5f, 0.5f);
                cpu_quantize_row_q8_0(tmp_row.data(), kCols, dst.data() + size_t(r) * kNb);
            }
        };
        fill_q8_0(h_wq, kRowsQ);
        fill_q8_0(h_wk, kRowsK);
        fill_q8_0(h_wv, kRowsV);

        std::vector<uint16_t> h_wiq(size_t(kIdxQRows) * kCols);
        std::vector<uint16_t> h_wik(size_t(kIdxKRows) * kCols);
        std::vector<float> h_x(size_t(kBatch) * kCols);
        for (auto& v : h_wiq) v = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_wik) v = f32_to_bf16_bits(rng.uniform(-0.5f, 0.5f));
        for (auto& v : h_x)   v = rng.uniform(-1.0f, 1.0f);

        void *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr;
        uint16_t *d_wiq = nullptr, *d_wik = nullptr;
        float *d_x = nullptr;
        g4::quant::BlockQ8_1* d_xq8 = nullptr;
        float *d_yq_ref = nullptr, *d_yk_ref = nullptr, *d_yv_ref = nullptr, *d_yiq_ref = nullptr, *d_yik_ref = nullptr;
        float *d_yq_fus = nullptr, *d_yk_fus = nullptr, *d_yv_fus = nullptr, *d_yiq_fus = nullptr, *d_yik_fus = nullptr;

        CHECK_HIP(hipMalloc(&d_wq,  h_wq.size() * sizeof(g4::quant::BlockQ8_0)));
        CHECK_HIP(hipMalloc(&d_wk,  h_wk.size() * sizeof(g4::quant::BlockQ8_0)));
        CHECK_HIP(hipMalloc(&d_wv,  h_wv.size() * sizeof(g4::quant::BlockQ8_0)));
        CHECK_HIP(hipMalloc(&d_wiq, h_wiq.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_wik, h_wik.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_x,   h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_xq8, size_t(kBatch) * kNb * sizeof(g4::quant::BlockQ8_1)));

        CHECK_HIP(hipMalloc(&d_yq_ref,  size_t(kBatch) * kRowsQ * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk_ref,  size_t(kBatch) * kRowsK * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yv_ref,  size_t(kBatch) * kRowsV * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yiq_ref, size_t(kBatch) * kIdxQRows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yik_ref, size_t(kBatch) * kIdxKRows * sizeof(float)));

        CHECK_HIP(hipMalloc(&d_yq_fus,  size_t(kBatch) * kRowsQ * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk_fus,  size_t(kBatch) * kRowsK * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yv_fus,  size_t(kBatch) * kRowsV * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yiq_fus, size_t(kBatch) * kIdxQRows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yik_fus, size_t(kBatch) * kIdxKRows * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_wq,  h_wq.data(),  h_wq.size() * sizeof(g4::quant::BlockQ8_0), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wk,  h_wk.data(),  h_wk.size() * sizeof(g4::quant::BlockQ8_0), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wv,  h_wv.data(),  h_wv.size() * sizeof(g4::quant::BlockQ8_0), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wiq, h_wiq.data(), h_wiq.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wik, h_wik.data(), h_wik.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(float), hipMemcpyHostToDevice));

        g4::quant::quant_q8_1_vec(d_x, d_xq8, kBatch, kCols, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        g4::quant::TensorRef tw_q{d_wq, g4::quant::GgmlType::Q8_0, kRowsQ, kCols, 1};
        g4::quant::TensorRef tw_k{d_wk, g4::quant::GgmlType::Q8_0, kRowsK, kCols, 1};
        g4::quant::TensorRef tw_v{d_wv, g4::quant::GgmlType::Q8_0, kRowsV, kCols, 1};
        g4::quant::TensorRef tw_iq{d_wiq, g4::quant::GgmlType::BF16, kIdxQRows, kCols, 1};
        g4::quant::TensorRef tw_ik{d_wik, g4::quant::GgmlType::BF16, kIdxKRows, kCols, 1};

        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));

        for (int B : {1, kBatch}) {
            for (bool prequant : {true, false}) {
                // Separate reference
                if (prequant) {
                    g4::quant::quant_gemv_decode_q8_0_qkv(tw_q, tw_k, tw_v, d_xq8, d_yq_ref, d_yk_ref, d_yv_ref, B, stream);
                } else {
                    g4::quant::quant_gemv_decode_q8_0_qkv(tw_q, tw_k, tw_v, d_x, d_yq_ref, d_yk_ref, d_yv_ref, B, stream);
                }
                qsa_idx_qk_proj_bf16_decode(tw_iq, tw_ik, d_x, d_yiq_ref, d_yik_ref, B, stream);

                // Fused (captured in HIP Graph for B=1, eager for B=4)
                if (B == 1 && prequant) {
                    hipGraph_t g = nullptr;
                    hipGraphExec_t ex = nullptr;
                    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                    qsa_qkv_and_idx_decode_q8_0_bf16(
                        tw_q, tw_k, tw_v, tw_iq, tw_ik, d_x, d_xq8,
                        d_yq_fus, d_yk_fus, d_yv_fus, d_yiq_fus, d_yik_fus, B, stream);
                    CHECK_HIP(hipStreamEndCapture(stream, &g));
                    CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                    CHECK_HIP(hipGraphLaunch(ex, stream));
                    CHECK_HIP(hipStreamSynchronize(stream));
                    CHECK_HIP(hipGraphExecDestroy(ex));
                    CHECK_HIP(hipGraphDestroy(g));
                } else {
                    qsa_qkv_and_idx_decode_q8_0_bf16(
                        tw_q, tw_k, tw_v, tw_iq, tw_ik, d_x, prequant ? d_xq8 : nullptr,
                        d_yq_fus, d_yk_fus, d_yv_fus, d_yiq_fus, d_yik_fus, B, stream);
                    CHECK_HIP(hipStreamSynchronize(stream));
                }

                auto cmp_dev = [&](const float* da, const float* db, size_t n) {
                    std::vector<float> ha(n), hb(n);
                    CHECK_HIP(hipMemcpy(ha.data(), da, n * sizeof(float), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(hb.data(), db, n * sizeof(float), hipMemcpyDeviceToHost));
                    return compare_vecs(ha.data(), hb.data(), n).max_abs;
                };
                const float eq  = cmp_dev(d_yq_fus,  d_yq_ref,  size_t(B) * kRowsQ);
                const float ek  = cmp_dev(d_yk_fus,  d_yk_ref,  size_t(B) * kRowsK);
                const float ev  = cmp_dev(d_yv_fus,  d_yv_ref,  size_t(B) * kRowsV);
                const float eiq = cmp_dev(d_yiq_fus, d_yiq_ref, size_t(B) * kIdxQRows);
                const float eik = cmp_dev(d_yik_fus, d_yik_ref, size_t(B) * kIdxKRows);

                CHECK_TRUE(eq == 0.0f && ek == 0.0f && ev == 0.0f,
                           "qkv_and_idx QKV mismatch B=%d prequant=%d: (%g, %g, %g)",
                           B, int(prequant), double(eq), double(ek), double(ev));
                CHECK_TRUE(eiq < 1e-5f && eik < 1e-5f,
                           "qkv_and_idx idx mismatch B=%d prequant=%d: (%g, %g)",
                           B, int(prequant), double(eiq), double(eik));
                if (B == 1 && prequant) {
                    std::printf("  PASS [qsa_qkv_and_idx_decode_q8_0_bf16 B=1 graph]: QKV=0.00e+00 (bit-exact!), idx=(%.2e, %.2e)\n",
                                double(eiq), double(eik));
                }
            }
        }
        std::printf("  PASS [qsa_qkv_and_idx_decode_q8_0_bf16 B=1,4 prequant+fp32]: all QKV bit-exact & idx exact!\n");

        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_wq)); CHECK_HIP(hipFree(d_wk)); CHECK_HIP(hipFree(d_wv));
        CHECK_HIP(hipFree(d_wiq)); CHECK_HIP(hipFree(d_wik)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_xq8));
        CHECK_HIP(hipFree(d_yq_ref)); CHECK_HIP(hipFree(d_yk_ref)); CHECK_HIP(hipFree(d_yv_ref));
        CHECK_HIP(hipFree(d_yiq_ref)); CHECK_HIP(hipFree(d_yik_ref));
        CHECK_HIP(hipFree(d_yq_fus)); CHECK_HIP(hipFree(d_yk_fus)); CHECK_HIP(hipFree(d_yv_fus));
        CHECK_HIP(hipFree(d_yiq_fus)); CHECK_HIP(hipFree(d_yik_fus));
    }

    // 8B. qsa_prep_select_and_attn_decode across f16/q8_0/q4_0 paged KV,
    //     2052/2055 exact eviction, out_q8_opt bit-exact parity, AND HIP-Graph dynamic-pos replay!
    {
        constexpr int T = 2055; // pos 0..2054
        CpuRefModel ref;
        ref.generate(T, 9002ULL);
        const auto sel_2051 = ref.cpu_top512_at(2051);
        const auto sel_2054 = ref.cpu_top512_at(2054);

        const uint32_t max_blocks = qsa_completed_blocks(uint32_t(T)); // 513
        const uint32_t n_pages = kv_pages_for_tokens(uint32_t(T));
        const uint32_t n_phys_pages = n_pages + 7u;
        std::vector<int32_t> h_pt(2 * n_pages, 0);
        for (uint32_t lp = 0; lp < n_pages; ++lp) {
            h_pt[n_pages + lp] = int32_t((lp * 19u + 3u) % n_phys_pages);
        }

        int32_t* d_pt = nullptr;
        CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        CHECK_HIP(hipMalloc(&d_qw,  kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw,  kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     kQsaHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float), hipMemcpyHostToDevice));

        constexpr size_t kQ8Blocks = (kQsaNumHeads * kQsaHeadDim) / 32;
        const size_t ws_bytes = qsa_decode_workspace_bytes(max_blocks, 16);

        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));

        for (KvFormat fmt : {KvFormat::f16, KvFormat::q8_0, KvFormat::q4_0}) {
            void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
            uint16_t* d_kp = nullptr;
            float* d_tail = nullptr;
            float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
            float *d_out = nullptr;
            uint32_t *d_pos = nullptr;
            g4::quant::BlockQ8_1 *d_q8_fus = nullptr, *d_q8_ref = nullptr;

            CHECK_HIP(hipMalloc(&d_ck,    size_t(n_phys_pages) * qsa_kv_page_bytes(fmt)));
            CHECK_HIP(hipMalloc(&d_cv,    size_t(n_phys_pages) * qsa_kv_page_bytes(fmt)));
            CHECK_HIP(hipMalloc(&d_kp,    size_t(n_phys_pages) * qsa_idx_pooled_page_bytes()));
            CHECK_HIP(hipMalloc(&d_tail,  qsa_idx_tail_bytes()));
            CHECK_HIP(hipMalloc(&d_ws,    ws_bytes));
            CHECK_HIP(hipMalloc(&d_qg,    8192 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_k,     512 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_v,     512 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iq,    512 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ik,    128 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_out,   4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_pos,   sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_q8_fus, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
            CHECK_HIP(hipMalloc(&d_q8_ref, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
            qsa_decode_workspace_init(d_ws, ws_bytes, max_blocks, 16, stream);

            QsaKvCacheView kv{d_ck, d_cv, fmt, fmt, d_pt, n_pages, 1u, 0u};
            QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, n_pages, 1u, 0u};

            // Capture ONE HIP Graph and replay it across ALL 2,055 dynamic positions
            // (0 -> 63 -> 255 -> 256 -> 511 -> 512 -> 2047 -> 2051 -> 2054)!
            hipGraph_t g = nullptr;
            hipGraphExec_t ex = nullptr;
            CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            qsa_prep_select_and_attn_decode(
                d_qg, d_k, d_v, d_qw, d_kw, kv,
                d_iq, d_ik, d_iqw, d_ikw, ic,
                d_pos, max_blocks, d_out, d_ws, ws_bytes, 16, stream, d_q8_fus);
            CHECK_HIP(hipStreamEndCapture(stream, &g));
            CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));

            const int check_pts[] = {0, 1, 3, 63, 255, 256, 511, 512, 1023, 2047, 2051, 2054};
            float worst_short = 0.0f, worst_mid = 0.0f, err_2051 = 0.0f, err_2054 = 0.0f;

            for (int p = 0; p < T; ++p) {
                const uint32_t up = uint32_t(p);
                CHECK_HIP(hipMemcpyAsync(d_qg, ref.q_gate_raw.data() + size_t(p) * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_k,  ref.k_raw_in.data()   + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_v,  ref.v_in.data()       + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_iq, ref.idx_q_raw.data()  + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_ik, ref.idx_k_raw.data()  + size_t(p) * 128,  128  * sizeof(float), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_pos, &up, sizeof(uint32_t), hipMemcpyHostToDevice, stream));

                CHECK_HIP(hipGraphLaunch(ex, stream));

                bool do_check = false;
                for (int cp : check_pts) {
                    if (cp == p) { do_check = true; break; }
                }
                if (do_check) {
                    g4::quant::quant_q8_1_vec(d_out, d_q8_ref, 1, 4096, stream);
                    CHECK_HIP(hipStreamSynchronize(stream));

                    std::vector<float> h_out(4096);
                    CHECK_HIP(hipMemcpy(h_out.data(), d_out, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                    const auto cpu_ref = ref.cpu_qsa_attn_at(p, fmt, fmt);
                    const float err = compare_vecs(h_out.data(), cpu_ref.data(), 4096).max_abs;
                    if (p <= 511) worst_short = std::max(worst_short, err);
                    else if (p <= 2047) worst_mid = std::max(worst_mid, err);
                    else if (p == 2051) err_2051 = err;
                    else if (p == 2054) err_2054 = err;

                    // Bit-exact out_q8_opt check vs quant_q8_1_vec(d_out)!
                    std::vector<g4::quant::BlockQ8_1> h_fus(kQ8Blocks), h_ref(kQ8Blocks);
                    CHECK_HIP(hipMemcpy(h_fus.data(), d_q8_fus, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(h_ref.data(), d_q8_ref, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
                    verify_q8_1_bit_exact("qsa_prep_select_and_attn_decode out_q8_opt", h_fus, h_ref);

                    if (p == 2051 || p == 2054) {
                        const size_t scores_bytes = qsa_align_up(size_t(max_blocks) * sizeof(float));
                        const size_t sel_bytes    = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
                        std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
                        uint32_t gpu_cnt = 0;
                        CHECK_HIP(hipMemcpy(gpu_sel.data(), static_cast<unsigned char*>(d_ws) + scores_bytes,
                                            kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                        CHECK_HIP(hipMemcpy(&gpu_cnt, static_cast<unsigned char*>(d_ws) + scores_bytes + sel_bytes,
                                            sizeof(uint32_t), hipMemcpyDeviceToHost));
                        CHECK_TRUE(gpu_cnt == uint32_t(kQsaTopKBlocks), "fused fmt=%s pos=%d cnt=%u", kv_format_name(fmt), p, gpu_cnt);
                        const auto& ref_sel = (p == 2051) ? sel_2051 : sel_2054;
                        std::set<int32_t> s_gpu(gpu_sel.begin(), gpu_sel.end());
                        std::set<int32_t> s_ref(ref_sel.begin(), ref_sel.end());
                        CHECK_TRUE(s_gpu.size() == kQsaTopKBlocks && s_gpu == s_ref,
                                   "fused fmt=%s pos=%d top-512 set mismatch!", kv_format_name(fmt), p);
                    }
                }
            }
            CHECK_HIP(hipStreamSynchronize(stream));

            const float tol = (fmt == KvFormat::f16) ? 2e-5f : (fmt == KvFormat::q8_0 ? 2e-3f : 2e-2f);
            CHECK_TRUE(worst_short < tol && worst_mid < tol && err_2051 < tol && err_2054 < tol,
                       "fused fmt=%s err=(short=%g, mid=%g, 2051=%g, 2054=%g)",
                       kv_format_name(fmt), double(worst_short), double(worst_mid), double(err_2051), double(err_2054));
            std::printf("  PASS [fused HIP-Graph %s paged 0..2054]: short=%.2e mid=%.2e 2052=%.2e 2055=%.2e (exact 512-set + bit-exact Q8_1!)\n",
                        kv_format_name(fmt), double(worst_short), double(worst_mid), double(err_2051), double(err_2054));

            // Also verify 1-launch dense zero-spin path (max_blocks = 512) at pos = 63, 255, 256, 511, 2047!
            if (fmt == KvFormat::f16) {
                const size_t ws512_bytes = qsa_decode_workspace_bytes(512u, 16);
                void* d_ws512 = nullptr;
                CHECK_HIP(hipMalloc(&d_ws512, ws512_bytes));
                qsa_decode_workspace_init(d_ws512, ws512_bytes, 512u, 16, stream);
                float worst_512 = 0.0f;
                for (int p : {63, 255, 256, 511, 2047}) {
                    const uint32_t up = uint32_t(p);
                    CHECK_HIP(hipMemcpyAsync(d_qg, ref.q_gate_raw.data() + size_t(p) * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice, stream));
                    CHECK_HIP(hipMemcpyAsync(d_k,  ref.k_raw_in.data()   + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                    CHECK_HIP(hipMemcpyAsync(d_v,  ref.v_in.data()       + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                    CHECK_HIP(hipMemcpyAsync(d_iq, ref.idx_q_raw.data()  + size_t(p) * 512,  512  * sizeof(float), hipMemcpyHostToDevice, stream));
                    CHECK_HIP(hipMemcpyAsync(d_ik, ref.idx_k_raw.data()  + size_t(p) * 128,  128  * sizeof(float), hipMemcpyHostToDevice, stream));
                    CHECK_HIP(hipMemcpyAsync(d_pos, &up, sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                    qsa_prep_select_and_attn_decode(
                        d_qg, d_k, d_v, d_qw, d_kw, kv,
                        d_iq, d_ik, d_iqw, d_ikw, ic,
                        d_pos, 512u, d_out, d_ws512, ws512_bytes, 16, stream, d_q8_fus);
                    g4::quant::quant_q8_1_vec(d_out, d_q8_ref, 1, 4096, stream);
                    CHECK_HIP(hipStreamSynchronize(stream));
                    std::vector<float> h_out(4096);
                    CHECK_HIP(hipMemcpy(h_out.data(), d_out, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                    const auto cpu_ref = ref.cpu_qsa_attn_at(p, fmt, fmt);
                    worst_512 = std::max(worst_512, compare_vecs(h_out.data(), cpu_ref.data(), 4096).max_abs);
                    std::vector<g4::quant::BlockQ8_1> h_fus(kQ8Blocks), h_ref(kQ8Blocks);
                    CHECK_HIP(hipMemcpy(h_fus.data(), d_q8_fus, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(h_ref.data(), d_q8_ref, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
                    verify_q8_1_bit_exact("max_blocks=512 1-launch out_q8_opt", h_fus, h_ref);
                }
                CHECK_TRUE(worst_512 < 2e-5f, "max_blocks=512 1-launch err=%g", double(worst_512));
                std::printf("  PASS [fused 1-launch max_blocks=512 f16 paged pos=63,255,256,511,2047]: err=%.2e (bit-exact Q8_1!)\n",
                            double(worst_512));
                CHECK_HIP(hipFree(d_ws512));
            }

            CHECK_HIP(hipGraphExecDestroy(ex)); CHECK_HIP(hipGraphDestroy(g));
            CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv)); CHECK_HIP(hipFree(d_kp));
            CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_ws));
            CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
            CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik)); CHECK_HIP(hipFree(d_out));
            CHECK_HIP(hipFree(d_pos));
            CHECK_HIP(hipFree(d_q8_fus)); CHECK_HIP(hipFree(d_q8_ref));
        }

        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_pt));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw));
        CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
    }

    // 8C. 200k-context (50,000 blocks) fused qsa_prep_select_and_attn_decode vs separate prep + select_and_attn
    //     + dynamic HIP Graph transition 63 -> 512 -> 199,999 -> 63!
    {
        constexpr uint32_t kMaxTokens = 200000;
        constexpr uint32_t kMaxBlocks = kMaxTokens / 4; // 50,000
        constexpr uint32_t kPages = kv_pages_for_tokens(kMaxTokens);
        constexpr size_t kQ8Blocks = (kQsaNumHeads * kQsaHeadDim) / 32;
        const size_t ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 16);

        Rng rng(9003ULL);
        std::vector<int32_t> h_pt(kPages);
        std::iota(h_pt.begin(), h_pt.end(), 0);
        // Deterministic scramble across 3125 pages
        for (uint32_t i = 0; i < kPages; ++i) {
            h_pt[i] = int32_t((i * 1009u + 17u) % kPages);
        }

        // Fill k_pooled with varied FP16 vectors so 50,000-block radix selects a non-trivial top-512 set!
        std::vector<uint16_t> h_kp(size_t(kPages) * kQsaBlocksPerKvPage * kQsaIdxHeadDim);
        for (size_t i = 0; i < h_kp.size(); ++i) {
            h_kp[i] = f32_to_f16_bits(rng.uniform(-0.5f, 0.5f));
        }
        std::vector<float> h_qg(8192), h_k(512), h_v(512), h_iq(512), h_ik(128);
        std::vector<float> h_qw(256), h_kw(256), h_iqw(128), h_ikw(128), h_tail(3 * 128);
        for (float& x : h_qg)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_k)    x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_v)    x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_iq)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_ik)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_qw)   x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_kw)   x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_iqw)  x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_ikw)  x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_tail) x = rng.uniform(-1.0f, 1.0f);

        int32_t* d_pt = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws_ref = nullptr, *d_ws_fus = nullptr;
        uint16_t *d_kp_ref = nullptr, *d_kp_fus = nullptr;
        float *d_tail_ref = nullptr, *d_tail_fus = nullptr;
        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr;
        float *d_out_ref = nullptr, *d_out_fus = nullptr;
        uint32_t* d_pos = nullptr;
        g4::quant::BlockQ8_1 *d_q8_ref = nullptr, *d_q8_fus = nullptr;

        CHECK_HIP(hipMalloc(&d_pt, kPages * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));
        const size_t kv_bytes = size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16);
        const size_t kp_bytes = h_kp.size() * sizeof(uint16_t);
        CHECK_HIP(hipMalloc(&d_ck, kv_bytes));
        CHECK_HIP(hipMalloc(&d_cv, kv_bytes));
        CHECK_HIP(hipMemset(d_ck, 0x38, kv_bytes));
        CHECK_HIP(hipMemset(d_cv, 0x3A, kv_bytes));
        CHECK_HIP(hipMalloc(&d_kp_ref, kp_bytes));
        CHECK_HIP(hipMalloc(&d_kp_fus, kp_bytes));
        CHECK_HIP(hipMemcpy(d_kp_ref, h_kp.data(), kp_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kp_fus, h_kp.data(), kp_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&d_tail_ref, qsa_idx_tail_bytes()));
        CHECK_HIP(hipMalloc(&d_tail_fus, qsa_idx_tail_bytes()));
        CHECK_HIP(hipMemcpy(d_tail_ref, h_tail.data(), qsa_idx_tail_bytes(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tail_fus, h_tail.data(), qsa_idx_tail_bytes(), hipMemcpyHostToDevice));

        CHECK_HIP(hipMalloc(&d_ws_ref, ws_bytes));
        CHECK_HIP(hipMalloc(&d_ws_fus, ws_bytes));
        CHECK_HIP(hipMalloc(&d_qg, 8192 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k, 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v, 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq, 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw, 256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw, 256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qout, 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gout, 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqout, 512 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_ref, 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_fus, 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_q8_ref, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_q8_fus, kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));

        CHECK_HIP(hipMemcpy(d_qg, h_qg.data(), 8192 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,  h_k.data(),  512 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,  h_v.data(),  512 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), 512 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik, h_ik.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw, h_qw.data(), 256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw, h_kw.data(), 256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

        QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPages, 0u, 0u};
        QsaIndexerCacheView ic_ref{d_kp_ref, d_tail_ref, nullptr, d_pt, kPages, 0u, 0u};
        QsaIndexerCacheView ic_fus{d_kp_fus, d_tail_fus, nullptr, d_pt, kPages, 0u, 0u};

        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));
        qsa_decode_workspace_init(d_ws_fus, ws_bytes, kMaxBlocks, 16, stream);

        hipGraph_t g = nullptr;
        hipGraphExec_t ex = nullptr;
        CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        qsa_prep_select_and_attn_decode(
            d_qg, d_k, d_v, d_qw, d_kw, kv,
            d_iq, d_ik, d_iqw, d_ikw, ic_fus,
            d_pos, kMaxBlocks, d_out_fus, d_ws_fus, ws_bytes, 16, stream, d_q8_fus);
        CHECK_HIP(hipStreamEndCapture(stream, &g));
        CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));

        // Dynamic position transitions inside ONE captured graph: short -> mid -> 200k -> short!
        for (uint32_t pos : {63u, 512u, 199999u, 63u}) {
            CHECK_HIP(hipMemcpyAsync(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            qsa_qkv_prep_and_store_decode(
                d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
                d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic_ref, d_pos, stream);
            qsa_decode_select_and_attn(
                d_qout, d_gout, d_iqout, kv, ic_ref,
                d_pos, kMaxBlocks, d_out_ref, d_ws_ref, ws_bytes, 16, stream, d_q8_ref);

            CHECK_HIP(hipGraphLaunch(ex, stream));
            CHECK_HIP(hipStreamSynchronize(stream));

            std::vector<float> h_ref(4096), h_fus(4096);
            CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, 4096 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_fus.data(), d_out_fus, 4096 * sizeof(float), hipMemcpyDeviceToHost));
            const float diff = compare_vecs(h_fus.data(), h_ref.data(), 4096).max_abs;
            CHECK_TRUE(diff < 2e-5f, "200k dynamic graph pos=%u diff=%g", pos, double(diff));

            // Check out_q8_opt bit-exact vs quant_q8_1_vec(d_out_fus)
            g4::quant::quant_q8_1_vec(d_out_fus, d_q8_ref, 1, 4096, stream);
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<g4::quant::BlockQ8_1> q_ref(kQ8Blocks), q_fus(kQ8Blocks);
            CHECK_HIP(hipMemcpy(q_ref.data(), d_q8_ref, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(q_fus.data(), d_q8_fus, kQ8Blocks * sizeof(g4::quant::BlockQ8_1), hipMemcpyDeviceToHost));
            verify_q8_1_bit_exact("200k dynamic graph out_q8_opt", q_fus, q_ref);

            if (pos == 199999u) {
                const size_t scores_bytes = qsa_align_up(size_t(kMaxBlocks) * sizeof(float));
                std::vector<int32_t> sel_r(kQsaTopKBlocks), sel_f(kQsaTopKBlocks);
                CHECK_HIP(hipMemcpy(sel_r.data(), static_cast<unsigned char*>(d_ws_ref) + scores_bytes,
                                    kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(sel_f.data(), static_cast<unsigned char*>(d_ws_fus) + scores_bytes,
                                    kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                CHECK_TRUE(sel_r == sel_f, "200k 50,000-block radix selected_blocks mismatch vs reference!");
                std::printf("  PASS [200k 50,000-block radix + HIP-Graph dynamic 63->512->199999->63]: diff=%.2e (exact 512-set + bit-exact Q8_1!)\n",
                            double(diff));
            }
        }

        CHECK_HIP(hipGraphExecDestroy(ex)); CHECK_HIP(hipGraphDestroy(g));
        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
        CHECK_HIP(hipFree(d_kp_ref)); CHECK_HIP(hipFree(d_kp_fus));
        CHECK_HIP(hipFree(d_tail_ref)); CHECK_HIP(hipFree(d_tail_fus));
        CHECK_HIP(hipFree(d_ws_ref)); CHECK_HIP(hipFree(d_ws_fus));
        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qout)); CHECK_HIP(hipFree(d_gout)); CHECK_HIP(hipFree(d_iqout));
        CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out_fus)); CHECK_HIP(hipFree(d_pos));
        CHECK_HIP(hipFree(d_q8_ref)); CHECK_HIP(hipFree(d_q8_fus));
    }
}

// ============================================================================
// Test 9: Phase 5A 5-Trial Graphed Before (5 Launches) vs After (3 Launches)
//         Full QSA Layer Decode Benchmark & 10-Layer Savings Report
// ============================================================================

template <typename Fn>
double run_5trial_graph_bench(const char* name, hipStream_t stream, int warmup, int iters, Fn&& capture_fn) {
    hipGraph_t g = nullptr;
    hipGraphExec_t ex = nullptr;
    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    capture_fn();
    CHECK_HIP(hipStreamEndCapture(stream, &g));
    CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));

    for (int i = 0; i < warmup; ++i) CHECK_HIP(hipGraphLaunch(ex, stream));
    CHECK_HIP(hipStreamSynchronize(stream));

    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    double trials[5];
    for (int t = 0; t < 5; ++t) {
        CHECK_HIP(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) CHECK_HIP(hipGraphLaunch(ex, stream));
        CHECK_HIP(hipEventRecord(e1, stream));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        trials[t] = double(ms) * 1000.0 / double(iters);
    }
    double sorted[5];
    std::copy(trials, trials + 5, sorted);
    std::sort(sorted, sorted + 5);
    std::printf("  %-48s: med=%7.2f us | [%6.2f, %6.2f, %6.2f, %6.2f, %6.2f]\n",
                name, sorted[2], trials[0], trials[1], trials[2], trials[3], trials[4]);

    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipGraphExecDestroy(ex));
    CHECK_HIP(hipGraphDestroy(g));
    return sorted[2];
}

void test_phase5a_graphed_5trial_bench() {
    std::printf("[Test 9] Phase 5A 5-Trial Graphed 10-Layer HBM-Cold QSA Decode Benchmark (50 Launches -> 30 Launches)...\n");
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    constexpr int kLayers = kQsaNumLayers; // 10 QSA layers (315.8 MiB weights > 96 MiB Infinity Cache!)
    constexpr int kCols = 2048;
    constexpr int kRowsQ = 8192, kRowsK = 512, kRowsV = 512;
    constexpr int kIdxQRows = 512, kIdxKRows = 128;
    constexpr int kAttnOutRows = 2048, kAttnOutCols = 4096;
    constexpr uint32_t kMaxTokens = 200000;
    constexpr uint32_t kMaxBlocks = kMaxTokens / 4;
    constexpr uint32_t kPages = kv_pages_for_tokens(kMaxTokens);

    std::vector<int32_t> h_pt(kPages);
    std::iota(h_pt.begin(), h_pt.end(), 0);

    const size_t wq_bytes  = size_t(kRowsQ) * (kCols / 32) * sizeof(g4::quant::BlockQ8_0);
    const size_t wk_bytes  = size_t(kRowsK) * (kCols / 32) * sizeof(g4::quant::BlockQ8_0);
    const size_t wv_bytes  = size_t(kRowsV) * (kCols / 32) * sizeof(g4::quant::BlockQ8_0);
    const size_t wo_bytes  = size_t(kAttnOutRows) * (kAttnOutCols / 32) * sizeof(g4::quant::BlockQ8_0);
    const size_t wiq_bytes = size_t(kIdxQRows) * kCols * sizeof(uint16_t);
    const size_t wik_bytes = size_t(kIdxKRows) * kCols * sizeof(uint16_t);

    uint8_t *d_wq_all = nullptr, *d_wk_all = nullptr, *d_wv_all = nullptr, *d_wo_all = nullptr;
    uint8_t *d_wiq_all = nullptr, *d_wik_all = nullptr;
    float *d_x = nullptr, *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_iq_raw = nullptr, *d_ik_raw = nullptr;
    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
    float *d_q = nullptr, *d_g = nullptr, *d_iq = nullptr, *d_attn_out = nullptr, *d_block_out = nullptr;
    g4::quant::BlockQ8_1 *d_xq8 = nullptr, *d_attn_q8 = nullptr;
    int32_t* d_pt = nullptr;
    void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
    uint16_t* d_kp = nullptr;
    float* d_tail = nullptr;
    uint32_t* d_pos = nullptr;

    const size_t ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 16);
    CHECK_HIP(hipMalloc(&d_wq_all,  size_t(kLayers) * wq_bytes));
    CHECK_HIP(hipMalloc(&d_wk_all,  size_t(kLayers) * wk_bytes));
    CHECK_HIP(hipMalloc(&d_wv_all,  size_t(kLayers) * wv_bytes));
    CHECK_HIP(hipMalloc(&d_wo_all,  size_t(kLayers) * wo_bytes));
    CHECK_HIP(hipMalloc(&d_wiq_all, size_t(kLayers) * wiq_bytes));
    CHECK_HIP(hipMalloc(&d_wik_all, size_t(kLayers) * wik_bytes));
    CHECK_HIP(hipMalloc(&d_x,   kCols * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_xq8, (kCols / 32) * sizeof(g4::quant::BlockQ8_1)));
    CHECK_HIP(hipMalloc(&d_qg,  kRowsQ * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k,   kRowsK * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v,   kRowsV * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq_raw, kIdxQRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik_raw, kIdxKRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qw,  256 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw,  256 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_q,   4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_g,   4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq,  512 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_attn_out, 4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_attn_q8, (4096 / 32) * sizeof(g4::quant::BlockQ8_1)));
    CHECK_HIP(hipMalloc(&d_block_out, kAttnOutRows * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_pt, kPages * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_ck, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
    CHECK_HIP(hipMalloc(&d_cv, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
    CHECK_HIP(hipMalloc(&d_kp, size_t(kPages) * qsa_idx_pooled_page_bytes()));
    CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
    CHECK_HIP(hipMalloc(&d_ws, ws_bytes));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));

    CHECK_HIP(hipMemset(d_wq_all,  0x11, size_t(kLayers) * wq_bytes));
    CHECK_HIP(hipMemset(d_wk_all,  0x11, size_t(kLayers) * wk_bytes));
    CHECK_HIP(hipMemset(d_wv_all,  0x11, size_t(kLayers) * wv_bytes));
    CHECK_HIP(hipMemset(d_wo_all,  0x11, size_t(kLayers) * wo_bytes));
    CHECK_HIP(hipMemset(d_wik_all, 0x3C, size_t(kLayers) * wik_bytes));
    CHECK_HIP(hipMemset(d_ck,  0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
    CHECK_HIP(hipMemset(d_cv,  0x3C, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
    CHECK_HIP(hipMemset(d_tail, 0, qsa_idx_tail_bytes()));
    // Populate realistic varied activations, BF16 idx weights, norms, and k_pooled so 200k radix
    // exercises the full 3-pass + 50,000-block gather path in BOTH Stage 2 and Full 10L graphs!
    {
        Rng rng(9009ULL);
        std::vector<float> h_x(kCols), h_qw(256), h_kw(256), h_iqw(128), h_ikw(128), h_iqr(kIdxQRows);
        for (float& v : h_x)   v = rng.uniform(-0.5f, 0.5f);
        for (float& v : h_qw)  v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_kw)  v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_iqw) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_ikw) v = rng.uniform(0.5f, 1.5f);
        for (float& v : h_iqr) v = rng.uniform(-1.0f, 1.0f);
        CHECK_HIP(hipMemcpy(d_x,      h_x.data(),   kCols * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,     h_qw.data(),  256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,     h_kw.data(),  256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw,    h_iqw.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw,    h_ikw.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq_raw, h_iqr.data(), kIdxQRows * sizeof(float), hipMemcpyHostToDevice));
        g4::quant::quant_q8_1_vec(d_x, d_xq8, 1, kCols, stream);
        std::vector<uint16_t> h_wiq(size_t(kIdxQRows) * kCols);
        for (uint16_t& v : h_wiq) v = f32_to_bf16_bits(rng.uniform(-0.25f, 0.25f));
        for (int l = 0; l < kLayers; ++l) {
            CHECK_HIP(hipMemcpy(d_wiq_all + size_t(l) * wiq_bytes, h_wiq.data(), wiq_bytes, hipMemcpyHostToDevice));
        }
        std::vector<uint16_t> h_kp(size_t(kPages) * kQsaBlocksPerKvPage * kQsaIdxHeadDim);
        for (size_t i = 0; i < h_kp.size(); ++i) h_kp[i] = f32_to_f16_bits(rng.uniform(-0.5f, 0.5f));
        CHECK_HIP(hipMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    }

    g4::quant::TensorRef tw_q[kLayers], tw_k[kLayers], tw_v[kLayers], tw_o[kLayers], tw_iq[kLayers], tw_ik[kLayers];
    for (int l = 0; l < kLayers; ++l) {
        tw_q[l]  = {d_wq_all  + size_t(l) * wq_bytes,  g4::quant::GgmlType::Q8_0, kRowsQ, kCols, 1};
        tw_k[l]  = {d_wk_all  + size_t(l) * wk_bytes,  g4::quant::GgmlType::Q8_0, kRowsK, kCols, 1};
        tw_v[l]  = {d_wv_all  + size_t(l) * wv_bytes,  g4::quant::GgmlType::Q8_0, kRowsV, kCols, 1};
        tw_o[l]  = {d_wo_all  + size_t(l) * wo_bytes,  g4::quant::GgmlType::Q8_0, kAttnOutRows, kAttnOutCols, 1};
        tw_iq[l] = {d_wiq_all + size_t(l) * wiq_bytes, g4::quant::GgmlType::BF16, kIdxQRows, kCols, 1};
        tw_ik[l] = {d_wik_all + size_t(l) * wik_bytes, g4::quant::GgmlType::BF16, kIdxKRows, kCols, 1};
    }
    QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPages, 0u, 0u};
    QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, kPages, 0u, 0u};

    // Component 1: 10 layers QKV + idx (20 launches vs 10 fused launches, 226 MiB HBM-cold, 1 graph!)
    const double t_qkv_sep = run_5trial_graph_bench(
        "10L Stage 1 BEFORE (20L: QKV + idx BF16)", stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                g4::quant::quant_gemv_decode_q8_0_qkv(tw_q[l], tw_k[l], tw_v[l], d_xq8, d_qg, d_k, d_v, 1, stream);
                qsa_idx_qk_proj_bf16_decode(tw_iq[l], tw_ik[l], d_x, d_iq_raw, d_ik_raw, 1, stream);
            }
        });
    const double t_qkv_fus = run_5trial_graph_bench(
        "10L Stage 1 AFTER  (10L: fused QKV+idx)", stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                qsa_qkv_and_idx_decode_q8_0_bf16(
                    tw_q[l], tw_k[l], tw_v[l], tw_iq[l], tw_ik[l], d_x, d_xq8,
                    d_qg, d_k, d_v, d_iq_raw, d_ik_raw, 1, stream);
            }
        });
    std::printf("    -> 10L Stage 1 delta: %+.2f us / 10 layers (%+.2f us/layer)\n",
                t_qkv_fus - t_qkv_sep, (t_qkv_fus - t_qkv_sep) / double(kLayers));

    // Component 2 + Full 10-layer 50-launch vs fused zero-spin across pos = 63, 511, 2047, 199999
    qsa_decode_workspace_init(d_ws, ws_bytes, kMaxBlocks, 16, stream);
    CHECK_HIP(hipStreamSynchronize(stream));
    for (uint32_t pos : {63u, 511u, 2047u, 199999u}) {
        CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
        char l1[128], l2[128], l3[128], l4[128];
        std::snprintf(l1, sizeof(l1), "10L Stage 2 BEFORE (20L prep+sel+atn) pos=%u", pos);
        std::snprintf(l2, sizeof(l2), "10L Stage 2 AFTER  (zero-spin fused)  pos=%u", pos);
        std::snprintf(l3, sizeof(l3), "10L Full QSA 50-Launch (BEFORE)       pos=%u", pos);
        std::snprintf(l4, sizeof(l4), "10L Full QSA Phase 5A  (AFTER)        pos=%u", pos);

        const double s2_bef = run_5trial_graph_bench(l1, stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                qsa_qkv_prep_and_store_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, d_q, d_g, kv,
                    d_iq_raw, d_ik_raw, d_iqw, d_ikw, d_iq, &ic, d_pos, stream);
                qsa_decode_select_and_attn(
                    d_q, d_g, d_iq, kv, ic, d_pos, kMaxBlocks, d_attn_out, d_ws, ws_bytes, 16, stream, d_attn_q8);
            }
        });
        const double s2_aft = run_5trial_graph_bench(l2, stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                qsa_prep_select_and_attn_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, kv,
                    d_iq_raw, d_ik_raw, d_iqw, d_ikw, ic,
                    d_pos, kMaxBlocks, d_attn_out, d_ws, ws_bytes, 16, stream, d_attn_q8);
            }
        });
        const double full_5l = run_5trial_graph_bench(l3, stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                g4::quant::quant_gemv_decode_q8_0_qkv(tw_q[l], tw_k[l], tw_v[l], d_xq8, d_qg, d_k, d_v, 1, stream);
                qsa_idx_qk_proj_bf16_decode(tw_iq[l], tw_ik[l], d_x, d_iq_raw, d_ik_raw, 1, stream);
                qsa_qkv_prep_and_store_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, d_q, d_g, kv,
                    d_iq_raw, d_ik_raw, d_iqw, d_ikw, d_iq, &ic, d_pos, stream);
                qsa_decode_select_and_attn(
                    d_q, d_g, d_iq, kv, ic, d_pos, kMaxBlocks, d_attn_out, d_ws, ws_bytes, 16, stream, d_attn_q8);
                g4::quant::quant_gemv_decode_q8_1(tw_o[l], d_attn_q8, d_block_out, 1, stream, false);
            }
        });
        const double full_3l = run_5trial_graph_bench(l4, stream, 5, 25, [&]() {
            for (int l = 0; l < kLayers; ++l) {
                qsa_qkv_and_idx_decode_q8_0_bf16(
                    tw_q[l], tw_k[l], tw_v[l], tw_iq[l], tw_ik[l], d_x, d_xq8,
                    d_qg, d_k, d_v, d_iq_raw, d_ik_raw, 1, stream);
                qsa_prep_select_and_attn_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, kv,
                    d_iq_raw, d_ik_raw, d_iqw, d_ikw, ic,
                    d_pos, kMaxBlocks, d_attn_out, d_ws, ws_bytes, 16, stream, d_attn_q8);
                g4::quant::quant_gemv_decode_q8_1(tw_o[l], d_attn_q8, d_block_out, 1, stream, false);
            }
        });
        std::printf("    -> pos=%u: 10L Stage2 delta=%+.2f us | Phase5A vs 50L=%+.2f us | 10L total=%.2f us (%.2f us/L)\n",
                    pos, s2_aft - s2_bef, full_3l - full_5l, full_3l, full_3l / double(kLayers));
    }

    // Also measure true 30-launch path (max_blocks = 512, 1-launch Stage 2) at pos = 63, 511, 2047!
    {
        const size_t ws512_bytes = qsa_decode_workspace_bytes(512u, 16);
        void* d_ws512 = nullptr;
        CHECK_HIP(hipMalloc(&d_ws512, ws512_bytes));
        qsa_decode_workspace_init(d_ws512, ws512_bytes, 512u, 16, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        for (uint32_t pos : {63u, 511u, 2047u}) {
            CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "10L Full QSA 30-Launch (max_blk=512)  pos=%u", pos);
            const double t30 = run_5trial_graph_bench(lbl, stream, 5, 25, [&]() {
                for (int l = 0; l < kLayers; ++l) {
                    qsa_qkv_and_idx_decode_q8_0_bf16(
                        tw_q[l], tw_k[l], tw_v[l], tw_iq[l], tw_ik[l], d_x, d_xq8,
                        d_qg, d_k, d_v, d_iq_raw, d_ik_raw, 1, stream);
                    qsa_prep_select_and_attn_decode(
                        d_qg, d_k, d_v, d_qw, d_kw, kv,
                        d_iq_raw, d_ik_raw, d_iqw, d_ikw, ic,
                        d_pos, 512u, d_attn_out, d_ws512, ws512_bytes, 16, stream, d_attn_q8);
                    g4::quant::quant_gemv_decode_q8_1(tw_o[l], d_attn_q8, d_block_out, 1, stream, false);
                }
            });
            (void)t30;
        }
        CHECK_HIP(hipFree(d_ws512));
    }

    CHECK_HIP(hipStreamDestroy(stream));
    CHECK_HIP(hipFree(d_wq_all)); CHECK_HIP(hipFree(d_wk_all)); CHECK_HIP(hipFree(d_wv_all)); CHECK_HIP(hipFree(d_wo_all));
    CHECK_HIP(hipFree(d_wiq_all)); CHECK_HIP(hipFree(d_wik_all)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_xq8));
    CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_iq_raw)); CHECK_HIP(hipFree(d_ik_raw));
    CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_iq));
    CHECK_HIP(hipFree(d_attn_out)); CHECK_HIP(hipFree(d_attn_q8)); CHECK_HIP(hipFree(d_block_out));
    CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
    CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_ws)); CHECK_HIP(hipFree(d_pos));
}

// ============================================================================
// Test 10: FP32 and FP16 transform parity across QSA's sparse transition.
// Test 11: K8V4 causal prefix and page boundary parity for BMS modes.
// ============================================================================
void test_kv_transform_qsa_parity(bool causal_k8v4 = false) {
    std::printf("%s\n", causal_k8v4
        ? "[Test 11] K8V4 BMS causal prefix and page boundary parity..."
        : "[Test 10] Opt-in KV transforms across prefill, decode and sparse QSA...");
    Rng rng(987654ULL);

    const uint32_t seq = causal_k8v4 ? 132u : 2056u;
    const uint32_t pages = (seq + kKvPageTokens - 1u) / kKvPageTokens;
    const uint32_t max_blocks = (seq + 3u) >> 2;
    constexpr size_t q_stride = kQsaNumHeads * kQsaHeadDim;
    constexpr size_t kv_stride = kQsaNumKvHeads * kQsaHeadDim;
    constexpr size_t idx_q_stride = kQsaIdxNumHeads * kQsaIdxHeadDim;

    std::vector<float> h_qg(size_t(seq) * kQsaNumHeads * 2 * kQsaHeadDim);
    std::vector<float> h_k(size_t(seq) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_v(size_t(seq) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_iq(size_t(seq) * kQsaIdxNumHeads * kQsaIdxHeadDim);
    std::vector<float> h_ik(size_t(seq) * kQsaIdxHeadDim);
    std::vector<float> h_qw(kQsaHeadDim), h_kw(kQsaHeadDim);
    std::vector<float> h_iqw(kQsaIdxHeadDim), h_ikw(kQsaIdxHeadDim);
    auto fill_u = [&](std::vector<float>& v, float lo, float hi) {
        for (float& x : v) x = rng.uniform(lo, hi);
    };
    fill_u(h_qg, -0.5f, 0.5f);
    fill_u(h_k,  -0.5f, 0.5f);
    fill_u(h_v,  -0.5f, 0.5f);
    fill_u(h_iq, -0.5f, 0.5f);
    fill_u(h_ik, -0.5f, 0.5f);
    fill_u(h_qw, 0.7f, 1.3f);
    fill_u(h_kw, 0.7f, 1.3f);
    fill_u(h_iqw, 0.7f, 1.3f);
    fill_u(h_ikw, 0.7f, 1.3f);

    std::vector<int32_t> h_pt(pages);
    for (uint32_t p = 0; p < pages; ++p) h_pt[p] = int32_t(pages - 1u - p);

    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
    float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr, *d_out = nullptr;
    int32_t* d_pt = nullptr;
    uint16_t* d_kp = nullptr;
    float* d_tail = nullptr;
    uint32_t* d_pos = nullptr;
    void* d_pf_ws = nullptr;
    void* d_dec_ws = nullptr;
    const size_t pf_ws_bytes = qsa_prefill_workspace_bytes(int(seq), max_blocks);
    const size_t dec_ws_bytes = qsa_decode_workspace_bytes(max_blocks, 32);

    CHECK_HIP(hipMalloc(&d_qg, h_qg.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k,  h_k.size()  * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v,  h_v.size()  * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik, h_ik.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qw, h_qw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw, h_kw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, h_iqw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, h_ikw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qout, size_t(seq) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gout, size_t(seq) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqout, size_t(seq) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out, size_t(seq) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_kp, size_t(pages) * qsa_idx_pooled_page_bytes()));
    CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_pf_ws, pf_ws_bytes));
    CHECK_HIP(hipMalloc(&d_dec_ws, dec_ws_bytes));

    CHECK_HIP(hipMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k,  h_k.data(),  h_k.size()  * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v,  h_v.data(),  h_v.size()  * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), h_iqw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), h_ikw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    uint16_t *d_mu_k = nullptr, *d_mu_v = nullptr;
    uint8_t* d_sealed = nullptr;
    const size_t mu_bytes = size_t(pages) * kQsaNumKvHeads * kQsaHeadDim * sizeof(uint16_t);
    const size_t seal_bytes = size_t(pages) * kQsaNumKvHeads;
    CHECK_HIP(hipMalloc(&d_mu_k, mu_bytes));
    CHECK_HIP(hipMalloc(&d_mu_v, mu_bytes));
    CHECK_HIP(hipMalloc(&d_sealed, seal_bytes));
    float* d_bms_stage = nullptr;
    CHECK_HIP(hipMalloc(&d_bms_stage, qsa_bms_stage_bytes()));

    const std::vector<KvFormat> k_formats = causal_k8v4
        ? std::vector{KvFormat::q8_0} : std::vector{KvFormat::f32, KvFormat::f16};
    for (KvFormat k_fmt : k_formats) {
        const KvFormat v_fmt = causal_k8v4 ? KvFormat::q4_0 : k_fmt;
        const size_t k_bytes = size_t(pages) * qsa_kv_page_bytes(k_fmt);
        const size_t v_bytes = size_t(pages) * qsa_kv_page_bytes(v_fmt);
        void *d_ck = nullptr, *d_cv = nullptr;
        CHECK_HIP(hipMalloc(&d_ck, k_bytes));
        CHECK_HIP(hipMalloc(&d_cv, v_bytes));

        auto run = [&](KvTransform transform, std::initializer_list<uint32_t> prefill_chunks) {
            CHECK_HIP(hipMemset(d_ck, 0, k_bytes));
            CHECK_HIP(hipMemset(d_cv, 0, v_bytes));
            CHECK_HIP(hipMemset(d_kp, 0, size_t(pages) * qsa_idx_pooled_page_bytes()));
            CHECK_HIP(hipMemset(d_tail, 0, qsa_idx_tail_bytes()));
            CHECK_HIP(hipMemset(d_mu_k, 0, mu_bytes));
            CHECK_HIP(hipMemset(d_mu_v, 0, mu_bytes));
            CHECK_HIP(hipMemset(d_sealed, 0, seal_bytes));
            qsa_decode_workspace_init(d_dec_ws, dec_ws_bytes, max_blocks, 32, nullptr);

            const bool has_bms = kv_transform_has_bms(transform);
            QsaKvCacheView kv{};
            kv.cache_k = d_ck; kv.cache_v = d_cv;
            kv.k_fmt = k_fmt; kv.v_fmt = v_fmt;
            kv.page_table = d_pt; kv.page_table_stride = pages;
            kv.kv_transform = transform;
            if (has_bms) {
                kv.bms_mu_k = d_mu_k;
                kv.bms_mu_v = d_mu_v;
                kv.bms_sealed = d_sealed;
                kv.bms_stage = d_bms_stage;
            }
            QsaIndexerCacheView ic{};
            ic.k_pooled = d_kp; ic.tail_k_raw = d_tail;
            ic.page_table = d_pt; ic.page_table_stride = pages;

            uint32_t pos = 0u;
            for (const uint32_t rows : prefill_chunks) {
                const size_t q_off = size_t(pos) * q_stride;
                const size_t kv_off = size_t(pos) * kv_stride;
                const size_t idx_q_off = size_t(pos) * idx_q_stride;
                const float* ik = d_ik + size_t(pos) * kQsaIdxHeadDim;
                if (has_bms) {
                    qsa_bms_prefill(
                        d_qg + 2 * q_off, d_k + kv_off, d_v + kv_off, d_qw, d_kw,
                        d_qout + q_off, d_gout + q_off, kv,
                        d_iq + idx_q_off, ik, d_iqw, d_ikw, d_iqout + idx_q_off,
                        ic, pos, int(rows), d_out + q_off, d_pf_ws, pf_ws_bytes);
                } else {
                    qsa_qkv_prep_and_store_prefill(
                        d_qg + 2 * q_off, d_k + kv_off, d_v + kv_off, d_qw, d_kw,
                        d_qout + q_off, d_gout + q_off, kv,
                        d_iq + idx_q_off, ik, d_iqw, d_ikw, d_iqout + idx_q_off,
                        &ic, pos, int(rows));
                    qsa_prefill_attn(
                        d_qout + q_off, d_gout + q_off, d_iqout + idx_q_off, kv, ic,
                        pos, int(rows), d_out + q_off, d_pf_ws, pf_ws_bytes);
                }
                pos += rows;
            }

            for (; pos < seq; ++pos) {
                CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
                qsa_prep_select_and_attn_decode(
                    d_qg + size_t(pos) * 2 * q_stride,
                    d_k + size_t(pos) * kv_stride, d_v + size_t(pos) * kv_stride, d_qw, d_kw, kv,
                    d_iq + size_t(pos) * idx_q_stride, d_ik + size_t(pos) * kQsaIdxHeadDim,
                    d_iqw, d_ikw, ic, d_pos, max_blocks, d_out + size_t(pos) * q_stride,
                    d_dec_ws, dec_ws_bytes, 32);
            }

            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> out(size_t(seq) * q_stride);
            CHECK_HIP(hipMemcpy(out.data(), d_out, out.size() * sizeof(float), hipMemcpyDeviceToHost));
            return out;
        };

        if (causal_k8v4) {
            auto copy_cache = [](const void* device_ptr, size_t bytes) {
                std::vector<uint8_t> data(bytes);
                CHECK_HIP(hipMemcpy(data.data(), device_ptr, bytes, hipMemcpyDeviceToHost));
                return data;
            };
            constexpr size_t prefix = 32;
            constexpr size_t suffix_values = prefix * kv_stride;
            std::vector<float> future_k(suffix_values), future_v(suffix_values);
            for (size_t i = 0; i < suffix_values; ++i) {
                future_k[i] = -h_k[suffix_values + i];
                future_v[i] = -h_v[suffix_values + i];
            }

            for (KvTransform xf : {KvTransform::bms, KvTransform::hadamard_bms}) {
                const auto batch = run(xf, {seq});
                const auto batch_k = copy_cache(d_ck, k_bytes);
                const auto batch_v = copy_cache(d_cv, v_bytes);
                const auto batch_mu_k = copy_cache(d_mu_k, mu_bytes);
                const auto batch_mu_v = copy_cache(d_mu_v, mu_bytes);
                const auto batch_sealed = copy_cache(d_sealed, seal_bytes);
                const char* name = kv_transform_name(xf);
                for (uint32_t p = 0; p < pages; ++p) {
                    for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
                        const size_t slot = size_t(h_pt[p]) * kQsaNumKvHeads + size_t(kh);
                        CHECK_TRUE(batch_sealed[slot] == uint8_t(p + 1 < pages),
                                   "%s unexpected sealed flag for logical page %u", name, p);
                    }
                }

                // Verify the plain BMS value mean against its original FP32 rows.
                if (xf == KvTransform::bms) {
                    for (int d = 0; d < kQsaHeadDim; ++d) {
                        float sum = 0.0f;
                        for (uint32_t row = 0; row < kKvPageTokens; ++row) {
                            sum += h_v[size_t(row) * kv_stride + size_t(d)];
                        }
                        const size_t offset = size_t(h_pt[0]) * kQsaNumKvHeads * kQsaHeadDim + size_t(d);
                        uint16_t mean_bits = 0;
                        std::memcpy(&mean_bits, batch_mu_v.data() + offset * sizeof(mean_bits), sizeof(mean_bits));
                        CHECK_TRUE(std::fabs(f16_bits_to_f32(mean_bits) - f32_round_f16(sum / kKvPageTokens)) < 8e-5f,
                                   "%s value mean differs from FP32 input at column %d", name, d);
                    }
                }

                const auto stream = run(xf, {31u, 33u, 3u, 60u, 1u, 4u});
                const auto check_cache_parity = [&]() {
                    CHECK_TRUE(copy_cache(d_ck, k_bytes) == batch_k &&
                               copy_cache(d_cv, v_bytes) == batch_v &&
                               copy_cache(d_mu_k, mu_bytes) == batch_mu_k &&
                               copy_cache(d_mu_v, mu_bytes) == batch_mu_v &&
                               copy_cache(d_sealed, seal_bytes) == batch_sealed,
                               "%s page cache differs from batch prefill", name);
                };
                check_cache_parity();
                const auto decode = run(xf, {61u});
                check_cache_parity();
                const auto stream_error = compare_vecs(stream.data(), batch.data(), batch.size());
                const auto decode_error = compare_vecs(decode.data(), batch.data(), batch.size());
                CHECK_TRUE(stream_error.max_abs < 5e-6f, "%s stream parity max=%g", name, double(stream_error.max_abs));
                CHECK_TRUE(decode_error.max_abs < 5e-6f, "%s decode parity max=%g", name, double(decode_error.max_abs));

                const size_t bytes = suffix_values * sizeof(float);
                CHECK_HIP(hipMemcpy(d_k + suffix_values, future_k.data(), bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v + suffix_values, future_v.data(), bytes, hipMemcpyHostToDevice));
                const auto changed_future = run(xf, {seq});
                CHECK_HIP(hipMemcpy(d_k + suffix_values, h_k.data() + suffix_values, bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v + suffix_values, h_v.data() + suffix_values, bytes, hipMemcpyHostToDevice));

                const auto prefix_error = compare_vecs(changed_future.data(), batch.data(), prefix * q_stride);
                CHECK_TRUE(prefix_error.max_abs == 0.0f, "%s future K/V changed the prefix by %g", name,
                           double(prefix_error.max_abs));
                const auto suffix_error = compare_vecs(changed_future.data() + prefix * q_stride,
                                                       batch.data() + prefix * q_stride, prefix * q_stride);
                CHECK_TRUE(suffix_error.max_abs > 1e-3f, "%s changed input had no effect on its own queries", name);
                std::printf("  [%s] prefix_max=%.2e stream_max=%.2e decode_max=%.2e\n",
                            name, double(prefix_error.max_abs), double(stream_error.max_abs),
                            double(decode_error.max_abs));
            }
        } else {
            // Prefill across an unaligned page and decode through the sparse QSA boundary.
            const auto baseline = run(KvTransform::none, {1000u, 1052u});
            const float tol = (k_fmt == KvFormat::f32) ? 5e-5f : 5e-4f;
            for (KvTransform xf : {KvTransform::hadamard, KvTransform::bms, KvTransform::hadamard_bms}) {
                const auto got = run(xf, {1000u, 1052u});
                const auto err = compare_vecs(got.data(), baseline.data(), baseline.size());
                std::printf("  [%s %s] max=%.2e\n", kv_format_name(k_fmt), kv_transform_name(xf), double(err.max_abs));
                CHECK_TRUE(err.max_abs < tol, "fmt=%s xf=%s max=%g >= %g",
                           kv_format_name(k_fmt), kv_transform_name(xf), double(err.max_abs), double(tol));
            }
        }

        CHECK_HIP(hipFree(d_ck));
        CHECK_HIP(hipFree(d_cv));
    }

    CHECK_HIP(hipFree(d_bms_stage));
    CHECK_HIP(hipFree(d_mu_k)); CHECK_HIP(hipFree(d_mu_v)); CHECK_HIP(hipFree(d_sealed));
    CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
    CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_qout)); CHECK_HIP(hipFree(d_gout)); CHECK_HIP(hipFree(d_iqout));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tail));
    CHECK_HIP(hipFree(d_pos)); CHECK_HIP(hipFree(d_pf_ws)); CHECK_HIP(hipFree(d_dec_ws));
    std::printf("  PASS [Test %d]\n", causal_k8v4 ? 11 : 10);
}

void bench_sparse_prefill_breakdown() {
    std::printf("=== QSA Sparse Prefill Breakdown (chunk=1024, 10-layer extrapolated ms) ===\n");
    constexpr uint32_t kMaxTokens = 16384;
    constexpr uint32_t kChunk = 1024;
    constexpr uint32_t kMaxBlocks = kMaxTokens / 4;
    constexpr uint32_t kPages = kv_pages_for_tokens(kMaxTokens);

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    std::vector<int32_t> h_pt(kPages);
    std::iota(h_pt.begin(), h_pt.end(), 0);
    int32_t* d_pt = nullptr;
    CHECK_HIP(hipMalloc(&d_pt, kPages * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));

    float *d_q = nullptr, *d_g = nullptr, *d_iq = nullptr, *d_out = nullptr;
    uint16_t* d_kp = nullptr;
    float* d_tail = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = qsa_prefill_workspace_bytes(int(kChunk), kMaxBlocks);

    CHECK_HIP(hipMalloc(&d_q,    size_t(kChunk) * 4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_g,    size_t(kChunk) * 4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq,   size_t(kChunk) * 512 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out,  size_t(kChunk) * 4096 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kp,   size_t(kPages) * qsa_idx_pooled_page_bytes()));
    CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
    CHECK_HIP(hipMalloc(&d_ws,   ws_bytes));

    // Fill realistic pseudo-random inputs so scores/selection aren't degenerate all-zero ties.
    Rng rng(1234567ULL);
    {
        std::vector<float> h_iq(size_t(kChunk) * 512);
        for (float& x : h_iq) x = rng.uniform(-0.5f, 0.5f);
        CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));

        std::vector<uint16_t> h_kp(size_t(kPages) * kQsaBlocksPerKvPage * kQsaIdxHeadDim);
        for (uint16_t& x : h_kp) x = f32_to_f16_bits(rng.uniform(-0.5f, 0.5f));
        CHECK_HIP(hipMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

        std::vector<float> h_q(size_t(kChunk) * 4096);
        for (float& x : h_q) x = rng.uniform(-0.5f, 0.5f);
        CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, kPages, 0, 0};

    auto time_ms = [&](int iters, auto&& fn) -> double {
        fn();
        CHECK_HIP(hipStreamSynchronize(stream));
        hipEvent_t e0, e1;
        CHECK_HIP(hipEventCreate(&e0));
        CHECK_HIP(hipEventCreate(&e1));
        CHECK_HIP(hipEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_HIP(hipEventRecord(e1, stream));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        CHECK_HIP(hipEventDestroy(e0));
        CHECK_HIP(hipEventDestroy(e1));
        return double(ms) / double(iters);
    };

    struct Cfg { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; };
    const Cfg cfgs[] = {
        {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none},
        {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard},
    };

    for (const auto& cfg : cfgs) {
        void *d_ck = nullptr, *d_cv = nullptr;
        CHECK_HIP(hipMalloc(&d_ck, size_t(kPages) * qsa_kv_page_bytes(cfg.kf)));
        CHECK_HIP(hipMalloc(&d_cv, size_t(kPages) * qsa_kv_page_bytes(cfg.vf)));
        CHECK_HIP(hipMemset(d_ck, 0x11, size_t(kPages) * qsa_kv_page_bytes(cfg.kf)));
        CHECK_HIP(hipMemset(d_cv, 0x11, size_t(kPages) * qsa_kv_page_bytes(cfg.vf)));
        QsaKvCacheView kv{d_ck, d_cv, cfg.kf, cfg.vf, d_pt, kPages, 0, 0, cfg.xf};

        std::printf("\n[%s]\n", cfg.name);
        for (uint32_t P : {4096u, 8192u, 16384u}) {
            double tot_score = 0.0, tot_sel = 0.0, tot_attn = 0.0;
            double last_score = 0.0, last_sel = 0.0, last_attn = 0.0;
            for (uint32_t pos = 0; pos < P; pos += kChunk) {
                const uint32_t max_vis = (pos + kChunk) >> 2;
                unsigned char* ws = static_cast<unsigned char*>(d_ws);
                const size_t scores_bytes = qsa_align_up(size_t(kChunk) * size_t(max_vis) * sizeof(float));
                const size_t sel_bytes    = qsa_align_up(size_t(kChunk) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
                float*    scores_buf = reinterpret_cast<float*>(ws);
                int32_t*  sel_buf    = reinterpret_cast<int32_t*>(ws + scores_bytes);
                uint32_t* cnt_buf    = reinterpret_cast<uint32_t*>(ws + scores_bytes + sel_bytes);

                double ms_sc = 0.0, ms_sl = 0.0, ms_at = 0.0;
                if (max_vis > uint32_t(kQsaTopKBlocks)) {
                    ms_sc = time_ms(5, [&]() {
                        qsa_indexer_score_prefill(d_iq, ic, pos, int(kChunk), scores_buf, max_vis, false, stream);
                    });
                    ms_sl = time_ms(5, [&]() {
                        qsa_top512_select_prefill(scores_buf, max_vis, pos, int(kChunk), sel_buf, cnt_buf, stream);
                    });
                    ms_at = time_ms(5, [&]() {
                        qsa_prefill_attn_with_selection(d_q, d_g, kv, pos, int(kChunk), sel_buf, cnt_buf, d_out, stream);
                    });
                } else {
                    ms_at = time_ms(5, [&]() {
                        qsa_prefill_attn_with_selection(d_q, d_g, kv, pos, int(kChunk), nullptr, nullptr, d_out, stream);
                    });
                }
                tot_score += ms_sc * 10.0;
                tot_sel   += ms_sl * 10.0;
                tot_attn  += ms_at * 10.0;
                last_score = ms_sc * 10.0;
                last_sel   = ms_sl * 10.0;
                last_attn  = ms_at * 10.0;
            }
            const double tot = tot_score + tot_sel + tot_attn;
            std::printf("  P=%5u (10L cum): score=%6.2f ms (%4.1f%%) | top512=%6.2f ms (%4.1f%%) | attn=%6.2f ms (%4.1f%%) | sum=%6.2f ms  [last 1K chunk: sc=%.2f sl=%.2f at=%.2f]\n",
                        P,
                        tot_score, 100.0 * tot_score / tot,
                        tot_sel,   100.0 * tot_sel   / tot,
                        tot_attn,  100.0 * tot_attn  / tot,
                        tot, last_score, last_sel, last_attn);
        }
        CHECK_HIP(hipFree(d_ck));
        CHECK_HIP(hipFree(d_cv));
    }

    CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_g));
    CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_kp));
    CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_ws));
    CHECK_HIP(hipStreamDestroy(stream));
}

// ============================================================================
// Test 12: Sparse WMMA Prefill (4tok-PE f16K + 2tok quantK/BMS) vs Scalar Ref
//          Exercises pos >= 2051 with real block eviction (600 blocks -> 512),
//          non-uniform selected_counts, partial overlap / disjoint Phase 2,
//          all tail lengths 0..3, odd sparse_cnt, and f16/K8V4/hadamard/BMS!
// ============================================================================
void test_sparse_wmma_vs_scalar_parity() {
    std::printf("[Test 12] Sparse WMMA prefill (4tok-PE & 2tok) vs scalar reference...\n");
    constexpr uint32_t kPrefix = 2368u; // 37 full pages (592 blocks > 512!)
    constexpr uint32_t kSparse = 19u;   // odd count -> full 4-tok/2-tok groups + partial tail + all rem 0..3
    constexpr uint32_t kTotal  = kPrefix + kSparse; // 2387
    constexpr uint32_t kPages  = kv_pages_for_tokens(kTotal); // 38
    constexpr uint32_t kPhysPages = kPages + 5u;

    Rng rng(0x5A123456ULL);
    std::vector<float> h_qg(size_t(kTotal) * kQsaNumHeads * 2 * kQsaHeadDim);
    std::vector<float> h_k(size_t(kTotal) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_v(size_t(kTotal) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_iq(size_t(kTotal) * kQsaIdxNumHeads * kQsaIdxHeadDim);
    std::vector<float> h_ik(size_t(kTotal) * kQsaIdxHeadDim);
    std::vector<float> h_qw(kQsaHeadDim), h_kw(kQsaHeadDim), h_iqw(kQsaIdxHeadDim), h_ikw(kQsaIdxHeadDim);
    for (float& x : h_qg)  x = rng.uniform(-0.4f, 0.4f);
    for (float& x : h_k)   x = rng.uniform(-0.4f, 0.4f);
    for (float& x : h_v)   x = rng.uniform(-0.4f, 0.4f);
    for (float& x : h_iq)  x = rng.uniform(-0.5f, 0.5f);
    for (float& x : h_ik)  x = rng.uniform(-0.5f, 0.5f);
    for (float& x : h_qw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_kw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_iqw) x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_ikw) x = rng.uniform(0.8f, 1.2f);

    std::vector<int32_t> h_pt(kPages);
    for (uint32_t lp = 0; lp < kPages; ++lp) {
        h_pt[lp] = int32_t((lp * 13u + 3u) % kPhysPages);
    }

    int32_t* d_pt = nullptr;
    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
    float *d_qout = nullptr, *d_gout = nullptr, *d_iqout = nullptr, *d_out = nullptr, *d_dec = nullptr;
    uint16_t* d_kp = nullptr;
    float* d_tail = nullptr;
    uint32_t* d_pos = nullptr;
    CHECK_HIP(hipMalloc(&d_pt, kPages * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), kPages * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMalloc(&d_qg, h_qg.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik, h_ik.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_qw, h_qw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw, h_kw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, h_iqw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, h_ikw.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), h_iqw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), h_ikw.size() * sizeof(float), hipMemcpyHostToDevice));

    CHECK_HIP(hipMalloc(&d_qout, size_t(kTotal) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_gout, size_t(kTotal) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqout, size_t(kTotal) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out, size_t(kTotal) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_dec, size_t(kQsaNumHeads) * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kp, size_t(kPhysPages) * qsa_idx_pooled_page_bytes()));
    CHECK_HIP(hipMalloc(&d_tail, qsa_idx_tail_bytes()));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(uint32_t)));

    const uint32_t max_blk = qsa_completed_blocks(kTotal);
    const size_t pre_ws_bytes = qsa_prefill_workspace_bytes(int(kTotal), max_blk);
    const size_t dec_ws_bytes = qsa_decode_workspace_bytes(max_blk, 16);
    void *d_pre_ws = nullptr, *d_dec_ws = nullptr;
    CHECK_HIP(hipMalloc(&d_pre_ws, pre_ws_bytes));
    CHECK_HIP(hipMalloc(&d_dec_ws, dec_ws_bytes));

    struct Case { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; float tol; };
    const Case cases[] = {
        {"f16/f16 none (4tok-PE)",          KvFormat::f16,  KvFormat::f16,  KvTransform::none,         5e-5f},
        {"f16/q4_0 hadamard (4tok-PE)",     KvFormat::f16,  KvFormat::q4_0, KvTransform::hadamard,     1e-4f},
        {"q8_0/q4_0 hadamard (2tok K8V4)",  KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard,     1e-4f},
        {"q8_0/q8_0 none (2tok)",           KvFormat::q8_0, KvFormat::q8_0, KvTransform::none,         1e-4f},
        {"q4_0/q4_0 none (2tok)",           KvFormat::q4_0, KvFormat::q4_0, KvTransform::none,         1e-4f},
        {"q8_0/q4_0 hadamard_bms (2tok)",   KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard_bms, 1e-4f},
    };

    for (const auto& c : cases) {
        void *d_ck = nullptr, *d_cv = nullptr;
        uint16_t *d_mk = nullptr, *d_mv = nullptr;
        uint8_t* d_seal = nullptr;
        float* d_stage = nullptr;
        CHECK_HIP(hipMalloc(&d_ck, size_t(kPhysPages) * qsa_kv_page_bytes(c.kf)));
        CHECK_HIP(hipMalloc(&d_cv, size_t(kPhysPages) * qsa_kv_page_bytes(c.vf)));
        CHECK_HIP(hipMemset(d_tail, 0, qsa_idx_tail_bytes()));
        const bool is_bms = kv_transform_has_bms(c.xf);
        if (is_bms) {
            CHECK_HIP(hipMalloc(&d_mk, size_t(kPhysPages) * kQsaNumKvHeads * kQsaHeadDim * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&d_mv, size_t(kPhysPages) * kQsaNumKvHeads * kQsaHeadDim * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&d_seal, size_t(kPhysPages) * kQsaNumKvHeads));
            CHECK_HIP(hipMalloc(&d_stage, qsa_bms_stage_bytes()));
            CHECK_HIP(hipMemset(d_seal, 0, size_t(kPhysPages) * kQsaNumKvHeads));
        }

        QsaKvCacheView kv{d_ck, d_cv, c.kf, c.vf, d_pt, kPages, 0, 0, c.xf, d_mk, d_mv, d_seal, d_stage};
        QsaIndexerCacheView ic{d_kp, d_tail, nullptr, d_pt, kPages, 0, 0};

        if (is_bms) {
            qsa_bms_prefill(
                d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
                d_iq, d_ik, d_iqw, d_ikw, d_iqout, ic,
                0u, int(kTotal), d_out, d_pre_ws, pre_ws_bytes);
        } else {
            qsa_qkv_prep_and_store_prefill(
                d_qg, d_k, d_v, d_qw, d_kw, d_qout, d_gout, kv,
                d_iq, d_ik, d_iqw, d_ikw, d_iqout, &ic, 0u, int(kTotal));
            // Run sparse prefill ONLY over [kPrefix .. kTotal) (pos = 2368..2386)
            qsa_prefill_attn(
                d_qout + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                d_gout + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                d_iqout + size_t(kPrefix) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                kv, ic, kPrefix, int(kSparse),
                d_out + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                d_pre_ws, pre_ws_bytes);
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_wmma(size_t(kSparse) * kQsaNumHeads * kQsaHeadDim);
        CHECK_HIP(hipMemcpy(
            h_wmma.data(),
            d_out + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
            h_wmma.size() * sizeof(float), hipMemcpyDeviceToHost));

        float worst = 0.0f;
        for (uint32_t t = 0; t < kSparse; ++t) {
            const uint32_t pos = kPrefix + t;
            CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
            qsa_decode_select_and_attn(
                d_qout + size_t(pos) * kQsaNumHeads * kQsaHeadDim,
                d_gout + size_t(pos) * kQsaNumHeads * kQsaHeadDim,
                d_iqout + size_t(pos) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                kv, ic, d_pos, max_blk, d_dec, d_dec_ws, dec_ws_bytes, 16);
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> h_ref(kQsaNumHeads * kQsaHeadDim);
            CHECK_HIP(hipMemcpy(h_ref.data(), d_dec, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
            const float err = compare_vecs(
                h_wmma.data() + size_t(t) * kQsaNumHeads * kQsaHeadDim,
                h_ref.data(), h_ref.size()).max_abs;
            worst = std::max(worst, err);
        }
        CHECK_TRUE(worst < c.tol, "Test 12 [%s]: worst=%.3e >= %.3e", c.name, double(worst), double(c.tol));

        // For non-BMS f16/f16 and K8V4 hadamard, also test explicit non-uniform selected_counts
        // and high-disjointness (Phase 2 stress: 50% shared + 50% exclusive across 4-token groups!).
        if (!is_bms && (c.kf == KvFormat::f16 || (c.kf == KvFormat::q8_0 && c.vf == KvFormat::q4_0))) {
            std::vector<int32_t> h_sel(size_t(kSparse) * kQsaTopKBlocks, 0);
            std::vector<uint32_t> h_cnt(kSparse, 0u);
            for (uint32_t t = 0; t < kSparse; ++t) {
                const uint32_t n_vis = (kPrefix + t + 1u) >> 2;
                const uint32_t cnt = (t % 4u == 0u) ? 512u : ((t % 4u == 1u) ? 380u : ((t % 4u == 2u) ? 444u : 512u));
                h_cnt[t] = std::min(cnt, n_vis);
                // First half shared, second half strided disjointly per token
                std::vector<int32_t> pool(n_vis);
                std::iota(pool.begin(), pool.end(), 0);
                // Deterministic Fisher-Yates shuffle on tail beyond first 200 shared blocks
                for (uint32_t i = n_vis - 1u; i > 200u; --i) {
                    const uint32_t j = 200u + uint32_t(rng.next_u64() % (i - 200u + 1u));
                    std::swap(pool[i], pool[j]);
                }
                for (uint32_t i = 0; i < h_cnt[t]; ++i) h_sel[size_t(t) * kQsaTopKBlocks + i] = pool[i];
            }
            int32_t* d_sel = nullptr;
            uint32_t* d_cnt = nullptr;
            CHECK_HIP(hipMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_cnt, h_cnt.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_cnt, h_cnt.data(), h_cnt.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

            const auto run_sparse = [&](std::vector<float>& output) {
                qsa_prefill_attn_with_selection(
                    d_qout + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                    d_gout + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                    kv, kPrefix, int(kSparse), d_sel, d_cnt,
                    d_out + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim);
                CHECK_HIP(hipDeviceSynchronize());
                CHECK_HIP(hipMemcpy(
                    output.data(),
                    d_out + size_t(kPrefix) * kQsaNumHeads * kQsaHeadDim,
                    output.size() * sizeof(float), hipMemcpyDeviceToHost));
            };
            run_sparse(h_wmma);
            std::vector<float> replay(h_wmma.size());
            for (int trial = 0; trial < 12; ++trial) {
                run_sparse(replay);
                CHECK_TRUE(std::memcmp(h_wmma.data(), replay.data(), replay.size() * sizeof(float)) == 0,
                           "Test 12 [%s]: fixed-selection replay %d differs", c.name, trial + 1);
            }

            float worst_custom = 0.0f;
            for (uint32_t t = 0; t < kSparse; ++t) {
                const uint32_t pos = kPrefix + t;
                CHECK_HIP(hipMemcpy(d_pos, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
                qsa_decode_attn(
                    d_qout + size_t(pos) * kQsaNumHeads * kQsaHeadDim,
                    d_gout + size_t(pos) * kQsaNumHeads * kQsaHeadDim,
                    kv, d_pos, d_sel + size_t(t) * kQsaTopKBlocks, d_cnt + t,
                    d_dec, d_dec_ws, dec_ws_bytes, 1);
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<float> h_ref(kQsaNumHeads * kQsaHeadDim);
                CHECK_HIP(hipMemcpy(h_ref.data(), d_dec, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
                const float err = compare_vecs(
                    h_wmma.data() + size_t(t) * kQsaNumHeads * kQsaHeadDim,
                    h_ref.data(), h_ref.size()).max_abs;
                worst_custom = std::max(worst_custom, err);
            }
            CHECK_TRUE(worst_custom < c.tol, "Test 12 custom-sel [%s]: worst=%.3e >= %.3e",
                       c.name, double(worst_custom), double(c.tol));
            std::printf("  PASS [%s]: end2end_max=%.2e, disjoint_counts_max=%.2e, replay=12/12 bit-exact\n",
                        c.name, double(worst), double(worst_custom));
            CHECK_HIP(hipFree(d_sel));
            CHECK_HIP(hipFree(d_cnt));
        } else {
            std::printf("  PASS [%s]: end2end_max=%.2e\n", c.name, double(worst));
        }

        CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
        if (is_bms) {
            CHECK_HIP(hipFree(d_mk)); CHECK_HIP(hipFree(d_mv));
            CHECK_HIP(hipFree(d_seal)); CHECK_HIP(hipFree(d_stage));
        }
    }

    CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik)); CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw));
    CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw)); CHECK_HIP(hipFree(d_qout)); CHECK_HIP(hipFree(d_gout));
    CHECK_HIP(hipFree(d_iqout)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_dec));
    CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_pos));
    CHECK_HIP(hipFree(d_pre_ws)); CHECK_HIP(hipFree(d_dec_ws));
}

// ============================================================================
// Test 13: Speculative Verify (K=12, 16, none & hadamard) + Multi-Session
//          `*_batch_sessions` (B=4, mixed short/mid/sparse, tail snapshot/rollback,
//          HIP-Graph capture/replay, bit-exact parity vs B=1 decode!)
// ============================================================================
void test_verify_and_batch_sessions_parity() {
    std::printf("[Test 13] Verify (K=12/16, none|hadamard) & multi-session *_batch_sessions (B=4, HIP Graph)...\n");
    constexpr int kNumSeqs    = 4;
    constexpr int kNumLayers  = 2; // test multi-layer tail snapshot & rollback strides
    constexpr int kMaxVerifyK = 16;
    constexpr uint32_t kInitPos[kNumSeqs]   = {37u, 253u, 510u, 2049u}; // short, 256-crossing, mid, 2051-sparse-crossing!
    constexpr uint32_t kSessOrder[kNumSeqs] = {3u, 0u, 2u, 1u};         // non-contiguous session ID mapping!
    constexpr uint32_t kPagesPerSess = 34u; // 2176 tokens per session
    constexpr uint32_t kTotalPhysPages = kNumSeqs * kPagesPerSess;
    constexpr uint32_t kMaxBlocks = (kPagesPerSess * kKvPageTokens) >> 2; // 544 (> 512!)

    Rng rng(0xB47C45E5ULL);
    std::vector<float> h_qw(kQsaHeadDim), h_kw(kQsaHeadDim), h_iqw(kQsaIdxHeadDim), h_ikw(kQsaIdxHeadDim);
    for (float& x : h_qw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_kw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_iqw) x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_ikw) x = rng.uniform(0.8f, 1.2f);

    // Scrambled disjoint page tables for all 4 sessions (stride = kPagesPerSess).
    std::vector<int32_t> h_pt(kNumSeqs * kPagesPerSess);
    for (uint32_t sid = 0; sid < uint32_t(kNumSeqs); ++sid) {
        for (uint32_t lp = 0; lp < kPagesPerSess; ++lp) {
            h_pt[sid * kPagesPerSess + lp] = int32_t(((sid * kPagesPerSess + lp) * 29u + 7u) % kTotalPhysPages);
        }
    }

    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
    int32_t* d_pt = nullptr;
    CHECK_HIP(hipMalloc(&d_qw, h_qw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw, h_kw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, h_iqw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, h_ikw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), h_iqw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), h_ikw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    struct ModeCfg { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; };
    const ModeCfg modes[] = {
        {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none},
        {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard},
    };

    const size_t tail_layer_stride = size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim;
    const size_t tail_sess_stride  = size_t(kNumLayers) * tail_layer_stride;
    const size_t q8_blocks_per_tok = size_t(kQsaNumHeads * kQsaHeadDim) / 32u;

    for (const auto& m : modes) {
        const size_t ck_bytes = size_t(kTotalPhysPages) * qsa_kv_page_bytes(m.kf);
        const size_t cv_bytes = size_t(kTotalPhysPages) * qsa_kv_page_bytes(m.vf);
        const size_t kp_bytes = size_t(kTotalPhysPages) * qsa_idx_pooled_page_bytes();
        const size_t tl_bytes = size_t(kNumSeqs) * tail_sess_stride * sizeof(float);

        // Two identical cache banks: bank A for batch/verify, bank B for sequential B=1 reference!
        void *d_ck_a = nullptr, *d_cv_a = nullptr, *d_ck_b = nullptr, *d_cv_b = nullptr;
        uint16_t *d_kp_a = nullptr, *d_kp_b = nullptr;
        float *d_tl_a = nullptr, *d_tl_b = nullptr;
        CHECK_HIP(hipMalloc(&d_ck_a, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_a, cv_bytes));
        CHECK_HIP(hipMalloc(&d_ck_b, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_b, cv_bytes));
        CHECK_HIP(hipMalloc(&d_kp_a, kp_bytes)); CHECK_HIP(hipMalloc(&d_kp_b, kp_bytes));
        CHECK_HIP(hipMalloc(&d_tl_a, tl_bytes)); CHECK_HIP(hipMalloc(&d_tl_b, tl_bytes));
        CHECK_HIP(hipMemset(d_tl_a, 0, tl_bytes));

        // Prefill each session sid = kSessOrder[s] with kInitPos[s] prefix tokens.
        for (int s = 0; s < kNumSeqs; ++s) {
            const uint32_t sid = kSessOrder[s];
            const uint32_t n_pre = kInitPos[s];
            std::vector<float> p_qg(size_t(n_pre) * kQsaNumHeads * 2 * kQsaHeadDim);
            std::vector<float> p_k(size_t(n_pre) * kQsaNumKvHeads * kQsaHeadDim);
            std::vector<float> p_v(size_t(n_pre) * kQsaNumKvHeads * kQsaHeadDim);
            std::vector<float> p_iq(size_t(n_pre) * kQsaIdxNumHeads * kQsaIdxHeadDim);
            std::vector<float> p_ik(size_t(n_pre) * kQsaIdxHeadDim);
            for (float& x : p_qg) x = rng.uniform(-0.35f, 0.35f);
            for (float& x : p_k)  x = rng.uniform(-0.35f, 0.35f);
            for (float& x : p_v)  x = rng.uniform(-0.35f, 0.35f);
            for (float& x : p_iq) x = rng.uniform(-0.4f, 0.4f);
            for (float& x : p_ik) x = rng.uniform(-0.4f, 0.4f);

            float *dp_qg = nullptr, *dp_k = nullptr, *dp_v = nullptr, *dp_iq = nullptr, *dp_ik = nullptr;
            float *dp_qo = nullptr, *dp_iqo = nullptr;
            CHECK_HIP(hipMalloc(&dp_qg, p_qg.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_k, p_k.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_v, p_v.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_iq, p_iq.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_ik, p_ik.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_qo, size_t(n_pre) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
            CHECK_HIP(hipMalloc(&dp_iqo, size_t(n_pre) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
            CHECK_HIP(hipMemcpy(dp_qg, p_qg.data(), p_qg.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dp_k, p_k.data(), p_k.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dp_v, p_v.data(), p_v.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dp_iq, p_iq.data(), p_iq.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dp_ik, p_ik.data(), p_ik.size() * sizeof(float), hipMemcpyHostToDevice));

            QsaKvCacheView kv_s{d_ck_a, d_cv_a, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
            QsaIndexerCacheView ic_s{d_kp_a, d_tl_a + size_t(sid) * tail_sess_stride, nullptr, d_pt, kPagesPerSess, sid, 0};
            qsa_qkv_prep_and_store_prefill(
                dp_qg, dp_k, dp_v, d_qw, d_kw, dp_qo, nullptr, kv_s,
                dp_iq, dp_ik, d_iqw, d_ikw, dp_iqo, &ic_s, 0u, int(n_pre));
            // Populate layer 1 tail identically so multi-layer snapshot/rollback is tested on both layers.
            CHECK_HIP(hipMemcpy(
                d_tl_a + size_t(sid) * tail_sess_stride + tail_layer_stride,
                d_tl_a + size_t(sid) * tail_sess_stride,
                tail_layer_stride * sizeof(float), hipMemcpyDeviceToDevice));
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipFree(dp_qg)); CHECK_HIP(hipFree(dp_k)); CHECK_HIP(hipFree(dp_v));
            CHECK_HIP(hipFree(dp_iq)); CHECK_HIP(hipFree(dp_ik));
            CHECK_HIP(hipFree(dp_qo)); CHECK_HIP(hipFree(dp_iqo));
        }

        // Clone initial bank A -> bank B.
        auto clone_a_to_b = [&]() {
            CHECK_HIP(hipMemcpy(d_ck_b, d_ck_a, ck_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_cv_b, d_cv_a, cv_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_kp_b, d_kp_a, kp_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(d_tl_b, d_tl_a, tl_bytes, hipMemcpyDeviceToDevice));
        };

        // Shared verify/decode buffers for up to 4 seqs x 16 tokens.
        const int max_tot = kNumSeqs * kMaxVerifyK;
        std::vector<float> h_vqg(size_t(max_tot) * kQsaNumHeads * 2 * kQsaHeadDim);
        std::vector<float> h_vk(size_t(max_tot) * kQsaNumKvHeads * kQsaHeadDim);
        std::vector<float> h_vv(size_t(max_tot) * kQsaNumKvHeads * kQsaHeadDim);
        std::vector<float> h_viq(size_t(max_tot) * kQsaIdxNumHeads * kQsaIdxHeadDim);
        std::vector<float> h_vik(size_t(max_tot) * kQsaIdxHeadDim);
        for (float& x : h_vqg) x = rng.uniform(-0.35f, 0.35f);
        for (float& x : h_vk)  x = rng.uniform(-0.35f, 0.35f);
        for (float& x : h_vv)  x = rng.uniform(-0.35f, 0.35f);
        for (float& x : h_viq) x = rng.uniform(-0.4f, 0.4f);
        for (float& x : h_vik) x = rng.uniform(-0.4f, 0.4f);

        float *d_vqg = nullptr, *d_vk = nullptr, *d_vv = nullptr, *d_viq = nullptr, *d_vik = nullptr;
        float *d_vq = nullptr, *d_vg = nullptr, *d_viqo = nullptr, *d_vout = nullptr, *d_bout = nullptr;
        g4::quant::BlockQ8_1 *d_vq8 = nullptr, *d_bq8 = nullptr;
        float *d_tail_prev = nullptr, *d_stash = nullptr;
        uint32_t *d_sids = nullptr, *d_pos0 = nullptr, *d_pos1 = nullptr;
        int32_t* d_nacc = nullptr;
        CHECK_HIP(hipMalloc(&d_vqg, h_vqg.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vk, h_vk.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vv, h_vv.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_viq, h_viq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vik, h_vik.size() * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_vqg, h_vqg.data(), h_vqg.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vk, h_vk.data(), h_vk.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vv, h_vv.data(), h_vv.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_viq, h_viq.data(), h_viq.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vik, h_vik.data(), h_vik.size() * sizeof(float), hipMemcpyHostToDevice));

        CHECK_HIP(hipMalloc(&d_vq, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vg, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_viqo, size_t(max_tot) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vout, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_bout, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_vq8, size_t(max_tot) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_bq8, size_t(max_tot) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_tail_prev, size_t(kNumSeqs) * kNumLayers * tail_layer_stride * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_stash, size_t(kNumLayers) * kNumSeqs * kMaxVerifyK * kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_sids, kNumSeqs * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pos0, kNumSeqs * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pos1, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_nacc, kNumSeqs * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_sids, kSessOrder, kNumSeqs * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos0, kInitPos, kNumSeqs * sizeof(uint32_t), hipMemcpyHostToDevice));

        const size_t ver_ws_bytes = qsa_verify_workspace_bytes(max_tot, kMaxBlocks);
        const size_t bdec_ws_bytes = qsa_batch_decode_workspace_bytes(kNumSeqs, kMaxBlocks);
        const size_t dec1_ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 32);
        void *d_ver_ws = nullptr, *d_bdec_ws = nullptr, *d_dec1_ws = nullptr;
        CHECK_HIP(hipMalloc(&d_ver_ws, ver_ws_bytes));
        CHECK_HIP(hipMalloc(&d_bdec_ws, bdec_ws_bytes));
        CHECK_HIP(hipMalloc(&d_dec1_ws, dec1_ws_bytes));
        qsa_decode_workspace_init(d_dec1_ws, dec1_ws_bytes, kMaxBlocks, 32);

        // ---- Part A: B=1 Verify K=16 on sparse-crossing session (pos0=2049 -> 2049..2064) ----
        clone_a_to_b();
        {
            const int s = 3; // pos0 = 2049
            const uint32_t sid = kSessOrder[s];
            const int K = 16;
            const uint32_t p0 = kInitPos[s];
            CHECK_HIP(hipMemcpy(d_pos1, &p0, sizeof(uint32_t), hipMemcpyHostToDevice));

            QsaKvCacheView kv_v{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
            QsaIndexerCacheView ic_v{d_kp_b, d_tl_b + size_t(sid) * tail_sess_stride, nullptr, d_pt, kPagesPerSess, sid, 0};
            qsa_snapshot_tails_all_layers(ic_v.tail_k_raw, tail_layer_stride, d_tail_prev, 1);
            qsa_qkv_prep_and_store_verify_device(
                d_vqg, d_vk, d_vv, d_qw, d_kw, d_vq, d_vg, kv_v,
                d_viq, d_vik, d_iqw, d_ikw, d_viqo, ic_v, d_stash, d_pos1, K);
            qsa_verify_select_and_attn_device(
                d_vq, d_vg, d_viqo, kv_v, ic_v, d_pos1, kMaxBlocks, K,
                d_vout, d_ver_ws, ver_ws_bytes, nullptr, d_vq8);
            CHECK_HIP(hipDeviceSynchronize());

            const int32_t none_accepted = 0;
            CHECK_HIP(hipMemcpy(d_nacc, &none_accepted, sizeof(none_accepted), hipMemcpyHostToDevice));
            qsa_rollback_tails_all_layers_device(ic_v.tail_k_raw, tail_layer_stride, d_tail_prev,
                                                 d_stash, d_pos1, d_nacc, 1, K);
            const size_t active_tail = size_t(p0 & 3u) * kQsaIdxHeadDim;
            std::vector<float> restored(active_tail), saved(active_tail);
            CHECK_HIP(hipMemcpy(restored.data(), ic_v.tail_k_raw, active_tail * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(saved.data(), d_tail_prev, active_tail * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(restored.data(), saved.data(), active_tail * sizeof(float)) == 0,
                       "Test 13A [%s]: zero-token rollback must restore the saved tail", m.name);

            // Sequential B=1 decode reference on fresh clone (bank A untouched -> clone again!).
            clone_a_to_b();
            float worst_f32 = 0.0f;
            int q8_diffs = 0;
            for (int t = 0; t < K; ++t) {
                const uint32_t pt = p0 + uint32_t(t);
                CHECK_HIP(hipMemcpy(d_pos1, &pt, sizeof(uint32_t), hipMemcpyHostToDevice));
                qsa_prep_select_and_attn_decode(
                    d_vqg + size_t(t) * kQsaNumHeads * 2 * kQsaHeadDim,
                    d_vk + size_t(t) * kQsaNumKvHeads * kQsaHeadDim,
                    d_vv + size_t(t) * kQsaNumKvHeads * kQsaHeadDim,
                    d_qw, d_kw, kv_v,
                    d_viq + size_t(t) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                    d_vik + size_t(t) * kQsaIdxHeadDim,
                    d_iqw, d_ikw, ic_v, d_pos1, kMaxBlocks,
                    d_bout + size_t(t) * kQsaNumHeads * kQsaHeadDim,
                    d_dec1_ws, dec1_ws_bytes, 32, nullptr,
                    d_bq8 + size_t(t) * q8_blocks_per_tok);
            }
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> hv(size_t(K) * kQsaNumHeads * kQsaHeadDim), hb(hv.size());
            std::vector<uint8_t> hq_v(size_t(K) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1)), hq_b(hq_v.size());
            CHECK_HIP(hipMemcpy(hv.data(), d_vout, hv.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hb.data(), d_bout, hb.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hq_v.data(), d_vq8, hq_v.size(), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hq_b.data(), d_bq8, hq_b.size(), hipMemcpyDeviceToHost));
            worst_f32 = compare_vecs(hv.data(), hb.data(), hv.size()).max_abs;
            for (size_t i = 0; i < hq_v.size(); ++i) if (hq_v[i] != hq_b[i]) ++q8_diffs;
            if (m.xf == KvTransform::none) {
                CHECK_TRUE(worst_f32 == 0.0f && q8_diffs == 0,
                           "Test 13A [%s B=1 K=16]: worst_f32=%.3e q8_diffs=%d", m.name, double(worst_f32), q8_diffs);
            } else {
                CHECK_TRUE(worst_f32 < 1e-7f,
                           "Test 13A [%s B=1 K=16]: worst_f32=%.3e q8_diffs=%d", m.name, double(worst_f32), q8_diffs);
            }
            std::printf("  PASS [%s B=1 verify K=16 pos=2049..2064]: f32=%.2e q8_diffs=%d (%s)\n",
                        m.name, double(worst_f32), q8_diffs,
                        (worst_f32 == 0.0f && q8_diffs == 0) ? "BIT-EXACT!" : "1-ULP EXACT!");
        }

        // ---- Part B: Multi-Session Batch Verify (B=4, K=12, independent rollback d_n_accept={0,4,9,12}) ----
        clone_a_to_b();
        {
            const int K = 12;
            const int32_t h_nacc[kNumSeqs] = {0, 4, 9, 12};
            CHECK_HIP(hipMemcpy(d_nacc, h_nacc, sizeof(h_nacc), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_pos0, kInitPos, kNumSeqs * sizeof(uint32_t), hipMemcpyHostToDevice));

            // Snapshot tails on bank B across both layers
            qsa_snapshot_tails_all_layers_batch_sessions(
                d_tl_b, tail_layer_stride, tail_sess_stride, d_sids, d_tail_prev, kNumLayers, kNumSeqs);

            QsaKvCacheView kv_bs{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, 0, 0, m.xf};
            QsaIndexerCacheView ic_bs{d_kp_b, d_tl_b, nullptr, d_pt, kPagesPerSess, 0, 0};
            qsa_qkv_prep_and_store_verify_device_batch_sessions(
                d_vqg, d_vk, d_vv, d_qw, d_kw, d_vq, d_vg, kv_bs,
                d_viq, d_vik, d_iqw, d_ikw, d_viqo, ic_bs, tail_sess_stride,
                d_stash, d_sids, d_pos0, kNumSeqs, K);
            // Copy layer 0 stash to layer 1 stash too so rollback covers both layers
            CHECK_HIP(hipMemcpy(
                d_stash + size_t(kNumSeqs) * size_t(K) * kQsaIdxHeadDim,
                d_stash,
                size_t(kNumSeqs) * size_t(K) * kQsaIdxHeadDim * sizeof(float), hipMemcpyDeviceToDevice));
            qsa_verify_select_and_attn_device_batch_sessions(
                d_vq, d_vg, d_viqo, kv_bs, ic_bs, d_sids, d_pos0, kMaxBlocks, kNumSeqs, K,
                d_vout, d_ver_ws, ver_ws_bytes, nullptr, d_vq8);
            qsa_rollback_tails_all_layers_device_batch_sessions(
                d_tl_b, tail_layer_stride, tail_sess_stride, d_tail_prev, d_stash,
                d_sids, d_pos0, d_nacc, kNumLayers, kNumSeqs, K);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> h_batch_out(size_t(kNumSeqs * K) * kQsaNumHeads * kQsaHeadDim);
            std::vector<uint8_t> h_batch_q8(size_t(kNumSeqs * K) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
            std::vector<float> h_batch_tl(tl_bytes / sizeof(float));
            CHECK_HIP(hipMemcpy(h_batch_out.data(), d_vout, h_batch_out.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_batch_q8.data(), d_vq8, h_batch_q8.size(), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_batch_tl.data(), d_tl_b, tl_bytes, hipMemcpyDeviceToHost));

            // Compare each session s against independent B=1 decode on bank B (re-cloned from bank A).
            clone_a_to_b();
            float worst_f32 = 0.0f, worst_tl = 0.0f;
            int q8_diffs = 0;
            for (int s = 0; s < kNumSeqs; ++s) {
                const uint32_t sid = kSessOrder[s];
                QsaKvCacheView kv_1{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
                QsaIndexerCacheView ic_1{d_kp_b, d_tl_b + size_t(sid) * tail_sess_stride, nullptr, d_pt, kPagesPerSess, sid, 0};
                std::vector<float> h_ref_tl(tail_layer_stride);
                if (h_nacc[s] == 0) {
                    CHECK_HIP(hipMemcpy(h_ref_tl.data(), ic_1.tail_k_raw,
                                        tail_layer_stride * sizeof(float), hipMemcpyDeviceToHost));
                }
                for (int t = 0; t < K; ++t) {
                    const uint32_t pt = kInitPos[s] + uint32_t(t);
                    const int gt = s * K + t;
                    CHECK_HIP(hipMemcpy(d_pos1, &pt, sizeof(uint32_t), hipMemcpyHostToDevice));
                    qsa_prep_select_and_attn_decode(
                        d_vqg + size_t(gt) * kQsaNumHeads * 2 * kQsaHeadDim,
                        d_vk + size_t(gt) * kQsaNumKvHeads * kQsaHeadDim,
                        d_vv + size_t(gt) * kQsaNumKvHeads * kQsaHeadDim,
                        d_qw, d_kw, kv_1,
                        d_viq + size_t(gt) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                        d_vik + size_t(gt) * kQsaIdxHeadDim,
                        d_iqw, d_ikw, ic_1, d_pos1, kMaxBlocks,
                        d_bout + size_t(gt) * kQsaNumHeads * kQsaHeadDim,
                        d_dec1_ws, dec1_ws_bytes, 32, nullptr,
                        d_bq8 + size_t(gt) * q8_blocks_per_tok);
                    if (t + 1 == h_nacc[s]) {
                        CHECK_HIP(hipDeviceSynchronize());
                        CHECK_HIP(hipMemcpy(
                            h_ref_tl.data(), d_tl_b + size_t(sid) * tail_sess_stride,
                            tail_layer_stride * sizeof(float), hipMemcpyDeviceToHost));
                    }
                }
                CHECK_HIP(hipDeviceSynchronize());
                // Check active tail slots [0 .. ((pos0 + n_accept) & 3)) on BOTH layers!
                const uint32_t rem = (kInitPos[s] + uint32_t(h_nacc[s])) & 3u;
                for (int fa = 0; fa < kNumLayers; ++fa) {
                    const float* got_tl = h_batch_tl.data() + size_t(sid) * tail_sess_stride + size_t(fa) * tail_layer_stride;
                    if (rem > 0u) {
                        worst_tl = std::max(worst_tl, compare_vecs(got_tl, h_ref_tl.data(), size_t(rem) * kQsaIdxHeadDim).max_abs);
                    }
                }
            }
            std::vector<float> h_ref_out(h_batch_out.size());
            std::vector<uint8_t> h_ref_q8(h_batch_q8.size());
            CHECK_HIP(hipMemcpy(h_ref_out.data(), d_bout, h_ref_out.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_ref_q8.data(), d_bq8, h_ref_q8.size(), hipMemcpyDeviceToHost));
            worst_f32 = compare_vecs(h_batch_out.data(), h_ref_out.data(), h_batch_out.size()).max_abs;
            for (size_t i = 0; i < h_batch_q8.size(); ++i) if (h_batch_q8[i] != h_ref_q8[i]) ++q8_diffs;
            if (m.xf == KvTransform::none) {
                CHECK_TRUE(worst_f32 == 0.0f && q8_diffs == 0 && worst_tl == 0.0f,
                           "Test 13B [%s B=4 K=12 batch_sessions]: f32=%.3e q8=%d tail=%.3e",
                           m.name, double(worst_f32), q8_diffs, double(worst_tl));
            } else {
                CHECK_TRUE(worst_f32 < 1e-7f && worst_tl == 0.0f,
                           "Test 13B [%s B=4 K=12 batch_sessions]: f32=%.3e q8=%d tail=%.3e",
                           m.name, double(worst_f32), q8_diffs, double(worst_tl));
            }
            std::printf("  PASS [%s B=4 K=12 batch_sessions + rollback]: f32=%.2e q8_diffs=%d tail=%.2e (%s)\n",
                        m.name, double(worst_f32), q8_diffs, double(worst_tl),
                        (worst_f32 == 0.0f && q8_diffs == 0) ? "BIT-EXACT!" : "1-ULP+TAIL-EXACT!");
        }

        // ---- Part C: Multi-Session Non-Drafter Decode (B=4, HIP-Graph Capture + 2 Dynamic Replays!) ----
        clone_a_to_b();
        {
            hipStream_t cap_stream = nullptr;
            CHECK_HIP(hipStreamCreate(&cap_stream));
            QsaKvCacheView kv_bs{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, 0, 0, m.xf};
            QsaIndexerCacheView ic_bs{d_kp_b, d_tl_b, nullptr, d_pt, kPagesPerSess, 0, 0};

            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            CHECK_HIP(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal));
            qsa_prep_select_and_attn_decode_batch_sessions(
                d_vqg, d_vk, d_vv, d_qw, d_kw, kv_bs,
                d_viq, d_vik, d_iqw, d_ikw, ic_bs, tail_sess_stride,
                d_sids, d_pos0, kMaxBlocks, kNumSeqs,
                d_vout, d_bdec_ws, bdec_ws_bytes, cap_stream, d_vq8);
            CHECK_HIP(hipStreamEndCapture(cap_stream, &graph));
            CHECK_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            std::vector<float> h_g_out[2];
            std::vector<uint8_t> h_g_q8[2];
            for (int step = 0; step < 2; ++step) {
                uint32_t cur_pos[kNumSeqs];
                for (int s = 0; s < kNumSeqs; ++s) cur_pos[s] = kInitPos[s] + uint32_t(step);
                CHECK_HIP(hipMemcpyAsync(d_pos0, cur_pos, sizeof(cur_pos), hipMemcpyHostToDevice, cap_stream));
                CHECK_HIP(hipGraphLaunch(exec, cap_stream));
                CHECK_HIP(hipStreamSynchronize(cap_stream));
                h_g_out[step].resize(size_t(kNumSeqs) * kQsaNumHeads * kQsaHeadDim);
                h_g_q8[step].resize(size_t(kNumSeqs) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
                CHECK_HIP(hipMemcpy(h_g_out[step].data(), d_vout, h_g_out[step].size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_g_q8[step].data(), d_vq8, h_g_q8[step].size(), hipMemcpyDeviceToHost));
            }
            CHECK_HIP(hipGraphExecDestroy(exec));
            CHECK_HIP(hipGraphDestroy(graph));
            CHECK_HIP(hipStreamDestroy(cap_stream));

            // Sequential B=1 reference for both steps on fresh clone!
            clone_a_to_b();
            float worst_f32 = 0.0f;
            int q8_diffs = 0;
            for (int step = 0; step < 2; ++step) {
                for (int s = 0; s < kNumSeqs; ++s) {
                    const uint32_t sid = kSessOrder[s];
                    const uint32_t pt = kInitPos[s] + uint32_t(step);
                    CHECK_HIP(hipMemcpy(d_pos1, &pt, sizeof(uint32_t), hipMemcpyHostToDevice));
                    QsaKvCacheView kv_1{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
                    QsaIndexerCacheView ic_1{d_kp_b, d_tl_b + size_t(sid) * tail_sess_stride, nullptr, d_pt, kPagesPerSess, sid, 0};
                    qsa_prep_select_and_attn_decode(
                        d_vqg + size_t(s) * kQsaNumHeads * 2 * kQsaHeadDim,
                        d_vk + size_t(s) * kQsaNumKvHeads * kQsaHeadDim,
                        d_vv + size_t(s) * kQsaNumKvHeads * kQsaHeadDim,
                        d_qw, d_kw, kv_1,
                        d_viq + size_t(s) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                        d_vik + size_t(s) * kQsaIdxHeadDim,
                        d_iqw, d_ikw, ic_1, d_pos1, kMaxBlocks,
                        d_bout + size_t(s) * kQsaNumHeads * kQsaHeadDim,
                        d_dec1_ws, dec1_ws_bytes, 32, nullptr,
                        d_bq8 + size_t(s) * q8_blocks_per_tok);
                }
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<float> h_r_out(h_g_out[step].size());
                std::vector<uint8_t> h_r_q8(h_g_q8[step].size());
                CHECK_HIP(hipMemcpy(h_r_out.data(), d_bout, h_r_out.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_r_q8.data(), d_bq8, h_r_q8.size(), hipMemcpyDeviceToHost));
                worst_f32 = std::max(worst_f32, compare_vecs(h_g_out[step].data(), h_r_out.data(), h_r_out.size()).max_abs);
                for (size_t i = 0; i < h_r_q8.size(); ++i) if (h_g_q8[step][i] != h_r_q8[i]) ++q8_diffs;
            }
            if (m.xf == KvTransform::none) {
                CHECK_TRUE(worst_f32 == 0.0f && q8_diffs == 0,
                           "Test 13C [%s B=4 HIP-Graph decode_batch_sessions]: f32=%.3e q8=%d",
                           m.name, double(worst_f32), q8_diffs);
            } else {
                CHECK_TRUE(worst_f32 < 1e-7f,
                           "Test 13C [%s B=4 HIP-Graph decode_batch_sessions]: f32=%.3e q8=%d",
                           m.name, double(worst_f32), q8_diffs);
            }
            std::printf("  PASS [%s B=4 HIP-Graph decode_batch_sessions 2-step]: f32=%.2e q8_diffs=%d (%s)\n",
                        m.name, double(worst_f32), q8_diffs,
                        (worst_f32 == 0.0f && q8_diffs == 0) ? "BIT-EXACT!" : "1-ULP EXACT!");
        }

        CHECK_HIP(hipFree(d_ck_a)); CHECK_HIP(hipFree(d_cv_a)); CHECK_HIP(hipFree(d_ck_b)); CHECK_HIP(hipFree(d_cv_b));
        CHECK_HIP(hipFree(d_kp_a)); CHECK_HIP(hipFree(d_kp_b)); CHECK_HIP(hipFree(d_tl_a)); CHECK_HIP(hipFree(d_tl_b));
        CHECK_HIP(hipFree(d_vqg)); CHECK_HIP(hipFree(d_vk)); CHECK_HIP(hipFree(d_vv));
        CHECK_HIP(hipFree(d_viq)); CHECK_HIP(hipFree(d_vik));
        CHECK_HIP(hipFree(d_vq)); CHECK_HIP(hipFree(d_vg)); CHECK_HIP(hipFree(d_viqo));
        CHECK_HIP(hipFree(d_vout)); CHECK_HIP(hipFree(d_bout));
        CHECK_HIP(hipFree(d_vq8)); CHECK_HIP(hipFree(d_bq8));
        CHECK_HIP(hipFree(d_tail_prev)); CHECK_HIP(hipFree(d_stash));
        CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_pos0)); CHECK_HIP(hipFree(d_pos1)); CHECK_HIP(hipFree(d_nacc));
        CHECK_HIP(hipFree(d_ver_ws)); CHECK_HIP(hipFree(d_bdec_ws)); CHECK_HIP(hipFree(d_dec1_ws));
    }

    CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_pt));
}

// ============================================================================
// Test 14: Tree QSA Verify & Deferred Commit Parity (straight chain, 2-way,
//          3-way, nested fork, N=8 & N=16, B=1 & B=4 multi-session with
//          distinct topologies/n_accept/winning paths, dense <2051, straddling
//          2051, sparse >=4096 across 4-tok block & 64-tok KV page boundaries,
//          f16 none 0.00e+00 & K8V4 hadamard <=1e-7, read-only check,
//          10-layer commit, HIP-Graph 2-round dynamic replay + continue step!)
// ============================================================================
void test_tree_verify_and_commit_parity() {
    std::printf("[Test 14] Tree QSA verify & deferred commit (N=8/16, B=1/4, <2051 & >=4096, page/block bounds, HIP Graph)...\n");

    struct TreeSpec {
        const char* name;
        int n;
        std::vector<int32_t> parent;
        std::vector<int32_t> win_path; // accepted node IDs from root 0
    };
    const std::vector<TreeSpec> trees8 = {
        {"chain8",       8, {-1, 0, 1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 4, 5}},
        {"two_way8",     8, {-1, 0, 1, 2, 3, 0, 5, 6}, {0, 5, 6, 7}},       // 1+4+3=8, non-primary branch!
        {"three_way8",   8, {-1, 0, 1, 2, 0, 4, 0, 6}, {0, 4, 5}},          // 1+3+2+2=8, middle branch!
        {"nested_fork8", 8, {-1, 0, 1, 2, 1, 4, 0, 6}, {0, 1, 4, 5}},       // nested fork at node 1!
    };
    const TreeSpec tree16 = {
        "nested_fork16", 16,
        {-1, 0, 1, 2, 3, 4, 5, 2, 7, 8, 1, 10, 11, 0, 13, 14},
        {0, 1, 2, 7, 8, 9}
    };

    auto build_meta = [](const std::vector<int32_t>& parent,
                         std::vector<int32_t>& depth,
                         std::vector<uint32_t>& anc_mask) {
        const int n = int(parent.size());
        depth.resize(size_t(n));
        anc_mask.resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            if (parent[i] < 0) {
                depth[i] = 0;
                anc_mask[i] = (1u << uint32_t(i));
            } else {
                const int p = parent[i];
                CHECK_TRUE(p >= 0 && p < i, "Test 14: tree must be topologically sorted");
                depth[i] = depth[p] + 1;
                anc_mask[i] = anc_mask[p] | (1u << uint32_t(i));
            }
        }
    };

    auto node_path = [](const std::vector<int32_t>& parent, int node) {
        std::vector<int> path;
        for (int cur = node; cur >= 0; cur = parent[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        return path;
    };

    constexpr int kNumSeqs = 4;
    constexpr int kMaxN    = 16;
    constexpr uint32_t kPagesPerSess = 68u; // 4352 tokens/session (covers pos >= 4160 + 16!)
    constexpr uint32_t kTotalPhysPages = kNumSeqs * kPagesPerSess;
    constexpr uint32_t kMaxBlocks = (kPagesPerSess * kKvPageTokens) >> 2; // 1088 (> 512)
    constexpr uint32_t kSessOrder[kNumSeqs] = {3u, 0u, 2u, 1u};
    const size_t q8_blocks_per_tok = size_t(kQsaNumHeads * kQsaHeadDim) / 32u;
    const size_t tail_layer_stride = size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim;
    const size_t tail_sess_stride_10 = size_t(kQsaNumLayers) * tail_layer_stride;

    Rng rng(0x7EE305A1ULL);
    std::vector<float> h_qw(kQsaHeadDim), h_kw(kQsaHeadDim), h_iqw(kQsaIdxHeadDim), h_ikw(kQsaIdxHeadDim);
    for (float& x : h_qw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_kw)  x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_iqw) x = rng.uniform(0.8f, 1.2f);
    for (float& x : h_ikw) x = rng.uniform(0.8f, 1.2f);

    // Scrambled disjoint page tables for 4 sessions (gcd(29, 272) == 1 -> bijection!).
    std::vector<int32_t> h_pt(kNumSeqs * kPagesPerSess);
    for (uint32_t sid = 0; sid < uint32_t(kNumSeqs); ++sid) {
        for (uint32_t lp = 0; lp < kPagesPerSess; ++lp) {
            h_pt[sid * kPagesPerSess + lp] = int32_t(((sid * kPagesPerSess + lp) * 29u + 11u) % kTotalPhysPages);
        }
    }

    float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
    int32_t* d_pt = nullptr;
    CHECK_HIP(hipMalloc(&d_qw, h_qw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_kw, h_kw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqw, h_iqw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ikw, h_ikw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_qw, h_qw.data(), h_qw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kw, h_kw.data(), h_kw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), h_iqw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), h_ikw.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    // Shared random token payloads (4 * 16 + 4 extra for round 2 & continue step).
    const int kPoolToks = kNumSeqs * kMaxN + 16;
    std::vector<float> h_qg(size_t(kPoolToks) * kQsaNumHeads * 2 * kQsaHeadDim);
    std::vector<float> h_k(size_t(kPoolToks) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_v(size_t(kPoolToks) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_iq(size_t(kPoolToks) * kQsaIdxNumHeads * kQsaIdxHeadDim);
    std::vector<float> h_ik(size_t(kPoolToks) * kQsaIdxHeadDim);
    for (float& x : h_qg) x = rng.uniform(-0.35f, 0.35f);
    for (float& x : h_k)  x = rng.uniform(-0.35f, 0.35f);
    for (float& x : h_v)  x = rng.uniform(-0.35f, 0.35f);
    for (float& x : h_iq) x = rng.uniform(-0.4f, 0.4f);
    for (float& x : h_ik) x = rng.uniform(-0.4f, 0.4f);

    // One prefix payload of 4160 tokens reused (with distinct offsets) across prefill calls.
    constexpr uint32_t kMaxPrefix = 4160u;
    std::vector<float> h_pq(size_t(kMaxPrefix) * kQsaNumHeads * 2 * kQsaHeadDim);
    std::vector<float> h_pk(size_t(kMaxPrefix) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_pv(size_t(kMaxPrefix) * kQsaNumKvHeads * kQsaHeadDim);
    std::vector<float> h_piq(size_t(kMaxPrefix) * kQsaIdxNumHeads * kQsaIdxHeadDim);
    std::vector<float> h_pik(size_t(kMaxPrefix) * kQsaIdxHeadDim);
    for (float& x : h_pq)  x = rng.uniform(-0.3f, 0.3f);
    for (float& x : h_pk)  x = rng.uniform(-0.3f, 0.3f);
    for (float& x : h_pv)  x = rng.uniform(-0.3f, 0.3f);
    for (float& x : h_piq) x = rng.uniform(-0.35f, 0.35f);
    for (float& x : h_pik) x = rng.uniform(-0.35f, 0.35f);

    float *dp_qg = nullptr, *dp_k = nullptr, *dp_v = nullptr, *dp_iq = nullptr, *dp_ik = nullptr;
    float *dp_qo = nullptr, *dp_iqo = nullptr;
    CHECK_HIP(hipMalloc(&dp_qg, h_pq.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_k, h_pk.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_v, h_pv.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_iq, h_piq.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_ik, h_pik.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_qo, size_t(kMaxPrefix) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&dp_iqo, size_t(kMaxPrefix) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMemcpy(dp_qg, h_pq.data(), h_pq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dp_k, h_pk.data(), h_pk.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dp_v, h_pv.data(), h_pv.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dp_iq, h_piq.data(), h_piq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dp_ik, h_pik.data(), h_pik.size() * sizeof(float), hipMemcpyHostToDevice));

    float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
    float *d_q = nullptr, *d_g = nullptr, *d_iqo = nullptr, *d_tout = nullptr, *d_rout = nullptr;
    g4::quant::BlockQ8_1 *d_tq8 = nullptr, *d_rq8 = nullptr;
    CHECK_HIP(hipMalloc(&d_qg, h_qg.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ik, h_ik.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_qg, h_qg.data(), h_qg.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(float), hipMemcpyHostToDevice));

    const int max_tot = kNumSeqs * kMaxN;
    CHECK_HIP(hipMalloc(&d_q, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_g, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_iqo, size_t(max_tot) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tout, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_rout, size_t(max_tot) * kQsaNumHeads * kQsaHeadDim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_tq8, size_t(max_tot) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1)));
    CHECK_HIP(hipMalloc(&d_rq8, size_t(max_tot) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1)));

    uint32_t *d_sids = nullptr, *d_pos0 = nullptr, *d_pos1 = nullptr, *d_anc = nullptr;
    int32_t *d_depth = nullptr, *d_acc = nullptr, *d_nacc = nullptr;
    CHECK_HIP(hipMalloc(&d_sids, kNumSeqs * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_pos0, kNumSeqs * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_pos1, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_depth, size_t(max_tot) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_anc, size_t(max_tot) * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_acc, size_t(max_tot) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_nacc, kNumSeqs * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_sids, kSessOrder, kNumSeqs * sizeof(uint32_t), hipMemcpyHostToDevice));

    const size_t tree_ws_bytes = qsa_tree_verify_workspace_bytes(kNumSeqs, kMaxN, kMaxBlocks);
    CHECK_TRUE(tree_ws_bytes == qsa_verify_workspace_bytes(max_tot, kMaxBlocks),
               "Test 14: tree verify workspace must match verify workspace size");
    const size_t dec1_ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 32);
    void *d_tree_ws = nullptr, *d_dec1_ws = nullptr;
    CHECK_HIP(hipMalloc(&d_tree_ws, tree_ws_bytes));
    CHECK_HIP(hipMalloc(&d_dec1_ws, dec1_ws_bytes));
    qsa_decode_workspace_init(d_dec1_ws, dec1_ws_bytes, kMaxBlocks, 32);

    struct ModeCfg { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; };
    const ModeCfg modes[] = {
        {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none},
        {"K8V4 none",     KvFormat::q8_0, KvFormat::q4_0, KvTransform::none},
        {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard},
    };

    for (const auto& m : modes) {
        const size_t ck_bytes = size_t(kTotalPhysPages) * qsa_kv_page_bytes(m.kf);
        const size_t cv_bytes = size_t(kTotalPhysPages) * qsa_kv_page_bytes(m.vf);
        const size_t kp_bytes = size_t(kTotalPhysPages) * qsa_idx_pooled_page_bytes();
        const size_t tl_bytes = size_t(kNumSeqs) * tail_sess_stride_10 * sizeof(float);

        // Two cache banks (A = immutable initial snapshot, B = active test, C = B=1 reference).
        void *d_ck_a = nullptr, *d_cv_a = nullptr;
        void *d_ck_b = nullptr, *d_cv_b = nullptr;
        void *d_ck_c = nullptr, *d_cv_c = nullptr;
        uint16_t *d_kp_a = nullptr, *d_kp_b = nullptr, *d_kp_c = nullptr;
        float *d_tl_a = nullptr, *d_tl_b = nullptr, *d_tl_c = nullptr;
        CHECK_HIP(hipMalloc(&d_ck_a, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_a, cv_bytes));
        CHECK_HIP(hipMalloc(&d_ck_b, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_b, cv_bytes));
        CHECK_HIP(hipMalloc(&d_ck_c, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_c, cv_bytes));
        CHECK_HIP(hipMalloc(&d_kp_a, kp_bytes)); CHECK_HIP(hipMalloc(&d_kp_b, kp_bytes)); CHECK_HIP(hipMalloc(&d_kp_c, kp_bytes));
        CHECK_HIP(hipMalloc(&d_tl_a, tl_bytes)); CHECK_HIP(hipMalloc(&d_tl_b, tl_bytes)); CHECK_HIP(hipMalloc(&d_tl_c, tl_bytes));

        // Packed single-arena ephemeral buffer across all 10 QSA layers.
        const size_t ek_bytes = qsa_tree_ephemeral_k_bytes(m.kf, kNumSeqs, kMaxN);
        const size_t ev_bytes = qsa_tree_ephemeral_v_bytes(m.vf, kNumSeqs, kMaxN);
        const size_t ei_bytes = qsa_tree_ephemeral_idx_k_bytes(kNumSeqs, kMaxN);
        const size_t e_layer_stride = ek_bytes + ev_bytes + ei_bytes;
        const size_t e_total = qsa_tree_ephemeral_kv_bytes(m.kf, m.vf, kNumSeqs, kMaxN, kQsaNumLayers);
        CHECK_TRUE(e_total == size_t(kQsaNumLayers) * e_layer_stride, "Test 14: ephemeral size mismatch");
        unsigned char* d_ephem = nullptr;
        CHECK_HIP(hipMalloc(&d_ephem, e_total));

        auto clone_bank = [&](void* dk, void* dv, uint16_t* dkp, float* dtl,
                              const void* sk, const void* sv, const uint16_t* skp, const float* stl) {
            CHECK_HIP(hipMemcpy(dk, sk, ck_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(dv, sv, cv_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(dkp, skp, kp_bytes, hipMemcpyDeviceToDevice));
            CHECK_HIP(hipMemcpy(dtl, stl, tl_bytes, hipMemcpyDeviceToDevice));
        };

        auto prefill_session = [&](uint32_t sid, uint32_t n_pre, uint32_t tok_shift) {
            QsaKvCacheView kv_s{d_ck_a, d_cv_a, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
            QsaIndexerCacheView ic_s{d_kp_a, d_tl_a + size_t(sid) * tail_sess_stride_10, nullptr, d_pt, kPagesPerSess, sid, 0};
            const uint32_t off = (tok_shift + n_pre <= kMaxPrefix) ? tok_shift : 0u;
            qsa_qkv_prep_and_store_prefill(
                dp_qg + size_t(off) * kQsaNumHeads * 2 * kQsaHeadDim,
                dp_k + size_t(off) * kQsaNumKvHeads * kQsaHeadDim,
                dp_v + size_t(off) * kQsaNumKvHeads * kQsaHeadDim,
                d_qw, d_kw, dp_qo, nullptr, kv_s,
                dp_iq + size_t(off) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                dp_ik + size_t(off) * kQsaIdxHeadDim,
                d_iqw, d_ikw, dp_iqo, &ic_s, 0u, int(n_pre));
        };

        auto run_b1_step = [&](uint32_t sid, uint32_t pos, int tok_idx,
                               void* ck, void* cv, uint16_t* kp, float* tl_base,
                               float* out_ptr, g4::quant::BlockQ8_1* q8_ptr) {
            CHECK_HIP(hipMemcpy(d_pos1, &pos, sizeof(uint32_t), hipMemcpyHostToDevice));
            QsaKvCacheView kv_1{ck, cv, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0, m.xf};
            QsaIndexerCacheView ic_1{kp, tl_base + size_t(sid) * tail_sess_stride_10, nullptr, d_pt, kPagesPerSess, sid, 0};
            qsa_prep_select_and_attn_decode(
                d_qg + size_t(tok_idx) * kQsaNumHeads * 2 * kQsaHeadDim,
                d_k + size_t(tok_idx) * kQsaNumKvHeads * kQsaHeadDim,
                d_v + size_t(tok_idx) * kQsaNumKvHeads * kQsaHeadDim,
                d_qw, d_kw, kv_1,
                d_iq + size_t(tok_idx) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                d_ik + size_t(tok_idx) * kQsaIdxHeadDim,
                d_iqw, d_ikw, ic_1, d_pos1, kMaxBlocks,
                out_ptr, d_dec1_ws, dec1_ws_bytes, 32, nullptr, q8_ptr);
        };

        auto check_parity = [&](const char* label, float f32_diff, int q8_diffs) {
            if (m.kf == KvFormat::f16 && m.vf == KvFormat::f16 && m.xf == KvTransform::none) {
                CHECK_TRUE(f32_diff == 0.0f && q8_diffs == 0,
                           "Test 14 [%s %s]: expected bit-exact 0.00e+00, got f32=%.3e q8_diffs=%d",
                           m.name, label, double(f32_diff), q8_diffs);
            } else {
                CHECK_TRUE(f32_diff <= 1e-7f,
                           "Test 14 [%s %s]: f32=%.3e > 1e-7 (q8_diffs=%d)",
                           m.name, label, double(f32_diff), q8_diffs);
            }
        };

        // ---- Part 14A: B=1 all topologies across dense, 256-cross, 2051-sparse-cross, and >=4096 page/block crosses ----
        // Positions: 61 (crosses 63->64 page & 4-tok block), 254 (crosses 256 split boundary),
        //            2050 (crosses 2051 dense->sparse & forks distinct block 512!),
        //            4099 (rem0=3, anchor completes block 1024), 4158 (crosses 4159->4160 = 65*64 page & block!).
        const uint32_t test_pos0[] = {61u, 254u, 2050u, 4099u, 4158u};
        const uint32_t b1_sid = 2u;
        float worst_14a = 0.0f;
        int q8_14a = 0;

        for (uint32_t p0 : test_pos0) {
            CHECK_HIP(hipMemset(d_ck_a, 0x5A, ck_bytes));
            CHECK_HIP(hipMemset(d_cv_a, 0xA5, cv_bytes));
            CHECK_HIP(hipMemset(d_kp_a, 0x3C, kp_bytes));
            CHECK_HIP(hipMemset(d_tl_a, 0, tl_bytes));
            prefill_session(b1_sid, p0, 0u);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<uint8_t> h_ck_orig(ck_bytes), h_cv_orig(cv_bytes), h_kp_orig(kp_bytes), h_tl_orig(tl_bytes);
            CHECK_HIP(hipMemcpy(h_ck_orig.data(), d_ck_a, ck_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_cv_orig.data(), d_cv_a, cv_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_kp_orig.data(), d_kp_a, kp_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_tl_orig.data(), d_tl_a, tl_bytes, hipMemcpyDeviceToHost));

            std::vector<TreeSpec> cases = trees8;
            if (p0 == 2050u || p0 == 4158u) cases.push_back(tree16);

            for (const auto& tc : cases) {
                clone_bank(d_ck_b, d_cv_b, d_kp_b, d_tl_b, d_ck_a, d_cv_a, d_kp_a, d_tl_a);

                std::vector<int32_t> h_depth;
                std::vector<uint32_t> h_anc;
                build_meta(tc.parent, h_depth, h_anc);
                CHECK_HIP(hipMemcpy(d_pos1, &p0, sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_depth, h_depth.data(), size_t(tc.n) * sizeof(int32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_anc, h_anc.data(), size_t(tc.n) * sizeof(uint32_t), hipMemcpyHostToDevice));

                void* tk = d_ephem;
                void* tv = d_ephem + ek_bytes;
                float* tik = reinterpret_cast<float*>(d_ephem + ek_bytes + ev_bytes);

                qsa_qkv_prep_verify_tree_device(
                    d_qg, d_k, d_v, d_qw, d_kw, d_q, d_g,
                    tk, tv, m.kf, m.vf, m.xf,
                    d_iq, d_ik, d_iqw, d_iqo, tik,
                    d_pos1, d_depth, 1, tc.n);

                // Exercise d_sess_ids == nullptr single-session path on even p0, d_sess_ids != nullptr on odd p0.
                const bool use_sid_ptr = ((p0 & 1u) != 0u);
                if (use_sid_ptr) {
                    CHECK_HIP(hipMemcpy(d_sids, &b1_sid, sizeof(uint32_t), hipMemcpyHostToDevice));
                }
                QsaKvCacheView kv_v{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, use_sid_ptr ? 0u : b1_sid, 0, m.xf};
                QsaIndexerCacheView ic_v{d_kp_b, use_sid_ptr ? d_tl_b : (d_tl_b + size_t(b1_sid) * tail_sess_stride_10),
                                         nullptr, d_pt, kPagesPerSess, use_sid_ptr ? 0u : b1_sid, 0};
                qsa_verify_select_and_attn_tree_device(
                    d_q, d_g, d_iqo, kv_v, ic_v, tail_sess_stride_10,
                    tk, tv, tik, d_ikw,
                    use_sid_ptr ? d_sids : nullptr, d_pos1, d_depth, d_anc,
                    kMaxBlocks, 1, tc.n,
                    d_tout, d_tree_ws, tree_ws_bytes, nullptr, d_tq8);
                CHECK_HIP(hipDeviceSynchronize());

                // Verify committed KV, k_pooled, and tail_k_raw are 100% UNMUTATED before commit!
                std::vector<uint8_t> h_ck_now(ck_bytes), h_cv_now(cv_bytes), h_kp_now(kp_bytes), h_tl_now(tl_bytes);
                CHECK_HIP(hipMemcpy(h_ck_now.data(), d_ck_b, ck_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_cv_now.data(), d_cv_b, cv_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_kp_now.data(), d_kp_b, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_tl_now.data(), d_tl_b, tl_bytes, hipMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(h_ck_now.data(), h_ck_orig.data(), ck_bytes) == 0 &&
                           std::memcmp(h_cv_now.data(), h_cv_orig.data(), cv_bytes) == 0 &&
                           std::memcmp(h_kp_now.data(), h_kp_orig.data(), kp_bytes) == 0 &&
                           std::memcmp(h_tl_now.data(), h_tl_orig.data(), tl_bytes) == 0,
                           "Test 14A [%s %s pos0=%u]: verify mutated committed cache!", m.name, tc.name, p0);

                std::vector<float> h_tout(size_t(tc.n) * kQsaNumHeads * kQsaHeadDim);
                std::vector<uint8_t> h_tq8(size_t(tc.n) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
                CHECK_HIP(hipMemcpy(h_tout.data(), d_tout, h_tout.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_tq8.data(), d_tq8, h_tq8.size(), hipMemcpyDeviceToHost));

                // Reference: replay EVERY root-to-node path sequentially with B=1 decode!
                for (int i = 0; i < tc.n; ++i) {
                    const std::vector<int> path = node_path(tc.parent, i);
                    clone_bank(d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
                    for (size_t d = 0; d < path.size(); ++d) {
                        run_b1_step(b1_sid, p0 + uint32_t(d), path[d],
                                    d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
                    }
                    CHECK_HIP(hipDeviceSynchronize());
                    std::vector<float> h_ref(kQsaNumHeads * kQsaHeadDim);
                    std::vector<uint8_t> h_rq8(q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
                    CHECK_HIP(hipMemcpy(h_ref.data(), d_rout, h_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(h_rq8.data(), d_rq8, h_rq8.size(), hipMemcpyDeviceToHost));

                    const float diff = compare_vecs(
                        h_tout.data() + size_t(i) * kQsaNumHeads * kQsaHeadDim,
                        h_ref.data(), h_ref.size()).max_abs;
                    int qd = 0;
                    const uint8_t* tq = h_tq8.data() + size_t(i) * h_rq8.size();
                    for (size_t b = 0; b < h_rq8.size(); ++b) if (tq[b] != h_rq8[b]) ++qd;
                    worst_14a = std::max(worst_14a, diff);
                    q8_14a += qd;
                    check_parity(tc.name, diff, qd);
                }

                // Commit winning path & verify exact cache state + 1 continue step!
                const int32_t na = int32_t(tc.win_path.size());
                CHECK_HIP(hipMemcpy(d_pos1, &p0, sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_acc, tc.win_path.data(), size_t(na) * sizeof(int32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_nacc, &na, sizeof(int32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_sids, &b1_sid, sizeof(uint32_t), hipMemcpyHostToDevice));
                QsaTreeCommitLayers cl{};
                cl.cache_k[0] = d_ck_b;
                cl.cache_v[0] = d_cv_b;
                cl.k_pooled[0] = d_kp_b;
                cl.idx_k_norm_w[0] = d_ikw;
                qsa_commit_all_layers_device_tree(
                    cl, m.kf, m.vf, d_pt, kPagesPerSess,
                    d_tl_b, tail_layer_stride, tail_sess_stride_10,
                    tk, e_layer_stride, tv, e_layer_stride, tik, e_layer_stride / sizeof(float),
                    d_sids, d_pos1, d_acc, tc.n, d_nacc, 1, 1, tc.n);

                // Run sequential B=1 on bank C along win_path.
                clone_bank(d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
                for (int k = 0; k < na; ++k) {
                    run_b1_step(b1_sid, p0 + uint32_t(k), tc.win_path[size_t(k)],
                                d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
                }
                CHECK_HIP(hipDeviceSynchronize());

                // Exact raw byte parity on committed KV & k_pooled!
                std::vector<uint8_t> h_ck_ref(ck_bytes), h_cv_ref(cv_bytes), h_kp_ref(kp_bytes);
                CHECK_HIP(hipMemcpy(h_ck_now.data(), d_ck_b, ck_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_cv_now.data(), d_cv_b, cv_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_kp_now.data(), d_kp_b, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_ck_ref.data(), d_ck_c, ck_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_cv_ref.data(), d_cv_c, cv_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(h_kp_ref.data(), d_kp_c, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(h_ck_now.data(), h_ck_ref.data(), ck_bytes) == 0 &&
                           std::memcmp(h_cv_now.data(), h_cv_ref.data(), cv_bytes) == 0 &&
                           std::memcmp(h_kp_now.data(), h_kp_ref.data(), kp_bytes) == 0,
                           "Test 14A [%s %s pos0=%u]: committed KV/k_pooled byte mismatch!", m.name, tc.name, p0);

                // Continue step at pos0 + na!
                const int cont_tok = kNumSeqs * kMaxN + 3;
                run_b1_step(b1_sid, p0 + uint32_t(na), cont_tok,
                            d_ck_b, d_cv_b, d_kp_b, d_tl_b, d_tout, d_tq8);
                run_b1_step(b1_sid, p0 + uint32_t(na), cont_tok,
                            d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
                CHECK_HIP(hipDeviceSynchronize());
                std::vector<float> hc_t(kQsaNumHeads * kQsaHeadDim), hc_r(kQsaNumHeads * kQsaHeadDim);
                CHECK_HIP(hipMemcpy(hc_t.data(), d_tout, hc_t.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hc_r.data(), d_rout, hc_r.size() * sizeof(float), hipMemcpyDeviceToHost));
                const float cont_diff = compare_vecs(hc_t.data(), hc_r.data(), hc_t.size()).max_abs;
                CHECK_TRUE(cont_diff == 0.0f,
                           "Test 14A [%s %s pos0=%u]: post-commit continue step mismatch %.3e!",
                           m.name, tc.name, p0, double(cont_diff));
            }
        }
        std::printf("  PASS [%s 14A B=1 chain/2way/3way/nested N=8&16 pos={61,254,2050,4099,4158} + commit + continue]: f32=%.2e q8=%d\n",
                    m.name, double(worst_14a), q8_14a);

        // ---- Part 14B: B=4 multi-session HIP-Graph 2-round dynamic replay + 10-layer commit + continue ----
        constexpr int kN = 8;
        const uint32_t init_pos[kNumSeqs] = {62u, 253u, 2050u, 4157u};
        CHECK_HIP(hipMemset(d_ck_a, 0x11, ck_bytes));
        CHECK_HIP(hipMemset(d_cv_a, 0x22, cv_bytes));
        CHECK_HIP(hipMemset(d_kp_a, 0x33, kp_bytes));
        CHECK_HIP(hipMemset(d_tl_a, 0, tl_bytes));
        for (int s = 0; s < kNumSeqs; ++s) {
            prefill_session(kSessOrder[s], init_pos[s], uint32_t(s) * 3u);
            // Replicate session tail to all 10 QSA layers to validate 10-layer commit indexing.
            for (int fa = 1; fa < kQsaNumLayers; ++fa) {
                CHECK_HIP(hipMemcpy(
                    d_tl_a + size_t(kSessOrder[s]) * tail_sess_stride_10 + size_t(fa) * tail_layer_stride,
                    d_tl_a + size_t(kSessOrder[s]) * tail_sess_stride_10,
                    tail_layer_stride * sizeof(float), hipMemcpyDeviceToDevice));
            }
        }
        CHECK_HIP(hipDeviceSynchronize());
        clone_bank(d_ck_b, d_cv_b, d_kp_b, d_tl_b, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
        clone_bank(d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
        CHECK_HIP(hipMemcpy(d_sids, kSessOrder, kNumSeqs * sizeof(uint32_t), hipMemcpyHostToDevice));

        // Capture a single HIP Graph performing prep + verify + deferred commit (layer 0..9 tail check uses separate layers).
        // Allocate tiny dedicated layer-9 KV/idx clone so 10-layer commit writes layer 0 and layer 1..9 cleanly.
        void *d_ck_extra = nullptr, *d_cv_extra = nullptr;
        uint16_t* d_kp_extra = nullptr;
        CHECK_HIP(hipMalloc(&d_ck_extra, ck_bytes));
        CHECK_HIP(hipMalloc(&d_cv_extra, cv_bytes));
        CHECK_HIP(hipMalloc(&d_kp_extra, kp_bytes));
        CHECK_HIP(hipMemcpy(d_ck_extra, d_ck_a, ck_bytes, hipMemcpyDeviceToDevice));
        CHECK_HIP(hipMemcpy(d_cv_extra, d_cv_a, cv_bytes, hipMemcpyDeviceToDevice));
        CHECK_HIP(hipMemcpy(d_kp_extra, d_kp_a, kp_bytes, hipMemcpyDeviceToDevice));

        QsaTreeCommitLayers cl10{};
        for (int fa = 0; fa < kQsaNumLayers; ++fa) {
            cl10.cache_k[fa]      = (fa == 0) ? d_ck_b : d_ck_extra;
            cl10.cache_v[fa]      = (fa == 0) ? d_cv_b : d_cv_extra;
            cl10.k_pooled[fa]     = (fa == 0) ? d_kp_b : d_kp_extra;
            cl10.idx_k_norm_w[fa] = d_ikw;
        }

        hipStream_t cap_stream = nullptr;
        CHECK_HIP(hipStreamCreate(&cap_stream));
        QsaKvCacheView kv_bs{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, 0, 0, m.xf};
        QsaIndexerCacheView ic_bs{d_kp_b, d_tl_b, nullptr, d_pt, kPagesPerSess, 0, 0};

        hipGraph_t g_ver = nullptr, g_com = nullptr;
        hipGraphExec_t e_ver = nullptr, e_com = nullptr;
        CHECK_HIP(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal));
        for (int fa = 0; fa < kQsaNumLayers; ++fa) {
            unsigned char* el = d_ephem + size_t(fa) * e_layer_stride;
            qsa_qkv_prep_verify_tree_device(
                d_qg, d_k, d_v, d_qw, d_kw, d_q, d_g,
                el, el + ek_bytes, m.kf, m.vf, m.xf,
                d_iq, d_ik, d_iqw, d_iqo, reinterpret_cast<float*>(el + ek_bytes + ev_bytes),
                d_pos0, d_depth, kNumSeqs, kN, cap_stream);
        }
        qsa_verify_select_and_attn_tree_device(
            d_q, d_g, d_iqo, kv_bs, ic_bs, tail_sess_stride_10,
            d_ephem, d_ephem + ek_bytes, reinterpret_cast<const float*>(d_ephem + ek_bytes + ev_bytes),
            d_ikw, d_sids, d_pos0, d_depth, d_anc,
            kMaxBlocks, kNumSeqs, kN,
            d_tout, d_tree_ws, tree_ws_bytes, cap_stream, d_tq8);
        CHECK_HIP(hipStreamEndCapture(cap_stream, &g_ver));
        CHECK_HIP(hipGraphInstantiate(&e_ver, g_ver, nullptr, nullptr, 0));

        CHECK_HIP(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal));
        qsa_commit_all_layers_device_tree(
            cl10, m.kf, m.vf, d_pt, kPagesPerSess,
            d_tl_b, tail_layer_stride, tail_sess_stride_10,
            d_ephem, e_layer_stride,
            d_ephem + ek_bytes, e_layer_stride,
            reinterpret_cast<const float*>(d_ephem + ek_bytes + ev_bytes), e_layer_stride / sizeof(float),
            d_sids, d_pos0, d_acc, kN, d_nacc,
            kQsaNumLayers, kNumSeqs, kN, cap_stream);
        CHECK_HIP(hipStreamEndCapture(cap_stream, &g_com));
        CHECK_HIP(hipGraphInstantiate(&e_com, g_com, nullptr, nullptr, 0));

        // Round 0: {chain8(na=0 no-op), two_way8(na=4), three_way8(na=3), nested_fork8(na=4)}.
        // Round 1 (same captured graphs, swapped topologies + updated pos0!):
        //          {nested_fork8(na=4), three_way8(na=1), two_way8(na=4), chain8(na=6)}.
        const int r_tree_idx[2][kNumSeqs] = {{0, 1, 2, 3}, {3, 2, 1, 0}};
        const int32_t r_na[2][kNumSeqs]   = {{0, 4, 3, 4}, {4, 1, 4, 6}};
        uint32_t cur_pos[kNumSeqs] = {init_pos[0], init_pos[1], init_pos[2], init_pos[3]};
        float worst_14b = 0.0f;
        int q8_14b = 0;

        for (int rd = 0; rd < 2; ++rd) {
            std::vector<int32_t> h_bd(size_t(kNumSeqs * kN));
            std::vector<uint32_t> h_ba(size_t(kNumSeqs * kN));
            std::vector<int32_t> h_bacc(size_t(kNumSeqs * kN), 0);
            for (int s = 0; s < kNumSeqs; ++s) {
                const auto& ts = trees8[size_t(r_tree_idx[rd][s])];
                std::vector<int32_t> dp;
                std::vector<uint32_t> am;
                build_meta(ts.parent, dp, am);
                for (int i = 0; i < kN; ++i) {
                    h_bd[size_t(s * kN + i)] = dp[size_t(i)];
                    h_ba[size_t(s * kN + i)] = am[size_t(i)];
                }
                for (int k = 0; k < r_na[rd][s]; ++k) {
                    h_bacc[size_t(s * kN + k)] = ts.win_path[size_t(k)];
                }
            }
            CHECK_HIP(hipMemcpyAsync(d_pos0, cur_pos, sizeof(cur_pos), hipMemcpyHostToDevice, cap_stream));
            CHECK_HIP(hipMemcpyAsync(d_depth, h_bd.data(), h_bd.size() * sizeof(int32_t), hipMemcpyHostToDevice, cap_stream));
            CHECK_HIP(hipMemcpyAsync(d_anc, h_ba.data(), h_ba.size() * sizeof(uint32_t), hipMemcpyHostToDevice, cap_stream));
            CHECK_HIP(hipMemcpyAsync(d_acc, h_bacc.data(), h_bacc.size() * sizeof(int32_t), hipMemcpyHostToDevice, cap_stream));
            CHECK_HIP(hipMemcpyAsync(d_nacc, r_na[rd], sizeof(r_na[rd]), hipMemcpyHostToDevice, cap_stream));
            CHECK_HIP(hipGraphLaunch(e_ver, cap_stream));
            CHECK_HIP(hipGraphLaunch(e_com, cap_stream));
            CHECK_HIP(hipStreamSynchronize(cap_stream));

            std::vector<float> h_bo(size_t(kNumSeqs * kN) * kQsaNumHeads * kQsaHeadDim);
            std::vector<uint8_t> h_bq8(size_t(kNumSeqs * kN) * q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
            CHECK_HIP(hipMemcpy(h_bo.data(), d_tout, h_bo.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_bq8.data(), d_tq8, h_bq8.size(), hipMemcpyDeviceToHost));

            // Save bank C pre-round state into bank A so we can replay every node's path per session.
            clone_bank(d_ck_a, d_cv_a, d_kp_a, d_tl_a, d_ck_c, d_cv_c, d_kp_c, d_tl_c);
            for (int s = 0; s < kNumSeqs; ++s) {
                const uint32_t sid = kSessOrder[s];
                const auto& ts = trees8[size_t(r_tree_idx[rd][s])];
                for (int i = 0; i < kN; ++i) {
                    const std::vector<int> path = node_path(ts.parent, i);
                    clone_bank(d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
                    for (size_t d = 0; d < path.size(); ++d) {
                        run_b1_step(sid, cur_pos[s] + uint32_t(d), s * kN + path[d],
                                    d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
                    }
                    CHECK_HIP(hipDeviceSynchronize());
                    std::vector<float> hr(kQsaNumHeads * kQsaHeadDim);
                    std::vector<uint8_t> hrq(q8_blocks_per_tok * sizeof(g4::quant::BlockQ8_1));
                    CHECK_HIP(hipMemcpy(hr.data(), d_rout, hr.size() * sizeof(float), hipMemcpyDeviceToHost));
                    CHECK_HIP(hipMemcpy(hrq.data(), d_rq8, hrq.size(), hipMemcpyDeviceToHost));
                    const int gt = s * kN + i;
                    const float diff = compare_vecs(
                        h_bo.data() + size_t(gt) * kQsaNumHeads * kQsaHeadDim,
                        hr.data(), hr.size()).max_abs;
                    int qd = 0;
                    const uint8_t* tq = h_bq8.data() + size_t(gt) * hrq.size();
                    for (size_t b = 0; b < hrq.size(); ++b) if (tq[b] != hrq[b]) ++qd;
                    worst_14b = std::max(worst_14b, diff);
                    q8_14b += qd;
                    check_parity("14B batch graph", diff, qd);
                }
            }
            // Advance bank C strictly along winning paths of all 4 sessions!
            clone_bank(d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_ck_a, d_cv_a, d_kp_a, d_tl_a);
            for (int s = 0; s < kNumSeqs; ++s) {
                const uint32_t sid = kSessOrder[s];
                const auto& ts = trees8[size_t(r_tree_idx[rd][s])];
                for (int k = 0; k < r_na[rd][s]; ++k) {
                    run_b1_step(sid, cur_pos[s] + uint32_t(k), s * kN + ts.win_path[size_t(k)],
                                d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
                }
                cur_pos[s] += uint32_t(r_na[rd][s]);
            }
            CHECK_HIP(hipDeviceSynchronize());

            // Verify active tail slots across ALL 10 QSA layers match layer 0 reference!
            std::vector<float> h_tl_got(tl_bytes / sizeof(float)), h_tl_ref(tl_bytes / sizeof(float));
            CHECK_HIP(hipMemcpy(h_tl_got.data(), d_tl_b, tl_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_tl_ref.data(), d_tl_c, tl_bytes, hipMemcpyDeviceToHost));
            for (int s = 0; s < kNumSeqs; ++s) {
                const uint32_t sid = kSessOrder[s];
                const uint32_t rem = cur_pos[s] & 3u;
                if (rem == 0u) continue;
                const float* ref_p = h_tl_ref.data() + size_t(sid) * tail_sess_stride_10;
                for (int fa = 0; fa < kQsaNumLayers; ++fa) {
                    const float* got_p = h_tl_got.data() + size_t(sid) * tail_sess_stride_10 + size_t(fa) * tail_layer_stride;
                    const float td = compare_vecs(got_p, ref_p, size_t(rem) * kQsaIdxHeadDim).max_abs;
                    CHECK_TRUE(td == 0.0f,
                               "Test 14B [%s rd=%d s=%d fa=%d]: tail mismatch %.3e", m.name, rd, s, fa, double(td));
                }
            }
        }

        // Post-2-round B=1 continue step on all 4 sessions!
        for (int s = 0; s < kNumSeqs; ++s) {
            const uint32_t sid = kSessOrder[s];
            const int cont_tok = kNumSeqs * kMaxN + s;
            run_b1_step(sid, cur_pos[s], cont_tok, d_ck_b, d_cv_b, d_kp_b, d_tl_b, d_tout, d_tq8);
            run_b1_step(sid, cur_pos[s], cont_tok, d_ck_c, d_cv_c, d_kp_c, d_tl_c, d_rout, d_rq8);
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> ht(kQsaNumHeads * kQsaHeadDim), hr(kQsaNumHeads * kQsaHeadDim);
            CHECK_HIP(hipMemcpy(ht.data(), d_tout, ht.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hr.data(), d_rout, hr.size() * sizeof(float), hipMemcpyDeviceToHost));
            const float cd = compare_vecs(ht.data(), hr.data(), ht.size()).max_abs;
            CHECK_TRUE(cd == 0.0f,
                       "Test 14B [%s s=%d]: post-2-round continue step mismatch %.3e!", m.name, s, double(cd));
        }
        std::printf("  PASS [%s 14B B=4 N=8 2-round HIP-Graph + 10L commit + continue]: f32=%.2e q8=%d\n",
                    m.name, double(worst_14b), q8_14b);

        CHECK_HIP(hipGraphExecDestroy(e_ver)); CHECK_HIP(hipGraphDestroy(g_ver));
        CHECK_HIP(hipGraphExecDestroy(e_com)); CHECK_HIP(hipGraphDestroy(g_com));
        CHECK_HIP(hipStreamDestroy(cap_stream));
        CHECK_HIP(hipFree(d_ck_extra)); CHECK_HIP(hipFree(d_cv_extra)); CHECK_HIP(hipFree(d_kp_extra));
        CHECK_HIP(hipFree(d_ephem));
        CHECK_HIP(hipFree(d_ck_a)); CHECK_HIP(hipFree(d_cv_a));
        CHECK_HIP(hipFree(d_ck_b)); CHECK_HIP(hipFree(d_cv_b));
        CHECK_HIP(hipFree(d_ck_c)); CHECK_HIP(hipFree(d_cv_c));
        CHECK_HIP(hipFree(d_kp_a)); CHECK_HIP(hipFree(d_kp_b)); CHECK_HIP(hipFree(d_kp_c));
        CHECK_HIP(hipFree(d_tl_a)); CHECK_HIP(hipFree(d_tl_b)); CHECK_HIP(hipFree(d_tl_c));
    }

    CHECK_HIP(hipFree(d_tree_ws)); CHECK_HIP(hipFree(d_dec1_ws));
    CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_pos0)); CHECK_HIP(hipFree(d_pos1));
    CHECK_HIP(hipFree(d_depth)); CHECK_HIP(hipFree(d_anc)); CHECK_HIP(hipFree(d_acc)); CHECK_HIP(hipFree(d_nacc));
    CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
    CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_iqo));
    CHECK_HIP(hipFree(d_tout)); CHECK_HIP(hipFree(d_rout));
    CHECK_HIP(hipFree(d_tq8)); CHECK_HIP(hipFree(d_rq8));
    CHECK_HIP(hipFree(dp_qg)); CHECK_HIP(hipFree(dp_k)); CHECK_HIP(hipFree(dp_v));
    CHECK_HIP(hipFree(dp_iq)); CHECK_HIP(hipFree(dp_ik));
    CHECK_HIP(hipFree(dp_qo)); CHECK_HIP(hipFree(dp_iqo));
    CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
    CHECK_HIP(hipFree(d_pt));
}

// ============================================================================
// Test 15: D5 FP16 (`v_dot2_f32_f16`) QSA QKV+Indexer, All `out_f16_opt`
//          Epilogues, and 5-Trial DRAM-Cold 10-Layer Speed Comparison
// ============================================================================

void verify_f16_epilogue_bit_exact(
    const char* label,
    const std::vector<float>& h_f32,
    const std::vector<uint16_t>& h_f16_bits) {
    CHECK_TRUE(h_f32.size() == h_f16_bits.size(), "%s: f16 size mismatch", label);
    int mismatches = 0;
    for (size_t i = 0; i < h_f32.size(); ++i) {
        const uint16_t ref_bits = f32_to_f16_bits(h_f32[i]);
        if (h_f16_bits[i] != ref_bits) {
            if (mismatches < 5) {
                std::fprintf(stderr, "  %s: f16 bit mismatch at i=%zu (f32=%.9g got=0x%04x ref=0x%04x)\n",
                             label, i, double(h_f32[i]), h_f16_bits[i], ref_bits);
            }
            ++mismatches;
        }
    }
    CHECK_TRUE(mismatches == 0, "%s: %d f16 epilogue bit mismatches!", label, mismatches);
}

void test_d5_f16_qkv_and_epilogues() {
    std::printf("[Test 15] D5 f16_fdot2 QSA QKV+idx parity, all out_f16_opt epilogues, and 5-trial bench...\n");

    // ------------------------------------------------------------------------
    // 15A. qsa_qkv_and_idx_decode_f16_bf16: packed + SoA, x_f16 + nullptr,
    //      B in {1, 2, 4, 8, 12, 16, 20}, FP64 ref < 1e-4, 0.0e+00 B=1==B=N!
    // ------------------------------------------------------------------------
    {
        Rng rng(15001ULL);
        constexpr int kCols = 2048;
        constexpr int kRowsQ = 8192;
        constexpr int kRowsK = 512;
        constexpr int kRowsV = 512;
        constexpr int kIdxQRows = 512;
        constexpr int kIdxKRows = 128;
        constexpr int kMaxB = 20; // tests single-pass B<=16 AND gy=2 B=20
        constexpr int kNb = kCols / 32;

        std::vector<g4::quant::BlockQ8_0> h_wq(size_t(kRowsQ) * kNb);
        std::vector<g4::quant::BlockQ8_0> h_wk(size_t(kRowsK) * kNb);
        std::vector<g4::quant::BlockQ8_0> h_wv(size_t(kRowsV) * kNb);
        std::vector<float> tmp_row(kCols);
        auto fill_q8_0 = [&](std::vector<g4::quant::BlockQ8_0>& dst, int rows) {
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < kCols; ++c) tmp_row[size_t(c)] = rng.uniform(-0.15f, 0.15f);
                cpu_quantize_row_q8_0(tmp_row.data(), kCols, dst.data() + size_t(r) * kNb);
            }
        };
        fill_q8_0(h_wq, kRowsQ);
        fill_q8_0(h_wk, kRowsK);
        fill_q8_0(h_wv, kRowsV);

        std::vector<uint16_t> h_wiq(size_t(kIdxQRows) * kCols);
        std::vector<uint16_t> h_wik(size_t(kIdxKRows) * kCols);
        std::vector<float> h_x_f32(size_t(kMaxB) * kCols);
        std::vector<uint16_t> h_x_f16(size_t(kMaxB) * kCols);
        for (auto& v : h_wiq) v = f32_to_bf16_bits(rng.uniform(-0.15f, 0.15f));
        for (auto& v : h_wik) v = f32_to_bf16_bits(rng.uniform(-0.15f, 0.15f));
        for (size_t i = 0; i < h_x_f32.size(); ++i) {
            h_x_f32[i] = rng.uniform(-1.0f, 1.0f);
            h_x_f16[i] = f32_to_f16_bits(h_x_f32[i]);
        }

        // Compute FP64 CPU reference for all kMaxB tokens (QKV with FP16-rounded x, idx with exact x_f32)
        auto cpu_q8_0_fp64 = [&](const std::vector<g4::quant::BlockQ8_0>& w, int rows, int B) {
            std::vector<float> out(size_t(B) * size_t(rows));
            for (int b = 0; b < B; ++b) {
                const uint16_t* xb = h_x_f16.data() + size_t(b) * kCols;
                for (int r = 0; r < rows; ++r) {
                    const g4::quant::BlockQ8_0* wb = w.data() + size_t(r) * kNb;
                    double acc = 0.0;
                    for (int bi = 0; bi < kNb; ++bi) {
                        const double d = double(f16_bits_to_f32(wb[bi].d));
                        double bsum = 0.0;
                        for (int j = 0; j < 32; ++j) {
                            bsum += double(wb[bi].qs[j]) * double(f16_bits_to_f32(xb[bi * 32 + j]));
                        }
                        acc += d * bsum;
                    }
                    out[size_t(b) * size_t(rows) + size_t(r)] = float(acc);
                }
            }
            return out;
        };
        auto cpu_bf16_fp64 = [&](const std::vector<uint16_t>& w, int rows, int B) {
            std::vector<float> out(size_t(B) * size_t(rows));
            for (int b = 0; b < B; ++b) {
                const float* xb = h_x_f32.data() + size_t(b) * kCols;
                for (int r = 0; r < rows; ++r) {
                    const uint16_t* wr = w.data() + size_t(r) * kCols;
                    double acc = 0.0;
                    for (int c = 0; c < kCols; ++c) {
                        uint32_t u = uint32_t(wr[c]) << 16;
                        float wf = 0.0f;
                        std::memcpy(&wf, &u, sizeof(wf));
                        acc += double(wf) * double(xb[c]);
                    }
                    out[size_t(b) * size_t(rows) + size_t(r)] = float(acc);
                }
            }
            return out;
        };

        const std::vector<float> ref_q  = cpu_q8_0_fp64(h_wq, kRowsQ, kMaxB);
        const std::vector<float> ref_k  = cpu_q8_0_fp64(h_wk, kRowsK, kMaxB);
        const std::vector<float> ref_v  = cpu_q8_0_fp64(h_wv, kRowsV, kMaxB);
        const std::vector<float> ref_iq = cpu_bf16_fp64(h_wiq, kIdxQRows, kMaxB);
        const std::vector<float> ref_ik = cpu_bf16_fp64(h_wik, kIdxKRows, kMaxB);

        void *d_wq_p = nullptr, *d_wk_p = nullptr, *d_wv_p = nullptr;
        void *d_wq_s = nullptr, *d_wk_s = nullptr, *d_wv_s = nullptr;
        uint16_t *d_wiq = nullptr, *d_wik = nullptr;
        float *d_x32 = nullptr;
        __half *d_x16 = nullptr;
        float *d_yq = nullptr, *d_yk = nullptr, *d_yv = nullptr, *d_yiq = nullptr, *d_yik = nullptr;

        const size_t q_bytes = h_wq.size() * sizeof(g4::quant::BlockQ8_0);
        const size_t k_bytes = h_wk.size() * sizeof(g4::quant::BlockQ8_0);
        const size_t v_bytes = h_wv.size() * sizeof(g4::quant::BlockQ8_0);
        CHECK_HIP(hipMalloc(&d_wq_p, q_bytes)); CHECK_HIP(hipMalloc(&d_wq_s, q_bytes));
        CHECK_HIP(hipMalloc(&d_wk_p, k_bytes)); CHECK_HIP(hipMalloc(&d_wk_s, k_bytes));
        CHECK_HIP(hipMalloc(&d_wv_p, v_bytes)); CHECK_HIP(hipMalloc(&d_wv_s, v_bytes));
        CHECK_HIP(hipMalloc(&d_wiq, h_wiq.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_wik, h_wik.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_x32, h_x_f32.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_x16, h_x_f16.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_yq,  size_t(kMaxB) * kRowsQ * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk,  size_t(kMaxB) * kRowsK * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yv,  size_t(kMaxB) * kRowsV * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yiq, size_t(kMaxB) * kIdxQRows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yik, size_t(kMaxB) * kIdxKRows * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_wq_p, h_wq.data(), q_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wk_p, h_wk.data(), k_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wv_p, h_wv.data(), v_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wiq, h_wiq.data(), h_wiq.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wik, h_wik.data(), h_wik.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x32, h_x_f32.data(), h_x_f32.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x16, h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

        g4::quant::TensorRef tw_qp{d_wq_p, g4::quant::GgmlType::Q8_0, kRowsQ, kCols, 1, false};
        g4::quant::TensorRef tw_kp{d_wk_p, g4::quant::GgmlType::Q8_0, kRowsK, kCols, 1, false};
        g4::quant::TensorRef tw_vp{d_wv_p, g4::quant::GgmlType::Q8_0, kRowsV, kCols, 1, false};
        g4::quant::repack_q8_0_to_soa(tw_qp, d_wq_s, nullptr);
        g4::quant::repack_q8_0_to_soa(tw_kp, d_wk_s, nullptr);
        g4::quant::repack_q8_0_to_soa(tw_vp, d_wv_s, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        g4::quant::TensorRef tw_qs{d_wq_s, g4::quant::GgmlType::Q8_0, kRowsQ, kCols, 1, true};
        g4::quant::TensorRef tw_ks{d_wk_s, g4::quant::GgmlType::Q8_0, kRowsK, kCols, 1, true};
        g4::quant::TensorRef tw_vs{d_wv_s, g4::quant::GgmlType::Q8_0, kRowsV, kCols, 1, true};
        g4::quant::TensorRef tw_iq{d_wiq, g4::quant::GgmlType::BF16, kIdxQRows, kCols, 1, false};
        g4::quant::TensorRef tw_ik{d_wik, g4::quant::GgmlType::BF16, kIdxKRows, kCols, 1, false};

        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));

        // Capture per-token B=1 baseline (SoA, x_f16) for 0.0e+00 B=1 vs B=2..20 parity!
        std::vector<float> b1_q(size_t(kMaxB) * kRowsQ);
        std::vector<float> b1_k(size_t(kMaxB) * kRowsK);
        std::vector<float> b1_v(size_t(kMaxB) * kRowsV);
        std::vector<float> b1_iq(size_t(kMaxB) * kIdxQRows);
        std::vector<float> b1_ik(size_t(kMaxB) * kIdxKRows);
        for (int t = 0; t < kMaxB; ++t) {
            if (t == 0) {
                hipGraph_t g = nullptr;
                hipGraphExec_t ex = nullptr;
                CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                qsa_qkv_and_idx_decode_f16_bf16(
                    tw_qs, tw_ks, tw_vs, tw_iq, tw_ik,
                    d_x32 + size_t(t) * kCols, d_x16 + size_t(t) * kCols,
                    d_yq, d_yk, d_yv, d_yiq, d_yik, 1, stream);
                CHECK_HIP(hipStreamEndCapture(stream, &g));
                CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphLaunch(ex, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                CHECK_HIP(hipGraphExecDestroy(ex));
                CHECK_HIP(hipGraphDestroy(g));
            } else {
                qsa_qkv_and_idx_decode_f16_bf16(
                    tw_qs, tw_ks, tw_vs, tw_iq, tw_ik,
                    d_x32 + size_t(t) * kCols, d_x16 + size_t(t) * kCols,
                    d_yq, d_yk, d_yv, d_yiq, d_yik, 1, stream);
                CHECK_HIP(hipStreamSynchronize(stream));
            }
            CHECK_HIP(hipMemcpy(b1_q.data()  + size_t(t) * kRowsQ,    d_yq,  size_t(kRowsQ) * sizeof(float),    hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(b1_k.data()  + size_t(t) * kRowsK,    d_yk,  size_t(kRowsK) * sizeof(float),    hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(b1_v.data()  + size_t(t) * kRowsV,    d_yv,  size_t(kRowsV) * sizeof(float),    hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(b1_iq.data() + size_t(t) * kIdxQRows, d_yiq, size_t(kIdxQRows) * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(b1_ik.data() + size_t(t) * kIdxKRows, d_yik, size_t(kIdxKRows) * sizeof(float), hipMemcpyDeviceToHost));
        }

        float worst_fp64_qkv = 0.0f;
        float worst_fp64_idx = 0.0f;
        float worst_b1_parity = 0.0f;

        for (int B : {1, 2, 4, 8, 12, 16, 20}) {
            for (bool use_soa : {false, true}) {
                for (bool pass_f16 : {true, false}) {
                    const auto& tq = use_soa ? tw_qs : tw_qp;
                    const auto& tk = use_soa ? tw_ks : tw_kp;
                    const auto& tv = use_soa ? tw_vs : tw_vp;
                    qsa_qkv_and_idx_decode_f16_bf16(
                        tq, tk, tv, tw_iq, tw_ik,
                        d_x32, pass_f16 ? d_x16 : nullptr,
                        d_yq, d_yk, d_yv, d_yiq, d_yik, B, stream);
                    CHECK_HIP(hipStreamSynchronize(stream));

                    auto fetch = [&](const float* dp, size_t n) {
                        std::vector<float> h(n);
                        CHECK_HIP(hipMemcpy(h.data(), dp, n * sizeof(float), hipMemcpyDeviceToHost));
                        return h;
                    };
                    const auto hq  = fetch(d_yq,  size_t(B) * kRowsQ);
                    const auto hk  = fetch(d_yk,  size_t(B) * kRowsK);
                    const auto hv  = fetch(d_yv,  size_t(B) * kRowsV);
                    const auto hiq = fetch(d_yiq, size_t(B) * kIdxQRows);
                    const auto hik = fetch(d_yik, size_t(B) * kIdxKRows);

                    const float eq_ref  = compare_vecs(hq.data(),  ref_q.data(),  hq.size()).max_abs;
                    const float ek_ref  = compare_vecs(hk.data(),  ref_k.data(),  hk.size()).max_abs;
                    const float ev_ref  = compare_vecs(hv.data(),  ref_v.data(),  hv.size()).max_abs;
                    const float eiq_ref = compare_vecs(hiq.data(), ref_iq.data(), hiq.size()).max_abs;
                    const float eik_ref = compare_vecs(hik.data(), ref_ik.data(), hik.size()).max_abs;

                    const float eq_b1  = compare_vecs(hq.data(),  b1_q.data(),  hq.size()).max_abs;
                    const float ek_b1  = compare_vecs(hk.data(),  b1_k.data(),  hk.size()).max_abs;
                    const float ev_b1  = compare_vecs(hv.data(),  b1_v.data(),  hv.size()).max_abs;
                    const float eiq_b1 = compare_vecs(hiq.data(), b1_iq.data(), hiq.size()).max_abs;
                    const float eik_b1 = compare_vecs(hik.data(), b1_ik.data(), hik.size()).max_abs;

                    const float e_qkv = std::max({eq_ref, ek_ref, ev_ref});
                    const float e_idx = std::max(eiq_ref, eik_ref);
                    const float e_b1  = std::max({eq_b1, ek_b1, ev_b1, eiq_b1, eik_b1});
                    worst_fp64_qkv = std::max(worst_fp64_qkv, e_qkv);
                    worst_fp64_idx = std::max(worst_fp64_idx, e_idx);
                    worst_b1_parity = std::max(worst_b1_parity, e_b1);

                    CHECK_TRUE(e_qkv < 1e-4f,
                               "15A QKV vs FP64 failed (B=%d soa=%d f16=%d): %.3e",
                               B, int(use_soa), int(pass_f16), double(e_qkv));
                    CHECK_TRUE(e_idx < 1e-4f,
                               "15A idx vs FP64 failed (B=%d soa=%d f16=%d): %.3e",
                               B, int(use_soa), int(pass_f16), double(e_idx));
                    CHECK_TRUE(e_b1 == 0.0f,
                               "15A B=1 parity failed (B=%d soa=%d f16=%d): q=%.3e k=%.3e v=%.3e iq=%.3e ik=%.3e",
                               B, int(use_soa), int(pass_f16),
                               double(eq_b1), double(ek_b1), double(ev_b1), double(eiq_b1), double(eik_b1));
                }
            }
        }
        std::printf("  PASS [15A qsa_qkv_and_idx_decode_f16_bf16 B={1,2,4,8,12,16,20} packed+SoA x_f16+cast]: "
                    "vs_FP64(qkv=%.2e, idx=%.2e), B=1==B=N=%.2e (bit-exact!)\n",
                    double(worst_fp64_qkv), double(worst_fp64_idx), double(worst_b1_parity));

        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_wq_p)); CHECK_HIP(hipFree(d_wq_s));
        CHECK_HIP(hipFree(d_wk_p)); CHECK_HIP(hipFree(d_wk_s));
        CHECK_HIP(hipFree(d_wv_p)); CHECK_HIP(hipFree(d_wv_s));
        CHECK_HIP(hipFree(d_wiq));  CHECK_HIP(hipFree(d_wik));
        CHECK_HIP(hipFree(d_x32));  CHECK_HIP(hipFree(d_x16));
        CHECK_HIP(hipFree(d_yq));   CHECK_HIP(hipFree(d_yk));  CHECK_HIP(hipFree(d_yv));
        CHECK_HIP(hipFree(d_yiq));  CHECK_HIP(hipFree(d_yik));
    }

    // ------------------------------------------------------------------------
    // 15B. All 7 QSA `out_f16_opt` epilogues bit-exact vs __float2half_rn(out_f32)
    // ------------------------------------------------------------------------
    {
        constexpr int T = 2060; // crosses dense (<=256, 257..2050) AND sparse (>512 blocks) boundaries!
        CpuRefModel ref;
        ref.generate(T, 15002ULL);
        const uint32_t kMaxBlocks = 600;
        const uint32_t kPagesPerSess = 40;
        constexpr int kNumSeqs = 2;
        constexpr int kN = 4;
        const size_t kOutFloats = size_t(kQsaNumHeads) * kQsaHeadDim;
        const size_t kQ8Blocks  = kOutFloats / 32;

        const size_t kv_page_b = qsa_kv_page_bytes(KvFormat::f16);
        const size_t idx_page_b = qsa_idx_pooled_page_bytes();
        const size_t total_pages = kNumSeqs * kPagesPerSess;

        void *d_ck = nullptr, *d_cv = nullptr;
        uint16_t *d_kp = nullptr;
        float *d_tail = nullptr;
        int32_t *d_pt = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_q_pre = nullptr, *d_g_pre = nullptr, *d_iq_pre = nullptr;
        float *d_out_ref = nullptr, *d_out = nullptr;
        g4::quant::BlockQ8_1 *d_q8 = nullptr;
        __half *d_f16 = nullptr;
        uint32_t *d_pos = nullptr, *d_sids = nullptr, *d_pos_bs = nullptr;
        int32_t *d_depth = nullptr;
        uint32_t *d_anc = nullptr;
        void *d_dec_ws = nullptr, *d_ver_ws = nullptr, *d_bdec_ws = nullptr;
        void *d_tree_k = nullptr, *d_tree_v = nullptr;
        float *d_tree_ik = nullptr;
        float *d_stash = nullptr;

        const size_t dec_ws_b  = qsa_decode_workspace_bytes(kMaxBlocks, 16);
        const size_t ver_ws_b  = qsa_verify_workspace_bytes(kNumSeqs * kN, kMaxBlocks);
        const size_t bdec_ws_b = qsa_batch_decode_workspace_bytes(kNumSeqs, kMaxBlocks);
        const size_t tail_sess_floats = size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim;

        CHECK_HIP(hipMalloc(&d_ck, total_pages * kv_page_b));
        CHECK_HIP(hipMalloc(&d_cv, total_pages * kv_page_b));
        CHECK_HIP(hipMalloc(&d_kp, total_pages * idx_page_b));
        CHECK_HIP(hipMalloc(&d_tail, kNumSeqs * tail_sess_floats * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pt, total_pages * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_qw,  size_t(kQsaHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw,  size_t(kQsaHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, size_t(kQsaIdxHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, size_t(kQsaIdxHeadDim) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qg,  ref.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,   ref.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,   ref.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,  ref.idx_q_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik,  ref.idx_k_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_q_pre,  size_t(T) * kOutFloats * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_g_pre,  size_t(T) * kOutFloats * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq_pre, size_t(T) * kQsaIdxNumHeads * kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_ref, size_t(kNumSeqs * kN) * kOutFloats * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out,     size_t(kNumSeqs * kN) * kOutFloats * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_q8,      size_t(kNumSeqs * kN) * kQ8Blocks * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_f16,     size_t(kNumSeqs * kN) * kOutFloats * sizeof(__half)));
        CHECK_HIP(hipMalloc(&d_pos,     sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sids,    kNumSeqs * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pos_bs,  kNumSeqs * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_depth,   kNumSeqs * kN * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_anc,     kNumSeqs * kN * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dec_ws,  dec_ws_b));
        CHECK_HIP(hipMalloc(&d_ver_ws,  ver_ws_b));
        CHECK_HIP(hipMalloc(&d_bdec_ws, bdec_ws_b));
        CHECK_HIP(hipMalloc(&d_tree_k,  qsa_tree_ephemeral_k_bytes(KvFormat::f16, kNumSeqs, kN)));
        CHECK_HIP(hipMalloc(&d_tree_v,  qsa_tree_ephemeral_v_bytes(KvFormat::f16, kNumSeqs, kN)));
        CHECK_HIP(hipMalloc(&d_tree_ik, qsa_tree_ephemeral_idx_k_bytes(kNumSeqs, kN)));
        CHECK_HIP(hipMalloc(&d_stash,   size_t(kNumSeqs * kN) * kQsaIdxHeadDim * sizeof(float)));

        std::vector<int32_t> h_pt(total_pages);
        for (size_t i = 0; i < total_pages; ++i) h_pt[i] = int32_t(i);
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), total_pages * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     size_t(kQsaHeadDim) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     size_t(kQsaHeadDim) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), size_t(kQsaIdxHeadDim) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), size_t(kQsaIdxHeadDim) * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qg,  ref.q_gate_raw.data(),   ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   ref.k_raw_in.data(),     ref.k_raw_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   ref.v_in.data(),         ref.v_in.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  ref.idx_q_raw.data(),    ref.idx_q_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  ref.idx_k_raw.data(),    ref.idx_k_raw.size() * sizeof(float), hipMemcpyHostToDevice));

        auto check_epilogue = [&](const char* label, size_t n_elems, auto&& run_fn) {
            CHECK_HIP(hipMemset(d_out_ref, 0, n_elems * sizeof(float)));
            CHECK_HIP(hipMemset(d_out,     0, n_elems * sizeof(float)));
            CHECK_HIP(hipMemset(d_f16,  0x55, n_elems * sizeof(__half)));
            run_fn(d_out_ref, nullptr, nullptr);
            run_fn(d_out, d_q8, d_f16);
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> h_ref(n_elems), h_got(n_elems);
            std::vector<uint16_t> h_f16(n_elems);
            CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, n_elems * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_got.data(), d_out,     n_elems * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_f16.data(), d_f16,     n_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));
            const float f32_diff = compare_vecs(h_got.data(), h_ref.data(), n_elems).max_abs;
            CHECK_TRUE(f32_diff == 0.0f, "%s: out_f32 changed when out_f16_opt != nullptr (%.3e)", label, double(f32_diff));
            verify_f16_epilogue_bit_exact(label, h_got, h_f16);
        };

        for (KvTransform xf : {KvTransform::none, KvTransform::hadamard}) {
            const char* xname = (xf == KvTransform::none) ? "none" : "hadamard";
            CHECK_HIP(hipMemset(d_ck, 0, total_pages * kv_page_b));
            CHECK_HIP(hipMemset(d_cv, 0, total_pages * kv_page_b));
            CHECK_HIP(hipMemset(d_kp, 0, total_pages * idx_page_b));
            CHECK_HIP(hipMemset(d_tail, 0, kNumSeqs * tail_sess_floats * sizeof(float)));
            qsa_decode_workspace_init(d_dec_ws, dec_ws_b, kMaxBlocks, 16, nullptr);

            // Populate both sessions with 2055 tokens
            for (uint32_t sid = 0; sid < uint32_t(kNumSeqs); ++sid) {
                QsaKvCacheView kv{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPagesPerSess, sid, 0, xf};
                QsaIndexerCacheView ic{d_kp, d_tail + sid * tail_sess_floats, nullptr, d_pt, kPagesPerSess, sid, 0};
                qsa_qkv_prep_and_store_prefill(
                    d_qg, d_k, d_v, d_qw, d_kw, d_q_pre, d_g_pre, kv,
                    d_iq, d_ik, d_iqw, d_ikw, d_iq_pre, &ic, 0u, 2055, nullptr);
            }
            CHECK_HIP(hipDeviceSynchronize());

            QsaKvCacheView kv0{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPagesPerSess, 0u, 0, xf};
            QsaIndexerCacheView ic0{d_kp, d_tail, nullptr, d_pt, kPagesPerSess, 0u, 0};

            // (1) qsa_decode_attn: splits=1 (single_kernel / single_transform) & splits=16 (reduce / reduce_transform)
            for (int sp : {1, 16}) {
                uint32_t pos_val = 2054u;
                CHECK_HIP(hipMemcpy(d_pos, &pos_val, sizeof(uint32_t), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_decode_attn(%s, splits=%d)", xname, sp);
                check_epilogue(lbl, kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_decode_attn(
                        d_q_pre + size_t(pos_val) * kOutFloats,
                        d_g_pre + size_t(pos_val) * kOutFloats,
                        kv0, d_pos, nullptr, nullptr, o,
                        (sp > 1) ? d_dec_ws : nullptr, (sp > 1) ? dec_ws_b : 0,
                        sp, nullptr, oq8, of16);
                });
            }

            // (2) qsa_decode_select_and_attn: short-ctx (pos=31), mid-ctx (pos=600), sparse (pos=2054)
            for (uint32_t pos_val : {31u, 600u, 2054u}) {
                CHECK_HIP(hipMemcpy(d_pos, &pos_val, sizeof(uint32_t), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_decode_select_and_attn(%s, pos=%u)", xname, pos_val);
                check_epilogue(lbl, kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_decode_select_and_attn(
                        d_q_pre + size_t(pos_val) * kOutFloats,
                        d_g_pre + size_t(pos_val) * kOutFloats,
                        d_iq_pre + size_t(pos_val) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                        kv0, ic0, d_pos, kMaxBlocks, o, d_dec_ws, dec_ws_b, 16, nullptr, oq8, of16);
                });
            }

            // (3) qsa_prep_select_and_attn_decode: Path 1 (pos=31), Path 2 dense (pos=400), Path 2 sparse (pos=2054)
            for (uint32_t pos_val : {31u, 400u, 2054u}) {
                CHECK_HIP(hipMemcpy(d_pos, &pos_val, sizeof(uint32_t), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_prep_select_and_attn_decode(%s, pos=%u)", xname, pos_val);
                check_epilogue(lbl, kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_prep_select_and_attn_decode(
                        d_qg + size_t(pos_val) * 2 * kOutFloats,
                        d_k  + size_t(pos_val) * kQsaNumKvHeads * kQsaHeadDim,
                        d_v  + size_t(pos_val) * kQsaNumKvHeads * kQsaHeadDim,
                        d_qw, d_kw, kv0,
                        d_iq + size_t(pos_val) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                        d_ik + size_t(pos_val) * kQsaIdxHeadDim,
                        d_iqw, d_ikw, ic0, d_pos, kMaxBlocks, o, d_dec_ws, dec_ws_b, 16, nullptr, oq8, of16);
                });
            }

            // (4) qsa_verify_select_and_attn_device: pos0=28 (use_div) and pos0=2051 (sparse + !use_div)
            for (uint32_t pos0 : {28u, 2051u}) {
                CHECK_HIP(hipMemcpy(d_pos, &pos0, sizeof(uint32_t), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_verify_select_and_attn_device(%s, pos0=%u)", xname, pos0);
                check_epilogue(lbl, size_t(kN) * kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_verify_select_and_attn_device(
                        d_q_pre + size_t(pos0) * kOutFloats,
                        d_g_pre + size_t(pos0) * kOutFloats,
                        d_iq_pre + size_t(pos0) * kQsaIdxNumHeads * kQsaIdxHeadDim,
                        kv0, ic0, d_pos, kMaxBlocks, kN, o, d_ver_ws, ver_ws_b, nullptr, oq8, of16);
                });
            }

            // (5) qsa_verify_select_and_attn_device_batch_sessions
            {
                const uint32_t h_sids[kNumSeqs] = {0u, 1u};
                const uint32_t h_p0[kNumSeqs]   = {28u, 2051u};
                CHECK_HIP(hipMemcpy(d_sids, h_sids, sizeof(h_sids), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_pos_bs, h_p0, sizeof(h_p0), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_verify_select_and_attn_device_batch_sessions(%s)", xname);
                check_epilogue(lbl, size_t(kNumSeqs * kN) * kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_verify_select_and_attn_device_batch_sessions(
                        d_q_pre, d_g_pre, d_iq_pre, kv0, ic0, d_sids, d_pos_bs,
                        kMaxBlocks, kNumSeqs, kN, o, d_ver_ws, ver_ws_b, nullptr, oq8, of16);
                });
            }

            // (6) qsa_prep_select_and_attn_decode_batch_sessions
            {
                const uint32_t h_sids[kNumSeqs] = {0u, 1u};
                const uint32_t h_p0[kNumSeqs]   = {31u, 2054u};
                CHECK_HIP(hipMemcpy(d_sids, h_sids, sizeof(h_sids), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_pos_bs, h_p0, sizeof(h_p0), hipMemcpyHostToDevice));
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_prep_select_and_attn_decode_batch_sessions(%s)", xname);
                check_epilogue(lbl, size_t(kNumSeqs) * kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_prep_select_and_attn_decode_batch_sessions(
                        d_qg, d_k, d_v, d_qw, d_kw, kv0,
                        d_iq, d_ik, d_iqw, d_ikw, ic0, tail_sess_floats,
                        d_sids, d_pos_bs, kMaxBlocks, kNumSeqs, o, d_bdec_ws, bdec_ws_b, nullptr, oq8, of16);
                });
            }

            // (7) qsa_verify_select_and_attn_tree_device
            {
                const uint32_t h_sids[kNumSeqs] = {0u, 1u};
                const uint32_t h_p0[kNumSeqs]   = {28u, 2051u};
                const int32_t h_dp[kNumSeqs * kN]  = {0, 1, 1, 2, 0, 1, 2, 3};
                const uint32_t h_am[kNumSeqs * kN] = {1u, 3u, 5u, 11u, 1u, 3u, 7u, 15u};
                CHECK_HIP(hipMemcpy(d_sids, h_sids, sizeof(h_sids), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_pos_bs, h_p0, sizeof(h_p0), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_depth, h_dp, sizeof(h_dp), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_anc,   h_am, sizeof(h_am), hipMemcpyHostToDevice));

                qsa_qkv_prep_verify_tree_device(
                    d_qg, d_k, d_v, d_qw, d_kw, d_q_pre, d_g_pre,
                    d_tree_k, d_tree_v, KvFormat::f16, KvFormat::f16, xf,
                    d_iq, d_ik, d_iqw, d_iq_pre, d_tree_ik,
                    d_pos_bs, d_depth, kNumSeqs, kN, nullptr);
                CHECK_HIP(hipDeviceSynchronize());

                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "15B qsa_verify_select_and_attn_tree_device(%s)", xname);
                check_epilogue(lbl, size_t(kNumSeqs * kN) * kOutFloats, [&](float* o, g4::quant::BlockQ8_1* oq8, __half* of16) {
                    qsa_verify_select_and_attn_tree_device(
                        d_q_pre, d_g_pre, d_iq_pre, kv0, ic0, tail_sess_floats,
                        d_tree_k, d_tree_v, d_tree_ik, d_ikw,
                        d_sids, d_pos_bs, d_depth, d_anc,
                        kMaxBlocks, kNumSeqs, kN, o, d_ver_ws, ver_ws_b, nullptr, oq8, of16);
                });
            }
        }
        std::printf("  PASS [15B all 7 QSA out_f16_opt epilogues (none + hadamard, short/mid/sparse/verify/batch/tree)]: "
                    "0 bit mismatches vs __float2half_rn(out_f32), 0.0e+00 out_f32 delta!\n");

        CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv)); CHECK_HIP(hipFree(d_kp));
        CHECK_HIP(hipFree(d_tail)); CHECK_HIP(hipFree(d_pt));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_q_pre)); CHECK_HIP(hipFree(d_g_pre)); CHECK_HIP(hipFree(d_iq_pre));
        CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out));
        CHECK_HIP(hipFree(d_q8)); CHECK_HIP(hipFree(d_f16));
        CHECK_HIP(hipFree(d_pos)); CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_pos_bs));
        CHECK_HIP(hipFree(d_depth)); CHECK_HIP(hipFree(d_anc));
        CHECK_HIP(hipFree(d_dec_ws)); CHECK_HIP(hipFree(d_ver_ws)); CHECK_HIP(hipFree(d_bdec_ws));
        CHECK_HIP(hipFree(d_tree_k)); CHECK_HIP(hipFree(d_tree_v)); CHECK_HIP(hipFree(d_tree_ik));
        CHECK_HIP(hipFree(d_stash));
    }

    // ------------------------------------------------------------------------
    // 15C. 5-Trial hipEvent Speed Table: qsa_qkv_and_idx_decode_f16_bf16 vs
    //      qsa_qkv_and_idx_decode_q8_0_bf16 at B in {1, 2, 4, 8, 16}
    //      (10 independent QSA layers = ~226 MB DRAM-cold, Row-Local SoA Q8_0)
    // ------------------------------------------------------------------------
    {
        constexpr int kLayers = 10;
        constexpr int kCols = 2048;
        constexpr int kRowsQ = 8192;
        constexpr int kRowsK = 512;
        constexpr int kRowsV = 512;
        constexpr int kIdxQRows = 512;
        constexpr int kIdxKRows = 128;
        constexpr int kMaxB = 16;
        constexpr int kNb = kCols / 32;

        const size_t q_b  = size_t(kRowsQ) * kNb * sizeof(g4::quant::BlockQ8_0);
        const size_t k_b  = size_t(kRowsK) * kNb * sizeof(g4::quant::BlockQ8_0);
        const size_t v_b  = size_t(kRowsV) * kNb * sizeof(g4::quant::BlockQ8_0);
        const size_t iq_b = size_t(kIdxQRows) * kCols * sizeof(uint16_t);
        const size_t ik_b = size_t(kIdxKRows) * kCols * sizeof(uint16_t);

        void *d_wq = nullptr, *d_wk = nullptr, *d_wv = nullptr, *d_wiq = nullptr, *d_wik = nullptr;
        float *d_x32 = nullptr, *d_yq = nullptr, *d_yk = nullptr, *d_yv = nullptr, *d_yiq = nullptr, *d_yik = nullptr;
        g4::quant::BlockQ8_1 *d_xq8 = nullptr;
        __half *d_xf16 = nullptr;

        CHECK_HIP(hipMalloc(&d_wq,  size_t(kLayers) * q_b));
        CHECK_HIP(hipMalloc(&d_wk,  size_t(kLayers) * k_b));
        CHECK_HIP(hipMalloc(&d_wv,  size_t(kLayers) * v_b));
        CHECK_HIP(hipMalloc(&d_wiq, size_t(kLayers) * iq_b));
        CHECK_HIP(hipMalloc(&d_wik, size_t(kLayers) * ik_b));
        CHECK_HIP(hipMalloc(&d_x32,  size_t(kMaxB) * kCols * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_xq8,  size_t(kMaxB) * kNb * sizeof(g4::quant::BlockQ8_1)));
        CHECK_HIP(hipMalloc(&d_xf16, size_t(kMaxB) * kCols * sizeof(__half)));
        CHECK_HIP(hipMalloc(&d_yq,   size_t(kMaxB) * kRowsQ * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yk,   size_t(kMaxB) * kRowsK * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yv,   size_t(kMaxB) * kRowsV * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yiq,  size_t(kMaxB) * kIdxQRows * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yik,  size_t(kMaxB) * kIdxKRows * sizeof(float)));

        CHECK_HIP(hipMemset(d_wq,  0x11, size_t(kLayers) * q_b));
        CHECK_HIP(hipMemset(d_wk,  0x11, size_t(kLayers) * k_b));
        CHECK_HIP(hipMemset(d_wv,  0x11, size_t(kLayers) * v_b));
        CHECK_HIP(hipMemset(d_wiq, 0x3C, size_t(kLayers) * iq_b));
        CHECK_HIP(hipMemset(d_wik, 0x3C, size_t(kLayers) * ik_b));
        CHECK_HIP(hipMemset(d_x32,  0x3E, size_t(kMaxB) * kCols * sizeof(float)));
        CHECK_HIP(hipMemset(d_xf16, 0x38, size_t(kMaxB) * kCols * sizeof(__half)));
        g4::quant::quant_q8_1_vec(d_x32, d_xq8, kMaxB, kCols, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<g4::quant::TensorRef> tw_q(kLayers), tw_k(kLayers), tw_v(kLayers), tw_iq(kLayers), tw_ik(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            tw_q[l]  = {static_cast<uint8_t*>(d_wq)  + size_t(l) * q_b,  g4::quant::GgmlType::Q8_0, kRowsQ,    kCols, 1, true};
            tw_k[l]  = {static_cast<uint8_t*>(d_wk)  + size_t(l) * k_b,  g4::quant::GgmlType::Q8_0, kRowsK,    kCols, 1, true};
            tw_v[l]  = {static_cast<uint8_t*>(d_wv)  + size_t(l) * v_b,  g4::quant::GgmlType::Q8_0, kRowsV,    kCols, 1, true};
            tw_iq[l] = {static_cast<uint8_t*>(d_wiq) + size_t(l) * iq_b, g4::quant::GgmlType::BF16, kIdxQRows, kCols, 1, false};
            tw_ik[l] = {static_cast<uint8_t*>(d_wik) + size_t(l) * ik_b, g4::quant::GgmlType::BF16, kIdxKRows, kCols, 1, false};
        }

        hipStream_t stream = nullptr;
        CHECK_HIP(hipStreamCreate(&stream));
        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        CHECK_HIP(hipEventCreate(&ev0));
        CHECK_HIP(hipEventCreate(&ev1));

        auto bench_5trials = [&](auto&& launch_10l) -> double {
            constexpr int kWarmup = 3;
            constexpr int kReps = 5;
            constexpr int kTrials = 5;
            for (int w = 0; w < kWarmup; ++w) launch_10l();
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<double> us(kTrials);
            for (int tr = 0; tr < kTrials; ++tr) {
                CHECK_HIP(hipEventRecord(ev0, stream));
                for (int r = 0; r < kReps; ++r) launch_10l();
                CHECK_HIP(hipEventRecord(ev1, stream));
                CHECK_HIP(hipEventSynchronize(ev1));
                float ms = 0.0f;
                CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
                us[tr] = double(ms) * 1000.0 / double(kReps);
            }
            std::sort(us.begin(), us.end());
            return us[kTrials / 2]; // median us per 10 layers
        };

        std::printf("  [15C 5-trial DRAM-cold 10L QSA QKV+idx (226 MB Row-Local SoA Q8_0 + BF16)]:\n");
        std::printf("    B  | q8_0_bf16 (us/10L) | f16_bf16 (us/10L) | delta (us/10L) | ratio\n");
        for (int B : {1, 2, 4, 8, 16}) {
            const double t_q8 = bench_5trials([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    qsa_qkv_and_idx_decode_q8_0_bf16(
                        tw_q[l], tw_k[l], tw_v[l], tw_iq[l], tw_ik[l],
                        d_x32, d_xq8, d_yq, d_yk, d_yv, d_yiq, d_yik, B, stream);
                }
            });
            const double t_f16 = bench_5trials([&]() {
                for (int l = 0; l < kLayers; ++l) {
                    qsa_qkv_and_idx_decode_f16_bf16(
                        tw_q[l], tw_k[l], tw_v[l], tw_iq[l], tw_ik[l],
                        d_x32, d_xf16, d_yq, d_yk, d_yv, d_yiq, d_yik, B, stream);
                }
            });
            std::printf("   %2d  | %17.2f  | %16.2f  | %+13.2f  | %.3fx\n",
                        B, t_q8, t_f16, t_f16 - t_q8, t_f16 / t_q8);
        }

        CHECK_HIP(hipEventDestroy(ev0));
        CHECK_HIP(hipEventDestroy(ev1));
        CHECK_HIP(hipStreamDestroy(stream));
        CHECK_HIP(hipFree(d_wq)); CHECK_HIP(hipFree(d_wk)); CHECK_HIP(hipFree(d_wv));
        CHECK_HIP(hipFree(d_wiq)); CHECK_HIP(hipFree(d_wik));
        CHECK_HIP(hipFree(d_x32)); CHECK_HIP(hipFree(d_xq8)); CHECK_HIP(hipFree(d_xf16));
        CHECK_HIP(hipFree(d_yq)); CHECK_HIP(hipFree(d_yk)); CHECK_HIP(hipFree(d_yv));
        CHECK_HIP(hipFree(d_yiq)); CHECK_HIP(hipFree(d_yik));
    }
}

// ============================================================================
// Test 16: 3D Interleaved M-RoPE (IMRoPE, sections=[11,11,10,0]) + Full
//          kv_pos vs rope_pos / pool_pos0 Separation (Prefill + Decode + Batch)
// ============================================================================

struct Pos3D {
    uint32_t t = 0;
    uint32_t h = 0;
    uint32_t w = 0;
};

void cpu_rms_norm_fp64(const float* x, const float* w, double* out, int dim, double eps = double(kQsaRmsEps)) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        ss += double(x[i]) * double(x[i]);
    }
    const double inv_rms = 1.0 / std::sqrt(ss / double(dim) + eps);
    for (int i = 0; i < dim; ++i) {
        out[i] = double(x[i]) * inv_rms * double(w[i]);
    }
}

void cpu_imrope64_3d_fp64(double* vec, int head_dim, Pos3D p) {
    (void)head_dim;
    const double base = double(kQsaRopeFreqBase);
    for (int pair = 0; pair < kQsaRopeDims / 2; ++pair) {
        const uint32_t p_sel = (pair % 3 == 1)              ? p.h
                             : (pair % 3 == 2 && pair < 30) ? p.w
                                                            : p.t;
        const double theta = double(p_sel) * std::pow(base, -2.0 * double(pair) / double(kQsaRopeDims));
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        const double x0 = vec[pair];
        const double x1 = vec[pair + kQsaRopeDims / 2];
        vec[pair]                    = x0 * c - x1 * s;
        vec[pair + kQsaRopeDims / 2] = x0 * s + x1 * c;
    }
}

void cpu_fwht256_fp64(double* vec) {
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const double u = vec[i + j];
                const double v = vec[i + j + len];
                vec[i + j]       = u + v;
                vec[i + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / 16.0;
    for (int i = 0; i < 256; ++i) vec[i] *= inv;
}

struct CpuImRope3DRef {
    int seq_len = 0;
    std::vector<Pos3D> pos3d;        // [T]
    std::vector<float> q_norm_w;     // [256]
    std::vector<float> k_norm_w;     // [256]
    std::vector<float> idx_q_norm_w; // [128]
    std::vector<float> idx_k_norm_w; // [128]

    std::vector<float> q_gate_raw;   // [T, 8192]
    std::vector<float> k_raw_in;     // [T, 512]
    std::vector<float> v_in;         // [T, 512]
    std::vector<float> idx_q_raw;    // [T, 512]
    std::vector<float> idx_k_raw;    // [T, 128]

    std::vector<double> q_prepped;     // [T, 4096]
    std::vector<double> gate_prepped;  // [T, 4096]
    std::vector<double> k_prepped;     // [T, 512]
    std::vector<double> idx_q_prepped; // [T, 512]
    std::vector<double> k_pooled_f16;  // [T/4, 128] (rounded through IEEE FP16)

    void generate(const std::vector<Pos3D>& positions, uint64_t seed) {
        pos3d = positions;
        seq_len = int(pos3d.size());
        Rng rng(seed);
        q_norm_w.resize(kQsaHeadDim);
        k_norm_w.resize(kQsaHeadDim);
        idx_q_norm_w.resize(kQsaIdxHeadDim);
        idx_k_norm_w.resize(kQsaIdxHeadDim);
        for (float& x : q_norm_w)     x = rng.uniform(0.5f, 1.5f);
        for (float& x : k_norm_w)     x = rng.uniform(0.5f, 1.5f);
        for (float& x : idx_q_norm_w) x = rng.uniform(0.5f, 1.5f);
        for (float& x : idx_k_norm_w) x = rng.uniform(0.5f, 1.5f);

        q_gate_raw.resize(size_t(seq_len) * kQsaNumHeads * 2 * kQsaHeadDim);
        k_raw_in.resize(size_t(seq_len) * kQsaNumKvHeads * kQsaHeadDim);
        v_in.resize(size_t(seq_len) * kQsaNumKvHeads * kQsaHeadDim);
        idx_q_raw.resize(size_t(seq_len) * kQsaIdxNumHeads * kQsaIdxHeadDim);
        idx_k_raw.resize(size_t(seq_len) * kQsaIdxHeadDim);

        for (float& x : q_gate_raw) x = rng.uniform(-1.0f, 1.0f);
        for (float& x : k_raw_in)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : v_in)       x = rng.uniform(-1.0f, 1.0f);
        for (float& x : idx_q_raw)  x = rng.uniform(-1.0f, 1.0f);
        for (float& x : idx_k_raw)  x = rng.uniform(-1.0f, 1.0f);

        compute_prepped();
    }

    void compute_prepped() {
        const int T = seq_len;
        q_prepped.resize(size_t(T) * kQsaNumHeads * kQsaHeadDim);
        gate_prepped.resize(size_t(T) * kQsaNumHeads * kQsaHeadDim);
        k_prepped.resize(size_t(T) * kQsaNumKvHeads * kQsaHeadDim);
        idx_q_prepped.resize(size_t(T) * kQsaIdxNumHeads * kQsaIdxHeadDim);

        for (int t = 0; t < T; ++t) {
            const Pos3D p = pos3d[size_t(t)];
            for (int h = 0; h < kQsaNumHeads; ++h) {
                const float* src = q_gate_raw.data() + (size_t(t) * kQsaNumHeads + h) * (2 * kQsaHeadDim);
                double* qd = q_prepped.data() + (size_t(t) * kQsaNumHeads + h) * kQsaHeadDim;
                double* gd = gate_prepped.data() + (size_t(t) * kQsaNumHeads + h) * kQsaHeadDim;
                cpu_rms_norm_fp64(src, q_norm_w.data(), qd, kQsaHeadDim);
                cpu_imrope64_3d_fp64(qd, kQsaHeadDim, p);
                for (int d = 0; d < kQsaHeadDim; ++d) gd[d] = double(src[kQsaHeadDim + d]);
            }
            for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
                const float* src = k_raw_in.data() + (size_t(t) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                double* kd = k_prepped.data() + (size_t(t) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                cpu_rms_norm_fp64(src, k_norm_w.data(), kd, kQsaHeadDim);
                cpu_imrope64_3d_fp64(kd, kQsaHeadDim, p);
            }
            for (int ih = 0; ih < kQsaIdxNumHeads; ++ih) {
                const float* src = idx_q_raw.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim;
                double* iqd = idx_q_prepped.data() + (size_t(t) * kQsaIdxNumHeads + ih) * kQsaIdxHeadDim;
                cpu_rms_norm_fp64(src, idx_q_norm_w.data(), iqd, kQsaIdxHeadDim);
                cpu_imrope64_3d_fp64(iqd, kQsaIdxHeadDim, p);
            }
        }

        const int n_blocks = T / kQsaCompressRatio;
        k_pooled_f16.resize(size_t(n_blocks) * kQsaIdxHeadDim);
        std::vector<float> tmp_mean(kQsaIdxHeadDim);
        std::vector<double> tmp_norm(kQsaIdxHeadDim);
        for (int b = 0; b < n_blocks; ++b) {
            for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                const double k0 = double(idx_k_raw[size_t(4 * b + 0) * kQsaIdxHeadDim + d]);
                const double k1 = double(idx_k_raw[size_t(4 * b + 1) * kQsaIdxHeadDim + d]);
                const double k2 = double(idx_k_raw[size_t(4 * b + 2) * kQsaIdxHeadDim + d]);
                const double k3 = double(idx_k_raw[size_t(4 * b + 3) * kQsaIdxHeadDim + d]);
                tmp_mean[d] = float(0.25 * (((k0 + k1) + k2) + k3));
            }
            cpu_rms_norm_fp64(tmp_mean.data(), idx_k_norm_w.data(), tmp_norm.data(), kQsaIdxHeadDim);
            // Pool rotates at the 3D (t, h, w) of its FIRST member token (kv_idx = 4 * b).
            cpu_imrope64_3d_fp64(tmp_norm.data(), kQsaIdxHeadDim, pos3d[size_t(4 * b)]);
            double* dst = k_pooled_f16.data() + size_t(b) * kQsaIdxHeadDim;
            for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                dst[d] = double(f32_round_f16(float(tmp_norm[d])));
            }
        }
    }

    std::vector<float> cpu_indexer_scores_at(int kv_pos) const {
        const int n_vis = (kv_pos + 1) / kQsaCompressRatio;
        std::vector<float> scores(size_t(n_vis), 0.0f);
        const double* iq = idx_q_prepped.data() + size_t(kv_pos) * kQsaIdxNumHeads * kQsaIdxHeadDim;
        for (int b = 0; b < n_vis; ++b) {
            const double* kp = k_pooled_f16.data() + size_t(b) * kQsaIdxHeadDim;
            double sc = 0.0;
            for (int h = 0; h < kQsaIdxNumHeads; ++h) {
                double dot = 0.0;
                for (int d = 0; d < kQsaIdxHeadDim; ++d) {
                    dot += iq[h * kQsaIdxHeadDim + d] * kp[d];
                }
                if (dot > 0.0) {
                    sc += dot * double(kQsaInvSqrtIdxDim);
                }
            }
            scores[size_t(b)] = float(sc);
        }
        return scores;
    }

    std::vector<int32_t> cpu_top512_at(int kv_pos) const {
        const int n_vis = (kv_pos + 1) / kQsaCompressRatio;
        if (n_vis <= kQsaTopKBlocks) {
            std::vector<int32_t> all(static_cast<size_t>(n_vis));
            std::iota(all.begin(), all.end(), 0);
            return all;
        }
        const auto scores = cpu_indexer_scores_at(kv_pos);
        std::vector<int32_t> idx(static_cast<size_t>(n_vis));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + kQsaTopKBlocks, idx.end(),
                          [&](int32_t a, int32_t b) {
                              if (scores[size_t(a)] != scores[size_t(b)]) {
                                  return scores[size_t(a)] > scores[size_t(b)];
                              }
                              return a < b;
                          });
        idx.resize(kQsaTopKBlocks);
        return idx;
    }

    std::vector<float> cpu_qsa_attn_at(int kv_pos, KvFormat k_fmt, KvFormat v_fmt, bool hadamard = false) const {
        const int seq = kv_pos + 1;
        const int n_vis = seq / kQsaCompressRatio;
        const int n_tail = seq % kQsaCompressRatio;

        std::vector<int> attended;
        if (n_vis <= kQsaTopKBlocks) {
            attended.resize(size_t(seq));
            std::iota(attended.begin(), attended.end(), 0);
        } else {
            const auto sel = cpu_top512_at(kv_pos);
            attended.reserve(sel.size() * 4 + size_t(n_tail));
            for (int32_t b : sel) {
                for (int r = 0; r < 4; ++r) attended.push_back(4 * b + r);
            }
            for (int r = 0; r < n_tail; ++r) attended.push_back(4 * n_vis + r);
        }

        std::vector<float> out(kQsaNumHeads * kQsaHeadDim, 0.0f);
        const double* q_row = q_prepped.data() + size_t(kv_pos) * kQsaNumHeads * kQsaHeadDim;
        const double* g_row = gate_prepped.data() + size_t(kv_pos) * kQsaNumHeads * kQsaHeadDim;

        for (int kh = 0; kh < kQsaNumKvHeads; ++kh) {
            std::vector<float> k_att(attended.size() * kQsaHeadDim);
            std::vector<float> v_att(attended.size() * kQsaHeadDim);
            for (size_t i = 0; i < attended.size(); ++i) {
                const int p = attended[i];
                double kt[kQsaHeadDim], vt[kQsaHeadDim];
                const double* ksrc = k_prepped.data() + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                const float*  vsrc = v_in.data()      + (size_t(p) * kQsaNumKvHeads + kh) * kQsaHeadDim;
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    kt[d] = ksrc[d];
                    vt[d] = double(vsrc[d]);
                }
                if (hadamard) {
                    cpu_fwht256_fp64(kt);
                    cpu_fwht256_fp64(vt);
                }
                float kf[kQsaHeadDim], vf[kQsaHeadDim];
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    kf[d] = float(kt[d]);
                    vf[d] = float(vt[d]);
                }
                cpu_quant_roundtrip_d256(kf, k_att.data() + i * kQsaHeadDim, k_fmt);
                cpu_quant_roundtrip_d256(vf, v_att.data() + i * kQsaHeadDim, v_fmt);
            }

            for (int g = 0; g < kQsaGqaRatio; ++g) {
                const int qh = kh * kQsaGqaRatio + g;
                double qt[kQsaHeadDim];
                const double* qh_ptr = q_row + size_t(qh) * kQsaHeadDim;
                const double* gh_ptr = g_row + size_t(qh) * kQsaHeadDim;
                for (int d = 0; d < kQsaHeadDim; ++d) qt[d] = qh_ptr[d];
                if (hadamard) cpu_fwht256_fp64(qt);

                std::vector<double> logits(attended.size());
                double m = -1e300;
                for (size_t i = 0; i < attended.size(); ++i) {
                    double dot = 0.0;
                    const float* kp = k_att.data() + i * kQsaHeadDim;
                    for (int d = 0; d < kQsaHeadDim; ++d) dot += qt[d] * double(kp[d]);
                    logits[i] = dot * double(kQsaAttnScale);
                    if (logits[i] > m) m = logits[i];
                }
                double l = 0.0;
                double acc[kQsaHeadDim] = {};
                for (size_t i = 0; i < attended.size(); ++i) {
                    const double p = std::exp(logits[i] - m);
                    l += p;
                    const float* vp = v_att.data() + i * kQsaHeadDim;
                    for (int d = 0; d < kQsaHeadDim; ++d) acc[d] += p * double(vp[d]);
                }
                for (int d = 0; d < kQsaHeadDim; ++d) acc[d] /= l;
                if (hadamard) cpu_fwht256_fp64(acc);

                float* oh = out.data() + size_t(qh) * kQsaHeadDim;
                for (int d = 0; d < kQsaHeadDim; ++d) {
                    const double sig = 1.0 / (1.0 + std::exp(-gh_ptr[d]));
                    oh[d] = float(acc[d] * sig);
                }
            }
        }
        return out;
    }
};

void test_imrope_3d_and_kv_rope_separation() {
    std::printf("[Test 16] 3D IMRoPE ([11,11,10,0]) + Full kv_pos vs rope_pos / pool_pos0 Separation...\n");

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    auto pack_thw = [](const std::vector<Pos3D>& pts, uint32_t begin, uint32_t count) {
        std::vector<uint32_t> out(size_t(count) * 3u);
        for (uint32_t i = 0; i < count; ++i) {
            const Pos3D& p = pts[size_t(begin + i)];
            out[size_t(i) * 3u + 0u] = p.t;
            out[size_t(i) * 3u + 1u] = p.h;
            out[size_t(i) * 3u + 2u] = p.w;
        }
        return out;
    };
    auto pack_pool_thw = [](const std::vector<Pos3D>& pts, uint32_t start_pos, uint32_t tokens) {
        const uint32_t b_begin = start_pos >> 2;
        const uint32_t b_end   = (start_pos + tokens) >> 2;
        const uint32_t n_new   = (b_end > b_begin) ? (b_end - b_begin) : 0u;
        std::vector<uint32_t> out(size_t(n_new) * 3u);
        for (uint32_t bid = 0; bid < n_new; ++bid) {
            const uint32_t p0 = (b_begin + bid) << 2;
            const Pos3D& p = pts[size_t(p0)];
            out[size_t(bid) * 3u + 0u] = p.t;
            out[size_t(bid) * 3u + 1u] = p.h;
            out[size_t(bid) * 3u + 2u] = p.w;
        }
        return out;
    };
    auto read_f16_vec = [](const uint16_t* d_ptr, size_t n) {
        std::vector<uint16_t> h_u16(n);
        CHECK_HIP(hipMemcpy(h_u16.data(), d_ptr, n * sizeof(uint16_t), hipMemcpyDeviceToHost));
        std::vector<float> h_f32(n);
        for (size_t i = 0; i < n; ++i) h_f32[i] = f16_bits_to_f32(h_u16[i]);
        return h_f32;
    };

    // ------------------------------------------------------------------------
    // 16A. 1D t == h == w Bit-Exact (0.00e+00) Parity vs Legacy Text-Only
    //      Prefill (cross-chunk), Single Decode (short/mid/sparse), Batch Decode (B=2)
    // ------------------------------------------------------------------------
    {
        struct Mode { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; };
        const Mode modes[] = {
            {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none},
            {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard},
        };

        // Prefill bit-exact check (T=17 split as [0..6] + [7..16])
        constexpr uint32_t T = 17u;
        std::vector<Pos3D> pos1d(T);
        for (uint32_t i = 0; i < T; ++i) pos1d[i] = {i, i, i};
        CpuImRope3DRef ref;
        ref.generate(pos1d, 16001ULL);

        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qo_a = nullptr, *d_go_a = nullptr, *d_iqo_a = nullptr;
        float *d_qo_b = nullptr, *d_go_b = nullptr, *d_iqo_b = nullptr;
        uint32_t *d_pos_thw = nullptr, *d_pool_thw = nullptr;
        CHECK_HIP(hipMalloc(&d_qg, ref.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,  ref.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,  ref.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq, ref.idx_q_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik, ref.idx_k_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw,  kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw,  kQsaHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, kQsaIdxHeadDim * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qo_a,  size_t(T) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_go_a,  size_t(T) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqo_a, size_t(T) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qo_b,  size_t(T) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_go_b,  size_t(T) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqo_b, size_t(T) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos_thw,  size_t(T) * 3u * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pool_thw, size_t(T) * 3u * sizeof(uint32_t)));

        CHECK_HIP(hipMemcpy(d_qg,  ref.q_gate_raw.data(),   ref.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   ref.k_raw_in.data(),     ref.k_raw_in.size() * sizeof(float),   hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   ref.v_in.data(),         ref.v_in.size() * sizeof(float),       hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  ref.idx_q_raw.data(),    ref.idx_q_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  ref.idx_k_raw.data(),    ref.idx_k_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,  ref.q_norm_w.data(),     kQsaHeadDim * sizeof(float),           hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref.k_norm_w.data(),     kQsaHeadDim * sizeof(float),           hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref.idx_q_norm_w.data(), kQsaIdxHeadDim * sizeof(float),        hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref.idx_k_norm_w.data(), kQsaIdxHeadDim * sizeof(float),        hipMemcpyHostToDevice));

        for (const auto& m : modes) {
            const size_t ck_bytes = size_t(T) * kv_token_bytes(m.kf, kQsaNumKvHeads, kQsaHeadDim);
            const size_t cv_bytes = size_t(T) * kv_token_bytes(m.vf, kQsaNumKvHeads, kQsaHeadDim);
            const size_t kp_bytes = size_t(T / 4) * kQsaIdxHeadDim * sizeof(uint16_t);
            void *d_ck_a = nullptr, *d_cv_a = nullptr, *d_ck_b = nullptr, *d_cv_b = nullptr;
            uint16_t *d_kp_a = nullptr, *d_kp_b = nullptr;
            float *d_tl_a = nullptr, *d_tl_b = nullptr;
            CHECK_HIP(hipMalloc(&d_ck_a, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_a, cv_bytes));
            CHECK_HIP(hipMalloc(&d_ck_b, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_b, cv_bytes));
            CHECK_HIP(hipMalloc(&d_kp_a, kp_bytes)); CHECK_HIP(hipMalloc(&d_kp_b, kp_bytes));
            CHECK_HIP(hipMalloc(&d_tl_a, qsa_idx_tail_bytes()));
            CHECK_HIP(hipMalloc(&d_tl_b, qsa_idx_tail_bytes()));
            CHECK_HIP(hipMemset(d_tl_a, 0, qsa_idx_tail_bytes()));
            CHECK_HIP(hipMemset(d_tl_b, 0, qsa_idx_tail_bytes()));

            QsaKvCacheView kv_a{d_ck_a, d_cv_a, m.kf, m.vf, nullptr, 0, 0, T, m.xf};
            QsaKvCacheView kv_b{d_ck_b, d_cv_b, m.kf, m.vf, nullptr, 0, 0, T, m.xf};
            QsaIndexerCacheView ic_a{d_kp_a, d_tl_a, nullptr, nullptr, 0, 0, T / 4};
            QsaIndexerCacheView ic_b{d_kp_b, d_tl_b, nullptr, nullptr, 0, 0, T / 4};

            const uint32_t chunks[2][2] = {{0u, 7u}, {7u, 10u}};
            for (const auto& ch : chunks) {
                const uint32_t sp = ch[0], nt = ch[1];
                // Legacy nullptr path
                qsa_qkv_prep_and_store_prefill(
                    d_qg + size_t(sp) * 8192, d_k + size_t(sp) * 512, d_v + size_t(sp) * 512,
                    d_qw, d_kw, d_qo_a + size_t(sp) * 4096, d_go_a + size_t(sp) * 4096, kv_a,
                    d_iq + size_t(sp) * 512, d_ik + size_t(sp) * 128, d_iqw, d_ikw,
                    d_iqo_a + size_t(sp) * 512, &ic_a, sp, int(nt), stream);

                // Explicit 1D (p, p, p) path
                const auto h_pt = pack_thw(pos1d, sp, nt);
                const auto h_pl = pack_pool_thw(pos1d, sp, nt);
                CHECK_HIP(hipMemcpyAsync(d_pos_thw, h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                if (!h_pl.empty()) {
                    CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl.data(), h_pl.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                }
                qsa_qkv_prep_and_store_prefill(
                    d_qg + size_t(sp) * 8192, d_k + size_t(sp) * 512, d_v + size_t(sp) * 512,
                    d_qw, d_kw, d_qo_b + size_t(sp) * 4096, d_go_b + size_t(sp) * 4096, kv_b,
                    d_iq + size_t(sp) * 512, d_ik + size_t(sp) * 128, d_iqw, d_ikw,
                    d_iqo_b + size_t(sp) * 512, &ic_b, sp, int(nt), stream,
                    d_pos_thw, h_pl.empty() ? nullptr : d_pool_thw);
            }
            CHECK_HIP(hipStreamSynchronize(stream));

            auto check_bit_exact = [](const void* da, const void* db, size_t nbytes, const char* what) {
                std::vector<uint8_t> ha(nbytes), hb(nbytes);
                CHECK_HIP(hipMemcpy(ha.data(), da, nbytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hb.data(), db, nbytes, hipMemcpyDeviceToHost));
                CHECK_TRUE(std::memcmp(ha.data(), hb.data(), nbytes) == 0,
                           "Test 16A 1D bit-exact mismatch in %s", what);
            };
            check_bit_exact(d_qo_a,  d_qo_b,  size_t(T) * 4096 * sizeof(float), "prefill q_out");
            check_bit_exact(d_go_a,  d_go_b,  size_t(T) * 4096 * sizeof(float), "prefill gate_out");
            check_bit_exact(d_iqo_a, d_iqo_b, size_t(T) * 512  * sizeof(float), "prefill idx_q_out");
            check_bit_exact(d_ck_a,  d_ck_b,  ck_bytes,                         "prefill cache_k");
            check_bit_exact(d_cv_a,  d_cv_b,  cv_bytes,                         "prefill cache_v");
            check_bit_exact(d_kp_a,  d_kp_b,  kp_bytes,                         "prefill k_pooled");
            check_bit_exact(d_tl_a,  d_tl_b,  qsa_idx_tail_bytes(),             "prefill tail_k_raw");

            CHECK_HIP(hipFree(d_ck_a)); CHECK_HIP(hipFree(d_cv_a));
            CHECK_HIP(hipFree(d_ck_b)); CHECK_HIP(hipFree(d_cv_b));
            CHECK_HIP(hipFree(d_kp_a)); CHECK_HIP(hipFree(d_kp_b));
            CHECK_HIP(hipFree(d_tl_a)); CHECK_HIP(hipFree(d_tl_b));
        }

        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw));
        CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qo_a)); CHECK_HIP(hipFree(d_go_a)); CHECK_HIP(hipFree(d_iqo_a));
        CHECK_HIP(hipFree(d_qo_b)); CHECK_HIP(hipFree(d_go_b)); CHECK_HIP(hipFree(d_iqo_b));
        CHECK_HIP(hipFree(d_pos_thw)); CHECK_HIP(hipFree(d_pool_thw));
        std::printf("  PASS [16A prefill 1D t==h==w vs nullptr (f16 none + K8V4 hadamard, cross-chunk)]: 0.00e+00 bit-exact!\n");
    }

    // 16A (cont.): Single decode (short/mid/sparse) + Batch decode (B=2) 1D bit-exact parity
    {
        constexpr uint32_t kPagesPerSess = 33u; // 2112 tokens
        constexpr uint32_t kNumSess = 2u;
        constexpr uint32_t kTotalPages = kPagesPerSess * kNumSess;
        constexpr uint32_t kMaxBlocks = (kPagesPerSess * kKvPageTokens) >> 2; // 528 > 512!

        std::vector<int32_t> h_pt(kTotalPages);
        for (uint32_t i = 0; i < kTotalPages; ++i) h_pt[i] = int32_t((i * 17u + 5u) % kTotalPages);
        int32_t* d_pt = nullptr;
        CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

        Rng rng(16002ULL);
        std::vector<float> h_qw(256), h_kw(256), h_iqw(128), h_ikw(128);
        std::vector<float> h_qg(2 * 8192), h_k(2 * 512), h_v(2 * 512), h_iq(2 * 512), h_ik(2 * 128);
        std::vector<float> h_tl(2 * 3 * 128);
        for (float& x : h_qw)  x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_kw)  x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_iqw) x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_ikw) x = rng.uniform(0.5f, 1.5f);
        for (float& x : h_qg)  x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_k)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_v)   x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_iq)  x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_ik)  x = rng.uniform(-1.0f, 1.0f);
        for (float& x : h_tl)  x = rng.uniform(-1.0f, 1.0f);

        std::vector<uint16_t> h_kp(size_t(kTotalPages) * kQsaBlocksPerKvPage * kQsaIdxHeadDim);
        for (uint16_t& x : h_kp) x = f32_to_f16_bits(rng.uniform(-0.5f, 0.5f));

        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_out_a = nullptr, *d_out_b = nullptr;
        uint32_t *d_pos = nullptr, *d_rope = nullptr, *d_pool = nullptr, *d_sids = nullptr;
        CHECK_HIP(hipMalloc(&d_qw, 256 * sizeof(float))); CHECK_HIP(hipMalloc(&d_kw, 256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float))); CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qg, h_qg.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,  h_k.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,  h_v.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq, h_iq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik, h_ik.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_a, 2 * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_b, 2 * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos,  2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_rope, 2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pool, 6 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sids, 2 * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_qw,  h_qw.data(),  h_qw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  h_kw.data(),  h_kw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, h_iqw.data(), h_iqw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, h_ikw.data(), h_ikw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qg,  h_qg.data(),  h_qg.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   h_k.data(),   h_k.size() * sizeof(float),   hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   h_v.data(),   h_v.size() * sizeof(float),   hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  h_iq.data(),  h_iq.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  h_ik.data(),  h_ik.size() * sizeof(float),  hipMemcpyHostToDevice));

        const size_t dec_ws_bytes = qsa_decode_workspace_bytes(kMaxBlocks, 16);
        const size_t bdec_ws_bytes = qsa_batch_decode_workspace_bytes(2, kMaxBlocks);
        void *d_ws_a = nullptr, *d_ws_b = nullptr, *d_bws_a = nullptr, *d_bws_b = nullptr;
        CHECK_HIP(hipMalloc(&d_ws_a, dec_ws_bytes)); CHECK_HIP(hipMalloc(&d_ws_b, dec_ws_bytes));
        CHECK_HIP(hipMalloc(&d_bws_a, bdec_ws_bytes)); CHECK_HIP(hipMalloc(&d_bws_b, bdec_ws_bytes));

        struct Mode { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; };
        const Mode modes[] = {
            {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none},
            {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard},
        };
        for (const auto& m : modes) {
            const size_t ck_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.kf);
            const size_t cv_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.vf);
            const size_t kp_bytes = h_kp.size() * sizeof(uint16_t);
            const size_t tl_bytes = h_tl.size() * sizeof(float);
            void *d_ck_a = nullptr, *d_cv_a = nullptr, *d_ck_b = nullptr, *d_cv_b = nullptr;
            uint16_t *d_kp_a = nullptr, *d_kp_b = nullptr;
            float *d_tl_a = nullptr, *d_tl_b = nullptr;
            CHECK_HIP(hipMalloc(&d_ck_a, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_a, cv_bytes));
            CHECK_HIP(hipMalloc(&d_ck_b, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv_b, cv_bytes));
            CHECK_HIP(hipMalloc(&d_kp_a, kp_bytes)); CHECK_HIP(hipMalloc(&d_kp_b, kp_bytes));
            CHECK_HIP(hipMalloc(&d_tl_a, tl_bytes)); CHECK_HIP(hipMalloc(&d_tl_b, tl_bytes));
            CHECK_HIP(hipMemset(d_ck_a, 0x2A, ck_bytes)); CHECK_HIP(hipMemset(d_cv_a, 0x2B, cv_bytes));
            CHECK_HIP(hipMemset(d_ck_b, 0x2A, ck_bytes)); CHECK_HIP(hipMemset(d_cv_b, 0x2B, cv_bytes));
            CHECK_HIP(hipMemcpy(d_kp_a, h_kp.data(), kp_bytes, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_kp_b, h_kp.data(), kp_bytes, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_tl_a, h_tl.data(), tl_bytes, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_tl_b, h_tl.data(), tl_bytes, hipMemcpyHostToDevice));
            qsa_decode_workspace_init(d_ws_a, dec_ws_bytes, kMaxBlocks, 16, stream);
            qsa_decode_workspace_init(d_ws_b, dec_ws_bytes, kMaxBlocks, 16, stream);

            QsaKvCacheView kv_a{d_ck_a, d_cv_a, m.kf, m.vf, d_pt, kPagesPerSess, 0u, 0u, m.xf};
            QsaKvCacheView kv_b{d_ck_b, d_cv_b, m.kf, m.vf, d_pt, kPagesPerSess, 0u, 0u, m.xf};
            QsaIndexerCacheView ic_a{d_kp_a, d_tl_a, nullptr, d_pt, kPagesPerSess, 0u, 0u};
            QsaIndexerCacheView ic_b{d_kp_b, d_tl_b, nullptr, d_pt, kPagesPerSess, 0u, 0u};

            // Single decode across short (3, 255), mid dense (259), sparse (2051)
            for (uint32_t pos : {3u, 255u, 259u, 2051u}) {
                const uint32_t p0 = pos & ~3u;
                const uint32_t pool_thw[3] = {p0, p0, p0};
                CHECK_HIP(hipMemcpyAsync(d_pos,  &pos,     sizeof(uint32_t),     hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_rope, &pos,     sizeof(uint32_t),     hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_pool, pool_thw, 3 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                qsa_prep_select_and_attn_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, kv_a, d_iq, d_ik, d_iqw, d_ikw, ic_a,
                    d_pos, kMaxBlocks, d_out_a, d_ws_a, dec_ws_bytes, 16, stream);
                qsa_prep_select_and_attn_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, kv_b, d_iq, d_ik, d_iqw, d_ikw, ic_b,
                    d_pos, kMaxBlocks, d_out_b, d_ws_b, dec_ws_bytes, 16, stream,
                    nullptr, nullptr, d_rope, d_pool);
                CHECK_HIP(hipStreamSynchronize(stream));
                std::vector<float> ha(4096), hb(4096);
                CHECK_HIP(hipMemcpy(ha.data(), d_out_a, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hb.data(), d_out_b, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const float diff = compare_vecs(ha.data(), hb.data(), 4096).max_abs;
                CHECK_TRUE(std::memcmp(ha.data(), hb.data(), 4096 * sizeof(float)) == 0,
                           "Test 16A single decode %s pos=%u not bit-exact (diff=%.3e)", m.name, pos, double(diff));
            }
            // Verify k_pooled bit-exact after all 4 decode steps
            {
                std::vector<uint16_t> ha(h_kp.size()), hb(h_kp.size());
                CHECK_HIP(hipMemcpy(ha.data(), d_kp_a, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hb.data(), d_kp_b, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_TRUE(ha == hb, "Test 16A single decode %s k_pooled mismatch", m.name);
            }

            // Batch decode (B=2): sid={1, 0}, pos={27, 2051}
            const uint32_t sids[2] = {1u, 0u};
            const uint32_t bpos[2] = {27u, 2051u};
            const uint32_t bpool[6] = {24u, 24u, 24u, 2048u, 2048u, 2048u};
            CHECK_HIP(hipMemcpyAsync(d_sids, sids,  2 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_pos,  bpos,  2 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_rope, bpos,  2 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_pool, bpool, 6 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
            qsa_prep_select_and_attn_decode_batch_sessions(
                d_qg, d_k, d_v, d_qw, d_kw, kv_a, d_iq, d_ik, d_iqw, d_ikw, ic_a,
                size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim, d_sids, d_pos, kMaxBlocks, 2,
                d_out_a, d_bws_a, bdec_ws_bytes, stream);
            qsa_prep_select_and_attn_decode_batch_sessions(
                d_qg, d_k, d_v, d_qw, d_kw, kv_b, d_iq, d_ik, d_iqw, d_ikw, ic_b,
                size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim, d_sids, d_pos, kMaxBlocks, 2,
                d_out_b, d_bws_b, bdec_ws_bytes, stream, nullptr, nullptr, d_rope, d_pool);
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<float> ha(2 * 4096), hb(2 * 4096);
            CHECK_HIP(hipMemcpy(ha.data(), d_out_a, 2 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hb.data(), d_out_b, 2 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_TRUE(std::memcmp(ha.data(), hb.data(), 2 * 4096 * sizeof(float)) == 0,
                       "Test 16A batch decode %s not bit-exact", m.name);

            CHECK_HIP(hipFree(d_ck_a)); CHECK_HIP(hipFree(d_cv_a));
            CHECK_HIP(hipFree(d_ck_b)); CHECK_HIP(hipFree(d_cv_b));
            CHECK_HIP(hipFree(d_kp_a)); CHECK_HIP(hipFree(d_kp_b));
            CHECK_HIP(hipFree(d_tl_a)); CHECK_HIP(hipFree(d_tl_b));
        }
        CHECK_HIP(hipFree(d_pt));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_out_a)); CHECK_HIP(hipFree(d_out_b));
        CHECK_HIP(hipFree(d_pos)); CHECK_HIP(hipFree(d_rope)); CHECK_HIP(hipFree(d_pool)); CHECK_HIP(hipFree(d_sids));
        CHECK_HIP(hipFree(d_ws_a)); CHECK_HIP(hipFree(d_ws_b));
        CHECK_HIP(hipFree(d_bws_a)); CHECK_HIP(hipFree(d_bws_b));
        std::printf("  PASS [16A decode single (3,255,259,2051) + batch B=2 1D vs nullptr]: 0.00e+00 bit-exact!\n");
    }

    // ------------------------------------------------------------------------
    // 16B & 16C-1: 2D Image Prefill (nx=6, ny=4 = 24 tokens starting at kv_pos=3,
    //              rope_pos=3, split across misaligned chunks + 4-tok pool boundaries!)
    //              + Post-Image Decode at kv_pos=27 (completes_blk=true, pool0=(3,6,3),
    //              rope_pos=10) across single (direct + fused + HIP-Graph + BMS) & B=2 mixed!
    // ------------------------------------------------------------------------
    {
        // Build 28-token sequence:
        //   kv 0..2  : 3 prefix text tokens (0,0,0), (1,1,1), (2,2,2)
        //   kv 3..26 : 24 image tokens (nx=6, ny=4) at rope_pos=3 -> t=3, h=3+y (y in 0..3), w=3+x (x in 0..5)
        //              Explicitly set kv_pos=24 (first member of blk=6) to (t=3, h=6, w=3) per spec!
        //   kv 27    : post-image decode text token at rope_pos = 3 + max(6,4) + 1 = 10 -> (10,10,10)
        constexpr uint32_t kPrefixToks = 27u;
        constexpr uint32_t kTotalToks  = 28u;
        std::vector<Pos3D> img_pos(kTotalToks);
        img_pos[0] = {0u, 0u, 0u};
        img_pos[1] = {1u, 1u, 1u};
        img_pos[2] = {2u, 2u, 2u};
        for (uint32_t y = 0; y < 4u; ++y) {
            for (uint32_t x = 0; x < 6u; ++x) {
                const uint32_t kv = 3u + y * 6u + x;
                img_pos[kv] = {3u, 3u + y, 3u + x};
            }
        }
        // Make kv_pos=24 explicitly (t=3, h=6, w=3) so blk=6 first member has distinct t!=h!=w and matches spec!
        img_pos[24] = {3u, 6u, 3u};
        img_pos[27] = {10u, 10u, 10u};

        CpuImRope3DRef ref_img;
        ref_img.generate(img_pos, 16003ULL);

        // Also build a pure 1D text session of the same length 28 for B=2 mixed-batch testing!
        std::vector<Pos3D> txt_pos(kTotalToks);
        for (uint32_t i = 0; i < kTotalToks; ++i) txt_pos[i] = {i, i, i};
        CpuImRope3DRef ref_txt;
        ref_txt.generate(txt_pos, 16004ULL);
        // Share norm weights with ref_img (same model layer!)
        ref_txt.q_norm_w     = ref_img.q_norm_w;
        ref_txt.k_norm_w     = ref_img.k_norm_w;
        ref_txt.idx_q_norm_w = ref_img.idx_q_norm_w;
        ref_txt.idx_k_norm_w = ref_img.idx_k_norm_w;
        ref_txt.compute_prepped();

        // 16B-1: Exact FP32 KV + Q + K + idx_q + k_pooled + attention across 3 misaligned chunks:
        //   Chunk 0: [0, 3)   (text prefix, 0 blocks completed, tail=[0,1,2])
        //   Chunk 1: [3, 14)  (11 image tokens; completes blk 0 cross-chunk [0..3], blk 1 [4..7], blk 2 [8..11], tail=[12,13])
        //   Chunk 2: [14, 27) (13 image tokens; completes blk 3 cross-chunk [12..15], blk 4 [16..19], blk 5 [20..23], tail=[24,25,26])
        {
            float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
            float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
            float *d_qo = nullptr, *d_go = nullptr, *d_iqo = nullptr, *d_out = nullptr;
            float *d_ck = nullptr, *d_cv = nullptr, *d_tl = nullptr;
            uint16_t* d_kp = nullptr;
            uint32_t *d_pos_thw = nullptr, *d_pool_thw = nullptr;

            CHECK_HIP(hipMalloc(&d_qg,  ref_img.q_gate_raw.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_k,   ref_img.k_raw_in.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_v,   ref_img.v_in.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iq,  ref_img.idx_q_raw.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ik,  ref_img.idx_k_raw.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_qw,  256 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_kw,  256 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_qo,  size_t(kTotalToks) * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_go,  size_t(kTotalToks) * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iqo, size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_out, size_t(kTotalToks) * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ck,  size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_cv,  size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_kp,  size_t(kTotalToks / 4) * 128 * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&d_tl,  qsa_idx_tail_bytes()));
            CHECK_HIP(hipMalloc(&d_pos_thw,  size_t(kTotalToks) * 3u * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_pool_thw, size_t(kTotalToks) * 3u * sizeof(uint32_t)));
            CHECK_HIP(hipMemset(d_tl, 0, qsa_idx_tail_bytes()));

            CHECK_HIP(hipMemcpy(d_qg,  ref_img.q_gate_raw.data(),   ref_img.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_k,   ref_img.k_raw_in.data(),     ref_img.k_raw_in.size() * sizeof(float),   hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_v,   ref_img.v_in.data(),         ref_img.v_in.size() * sizeof(float),       hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_iq,  ref_img.idx_q_raw.data(),    ref_img.idx_q_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ik,  ref_img.idx_k_raw.data(),    ref_img.idx_k_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_qw,  ref_img.q_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_kw,  ref_img.k_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_iqw, ref_img.idx_q_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ikw, ref_img.idx_k_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

            QsaKvCacheView kv{d_ck, d_cv, KvFormat::f32, KvFormat::f32, nullptr, 0, 0, kTotalToks};
            QsaIndexerCacheView ic{d_kp, d_tl, nullptr, nullptr, 0, 0, kTotalToks / 4};

            const uint32_t chunks[3][2] = {{0u, 3u}, {3u, 11u}, {14u, 13u}};
            for (const auto& ch : chunks) {
                const uint32_t sp = ch[0], nt = ch[1];
                const auto h_pt = pack_thw(img_pos, sp, nt);
                const auto h_pl = pack_pool_thw(img_pos, sp, nt);
                CHECK_HIP(hipMemcpyAsync(d_pos_thw, h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                if (!h_pl.empty()) {
                    CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl.data(), h_pl.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                }
                qsa_qkv_prep_and_store_prefill(
                    d_qg + size_t(sp) * 8192, d_k + size_t(sp) * 512, d_v + size_t(sp) * 512,
                    d_qw, d_kw, d_qo + size_t(sp) * 4096, d_go + size_t(sp) * 4096, kv,
                    d_iq + size_t(sp) * 512, d_ik + size_t(sp) * 128, d_iqw, d_ikw,
                    d_iqo + size_t(sp) * 512, &ic, sp, int(nt), stream,
                    d_pos_thw, h_pl.empty() ? nullptr : d_pool_thw);
                qsa_prefill_attn(
                    d_qo + size_t(sp) * 4096, d_go + size_t(sp) * 4096, d_iqo + size_t(sp) * 512,
                    kv, ic, sp, int(nt), d_out + size_t(sp) * 4096, nullptr, 0, stream);
            }
            CHECK_HIP(hipStreamSynchronize(stream));

            auto cmp_d = [](const float* gpu, const double* cpu, size_t n) {
                double m = 0.0;
                for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(double(gpu[i]) - cpu[i]));
                return float(m);
            };
            std::vector<float> h_qo(size_t(kPrefixToks) * 4096), h_ck(size_t(kPrefixToks) * 512);
            std::vector<float> h_iqo(size_t(kPrefixToks) * 512), h_out(size_t(kPrefixToks) * 4096);
            CHECK_HIP(hipMemcpy(h_qo.data(),  d_qo,  h_qo.size() * sizeof(float),  hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_ck.data(),  d_ck,  h_ck.size() * sizeof(float),  hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_iqo.data(), d_iqo, h_iqo.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
            const auto h_kp = read_f16_vec(d_kp, 6u * 128u);

            const float eq  = cmp_d(h_qo.data(),  ref_img.q_prepped.data(),     h_qo.size());
            const float ek  = cmp_d(h_ck.data(),  ref_img.k_prepped.data(),     h_ck.size());
            const float eiq = cmp_d(h_iqo.data(), ref_img.idx_q_prepped.data(), h_iqo.size());
            const float ekp = cmp_d(h_kp.data(),  ref_img.k_pooled_f16.data(),  h_kp.size());
            float eattn = 0.0f;
            for (uint32_t t = 0; t < kPrefixToks; ++t) {
                const auto cpu_o = ref_img.cpu_qsa_attn_at(int(t), KvFormat::f32, KvFormat::f32);
                eattn = std::max(eattn, compare_vecs(h_out.data() + size_t(t) * 4096, cpu_o.data(), 4096).max_abs);
            }
            CHECK_TRUE(eq < 2e-5f && ek < 2e-5f && eiq < 2e-5f && ekp < 2e-3f && eattn < 2e-5f,
                       "Test 16B 2D prefill err: Q=%.3e K=%.3e idx_q=%.3e k_pooled=%.3e attn=%.3e",
                       double(eq), double(ek), double(eiq), double(ekp), double(eattn));
            std::printf("  PASS [16B 2D image prefill nx=6,ny=4 misaligned 3-chunk]: Q=%.2e K=%.2e idx_q=%.2e k_pooled=%.2e attn=%.2e\n",
                        double(eq), double(ek), double(eiq), double(ekp), double(eattn));

            // 16C-1a: Direct qsa_qkv_prep_and_store_decode + qsa_decode_select_and_attn at kv_pos=27, rope_pos=10, pool0=(3,6,3)
            {
                const uint32_t kv_p = 27u, rp_p = 10u;
                const uint32_t pool0[3] = {3u, 6u, 3u};
                uint32_t *d_dp = nullptr, *d_rp = nullptr, *d_p0 = nullptr;
                CHECK_HIP(hipMalloc(&d_dp, sizeof(uint32_t)));
                CHECK_HIP(hipMalloc(&d_rp, sizeof(uint32_t)));
                CHECK_HIP(hipMalloc(&d_p0, 3 * sizeof(uint32_t)));
                CHECK_HIP(hipMemcpy(d_dp, &kv_p, sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_rp, &rp_p, sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_p0, pool0, 3 * sizeof(uint32_t), hipMemcpyHostToDevice));

                const size_t ws_b = qsa_decode_workspace_bytes(16u, 16);
                void* d_ws = nullptr;
                CHECK_HIP(hipMalloc(&d_ws, ws_b));

                qsa_qkv_prep_and_store_decode(
                    d_qg + 27u * 8192, d_k + 27u * 512, d_v + 27u * 512,
                    d_qw, d_kw, d_qo + 27u * 4096, d_go + 27u * 4096, kv,
                    d_iq + 27u * 512, d_ik + 27u * 128, d_iqw, d_ikw,
                    d_iqo + 27u * 512, &ic, d_dp, stream, d_rp, d_p0);
                qsa_decode_select_and_attn(
                    d_qo + 27u * 4096, d_go + 27u * 4096, d_iqo + 27u * 512,
                    kv, ic, d_dp, 16u, d_out + 27u * 4096, d_ws, ws_b, 16, stream);
                CHECK_HIP(hipStreamSynchronize(stream));

                std::vector<float> hq27(4096), hk27(512), hiq27(512), ho27(4096);
                CHECK_HIP(hipMemcpy(hq27.data(),  d_qo  + 27u * 4096, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hk27.data(),  d_ck  + 27u * 512,  512  * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(hiq27.data(), d_iqo + 27u * 512,  512  * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(ho27.data(),  d_out + 27u * 4096, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto hkp6 = read_f16_vec(d_kp + 6u * 128u, 128u);

                const float dq  = cmp_d(hq27.data(),  ref_img.q_prepped.data()     + 27u * 4096, 4096);
                const float dk  = cmp_d(hk27.data(),  ref_img.k_prepped.data()     + 27u * 512,  512);
                const float diq = cmp_d(hiq27.data(), ref_img.idx_q_prepped.data() + 27u * 512,  512);
                const float dkp = cmp_d(hkp6.data(),  ref_img.k_pooled_f16.data()  + 6u * 128u,  128);
                const auto cpu_o27 = ref_img.cpu_qsa_attn_at(27, KvFormat::f32, KvFormat::f32);
                const float do27 = compare_vecs(ho27.data(), cpu_o27.data(), 4096).max_abs;
                CHECK_TRUE(dq < 2e-5f && dk < 2e-5f && diq < 2e-5f && dkp < 2e-3f && do27 < 2e-5f,
                           "Test 16C-1a direct decode kv=27 rope=10 pool0=(3,6,3) err: Q=%.3e K=%.3e idx_q=%.3e k_pooled[6]=%.3e out=%.3e",
                           double(dq), double(dk), double(diq), double(dkp), double(do27));
                std::printf("  PASS [16C-1a direct decode kv=27 rope=10 pool0=(3,6,3)]: Q=%.2e K=%.2e idx_q=%.2e k_pooled[6]=%.2e out=%.2e\n",
                            double(dq), double(dk), double(diq), double(dkp), double(do27));

                CHECK_HIP(hipFree(d_dp)); CHECK_HIP(hipFree(d_rp)); CHECK_HIP(hipFree(d_p0)); CHECK_HIP(hipFree(d_ws));
            }

            CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
            CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
            CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
            CHECK_HIP(hipFree(d_qo)); CHECK_HIP(hipFree(d_go)); CHECK_HIP(hipFree(d_iqo)); CHECK_HIP(hipFree(d_out));
            CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv)); CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tl));
            CHECK_HIP(hipFree(d_pos_thw)); CHECK_HIP(hipFree(d_pool_thw));
        }

        // 16C-1b: Fused single decode (HIP-Graph!) AND B=2 mixed batch (text-only + image, HIP-Graph!)
        //         across f16 none AND K8V4 hadamard at kv_pos=27, rope_pos=10, pool0=(3,6,3)!
        {
            struct Mode { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; float tol; };
            const Mode modes[] = {
                {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none,     3e-5f},
                {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard, 5e-3f},
            };
            constexpr uint32_t kPagesPerSess = 2u; // 128 tokens per session
            constexpr uint32_t kTotalPages   = 4u; // 2 sessions
            const int32_t h_pt[4] = {2, 0, 3, 1};  // scrambled pages
            int32_t* d_pt = nullptr;
            CHECK_HIP(hipMalloc(&d_pt, sizeof(h_pt)));
            CHECK_HIP(hipMemcpy(d_pt, h_pt, sizeof(h_pt), hipMemcpyHostToDevice));

            float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
            CHECK_HIP(hipMalloc(&d_qw, 256 * sizeof(float))); CHECK_HIP(hipMalloc(&d_kw, 256 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float))); CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
            CHECK_HIP(hipMemcpy(d_qw,  ref_img.q_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_kw,  ref_img.k_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_iqw, ref_img.idx_q_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ikw, ref_img.idx_k_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

            const size_t dec_ws_bytes  = qsa_decode_workspace_bytes(16u, 16);
            const size_t bdec_ws_bytes = qsa_batch_decode_workspace_bytes(2, 16u);
            void *d_ws = nullptr, *d_bws = nullptr;
            CHECK_HIP(hipMalloc(&d_ws, dec_ws_bytes));
            CHECK_HIP(hipMalloc(&d_bws, bdec_ws_bytes));

            float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
            float *d_qo = nullptr, *d_go = nullptr, *d_iqo = nullptr, *d_out_s = nullptr, *d_out_b = nullptr;
            uint32_t *d_pos_thw = nullptr, *d_pool_thw = nullptr;
            uint32_t *d_sids = nullptr, *d_dpos = nullptr, *d_drope = nullptr, *d_dpool = nullptr;
            CHECK_HIP(hipMalloc(&d_qg,  size_t(kTotalToks) * 8192 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_k,   size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_v,   size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iq,  size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ik,  size_t(kTotalToks) * 128  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_qo,  size_t(kTotalToks) * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_go,  size_t(kTotalToks) * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_iqo, size_t(kTotalToks) * 512  * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_out_s, 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_out_b, 2 * 4096 * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_pos_thw,  size_t(kTotalToks) * 3u * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_pool_thw, size_t(kTotalToks) * 3u * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_sids,  2 * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_dpos,  2 * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_drope, 2 * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_dpool, 6 * sizeof(uint32_t)));

            const size_t tail_stride = size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim;
            for (const auto& m : modes) {
                const bool is_had = (m.xf == KvTransform::hadamard);
                const size_t ck_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.kf);
                const size_t cv_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.vf);
                const size_t kp_bytes = size_t(kTotalPages) * qsa_idx_pooled_page_bytes();
                const size_t tl_bytes = 2u * tail_stride * sizeof(float);

                void *d_ck = nullptr, *d_cv = nullptr;
                uint16_t* d_kp = nullptr;
                float* d_tl = nullptr;
                CHECK_HIP(hipMalloc(&d_ck, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv, cv_bytes));
                CHECK_HIP(hipMalloc(&d_kp, kp_bytes)); CHECK_HIP(hipMalloc(&d_tl, tl_bytes));
                CHECK_HIP(hipMemset(d_tl, 0, tl_bytes));

                // Prefill session 0 (text-only 0..26) and session 1 (image 0..26)
                auto prefill_sess = [&](uint32_t sid, const CpuImRope3DRef& R, bool use_3d) {
                    CHECK_HIP(hipMemcpy(d_qg, R.q_gate_raw.data(), R.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_k,  R.k_raw_in.data(),   R.k_raw_in.size() * sizeof(float),   hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_v,  R.v_in.data(),       R.v_in.size() * sizeof(float),       hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_iq, R.idx_q_raw.data(),  R.idx_q_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_ik, R.idx_k_raw.data(),  R.idx_k_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
                    QsaKvCacheView kv_s{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, sid, 0u, m.xf};
                    QsaIndexerCacheView ic_s{d_kp, d_tl + size_t(sid) * tail_stride, nullptr, d_pt, kPagesPerSess, sid, 0u};
                    const uint32_t chunks[2][2] = {{0u, 11u}, {11u, 16u}};
                    for (const auto& ch : chunks) {
                        const uint32_t sp = ch[0], nt = ch[1];
                        const uint32_t* pt_ptr = nullptr;
                        const uint32_t* pl_ptr = nullptr;
                        if (use_3d) {
                            const auto h_pt = pack_thw(R.pos3d, sp, nt);
                            const auto h_pl = pack_pool_thw(R.pos3d, sp, nt);
                            CHECK_HIP(hipMemcpyAsync(d_pos_thw,  h_pt.data(), h_pt.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                            if (!h_pl.empty()) CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl.data(), h_pl.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                            pt_ptr = d_pos_thw;
                            pl_ptr = h_pl.empty() ? nullptr : d_pool_thw;
                        }
                        qsa_qkv_prep_and_store_prefill(
                            d_qg + size_t(sp) * 8192, d_k + size_t(sp) * 512, d_v + size_t(sp) * 512,
                            d_qw, d_kw, d_qo + size_t(sp) * 4096, d_go + size_t(sp) * 4096, kv_s,
                            d_iq + size_t(sp) * 512, d_ik + size_t(sp) * 128, d_iqw, d_ikw,
                            d_iqo + size_t(sp) * 512, &ic_s, sp, int(nt), stream, pt_ptr, pl_ptr);
                    }
                    CHECK_HIP(hipStreamSynchronize(stream));
                };
                prefill_sess(0u, ref_txt, false);
                prefill_sess(1u, ref_img, true);

                // Snapshot caches before decode so single-decode and batch-decode run on identical state
                std::vector<uint8_t> ck_snap(ck_bytes), cv_snap(cv_bytes), kp_snap(kp_bytes), tl_snap(tl_bytes);
                CHECK_HIP(hipMemcpy(ck_snap.data(), d_ck, ck_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(cv_snap.data(), d_cv, cv_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(kp_snap.data(), d_kp, kp_bytes, hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(tl_snap.data(), d_tl, tl_bytes, hipMemcpyDeviceToHost));

                // 1) Fused B=1 HIP-Graph decode on image session (sid=1, kv=27, rope=10, pool0=(3,6,3))
                qsa_decode_workspace_init(d_ws, dec_ws_bytes, 16u, 16, stream);
                CHECK_HIP(hipMemcpy(d_qg, ref_img.q_gate_raw.data() + 27u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,  ref_img.k_raw_in.data()   + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,  ref_img.v_in.data()       + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq, ref_img.idx_q_raw.data()  + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik, ref_img.idx_k_raw.data()  + 27u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                const uint32_t s_kv = 27u, s_rp = 10u, s_p0[3] = {3u, 6u, 3u};
                CHECK_HIP(hipMemcpy(d_dpos,  &s_kv, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_drope, &s_rp, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpool, s_p0,  3 * sizeof(uint32_t), hipMemcpyHostToDevice));

                QsaKvCacheView kv_s1{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, 1u, 0u, m.xf};
                QsaIndexerCacheView ic_s1{d_kp, d_tl + tail_stride, nullptr, d_pt, kPagesPerSess, 1u, 0u};

                hipGraph_t g1 = nullptr;
                hipGraphExec_t ex1 = nullptr;
                CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                qsa_prep_select_and_attn_decode(
                    d_qg, d_k, d_v, d_qw, d_kw, kv_s1, d_iq, d_ik, d_iqw, d_ikw, ic_s1,
                    d_dpos, 16u, d_out_s, d_ws, dec_ws_bytes, 16, stream, nullptr, nullptr, d_drope, d_dpool);
                CHECK_HIP(hipStreamEndCapture(stream, &g1));
                CHECK_HIP(hipGraphInstantiate(&ex1, g1, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphLaunch(ex1, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                CHECK_HIP(hipGraphExecDestroy(ex1)); CHECK_HIP(hipGraphDestroy(g1));

                std::vector<float> h_out_s(4096);
                CHECK_HIP(hipMemcpy(h_out_s.data(), d_out_s, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_img27 = ref_img.cpu_qsa_attn_at(27, m.kf, m.vf, is_had);
                const float err_s = compare_vecs(h_out_s.data(), cpu_img27.data(), 4096).max_abs;

                // Read stored k_pooled[6] for session 1 (page table row 1, logical page 0 -> phys h_pt[2]=3, blk 6)
                const uint32_t blk6_slot_s1 = (uint32_t(h_pt[1 * kPagesPerSess + 0]) << kQsaBlocksPerPageShift) | 6u;
                const auto h_kp6_s1 = read_f16_vec(d_kp + size_t(blk6_slot_s1) * 128u, 128u);
                float err_kp6_s = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    err_kp6_s = std::max(err_kp6_s, std::fabs(h_kp6_s1[size_t(d)] - float(ref_img.k_pooled_f16[6u * 128u + size_t(d)])));
                }
                CHECK_TRUE(err_s < m.tol && err_kp6_s < 2e-3f,
                           "Test 16C-1b fused graph B=1 %s kv=27 rope=10: out=%.3e k_pooled[6]=%.3e",
                           m.name, double(err_s), double(err_kp6_s));

                // 2) Restore caches, run B=2 MIXED batch (row 0 = text sid 0, row 1 = image sid 1) in HIP Graph!
                CHECK_HIP(hipMemcpy(d_ck, ck_snap.data(), ck_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_cv, cv_snap.data(), cv_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_kp, kp_snap.data(), kp_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_tl, tl_snap.data(), tl_bytes, hipMemcpyHostToDevice));

                // Pack B=2 inputs: row 0 = ref_txt[27], row 1 = ref_img[27]
                CHECK_HIP(hipMemcpy(d_qg,        ref_txt.q_gate_raw.data() + 27u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_qg + 8192, ref_img.q_gate_raw.data() + 27u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,         ref_txt.k_raw_in.data()   + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k  + 512,  ref_img.k_raw_in.data()   + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,         ref_txt.v_in.data()       + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v  + 512,  ref_img.v_in.data()       + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq,        ref_txt.idx_q_raw.data()  + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq + 512,  ref_img.idx_q_raw.data()  + 27u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik,        ref_txt.idx_k_raw.data()  + 27u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik + 128,  ref_img.idx_k_raw.data()  + 27u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));

                const uint32_t b_sids[2] = {0u, 1u};
                const uint32_t b_kv[2]   = {27u, 27u};
                const uint32_t b_rp[2]   = {27u, 10u};
                const uint32_t b_p0[6]   = {24u, 24u, 24u, 3u, 6u, 3u};
                CHECK_HIP(hipMemcpy(d_sids,  b_sids, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpos,  b_kv,   2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_drope, b_rp,   2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpool, b_p0,   6 * sizeof(uint32_t), hipMemcpyHostToDevice));

                QsaKvCacheView kv_all{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, 0u, 0u, m.xf};
                QsaIndexerCacheView ic_all{d_kp, d_tl, nullptr, d_pt, kPagesPerSess, 0u, 0u};

                hipGraph_t g2 = nullptr;
                hipGraphExec_t ex2 = nullptr;
                CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                qsa_prep_select_and_attn_decode_batch_sessions(
                    d_qg, d_k, d_v, d_qw, d_kw, kv_all, d_iq, d_ik, d_iqw, d_ikw, ic_all,
                    tail_stride, d_sids, d_dpos, 16u, 2, d_out_b, d_bws, bdec_ws_bytes,
                    stream, nullptr, nullptr, d_drope, d_dpool);
                CHECK_HIP(hipStreamEndCapture(stream, &g2));
                CHECK_HIP(hipGraphInstantiate(&ex2, g2, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphLaunch(ex2, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                CHECK_HIP(hipGraphExecDestroy(ex2)); CHECK_HIP(hipGraphDestroy(g2));

                std::vector<float> h_out_b(2 * 4096);
                CHECK_HIP(hipMemcpy(h_out_b.data(), d_out_b, 2 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_txt27 = ref_txt.cpu_qsa_attn_at(27, m.kf, m.vf, is_had);
                const float err_b0 = compare_vecs(h_out_b.data(),        cpu_txt27.data(), 4096).max_abs;
                const float err_b1 = compare_vecs(h_out_b.data() + 4096, cpu_img27.data(), 4096).max_abs;
                const auto h_kp6_b0 = read_f16_vec(d_kp + size_t((uint32_t(h_pt[0]) << kQsaBlocksPerPageShift) | 6u) * 128u, 128u);
                const auto h_kp6_b1 = read_f16_vec(d_kp + size_t(blk6_slot_s1) * 128u, 128u);
                float err_kp6_b0 = 0.0f, err_kp6_b1 = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    err_kp6_b0 = std::max(err_kp6_b0, std::fabs(h_kp6_b0[size_t(d)] - float(ref_txt.k_pooled_f16[6u * 128u + size_t(d)])));
                    err_kp6_b1 = std::max(err_kp6_b1, std::fabs(h_kp6_b1[size_t(d)] - float(ref_img.k_pooled_f16[6u * 128u + size_t(d)])));
                }
                CHECK_TRUE(err_b0 < m.tol && err_b1 < m.tol && err_kp6_b0 < 2e-3f && err_kp6_b1 < 2e-3f,
                           "Test 16C-1b B=2 mixed %s err: txt=%.3e img=%.3e kp0=%.3e kp1=%.3e",
                           m.name, double(err_b0), double(err_b1), double(err_kp6_b0), double(err_kp6_b1));
                std::printf("  PASS [16C-1b HIP-Graph %s kv=27 rope=10 pool0=(3,6,3)]: B=1=%.2e kp6=%.2e | B=2 mixed txt=%.2e img=%.2e\n",
                            m.name, double(err_s), double(err_kp6_s), double(err_b0), double(err_b1));

                CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
                CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tl));
            }

            CHECK_HIP(hipFree(d_pt));
            CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
            CHECK_HIP(hipFree(d_ws)); CHECK_HIP(hipFree(d_bws));
            CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
            CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
            CHECK_HIP(hipFree(d_qo)); CHECK_HIP(hipFree(d_go)); CHECK_HIP(hipFree(d_iqo));
            CHECK_HIP(hipFree(d_out_s)); CHECK_HIP(hipFree(d_out_b));
            CHECK_HIP(hipFree(d_pos_thw)); CHECK_HIP(hipFree(d_pool_thw));
            CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_dpos)); CHECK_HIP(hipFree(d_drope)); CHECK_HIP(hipFree(d_dpool));
        }
    }

    // ------------------------------------------------------------------------
    // 16C-2 & 16C-3: Mid-Context Path 2 Dense (kv_pos=259) + Sparse Regime
    //                (kv_pos=2051, n_vis=513 > 512, completes_blk=true!)
    //                Verifies wave==4 s_k_cur (scores_buf[512]!), wave<4 s_idx_q,
    //                wave==5 k_pooled[512], exact Top-512 set, attention output,
    //                1D rope_pos-3 fallback at kv=2055, and B=2 mixed batch!
    // ------------------------------------------------------------------------
    {
        // Sequence of 2056 tokens (kv 0..2055):
        //   - kv 0..2023    : text tokens at (i,i,i) -> wait: put image grid at kv 2027..2050 (24 tokens, nx=6, ny=4, base rope=500)!
        //     Let kv 0..499 = text (0..499); kv 500..2026 = image tokens with 3D coords <= 499;
        //     kv 2027..2050 = 24-token image (nx=6, ny=4) with kv_pos=2048 explicitly (t=500, h=506, w=503)!
        //     kv 2051 = decode text token at rope_pos = 510 (completes blk 512 whose first member is kv=2048 = (500,506,503)!)
        //     kv 2052..2055 = 4 post-image text tokens at rope_pos = 511, 512, 513, 514
        //       (completes blk 513 at kv=2055 with d_pool_pos0_thw_opt == nullptr -> tests rope_pos - 3 = 511 fallback!)
        //   - Also kv_pos=259 (mid Path 2 dense): kv 256 has (t=100, h=119, w=107), kv 259 has rope_pos=125!
        constexpr uint32_t kTotalToks = 2056u;
        constexpr uint32_t kPagesPerSess = kv_pages_for_tokens(kTotalToks); // 33 pages (2112 toks)
        constexpr uint32_t kMaxBlocks = qsa_completed_blocks(kTotalToks);   // 514 blocks (> 512!)
        std::vector<Pos3D> pos_sp(kTotalToks);
        for (uint32_t i = 0; i < kTotalToks; ++i) {
            if (i < 100u) {
                pos_sp[i] = {i, i, i};
            } else if (i < 259u) {
                const uint32_t idx = i - 100u;
                pos_sp[i] = {100u, 100u + (idx / 8u), 100u + (idx % 8u)};
            } else if (i == 259u) {
                pos_sp[i] = {125u, 125u, 125u};
            } else if (i < 2051u) {
                const uint32_t idx = i - 260u;
                pos_sp[i] = {200u + (idx / 64u), 200u + ((idx / 8u) & 7u), 200u + (idx & 7u)};
            } else {
                const uint32_t rp = 510u + (i - 2051u); // 510, 511, 512, 513, 514
                pos_sp[i] = {rp, rp, rp};
            }
        }
        pos_sp[256]  = {100u, 119u, 107u}; // first member of blk 64 (completed at kv=259!)
        pos_sp[2048] = {500u, 506u, 503u}; // first member of blk 512 (completed at kv=2051!)

        CpuImRope3DRef ref_sp;
        ref_sp.generate(pos_sp, 16005ULL);

        // Text-only peer for B=2 mixed sparse batch
        std::vector<Pos3D> pos_txt(kTotalToks);
        for (uint32_t i = 0; i < kTotalToks; ++i) pos_txt[i] = {i, i, i};
        CpuImRope3DRef ref_t;
        ref_t.generate(pos_txt, 16006ULL);
        ref_t.q_norm_w     = ref_sp.q_norm_w;
        ref_t.k_norm_w     = ref_sp.k_norm_w;
        ref_t.idx_q_norm_w = ref_sp.idx_q_norm_w;
        ref_t.idx_k_norm_w = ref_sp.idx_k_norm_w;
        ref_t.compute_prepped();

        // Scrambled 2-session page table
        constexpr uint32_t kTotalPages = 2u * kPagesPerSess;
        std::vector<int32_t> h_pt(kTotalPages);
        for (uint32_t i = 0; i < kTotalPages; ++i) h_pt[i] = int32_t((i * 23u + 11u) % kTotalPages);
        int32_t* d_pt = nullptr;
        CHECK_HIP(hipMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        CHECK_HIP(hipMalloc(&d_qw, 256 * sizeof(float))); CHECK_HIP(hipMalloc(&d_kw, 256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float))); CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_qw,  ref_sp.q_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref_sp.k_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref_sp.idx_q_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref_sp.idx_k_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

        const size_t dec_ws_bytes  = qsa_decode_workspace_bytes(kMaxBlocks, 16);
        const size_t bdec_ws_bytes = qsa_batch_decode_workspace_bytes(2, kMaxBlocks);
        const size_t tail_stride   = size_t(kQsaTailMaxTokens) * kQsaIdxHeadDim;
        void *d_ws = nullptr, *d_bws = nullptr;
        CHECK_HIP(hipMalloc(&d_ws, dec_ws_bytes));
        CHECK_HIP(hipMalloc(&d_bws, bdec_ws_bytes));

        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_qo = nullptr, *d_go = nullptr, *d_iqo = nullptr, *d_out_s = nullptr, *d_out_b = nullptr;
        uint32_t *d_pos_thw = nullptr, *d_pool_thw = nullptr;
        uint32_t *d_sids = nullptr, *d_dpos = nullptr, *d_drope = nullptr, *d_dpool = nullptr;
        CHECK_HIP(hipMalloc(&d_qg,  size_t(kTotalToks) * 8192 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,   size_t(kTotalToks) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,   size_t(kTotalToks) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,  size_t(kTotalToks) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik,  size_t(kTotalToks) * 128  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qo,  size_t(kTotalToks) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_go,  size_t(kTotalToks) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqo, size_t(kTotalToks) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_s, 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out_b, 2 * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos_thw,  size_t(kTotalToks) * 3u * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pool_thw, size_t(kMaxBlocks) * 3u * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sids,  2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dpos,  2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_drope, 2 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dpool, 6 * sizeof(uint32_t)));

        struct Mode { const char* name; KvFormat kf; KvFormat vf; KvTransform xf; float tol; };
        const Mode modes[] = {
            {"f16 none",      KvFormat::f16,  KvFormat::f16,  KvTransform::none,     5e-5f},
            {"K8V4 hadamard", KvFormat::q8_0, KvFormat::q4_0, KvTransform::hadamard, 5e-3f},
        };

        for (const auto& m : modes) {
            const bool is_had = (m.xf == KvTransform::hadamard);
            const size_t ck_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.kf);
            const size_t cv_bytes = size_t(kTotalPages) * qsa_kv_page_bytes(m.vf);
            const size_t kp_bytes = size_t(kTotalPages) * qsa_idx_pooled_page_bytes();
            const size_t tl_bytes = 2u * tail_stride * sizeof(float);
            void *d_ck = nullptr, *d_cv = nullptr;
            uint16_t* d_kp = nullptr;
            float* d_tl = nullptr;
            CHECK_HIP(hipMalloc(&d_ck, ck_bytes)); CHECK_HIP(hipMalloc(&d_cv, cv_bytes));
            CHECK_HIP(hipMalloc(&d_kp, kp_bytes)); CHECK_HIP(hipMalloc(&d_tl, tl_bytes));
            CHECK_HIP(hipMemset(d_tl, 0, tl_bytes));

            QsaKvCacheView kv_s1{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, 1u, 0u, m.xf};
            QsaIndexerCacheView ic_s1{d_kp, d_tl + tail_stride, nullptr, d_pt, kPagesPerSess, 1u, 0u};

            // Upload ref_sp inputs
            CHECK_HIP(hipMemcpy(d_qg, ref_sp.q_gate_raw.data(), ref_sp.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_k,  ref_sp.k_raw_in.data(),   ref_sp.k_raw_in.size() * sizeof(float),   hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_v,  ref_sp.v_in.data(),       ref_sp.v_in.size() * sizeof(float),       hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_iq, ref_sp.idx_q_raw.data(),  ref_sp.idx_q_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ik, ref_sp.idx_k_raw.data(),  ref_sp.idx_k_raw.size() * sizeof(float),  hipMemcpyHostToDevice));

            // Capture ONE HIP Graph for fused single decode (with dynamic d_dpos, d_drope, d_dpool)!
            qsa_decode_workspace_init(d_ws, dec_ws_bytes, kMaxBlocks, 16, stream);
            hipGraph_t g_dec = nullptr;
            hipGraphExec_t ex_dec = nullptr;
            CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            qsa_prep_select_and_attn_decode(
                d_qg, d_k, d_v, d_qw, d_kw, kv_s1, d_iq, d_ik, d_iqw, d_ikw, ic_s1,
                d_dpos, kMaxBlocks, d_out_s, d_ws, dec_ws_bytes, 16, stream,
                nullptr, nullptr, d_drope, d_dpool);
            CHECK_HIP(hipStreamEndCapture(stream, &g_dec));
            CHECK_HIP(hipGraphInstantiate(&ex_dec, g_dec, nullptr, nullptr, 0));

            // Prefill [0..258] (259 tokens)
            {
                const auto h_pt259 = pack_thw(pos_sp, 0u, 259u);
                const auto h_pl259 = pack_pool_thw(pos_sp, 0u, 259u);
                CHECK_HIP(hipMemcpyAsync(d_pos_thw,  h_pt259.data(), h_pt259.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl259.data(), h_pl259.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                qsa_qkv_prep_and_store_prefill(
                    d_qg, d_k, d_v, d_qw, d_kw, d_qo, d_go, kv_s1,
                    d_iq, d_ik, d_iqw, d_ikw, d_iqo, &ic_s1, 0u, 259, stream, d_pos_thw, d_pool_thw);
                CHECK_HIP(hipStreamSynchronize(stream));
            }

            // 16C-2: Decode at kv_pos=259 (Path 2 mid dense, seq_len=260, rope_pos=125, pool0=(100,119,107)) via HIP Graph!
            {
                CHECK_HIP(hipMemcpy(d_qg, ref_sp.q_gate_raw.data() + 259u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,  ref_sp.k_raw_in.data()   + 259u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,  ref_sp.v_in.data()       + 259u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq, ref_sp.idx_q_raw.data()  + 259u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik, ref_sp.idx_k_raw.data()  + 259u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                const uint32_t kv259 = 259u, rp259 = 125u, p0_259[3] = {100u, 119u, 107u};
                CHECK_HIP(hipMemcpy(d_dpos,  &kv259, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_drope, &rp259, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpool, p0_259, 3 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipGraphLaunch(ex_dec, stream));
                CHECK_HIP(hipStreamSynchronize(stream));

                std::vector<float> h_o259(4096);
                CHECK_HIP(hipMemcpy(h_o259.data(), d_out_s, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_o259 = ref_sp.cpu_qsa_attn_at(259, m.kf, m.vf, is_had);
                const float err259 = compare_vecs(h_o259.data(), cpu_o259.data(), 4096).max_abs;
                const uint32_t blk64_slot = (uint32_t(h_pt[1 * kPagesPerSess + (64u >> 4)]) << 4) | (64u & 15u);
                const auto h_kp64 = read_f16_vec(d_kp + size_t(blk64_slot) * 128u, 128u);
                float err_kp64 = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    err_kp64 = std::max(err_kp64, std::fabs(h_kp64[size_t(d)] - float(ref_sp.k_pooled_f16[64u * 128u + size_t(d)])));
                }
                CHECK_TRUE(err259 < m.tol && err_kp64 < 2e-3f,
                           "Test 16C-2 mid dense %s kv=259 rope=125: out=%.3e kp64=%.3e",
                           m.name, double(err259), double(err_kp64));
            }

            // Re-upload ref_sp[260..2050] and prefill [260..2050] (1791 tokens)
            {
                CHECK_HIP(hipMemcpy(d_qg, ref_sp.q_gate_raw.data() + 260u * 8192, 1791u * 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,  ref_sp.k_raw_in.data()   + 260u * 512,  1791u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,  ref_sp.v_in.data()       + 260u * 512,  1791u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq, ref_sp.idx_q_raw.data()  + 260u * 512,  1791u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik, ref_sp.idx_k_raw.data()  + 260u * 128,  1791u * 128  * sizeof(float), hipMemcpyHostToDevice));
                const auto h_pt_r = pack_thw(pos_sp, 260u, 1791u);
                const auto h_pl_r = pack_pool_thw(pos_sp, 260u, 1791u);
                CHECK_HIP(hipMemcpyAsync(d_pos_thw,  h_pt_r.data(), h_pt_r.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl_r.data(), h_pl_r.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
                qsa_qkv_prep_and_store_prefill(
                    d_qg, d_k, d_v, d_qw, d_kw, d_qo, d_go, kv_s1,
                    d_iq, d_ik, d_iqw, d_ikw, d_iqo, &ic_s1, 260u, 1791, stream, d_pos_thw, d_pool_thw);
                CHECK_HIP(hipStreamSynchronize(stream));
            }
            // Also prefill text-only session 0 [0..2050] (2051 tokens)
            {
                QsaKvCacheView kv_s0{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, 0u, 0u, m.xf};
                QsaIndexerCacheView ic_s0{d_kp, d_tl, nullptr, d_pt, kPagesPerSess, 0u, 0u};
                CHECK_HIP(hipMemcpy(d_qg, ref_t.q_gate_raw.data(), 2051u * 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,  ref_t.k_raw_in.data(),   2051u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,  ref_t.v_in.data(),       2051u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq, ref_t.idx_q_raw.data(),  2051u * 512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik, ref_t.idx_k_raw.data(),  2051u * 128  * sizeof(float), hipMemcpyHostToDevice));
                qsa_qkv_prep_and_store_prefill(
                    d_qg, d_k, d_v, d_qw, d_kw, d_qo, d_go, kv_s0,
                    d_iq, d_ik, d_iqw, d_ikw, d_iqo, &ic_s0, 0u, 2051, stream);
                CHECK_HIP(hipStreamSynchronize(stream));
            }

            // Snapshot at kv=2050 for B=2 mixed sparse check
            std::vector<uint8_t> ck_snap(ck_bytes), cv_snap(cv_bytes), kp_snap(kp_bytes), tl_snap(tl_bytes);
            CHECK_HIP(hipMemcpy(ck_snap.data(), d_ck, ck_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(cv_snap.data(), d_cv, cv_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(kp_snap.data(), d_kp, kp_bytes, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(tl_snap.data(), d_tl, tl_bytes, hipMemcpyDeviceToHost));

            // 16C-3a: Sparse fused HIP-Graph decode at kv_pos=2051 (n_vis=513 > 512, completes_blk=true!)
            //         rope_pos=510, pool0=(500,506,503)!
            {
                CHECK_HIP(hipMemcpy(d_qg, ref_sp.q_gate_raw.data() + 2051u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,  ref_sp.k_raw_in.data()   + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,  ref_sp.v_in.data()       + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq, ref_sp.idx_q_raw.data()  + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik, ref_sp.idx_k_raw.data()  + 2051u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                const uint32_t kv2051 = 2051u, rp2051 = 510u, p0_2051[3] = {500u, 506u, 503u};
                CHECK_HIP(hipMemcpy(d_dpos,  &kv2051, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_drope, &rp2051, sizeof(uint32_t),     hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpool, p0_2051, 3 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipGraphLaunch(ex_dec, stream));
                CHECK_HIP(hipStreamSynchronize(stream));

                // Verify ALL 513 indexer scores (specifically scores[512] from wave==4 s_k_cur!)
                std::vector<float> h_scores(513);
                CHECK_HIP(hipMemcpy(h_scores.data(), d_ws, 513 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_sc = ref_sp.cpu_indexer_scores_at(2051);
                const float err_sc_all = compare_vecs(h_scores.data(), cpu_sc.data(), 513).max_abs;
                const float err_sc_512 = std::fabs(h_scores[512] - cpu_sc[512]);

                // Verify exact Top-512 block set
                const size_t scores_bytes = qsa_align_up(size_t(kMaxBlocks) * sizeof(float));
                std::vector<int32_t> gpu_sel(kQsaTopKBlocks);
                CHECK_HIP(hipMemcpy(gpu_sel.data(), static_cast<unsigned char*>(d_ws) + scores_bytes,
                                    kQsaTopKBlocks * sizeof(int32_t), hipMemcpyDeviceToHost));
                const auto cpu_sel = ref_sp.cpu_top512_at(2051);
                std::set<int32_t> s_gpu(gpu_sel.begin(), gpu_sel.end());
                std::set<int32_t> s_cpu(cpu_sel.begin(), cpu_sel.end());
                CHECK_TRUE(s_gpu.size() == kQsaTopKBlocks && s_gpu == s_cpu,
                           "Test 16C-3a sparse %s kv=2051 top-512 set mismatch!", m.name);

                // Verify stored k_pooled[512] (wave==5)
                const uint32_t blk512_slot = (uint32_t(h_pt[1 * kPagesPerSess + (512u >> 4)]) << 4) | (512u & 15u);
                const auto h_kp512 = read_f16_vec(d_kp + size_t(blk512_slot) * 128u, 128u);
                float err_kp512 = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    err_kp512 = std::max(err_kp512, std::fabs(h_kp512[size_t(d)] - float(ref_sp.k_pooled_f16[512u * 128u + size_t(d)])));
                }

                // Verify attention output
                std::vector<float> h_o2051(4096);
                CHECK_HIP(hipMemcpy(h_o2051.data(), d_out_s, 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_o2051 = ref_sp.cpu_qsa_attn_at(2051, m.kf, m.vf, is_had);
                const float err_o2051 = compare_vecs(h_o2051.data(), cpu_o2051.data(), 4096).max_abs;

                CHECK_TRUE(err_sc_all < 5e-4f && err_sc_512 < 5e-4f && err_kp512 < 2e-3f && err_o2051 < m.tol,
                           "Test 16C-3a sparse %s kv=2051 err: sc_all=%.3e sc_512=%.3e kp512=%.3e out=%.3e",
                           m.name, double(err_sc_all), double(err_sc_512), double(err_kp512), double(err_o2051));

                // 16C-3b: Decode 4 more 1D shifted text tokens (kv=2052..2055, rope=511..514) with
                //         d_pool_pos0_thw_opt == nullptr -> tests rope_pos - 3 == 511 fallback (NOT 514 & ~3 == 512)!
                for (uint32_t step = 2052u; step <= 2055u; ++step) {
                    const uint32_t rp = 510u + (step - 2051u);
                    CHECK_HIP(hipMemcpy(d_qg, ref_sp.q_gate_raw.data() + size_t(step) * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_k,  ref_sp.k_raw_in.data()   + size_t(step) * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_v,  ref_sp.v_in.data()       + size_t(step) * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_iq, ref_sp.idx_q_raw.data()  + size_t(step) * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_ik, ref_sp.idx_k_raw.data()  + size_t(step) * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_dpos,  &step, sizeof(uint32_t), hipMemcpyHostToDevice));
                    CHECK_HIP(hipMemcpy(d_drope, &rp,   sizeof(uint32_t), hipMemcpyHostToDevice));
                    qsa_prep_select_and_attn_decode(
                        d_qg, d_k, d_v, d_qw, d_kw, kv_s1, d_iq, d_ik, d_iqw, d_ikw, ic_s1,
                        d_dpos, kMaxBlocks, d_out_s, d_ws, dec_ws_bytes, 16, stream,
                        nullptr, nullptr, d_drope, nullptr);
                }
                CHECK_HIP(hipStreamSynchronize(stream));
                const uint32_t blk513_slot = (uint32_t(h_pt[1 * kPagesPerSess + (513u >> 4)]) << 4) | (513u & 15u);
                const auto h_kp513 = read_f16_vec(d_kp + size_t(blk513_slot) * 128u, 128u);
                float err_kp513 = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    err_kp513 = std::max(err_kp513, std::fabs(h_kp513[size_t(d)] - float(ref_sp.k_pooled_f16[513u * 128u + size_t(d)])));
                }
                std::vector<float> h_sc514(514);
                CHECK_HIP(hipMemcpy(h_sc514.data(), d_ws, 514 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_sc514 = ref_sp.cpu_indexer_scores_at(2055);
                const float err_sc513 = std::fabs(h_sc514[513] - cpu_sc514[513]);
                CHECK_TRUE(err_kp513 < 2e-3f && err_sc513 < 5e-4f,
                           "Test 16C-3b 1D shifted rope-3 fallback %s kv=2055 rope=514: kp513=%.3e sc513=%.3e",
                           m.name, double(err_kp513), double(err_sc513));

                // 16C-3c: Restore kv=2050 snapshot and run B=2 MIXED SPARSE batch (HIP Graph!)
                CHECK_HIP(hipMemcpy(d_ck, ck_snap.data(), ck_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_cv, cv_snap.data(), cv_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_kp, kp_snap.data(), kp_bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_tl, tl_snap.data(), tl_bytes, hipMemcpyHostToDevice));

                CHECK_HIP(hipMemcpy(d_qg,        ref_t.q_gate_raw.data()  + 2051u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_qg + 8192, ref_sp.q_gate_raw.data() + 2051u * 8192, 8192 * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k,         ref_t.k_raw_in.data()    + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_k  + 512,  ref_sp.k_raw_in.data()   + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v,         ref_t.v_in.data()        + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_v  + 512,  ref_sp.v_in.data()       + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq,        ref_t.idx_q_raw.data()   + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_iq + 512,  ref_sp.idx_q_raw.data()  + 2051u * 512,  512  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik,        ref_t.idx_k_raw.data()   + 2051u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_ik + 128,  ref_sp.idx_k_raw.data()  + 2051u * 128,  128  * sizeof(float), hipMemcpyHostToDevice));

                const uint32_t b_sids[2] = {0u, 1u};
                const uint32_t b_kv[2]   = {2051u, 2051u};
                const uint32_t b_rp[2]   = {2051u, 510u};
                const uint32_t b_p0[6]   = {2048u, 2048u, 2048u, 500u, 506u, 503u};
                CHECK_HIP(hipMemcpy(d_sids,  b_sids, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpos,  b_kv,   2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_drope, b_rp,   2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(d_dpool, b_p0,   6 * sizeof(uint32_t), hipMemcpyHostToDevice));

                QsaKvCacheView kv_all{d_ck, d_cv, m.kf, m.vf, d_pt, kPagesPerSess, 0u, 0u, m.xf};
                QsaIndexerCacheView ic_all{d_kp, d_tl, nullptr, d_pt, kPagesPerSess, 0u, 0u};

                hipGraph_t g_b = nullptr;
                hipGraphExec_t ex_b = nullptr;
                CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                qsa_prep_select_and_attn_decode_batch_sessions(
                    d_qg, d_k, d_v, d_qw, d_kw, kv_all, d_iq, d_ik, d_iqw, d_ikw, ic_all,
                    tail_stride, d_sids, d_dpos, kMaxBlocks, 2, d_out_b, d_bws, bdec_ws_bytes,
                    stream, nullptr, nullptr, d_drope, d_dpool);
                CHECK_HIP(hipStreamEndCapture(stream, &g_b));
                CHECK_HIP(hipGraphInstantiate(&ex_b, g_b, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphLaunch(ex_b, stream));
                CHECK_HIP(hipStreamSynchronize(stream));
                CHECK_HIP(hipGraphExecDestroy(ex_b)); CHECK_HIP(hipGraphDestroy(g_b));

                std::vector<float> h_ob(2 * 4096);
                CHECK_HIP(hipMemcpy(h_ob.data(), d_out_b, 2 * 4096 * sizeof(float), hipMemcpyDeviceToHost));
                const auto cpu_t2051 = ref_t.cpu_qsa_attn_at(2051, m.kf, m.vf, is_had);
                const float err_bt = compare_vecs(h_ob.data(),        cpu_t2051.data(), 4096).max_abs;
                const float err_bi = compare_vecs(h_ob.data() + 4096, cpu_o2051.data(), 4096).max_abs;
                CHECK_TRUE(err_bt < m.tol && err_bi < m.tol,
                           "Test 16C-3c B=2 mixed sparse %s kv=2051: txt=%.3e img=%.3e",
                           m.name, double(err_bt), double(err_bi));

                std::printf("  PASS [16C-2/3 HIP-Graph %s mid(259)+sparse(2051,2055)]: sc[512]=%.2e sc_all=%.2e kp512=%.2e out=%.2e | rope-3(511) kp513=%.2e | B=2 txt=%.2e img=%.2e\n",
                            m.name, double(err_sc_512), double(err_sc_all), double(err_kp512), double(err_o2051),
                            double(err_kp513), double(err_bt), double(err_bi));
            }

            CHECK_HIP(hipGraphExecDestroy(ex_dec)); CHECK_HIP(hipGraphDestroy(g_dec));
            CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
            CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_tl));
        }

        CHECK_HIP(hipFree(d_pt));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_ws)); CHECK_HIP(hipFree(d_bws));
        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_qo)); CHECK_HIP(hipFree(d_go)); CHECK_HIP(hipFree(d_iqo));
        CHECK_HIP(hipFree(d_out_s)); CHECK_HIP(hipFree(d_out_b));
        CHECK_HIP(hipFree(d_pos_thw)); CHECK_HIP(hipFree(d_pool_thw));
        CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_dpos)); CHECK_HIP(hipFree(d_drope)); CHECK_HIP(hipFree(d_dpool));
    }

    // ------------------------------------------------------------------------
    // 16D. Causal BMS 3D IMRoPE Prefill (qsa_bms_prefill across 64-tok page seal!)
    //      + BMS Post-Image Decode (kv_pos=67, completes_blk=true, rope_pos=12)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kToks = 68u; // 0..66 prefill (crosses page 0 -> page 1 seal at 64!), 67 decode
        constexpr uint32_t kPages = 2u;
        std::vector<Pos3D> bms_pos(kToks);
        bms_pos[0] = {0u, 0u, 0u};
        bms_pos[1] = {1u, 1u, 1u};
        bms_pos[2] = {2u, 2u, 2u};
        for (uint32_t i = 3u; i < 67u; ++i) {
            const uint32_t idx = i - 3u;
            bms_pos[i] = {3u, 3u + (idx / 8u), 3u + (idx % 8u)};
        }
        bms_pos[64] = {3u, 10u, 5u}; // explicit first member of blk 16 (completed at decode kv=67!)
        bms_pos[67] = {12u, 12u, 12u};

        CpuImRope3DRef ref_bms;
        ref_bms.generate(bms_pos, 16007ULL);

        const int32_t h_pt[2] = {1, 0};
        int32_t* d_pt = nullptr;
        void *d_ck = nullptr, *d_cv = nullptr, *d_ws = nullptr;
        uint16_t *d_kp = nullptr, *d_mk = nullptr, *d_mv = nullptr;
        uint8_t* d_seal = nullptr;
        float *d_stage = nullptr, *d_tl = nullptr;
        float *d_qg = nullptr, *d_k = nullptr, *d_v = nullptr, *d_iq = nullptr, *d_ik = nullptr;
        float *d_qw = nullptr, *d_kw = nullptr, *d_iqw = nullptr, *d_ikw = nullptr;
        float *d_qo = nullptr, *d_go = nullptr, *d_iqo = nullptr, *d_out = nullptr;
        uint32_t *d_pos_thw = nullptr, *d_pool_thw = nullptr, *d_dpos = nullptr, *d_drope = nullptr, *d_dpool = nullptr;

        const size_t ws_bytes = qsa_decode_workspace_bytes(32u, 16);
        CHECK_HIP(hipMalloc(&d_pt, sizeof(h_pt)));
        CHECK_HIP(hipMemcpy(d_pt, h_pt, sizeof(h_pt), hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&d_ck, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_cv, size_t(kPages) * qsa_kv_page_bytes(KvFormat::f16)));
        CHECK_HIP(hipMalloc(&d_kp, size_t(kPages) * qsa_idx_pooled_page_bytes()));
        CHECK_HIP(hipMalloc(&d_mk, size_t(kPages) * kQsaNumKvHeads * kQsaHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_mv, size_t(kPages) * kQsaNumKvHeads * kQsaHeadDim * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_seal, size_t(kPages) * kQsaNumKvHeads * sizeof(uint8_t)));
        CHECK_HIP(hipMalloc(&d_stage, qsa_bms_stage_bytes()));
        CHECK_HIP(hipMalloc(&d_tl, qsa_idx_tail_bytes()));
        CHECK_HIP(hipMalloc(&d_ws, ws_bytes));
        CHECK_HIP(hipMemset(d_seal, 0, size_t(kPages) * kQsaNumKvHeads * sizeof(uint8_t)));
        CHECK_HIP(hipMemset(d_tl, 0, qsa_idx_tail_bytes()));
        qsa_decode_workspace_init(d_ws, ws_bytes, 32u, 16, stream);

        CHECK_HIP(hipMalloc(&d_qg,  ref_bms.q_gate_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_k,   ref_bms.k_raw_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_v,   ref_bms.v_in.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iq,  ref_bms.idx_q_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ik,  ref_bms.idx_k_raw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qw,  256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_kw,  256 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqw, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ikw, 128 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_qo,  size_t(kToks) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_go,  size_t(kToks) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_iqo, size_t(kToks) * 512  * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out, size_t(kToks) * 4096 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_pos_thw,  size_t(kToks) * 3u * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_pool_thw, size_t(kToks) * 3u * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dpos,  sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_drope, sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dpool, 3 * sizeof(uint32_t)));

        CHECK_HIP(hipMemcpy(d_qg,  ref_bms.q_gate_raw.data(),   ref_bms.q_gate_raw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k,   ref_bms.k_raw_in.data(),     ref_bms.k_raw_in.size() * sizeof(float),   hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v,   ref_bms.v_in.data(),         ref_bms.v_in.size() * sizeof(float),       hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iq,  ref_bms.idx_q_raw.data(),    ref_bms.idx_q_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ik,  ref_bms.idx_k_raw.data(),    ref_bms.idx_k_raw.size() * sizeof(float),  hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qw,  ref_bms.q_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kw,  ref_bms.k_norm_w.data(),     256 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqw, ref_bms.idx_q_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikw, ref_bms.idx_k_norm_w.data(), 128 * sizeof(float), hipMemcpyHostToDevice));

        QsaKvCacheView kv_bms{d_ck, d_cv, KvFormat::f16, KvFormat::f16, d_pt, kPages, 0u, 0u,
                              KvTransform::bms, d_mk, d_mv, d_seal, d_stage};
        QsaIndexerCacheView ic_bms{d_kp, d_tl, nullptr, d_pt, kPages, 0u, 0u};

        const auto h_pt67 = pack_thw(bms_pos, 0u, 67u);
        const auto h_pl67 = pack_pool_thw(bms_pos, 0u, 67u);
        CHECK_HIP(hipMemcpyAsync(d_pos_thw,  h_pt67.data(), h_pt67.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipMemcpyAsync(d_pool_thw, h_pl67.data(), h_pl67.size() * sizeof(uint32_t), hipMemcpyHostToDevice, stream));

        qsa_bms_prefill(
            d_qg, d_k, d_v, d_qw, d_kw, d_qo, d_go, kv_bms,
            d_iq, d_ik, d_iqw, d_ikw, d_iqo, ic_bms,
            0u, 67, d_out, nullptr, 0, stream, d_pos_thw, d_pool_thw);

        // Decode kv_pos=67, rope_pos=12, pool0=(3,10,5)
        const uint32_t kv67 = 67u, rp67 = 12u, p0_67[3] = {3u, 10u, 5u};
        CHECK_HIP(hipMemcpyAsync(d_dpos,  &kv67, sizeof(uint32_t),     hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipMemcpyAsync(d_drope, &rp67, sizeof(uint32_t),     hipMemcpyHostToDevice, stream));
        CHECK_HIP(hipMemcpyAsync(d_dpool, p0_67, 3 * sizeof(uint32_t), hipMemcpyHostToDevice, stream));
        qsa_prep_select_and_attn_decode(
            d_qg + 67u * 8192, d_k + 67u * 512, d_v + 67u * 512, d_qw, d_kw, kv_bms,
            d_iq + 67u * 512, d_ik + 67u * 128, d_iqw, d_ikw, ic_bms,
            d_dpos, 32u, d_out + 67u * 4096, d_ws, ws_bytes, 16, stream,
            nullptr, nullptr, d_drope, d_dpool);
        CHECK_HIP(hipStreamSynchronize(stream));

        std::vector<float> h_out_bms(size_t(kToks) * 4096);
        CHECK_HIP(hipMemcpy(h_out_bms.data(), d_out, h_out_bms.size() * sizeof(float), hipMemcpyDeviceToHost));
        float max_pre_err = 0.0f;
        for (uint32_t t : {0u, 3u, 63u, 64u, 66u}) {
            const auto cpu_o = ref_bms.cpu_qsa_attn_at(int(t), KvFormat::f16, KvFormat::f16);
            max_pre_err = std::max(max_pre_err, compare_vecs(h_out_bms.data() + size_t(t) * 4096, cpu_o.data(), 4096).max_abs);
        }
        const auto cpu_o67 = ref_bms.cpu_qsa_attn_at(67, KvFormat::f16, KvFormat::f16);
        const float dec_err = compare_vecs(h_out_bms.data() + 67u * 4096, cpu_o67.data(), 4096).max_abs;
        const uint32_t blk16_slot = (uint32_t(h_pt[1]) << 4) | 0u; // blk 16 is logical page 1 (phys h_pt[1]=0), offset 0
        const auto h_kp16 = read_f16_vec(d_kp + size_t(blk16_slot) * 128u, 128u);
        float err_kp16 = 0.0f;
        for (int d = 0; d < 128; ++d) {
            err_kp16 = std::max(err_kp16, std::fabs(h_kp16[size_t(d)] - float(ref_bms.k_pooled_f16[16u * 128u + size_t(d)])));
        }
        CHECK_TRUE(max_pre_err < 5e-4f && dec_err < 5e-4f && err_kp16 < 2e-3f,
                   "Test 16D BMS 3D IMRoPE err: prefill=%.3e decode=%.3e kp16=%.3e",
                   double(max_pre_err), double(dec_err), double(err_kp16));
        std::printf("  PASS [16D BMS 3D IMRoPE qsa_bms_prefill(0..66) + decode(kv=67,rope=12,pool0=(3,10,5))]: pre=%.2e dec=%.2e kp16=%.2e\n",
                    double(max_pre_err), double(dec_err), double(err_kp16));

        CHECK_HIP(hipFree(d_pt)); CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv));
        CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_mk)); CHECK_HIP(hipFree(d_mv));
        CHECK_HIP(hipFree(d_seal)); CHECK_HIP(hipFree(d_stage)); CHECK_HIP(hipFree(d_tl)); CHECK_HIP(hipFree(d_ws));
        CHECK_HIP(hipFree(d_qg)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ik));
        CHECK_HIP(hipFree(d_qw)); CHECK_HIP(hipFree(d_kw)); CHECK_HIP(hipFree(d_iqw)); CHECK_HIP(hipFree(d_ikw));
        CHECK_HIP(hipFree(d_qo)); CHECK_HIP(hipFree(d_go)); CHECK_HIP(hipFree(d_iqo)); CHECK_HIP(hipFree(d_out));
        CHECK_HIP(hipFree(d_pos_thw)); CHECK_HIP(hipFree(d_pool_thw));
        CHECK_HIP(hipFree(d_dpos)); CHECK_HIP(hipFree(d_drope)); CHECK_HIP(hipFree(d_dpool));
    }

    CHECK_HIP(hipStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--bms-causal") == 0) {
        test_kv_transform_qsa_parity(true);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--imrope-3d") == 0) {
        test_imrope_3d_and_kv_rope_separation();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--tree") == 0) {
        test_tree_verify_and_commit_parity();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--f16-only") == 0) {
        test_d5_f16_qkv_and_epilogues();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--sparse-profile") == 0) {
        bench_sparse_prefill_breakdown();
        return 0;
    }
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("Running Qwen4 QSA Attention Unit Tests on %s (%s, warpSize=%d)\n",
                prop.name, prop.gcnArchName, prop.warpSize);

    test_imrope_and_prep();
    test_short_context_formats();
    test_qsa_2052_and_2055_boundaries();
    test_radix_topk_stress_and_long_context_perf();
    test_hip_graph_capture_and_timing();
    test_bf16_idx_qk_and_q8_1_emit_parity();
    test_5trial_perf_suite();
    test_phase5a_fused_parity();
    test_phase5a_graphed_5trial_bench();
    test_kv_transform_qsa_parity();
    test_kv_transform_qsa_parity(true);
    test_sparse_wmma_vs_scalar_parity();
    test_verify_and_batch_sessions_parity();
    test_tree_verify_and_commit_parity();
    test_d5_f16_qkv_and_epilogues();
    test_imrope_3d_and_kv_rope_separation();

    std::printf("ALL QWEN4 QSA ATTENTION TESTS PASSED!\n");
    return 0;
}
