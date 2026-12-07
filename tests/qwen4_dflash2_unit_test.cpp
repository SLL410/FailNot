// Unit, parity, and latency benchmark test for the standalone Qwen4-35B-A3B DFlash 2 draft module.
//
// Modes:
//   --cpu-only : Runs strictly on CPU (no HIP device calls). Validates both real local GGUF
//                checkpoints (BF16 and Q8_0: all 45 KV keys, all 81 tensor shapes/dtypes, finite
//                payload spot checks) plus analytical CPU reference checks for 2-tap dynamic conv,
//                NeoX-128 RoPE + causal SWA attention (including wrap-around at W=2048), and
//                greedy + probabilistic bilinear top-16 candidate path selector walk.
//   (default)  : Runs all CPU checks + full GPU kernel-by-kernel parity against FP32 CPU reference
//                + full 5-layer DFlash2Engine end-to-end parity on real BF16 and Q8_0 checkpoints
//                + 5-trial GPU latency benchmark (inject + 5L draft + selector).

#include "g4/gguf.hpp"
#include "g4/models/qwen4_dflash2.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/types.hpp"
#include "../src/models/qwen4_35b/qwen4_35b_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

#ifdef _WIN32
constexpr const char* kDefaultBf16Path = "";
constexpr const char* kDefaultQ8Path = "";
#else
constexpr const char* kDefaultBf16Path =
    "/home/user/바탕화면/gemma4-optimize/qwen4/dflash2/dflash2-Qwen4-35B-A3B-BF16.gguf";
constexpr const char* kDefaultQ8Path =
    "/home/user/바탕화면/gemma4-optimize/qwen4/dflash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf";
#endif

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
// Portable Host FP16 / BF16 / Q8_0 / SplitMix64 Helpers
// ============================================================================

inline uint16_t host_f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    // Round-to-nearest-even
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float host_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float host_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t host_f32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | static_cast<uint16_t>((mant >> 13) | 1u));
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (unbiased < -24) return sign;
    if (unbiased < -14) {
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -unbiased - 1;
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hmant & 1u))) ++hmant;
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            ++hexp;
            if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

inline double host_splitmix64_uniform01(uint64_t seed, int step) noexcept {
    uint64_t z = seed ^ 0x85ebca6bull;
    z += 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(step + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

inline float deterministic_val(uint64_t idx, float scale = 0.25f) noexcept {
    uint64_t z = (idx + 1ull) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
    return static_cast<float>((u * 2.0 - 1.0) * scale);
}

std::vector<g4::quant::BlockQ8_0> host_quantize_q8_0(const std::vector<float>& src, int rows, int cols) {
    check((cols % 32) == 0, "host_quantize_q8_0: cols % 32 == 0");
    const int nb = cols / 32;
    std::vector<g4::quant::BlockQ8_0> dst(static_cast<size_t>(rows) * nb);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float* p = src.data() + static_cast<size_t>(r) * cols + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(p[i]));
            const float d = amax / 127.0f;
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            auto& blk = dst[static_cast<size_t>(r) * nb + b];
            blk.d = host_f32_to_fp16(d);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::lrintf(p[i] * id));
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = static_cast<int8_t>(q);
            }
        }
    }
    return dst;
}

std::vector<float> host_dequant_tensor(const uint8_t* raw, g4::quant::GgmlType dt, int rows, int cols) {
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    if (dt == g4::quant::GgmlType::F32) {
        std::memcpy(out.data(), raw, out.size() * sizeof(float));
    } else if (dt == g4::quant::GgmlType::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < out.size(); ++i) out[i] = host_bf16_to_f32(p[i]);
    } else if (dt == g4::quant::GgmlType::Q8_0) {
        const int nb = cols / 32;
        const auto* blks = reinterpret_cast<const g4::quant::BlockQ8_0*>(raw);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < nb; ++b) {
                const auto& blk = blks[static_cast<size_t>(r) * nb + b];
                const float d = host_fp16_to_f32(blk.d);
                for (int i = 0; i < 32; ++i) {
                    out[static_cast<size_t>(r) * cols + b * 32 + i] = d * static_cast<float>(blk.qs[i]);
                }
            }
        }
    } else {
        check(false, "host_dequant_tensor: unsupported dtype");
    }
    return out;
}

// ============================================================================
// Exact FP32 CPU Reference Implementations (Matching vendor/llama.cpp)
// ============================================================================

void cpu_rmsnorm(const float* x, const float* w, float* y, int n_tokens, int cols, float eps) {
    for (int t = 0; t < n_tokens; ++t) {
        double sq = 0.0;
        for (int d = 0; d < cols; ++d) {
            const double v = x[static_cast<size_t>(t) * cols + d];
            sq += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / cols) + eps);
        for (int d = 0; d < cols; ++d) {
            y[static_cast<size_t>(t) * cols + d] = x[static_cast<size_t>(t) * cols + d] * inv_rms * w[d];
        }
    }
}

void cpu_conv_2tap(const float* hidden,
                   const float* dynamic,
                   const float* base,
                   float* out,
                   const float* residual_opt,
                   int n_tokens,
                   int hidden_size,
                   int group_size,
                   int side) {
    const int n_groups = hidden_size / group_size;
    for (int t = 0; t < n_tokens; ++t) {
        for (int d = 0; d < hidden_size; ++d) {
            const int g = d / group_size;
            const float w0 = base[(side * 2 + 0) * hidden_size + d] +
                             dynamic[t * (4 * n_groups) + (side * 2 + 0) * n_groups + g];
            const float w1 = base[(side * 2 + 1) * hidden_size + d] +
                             dynamic[t * (4 * n_groups) + (side * 2 + 1) * n_groups + g];
            const size_t idx = static_cast<size_t>(t) * hidden_size + d;
            float y = w0 * hidden[idx] + ((t > 0) ? (w1 * hidden[idx - hidden_size]) : 0.0f);
            if (residual_opt) y += residual_opt[idx];
            out[idx] = y;
        }
    }
}

void cpu_head_norm_rope_neox128(float* vec, const float* norm_w, int pos, float eps, double freq_base) {
    double sq = 0.0;
    for (int d = 0; d < 128; ++d) sq += static_cast<double>(vec[d]) * vec[d];
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / 128.0) + eps);
    for (int d = 0; d < 128; ++d) vec[d] = vec[d] * inv_rms * norm_w[d];

    for (int i = 0; i < 64; ++i) {
        const double inv_freq = std::pow(freq_base, -2.0 * static_cast<double>(i) / 128.0);
        const double theta = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(theta));
        const float s = static_cast<float>(std::sin(theta));
        const float x0 = vec[i];
        const float x1 = vec[i + 64];
        vec[i]      = x0 * c - x1 * s;
        vec[i + 64] = x0 * s + x1 * c;
    }
}

void cpu_kv_inject_ring(const float* k_raw,
                        const float* v_raw,
                        const float* k_norm_w,
                        uint16_t* k_ring_fp16,
                        uint16_t* v_ring_fp16,
                        int n_tokens,
                        int pos_start,
                        int kv_heads,
                        int sliding_window,
                        float rms_eps,
                        double rope_freq_base) {
    for (int t = 0; t < n_tokens; ++t) {
        const int pos = pos_start + t;
        const int slot = pos % sliding_window;
        for (int h = 0; h < kv_heads; ++h) {
            std::array<float, 128> k_buf{};
            const size_t src = (static_cast<size_t>(t) * kv_heads + h) * 128u;
            std::memcpy(k_buf.data(), k_raw + src, 128 * sizeof(float));
            cpu_head_norm_rope_neox128(k_buf.data(), k_norm_w, pos, rms_eps, rope_freq_base);

            const size_t dst = (static_cast<size_t>(h) * sliding_window + slot) * 128u;
            for (int d = 0; d < 128; ++d) {
                k_ring_fp16[dst + d] = host_f32_to_fp16(k_buf[d]);
                v_ring_fp16[dst + d] = host_f32_to_fp16(v_raw[src + d]);
            }
        }
    }
}

void cpu_causal_swa_attn(const float* q_blk,
                         const float* k_blk,
                         const float* v_blk,
                         const uint16_t* k_ring_fp16,
                         const uint16_t* v_ring_fp16,
                         float* out,
                         int n_tokens,
                         int pos_start,
                         int ctx_pos_begin,
                         int q_heads,
                         int kv_heads,
                         int sliding_window) {
    const float scale = 1.0f / std::sqrt(128.0f);
    const int gqa_ratio = q_heads / kv_heads;
    for (int t = 0; t < n_tokens; ++t) {
        const int pos_q = pos_start + t;
        const int k_min = std::max(ctx_pos_begin, pos_q - (sliding_window - 1));
        const int n_ring = std::max(0, pos_start - k_min);
        const int n_blk = t + 1;
        const int n_total = n_ring + n_blk;

        for (int qh = 0; qh < q_heads; ++qh) {
            const int kvh = qh / gqa_ratio;
            const float* qp = q_blk + (static_cast<size_t>(t) * q_heads + qh) * 128u;

            std::vector<float> scores(static_cast<size_t>(n_total), 0.0f);
            float max_s = -std::numeric_limits<float>::infinity();

            for (int r = 0; r < n_ring; ++r) {
                const int p = k_min + r;
                const int slot = p % sliding_window;
                const uint16_t* kp = k_ring_fp16 + (static_cast<size_t>(kvh) * sliding_window + slot) * 128u;
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += static_cast<double>(qp[d]) * host_fp16_to_f32(kp[d]);
                scores[r] = static_cast<float>(dot) * scale;
                max_s = std::max(max_s, scores[r]);
            }
            for (int j = 0; j < n_blk; ++j) {
                const float* kp = k_blk + (static_cast<size_t>(j) * kv_heads + kvh) * 128u;
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += static_cast<double>(qp[d]) * kp[d];
                scores[n_ring + j] = static_cast<float>(dot) * scale;
                max_s = std::max(max_s, scores[n_ring + j]);
            }

            double sum_exp = 0.0;
            for (int idx = 0; idx < n_total; ++idx) {
                scores[idx] = std::exp(scores[idx] - max_s);
                sum_exp += scores[idx];
            }
            const double inv_sum = 1.0 / sum_exp;

            float* op = out + (static_cast<size_t>(t) * q_heads + qh) * 128u;
            std::fill(op, op + 128, 0.0f);
            for (int r = 0; r < n_ring; ++r) {
                const int p = k_min + r;
                const int slot = p % sliding_window;
                const uint16_t* vp = v_ring_fp16 + (static_cast<size_t>(kvh) * sliding_window + slot) * 128u;
                const float w = static_cast<float>(scores[r] * inv_sum);
                for (int d = 0; d < 128; ++d) op[d] += w * host_fp16_to_f32(vp[d]);
            }
            for (int j = 0; j < n_blk; ++j) {
                const float* vp = v_blk + (static_cast<size_t>(j) * kv_heads + kvh) * 128u;
                const float w = static_cast<float>(scores[n_ring + j] * inv_sum);
                for (int d = 0; d < 128; ++d) op[d] += w * vp[d];
            }
        }
    }
}

void cpu_matmul(const float* x, const float* w, float* y, int batch, int rows, int cols) {
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + static_cast<size_t>(b) * cols;
        float* yb = y + static_cast<size_t>(b) * rows;
        for (int r = 0; r < rows; ++r) {
            const float* wr = w + static_cast<size_t>(r) * cols;
            double acc = 0.0;
            for (int c = 0; c < cols; ++c) acc += static_cast<double>(xb[c]) * wr[c];
            yb[r] = static_cast<float>(acc);
        }
    }
}

void cpu_matmul_q8_1_act(const float* x, const float* w, float* y, int batch, int rows, int cols) {
    // Quantize x per 32-element block identically to BlockQ8_1 (FP16 scale + int8 round-nearest-even)
    std::vector<float> xq(static_cast<size_t>(batch) * cols, 0.0f);
    const int nb = cols / 32;
    for (int b = 0; b < batch; ++b) {
        const float* xb = x + static_cast<size_t>(b) * cols;
        float* xqb = xq.data() + static_cast<size_t>(b) * cols;
        for (int bi = 0; bi < nb; ++bi) {
            const float* p = xb + bi * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::abs(p[i]));
            const float d = host_fp16_to_f32(host_f32_to_fp16(amax * (1.0f / 127.0f)));
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int q = static_cast<int>(std::nearbyintf(p[i] * id));
                xqb[bi * 32 + i] = d * static_cast<float>(q);
            }
        }
    }
    cpu_matmul(xq.data(), w, y, batch, rows, cols);
}

void cpu_topk16(const float* logits, int n_rows, int vocab_size, float logit_scale,
                int32_t* out_ids, float* out_vals) {
    for (int r = 0; r < n_rows; ++r) {
        const float* row = logits + static_cast<size_t>(r) * vocab_size;
        std::vector<std::pair<float, int32_t>> items(static_cast<size_t>(vocab_size));
        for (int v = 0; v < vocab_size; ++v) items[v] = {row[v] * logit_scale, v};
        std::partial_sort(items.begin(), items.begin() + 16, items.end(),
                          [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                          });
        for (int k = 0; k < 16; ++k) {
            out_vals[r * 16 + k] = items[k].first;
            out_ids[r * 16 + k] = items[k].second;
        }
    }
}

void cpu_selector_walk(int anchor_token_id,
                       const int32_t* cand_ids,
                       const float* unary_vals,
                       const float* gate,
                       const float* pred_f32,
                       const float* succ_f32,
                       int* draft_out,
                       float* probs_opt,
                       int n_draft,
                       int top_k,
                       int rank,
                       bool greedy,
                       float temperature,
                       uint64_t rng_seed) {
    const bool do_sample = (!greedy) && (temperature > 0.0f);
    const float eff_temp = do_sample ? temperature : 1.0f;

    int prev_id = anchor_token_id;
    std::vector<float> cond(static_cast<size_t>(rank));
    std::vector<float> score(static_cast<size_t>(top_k));
    std::vector<float> probs(static_cast<size_t>(top_k));

    for (int s = 0; s < n_draft; ++s) {
        const float* p_row = pred_f32 + static_cast<size_t>(prev_id) * rank;
        const float* g_row = gate + static_cast<size_t>(s) * rank;
        for (int r = 0; r < rank; ++r) cond[r] = p_row[r] * g_row[r];

        int best_k = 0;
        float max_s = -std::numeric_limits<float>::infinity();
        for (int k = 0; k < top_k; ++k) {
            const int32_t cid = cand_ids[s * top_k + k];
            const float* s_row = succ_f32 + static_cast<size_t>(cid) * rank;
            double dot = 0.0;
            for (int r = 0; r < rank; ++r) dot += static_cast<double>(s_row[r]) * cond[r];
            score[k] = unary_vals[s * top_k + k] + static_cast<float>(dot);
            if (score[k] > max_s) {
                max_s = score[k];
                best_k = k;
            }
        }

        int chosen_k = best_k;
        if (do_sample || probs_opt) {
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                probs[k] = std::exp((score[k] - max_s) / eff_temp);
                sum += probs[k];
            }
            for (int k = 0; k < top_k; ++k) {
                probs[k] /= sum;
                if (probs_opt) probs_opt[s * top_k + k] = probs[k];
            }
            if (do_sample) {
                std::vector<int> sorted_idx(static_cast<size_t>(top_k));
                std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
                std::sort(sorted_idx.begin(), sorted_idx.end(), [&](int a, int b) {
                    return cand_ids[s * top_k + a] < cand_ids[s * top_k + b];
                });
                double u = host_splitmix64_uniform01(rng_seed, s);
                for (int k : sorted_idx) {
                    u -= static_cast<double>(probs[k]);
                    if (u < 0.0) {
                        chosen_k = k;
                        break;
                    }
                }
            }
        }

        prev_id = cand_ids[s * top_k + chosen_k];
        draft_out[s] = prev_id;
    }
}

g4::DFlash2Proposal cpu_selector_tree(int anchor, const int32_t* cand, const float* unary,
                                       const float* gate, const float* pred, const float* succ,
                                       int n_draft, int max_nodes, float cutoff, bool tree) {
    constexpr int TopK = g4::kDFlash2SelectorTopK;
    constexpr int Rank = g4::kDFlash2SelectorRank;
    struct Candidate {
        int token;
        int parent;
        int depth;
        int index;
        double probability;
    };
    std::vector<Candidate> selected{{anchor, -1, 0, 0, 1.0}};
    std::vector<Candidate> frontier;
    while (static_cast<int>(selected.size()) < max_nodes) {
        const auto node = selected.back();
        if (node.depth < n_draft) {
            const int r = node.depth;
            std::array<double, TopK> logits{};
            for (int k = 0; k < TopK; ++k) {
                const int token = cand[r * TopK + k];
                double logit = unary[r * TopK + k];
                for (int j = 0; j < Rank; ++j) {
                    logit += static_cast<double>(succ[token * Rank + j]) *
                             (pred[node.token * Rank + j] * gate[r * Rank + j]);
                }
                logits[k] = logit;
            }
            const auto best = std::max_element(logits.begin(), logits.end());
            std::array<double, TopK> exps{};
            for (int k = 0; k < TopK; ++k) exps[k] = std::exp(logits[k] - *best);
            const double sum = std::accumulate(exps.begin(), exps.end(), 0.0);
            for (int k = 0; k < TopK; ++k) {
                if (!tree && k != best - logits.begin()) continue;
                const double prob = exps[k] / sum * (tree ? node.probability : 1.0);
                if (prob >= cutoff) {
                    frontier.push_back({cand[r * TopK + k], static_cast<int>(selected.size()) - 1,
                                        r + 1, k, prob});
                }
            }
        }
        if (frontier.empty()) break;
        auto best = std::min_element(frontier.begin(), frontier.end(), [](const auto& a, const auto& b) {
            return std::tuple(-a.probability, a.depth, a.index, a.parent) <
                   std::tuple(-b.probability, b.depth, b.index, b.parent);
        });
        selected.push_back(*best);
        frontier.erase(best);
    }

    g4::DFlash2Proposal out{};
    auto dfs = [&](auto&& visit, int src, int parent, uint32_t mask) -> void {
        const int dst = out.count++;
        out.token[dst] = static_cast<uint32_t>(selected[src].token);
        out.parent[dst] = parent;
        out.depth[dst] = selected[src].depth;
        out.probability[dst] = static_cast<float>(selected[src].probability);
        out.ancestors[dst] = mask | (1u << dst);
        for (int i = src + 1; i < static_cast<int>(selected.size()); ++i) {
            if (selected[i].parent == src) visit(visit, i, dst, out.ancestors[dst]);
        }
    };
    dfs(dfs, 0, -1, 0u);
    g4::qwen4::compute_gdn_tree_slots(out.parent, out.count, out.save_slot, out.load_slot);
    return out;
}

void test_tree_acceptance() {
    constexpr uint32_t eos = 248046;
    const std::vector<uint32_t> stops{eos};
    g4::DFlash2Proposal tree{};
    tree.count = 4;
    tree.token[0] = 10;
    tree.token[1] = 11;
    tree.token[2] = 12;
    tree.token[3] = 13;
    tree.parent[0] = -1;
    tree.parent[1] = tree.parent[2] = 0;
    tree.parent[3] = 2;
    tree.depth[1] = tree.depth[2] = 1;
    tree.depth[3] = 2;
    tree.ancestors[3] = 13u;
    g4::dflash2_pad_proposal(tree, 6);
    check(tree.count == 4 && tree.token[5] == 10 && tree.parent[5] == 4 && tree.depth[5] == 4 &&
              tree.ancestors[5] == 61u && tree.save_slot[5] == -1 && tree.load_slot[5] == -1,
          "tree padding metadata");
    std::array<int32_t, 6> next{99, -1, 13, 10, -1, -1};
    auto path = g4::dflash2_accept_greedy(tree, next.data(), 8, stops);
    check(path.count == 1 && path.node[0] == 0 && path.emitted[0] == 99, "tree root miss");
    next[0] = 12;
    path = g4::dflash2_accept_greedy(tree, next.data(), 8, stops);
    check(path.count == 3 && path.node[1] == 2 && path.node[2] == 3 && path.emitted[2] == 10,
          "tree sibling hit and padding rejection");
    path = g4::dflash2_accept_greedy(tree, next.data(), 1, stops);
    check(path.count == 1 && path.emitted[0] == 12, "tree output limit leaves bonus uncommitted");
    next[2] = static_cast<int32_t>(eos);
    tree.token[3] = eos;
    path = g4::dflash2_accept_greedy(tree, next.data(), 8, stops);
    check(path.count == 2 && path.node[1] == 2 && path.emitted[1] == eos, "tree EOS leaves stop uncommitted");

    tree.count = 8;
    std::array<int32_t, 8> chain_next{};
    for (int i = 0; i < tree.count; ++i) {
        tree.parent[i] = i - 1;
        tree.token[i] = 100u + static_cast<uint32_t>(i);
        chain_next[i] = 101 + i;
    }
    path = g4::dflash2_accept_greedy(tree, chain_next.data(), 8, stops);
    check(path.count == 8 && path.node[7] == 7 && path.emitted[7] == 108, "tree reaches full trained depth");
    std::cout << "[PASS] CPU tree acceptance (root miss, sibling hit, full depth, padding, EOS, output limit)\n";
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value detected in diff");
        m = std::max(m, std::abs(a[i] - b[i]));
    }
    return m;
}

// ============================================================================
// CPU-Only Validation Suite
// ============================================================================

void test_gguf_inspection(const std::string& path, g4::quant::GgmlType expected_dtype) {
    check(std::filesystem::exists(path), "GGUF file not found: " + path);
    g4::GgufReader r(path);
    check(g4::is_dflash2_model(r), "is_dflash2_model returned false for " + path);

    const auto info = g4::inspect_dflash2(r);
    const auto info_by_path = g4::inspect_dflash2(path);
    check(info.total_weight_bytes == info_by_path.total_weight_bytes, "inspect_dflash2(path) mismatch");
    check(info.weight_arena_bytes >= info.total_weight_bytes, "weight_arena_bytes < total_weight_bytes");
    check(info.scratch_bytes > uint64_t(g4::kDFlash2DraftTokens) * g4::kDFlash2VocabSize * sizeof(float),
          "scratch_bytes must include full d_scratch_arena");
    check((expected_dtype == g4::quant::GgmlType::Q8_0) ? (info.upload_repack_bytes > 0u)
                                                        : (info.upload_repack_bytes == 0u),
          "upload_repack_bytes mismatch for dtype");

    check(info.kv_count == 45u, "expected 45 KV metadata entries, got " + std::to_string(info.kv_count));
    check(info.tensor_count == 81u, "expected 81 tensors, got " + std::to_string(info.tensor_count));
    check(info.block_count == 5u, "block_count != 5");
    check(info.context_length == 1048576ull, "context_length != 1048576");
    check(info.embedding_length == 2048u, "embedding_length != 2048");
    check(info.feed_forward_length == 6144u, "feed_forward_length != 6144");
    check(info.head_count == 16u, "head_count != 16");
    check(info.head_count_kv == 2u, "head_count_kv != 2");
    check(info.key_length == 128u && info.value_length == 128u, "key/value_length != 128");
    check(info.rope_dimension_count == 128u, "rope_dimension_count != 128");
    check(std::abs(info.rope_freq_base - 1e7) < 1.0, "rope_freq_base != 1e7");
    check(std::abs(info.rms_eps - 1e-6) < 1e-10, "rms_eps != 1e-6");
    check(info.block_size == 8u, "block_size != 8");
    check(info.conv_kernel_size == 2u, "conv_kernel_size != 2");
    check(info.conv_group_size == 16u, "conv_group_size != 16");
    check(info.selector_rank == 256u, "selector_rank != 256");
    check(info.selector_top_k == 16u, "selector_top_k != 16");
    check(std::abs(info.logit_scale - 1.0) < 1e-6, "logit_scale != 1.0");
    check(info.sliding_window == 2048u, "sliding_window != 2048");
    check(info.causal == true, "causal != true");
    check(info.mask_token_id == 248077u, "mask_token_id != 248077");
    check(info.vocab_size == 248320u, "vocab_size != 248320");
    check(info.target_layers == std::vector<uint32_t>({20u, 24u, 28u, 32u, 36u}), "target_layers mismatch");
    check(info.sliding_window_pattern == std::vector<bool>({true, true, true, true, true}), "swa pattern mismatch");
    check(info.rope_dimension_sections == std::array<uint32_t, 4>({64u, 0u, 0u, 0u}), "rope sections mismatch");
    check(info.primary_weight_dtype == expected_dtype, "primary_weight_dtype mismatch");
    check(info.total_weight_bytes == r.tensor_byte_size(), "total_weight_bytes != r.tensor_byte_size()");
    check(info.kv_bytes_per_session == 10ull * 1024ull * 1024ull, "kv_bytes_per_session != 10 MiB");

    // Spot-check real tensor payloads are finite on host
    const auto enc_norm_bytes = r.tensor_data("enc.output_norm.weight");
    check(enc_norm_bytes.size() == 2048u * sizeof(float), "enc.output_norm size mismatch");
    const auto* enc_norm = reinterpret_cast<const float*>(enc_norm_bytes.data());
    for (int i = 0; i < 2048; ++i) check(std::isfinite(enc_norm[i]), "non-finite enc.output_norm");

    const auto conv_base_bytes = r.tensor_data("blk.0.attn_conv_base");
    check(conv_base_bytes.size() == 2048u * 2u * 2u * sizeof(float), "attn_conv_base size mismatch");
    const auto* conv_base = reinterpret_cast<const float*>(conv_base_bytes.data());
    for (int i = 0; i < 2048 * 4; ++i) check(std::isfinite(conv_base[i]), "non-finite attn_conv_base");

    std::cout << "[PASS] GGUF inspect (" << g4::quant::ggml_type_name(expected_dtype) << "): "
              << info.kv_count << " KV keys, " << info.tensor_count << " tensors, "
              << std::fixed << std::setprecision(2)
              << (static_cast<double>(info.total_weight_bytes) / (1024.0 * 1024.0))
              << " MiB weights, " << (info.kv_bytes_per_session >> 20) << " MiB/sess KV ring\n";
}

void test_cpu_analytical_references() {
    // 1. Analytical 2-tap dynamic causal convolution check
    {
        constexpr int B = 4;
        constexpr int H = 32;
        constexpr int G = 16; // 2 groups
        std::vector<float> hidden(B * H, 0.0f);
        std::vector<float> dyn(B * 8, 0.0f);  // 4 * n_groups = 8
        std::vector<float> base(4 * H, 0.0f); // 2 sides * 2 taps * H
        std::vector<float> out(B * H, 0.0f);
        std::vector<float> res(B * H, 0.0f);

        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < H; ++d) {
                hidden[t * H + d] = static_cast<float>(t + 1) + 0.1f * static_cast<float>(d);
                res[t * H + d] = 10.0f;
            }
        }
        // side=0: base tap0=1.0, tap1=0.5; dyn tap0=[0.2, -0.1], tap1=[0.3, 0.4]
        for (int d = 0; d < H; ++d) {
            base[0 * H + d] = 1.0f;
            base[1 * H + d] = 0.5f;
            base[2 * H + d] = 2.0f;
            base[3 * H + d] = -0.25f;
        }
        for (int t = 0; t < B; ++t) {
            dyn[t * 8 + 0] = 0.2f;  dyn[t * 8 + 1] = -0.1f; // side=0 tap=0 g=0,1
            dyn[t * 8 + 2] = 0.3f;  dyn[t * 8 + 3] = 0.4f;  // side=0 tap=1 g=0,1
            dyn[t * 8 + 4] = 0.5f;  dyn[t * 8 + 5] = 0.25f; // side=1 tap=0 g=0,1
            dyn[t * 8 + 6] = -0.5f; dyn[t * 8 + 7] = 0.75f; // side=1 tap=1 g=0,1
        }

        cpu_conv_2tap(hidden.data(), dyn.data(), base.data(), out.data(), nullptr, B, H, G, 0);
        // t=0 must have hard zero left pad: out[0, d=0] = (1.0 + 0.2) * 1.0 = 1.2
        check(std::abs(out[0 * H + 0] - 1.2f) < 1e-6f, "conv_2tap side=0 t=0 g=0 mismatch");
        // t=0 g=1 (d=16): (1.0 - 0.1) * (1.0 + 1.6) = 0.9 * 2.6 = 2.34
        check(std::abs(out[0 * H + 16] - 2.34f) < 1e-5f, "conv_2tap side=0 t=0 g=1 mismatch");
        // t=1 g=0 (d=0): (1.0 + 0.2) * 2.0 + (0.5 + 0.3) * 1.0 = 2.4 + 0.8 = 3.2
        check(std::abs(out[1 * H + 0] - 3.2f) < 1e-6f, "conv_2tap side=0 t=1 g=0 mismatch");

        cpu_conv_2tap(hidden.data(), dyn.data(), base.data(), out.data(), res.data(), B, H, G, 1);
        // side=1 with residual=10.0, t=1 g=1 (d=16):
        // w0 = 2.0 + 0.25 = 2.25, w1 = -0.25 + 0.75 = 0.5
        // x[1,16] = 3.6, x[0,16] = 2.6 -> 10.0 + 2.25*3.6 + 0.5*2.6 = 10.0 + 8.1 + 1.3 = 19.4
        check(std::abs(out[1 * H + 16] - 19.4f) < 1e-5f, "conv_2tap side=1 residual mismatch");
    }

    // 2. Analytical NeoX-128 RoPE + Causal SWA Attention (wrap-around & causality)
    {
        std::array<float, 128> v{};
        std::array<float, 128> w{};
        w.fill(1.0f);
        v[0] = 1.0f;
        v[64] = 0.0f;
        // At pos=0: RMSNorm scales by sqrt(128), RoPE is identity
        auto v0 = v;
        cpu_head_norm_rope_neox128(v0.data(), w.data(), 0, 0.0f, 1e7);
        check(std::abs(v0[0] - std::sqrt(128.0f)) < 1e-5f && std::abs(v0[64]) < 1e-6f,
              "NeoX-128 RoPE pos=0 identity mismatch");
        // At pos=1, pair 0 has theta = 1.0 rad -> (cos(1), sin(1)) * sqrt(128)
        auto v1 = v;
        cpu_head_norm_rope_neox128(v1.data(), w.data(), 1, 0.0f, 1e7);
        const float mag = std::sqrt(128.0f);
        check(std::abs(v1[0] - mag * std::cos(1.0f)) < 1e-4f &&
              std::abs(v1[64] - mag * std::sin(1.0f)) < 1e-4f,
              "NeoX-128 RoPE pos=1 rotation mismatch");

        // Causality & SWA boundary test:
        // Place huge value at ring pos=0, normal values at ring pos=1..2047, query at pos_start=2048.
        // For t=0 (pos_q=2048): pos_q - 0 = 2048 >= W(2048), so ring pos=0 MUST be masked out!
        constexpr int W = 2048;
        constexpr int KVH = 2;
        constexpr int QH = 16;
        constexpr int B = 4;
        std::vector<uint16_t> k_ring(KVH * W * 128, 0);
        std::vector<uint16_t> v_ring(KVH * W * 128, 0);
        // Set ring slot 0 (pos=0) to huge V=1000.0 and K=1.0
        for (int h = 0; h < KVH; ++h) {
            for (int d = 0; d < 128; ++d) {
                k_ring[(h * W + 0) * 128 + d] = host_f32_to_fp16(1.0f);
                v_ring[(h * W + 0) * 128 + d] = host_f32_to_fp16(1000.0f);
            }
            // Set ring slot 2047 (pos=2047) to K=1.0, V=2.0
            for (int d = 0; d < 128; ++d) {
                k_ring[(h * W + 2047) * 128 + d] = host_f32_to_fp16(1.0f);
                v_ring[(h * W + 2047) * 128 + d] = host_f32_to_fp16(2.0f);
            }
        }
        std::vector<float> q_blk(B * QH * 128, 1.0f);
        std::vector<float> k_blk(B * KVH * 128, 0.0f);
        std::vector<float> v_blk(B * KVH * 128, 0.0f);
        // Put V=500.0 at future block position t=1 (must NOT leak into t=0!)
        for (int h = 0; h < KVH; ++h) {
            for (int d = 0; d < 128; ++d) {
                k_blk[(0 * KVH + h) * 128 + d] = 1.0f;
                v_blk[(0 * KVH + h) * 128 + d] = 2.0f;
                k_blk[(1 * KVH + h) * 128 + d] = 10.0f;
                v_blk[(1 * KVH + h) * 128 + d] = 500.0f;
            }
        }
        std::vector<float> out(B * QH * 128, 0.0f);
        // Only pos=2047 and pos=0 were non-zero in ring, ctx_pos_begin=0, pos_start=2048.
        // For t=0: k_min = max(0, 2048 - 2047) = 1 -> pos=0 excluded!
        // All attended ring keys (1..2046 have K=0,V=0; 2047 has K=1,V=2) and block j=0 (K=1,V=2)
        // have V <= 2.0 -> output at t=0 MUST be <= 2.0 (if pos=0 or block j=1 leaked, it would be > 50!).
        cpu_causal_swa_attn(q_blk.data(), k_blk.data(), v_blk.data(),
                            k_ring.data(), v_ring.data(), out.data(),
                            B, 2048, 0, QH, KVH, W);
        check(out[0] > 0.0f && out[0] <= 2.001f,
              "SWA boundary or causal mask violated at t=0: got " + std::to_string(out[0]));
        // For t=1, block j=1 (K=10 -> huge dot, V=500) IS visible -> output must be near 500!
        check(out[1 * QH * 128] > 499.0f,
              "Causal block j=1 not attended at t=1: got " + std::to_string(out[1 * QH * 128]));
    }

    // 3. Analytical Top-16 Bilinear Selector Walk (Greedy + Probabilistic)
    {
        constexpr int kDraft = 3;
        constexpr int kTopK = 4;
        constexpr int kRank = 8;
        constexpr int kVocab = 16;

        std::vector<float> pred(kVocab * kRank, 0.0f);
        std::vector<float> succ(kVocab * kRank, 0.0f);
        std::vector<float> gate(kDraft * kRank, 1.0f);
        std::vector<int32_t> cand = {
            2, 3, 4, 5,
            6, 7, 8, 9,
            10, 11, 12, 13,
        };
        std::vector<float> unary = {
            1.0f, 0.9f, 0.1f, 0.0f,
            0.5f, 0.5f, 0.5f, 0.5f,
            0.2f, 0.2f, 0.2f, 0.2f,
        };
        // Anchor = 1: pred[1] favors succ[3] (+2.0) over succ[2] (0.0) -> overrides unary (0.9+2 > 1.0)!
        pred[1 * kRank + 0] = 1.0f;
        succ[3 * kRank + 0] = 2.0f;
        // Step 1: prev=3 -> pred[3] favors succ[8] (+3.0)
        pred[3 * kRank + 1] = 1.0f;
        succ[8 * kRank + 1] = 3.0f;
        // Step 2: prev=8 -> pred[8] favors succ[13] (+4.0)
        pred[8 * kRank + 2] = 1.0f;
        succ[13 * kRank + 2] = 4.0f;

        std::array<int, kDraft> draft_greedy{};
        std::array<float, kDraft * kTopK> probs{};
        cpu_selector_walk(1, cand.data(), unary.data(), gate.data(),
                          pred.data(), succ.data(),
                          draft_greedy.data(), probs.data(),
                          kDraft, kTopK, kRank, true, 1.0f, 42ull);
        check(draft_greedy[0] == 3 && draft_greedy[1] == 8 && draft_greedy[2] == 13,
              "CPU selector greedy walk mismatch");
        // Verify probs sum to 1 at each step
        for (int s = 0; s < kDraft; ++s) {
            float psum = 0.0f;
            for (int k = 0; k < kTopK; ++k) psum += probs[s * kTopK + k];
            check(std::abs(psum - 1.0f) < 1e-5f, "selector probs do not sum to 1");
        }

        // Verify probabilistic sampling is deterministic for same seed and valid token IDs
        std::array<int, kDraft> draft_s1{}, draft_s2{};
        cpu_selector_walk(1, cand.data(), unary.data(), gate.data(),
                          pred.data(), succ.data(),
                          draft_s1.data(), nullptr,
                          kDraft, kTopK, kRank, false, 1.0f, 12345ull);
        cpu_selector_walk(1, cand.data(), unary.data(), gate.data(),
                          pred.data(), succ.data(),
                          draft_s2.data(), nullptr,
                          kDraft, kTopK, kRank, false, 1.0f, 12345ull);
        check(draft_s1 == draft_s2, "probabilistic selector not deterministic for same seed");
    }

    std::cout << "[PASS] CPU analytical references (conv_2tap, NeoX-128 RoPE + causal SWA, bilinear selector)\n";
}

// ============================================================================
// GPU Kernel-by-Kernel Parity & Full End-to-End Parity + 5-Trial Latency Suite
// ============================================================================

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) hip_ok(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
    }
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        check(h.size() <= count, "DevBuf::upload overflow");
        hip_ok(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "H2D");
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        hip_ok(hipMemcpy(h.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost), "D2H");
    }
};

void test_gpu_selector_tree() {
    constexpr int B = g4::kDFlash2MaxSessions;
    constexpr int D = g4::kDFlash2DraftTokens;
    constexpr int TopK = g4::kDFlash2SelectorTopK;
    constexpr int Rank = g4::kDFlash2SelectorRank;
    constexpr int Vocab = 127;
    std::vector<int32_t> cand(B * D * TopK);
    std::vector<float> unary(B * D * TopK), gate(B * D * Rank);
    std::vector<float> pred(Vocab * Rank), succ(Vocab * Rank);
    for (int r = 0; r < B * D; ++r) {
        const int seq = r / D;
        for (int k = 0; k < TopK; ++k) {
            cand[r * TopK + k] = (r * 17 + k * 7) % Vocab;
            // Uniform ties, peaked chains, and two families of branching scores.
            unary[r * TopK + k] = seq == 0 ? 0.0f :
                                 seq == 1 ? -6.0f * k :
                                 seq == 2 ? deterministic_val(r * TopK + k, 2.5f) :
                                            -0.4f * k + deterministic_val(r * TopK + k, 0.6f);
        }
        for (int j = 0; j < Rank; ++j) {
            gate[r * Rank + j] = seq == 0 ? 0.0f : deterministic_val(r * Rank + j, 0.7f);
        }
    }
    for (int i = 0; i < Vocab * Rank; ++i) {
        pred[i] = deterministic_val(i + 837, 0.36f);
        succ[i] = deterministic_val(i + 5621, 0.45f);
    }

    using namespace g4;
    using namespace dflash2_ops;
    DFlash2BatchDraftDeviceParams params{};
    DevBuf<DFlash2BatchDraftDeviceParams> d_params(1);
    DevBuf<DFlash2Proposal> d_proposals(B);
    DevBuf<int32_t> d_cand(cand.size());
    DevBuf<float> d_unary(unary.size()), d_gate(gate.size());
    d_cand.upload(cand);
    d_unary.upload(unary);
    d_gate.upload(gate);

    auto run = [&](const quant::TensorRef& rp, const quant::TensorRef& rs,
                   const std::vector<float>& pred_ref, const std::vector<float>& succ_ref) {
        const std::array shapes{
            std::tuple{1, 16, 0.0f, true}, std::tuple{2, 16, 0.1f, true},
            std::tuple{3, 8, 0.05f, true}, std::tuple{4, 8, 0.2f, true},
            std::tuple{4, 8, 0.0f, false}, std::tuple{3, 8, 0.1f, false},
            std::tuple{2, 4, 1.0f, false}, std::tuple{4, 2, 0.3f, true}};
        hipStream_t stream{};
        hip_ok(hipStreamCreate(&stream), "selector test stream");
        for (const auto& [batch, budget, cutoff, tree] : shapes) {
            hipGraph_t graph{};
            hipGraphExec_t exec{};
            hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture selector");
            selector_tree(d_cand.ptr, d_unary.ptr, d_gate.ptr, rp, rs, batch, D,
                          d_params.ptr, {d_proposals.ptr, budget, cutoff, tree}, stream);
            hip_ok(hipStreamEndCapture(stream, &graph), "end selector capture");
            hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate selector");
            for (int trial = 0; trial < 2; ++trial) {
                for (int s = 0; s < batch; ++s) params.sess[s].anchor_token_id = 17 * s + trial;
                d_params.upload({params});
                hip_ok(hipGraphLaunch(exec, stream), "replay selector");
                hip_ok(hipStreamSynchronize(stream), "sync selector");
                std::vector<DFlash2Proposal> actual;
                d_proposals.download(actual);
                for (int s = 0; s < batch; ++s) {
                    const auto expected = cpu_selector_tree(params.sess[s].anchor_token_id,
                        cand.data() + s * D * TopK, unary.data() + s * D * TopK,
                        gate.data() + s * D * Rank, pred_ref.data(), succ_ref.data(), D, budget, cutoff, tree);
                    check(actual[s].count == expected.count, "selector tree node count");
                    for (int i = 0; i < expected.count; ++i) {
                        const auto& a = actual[s];
                        check(a.token[i] == expected.token[i] && a.parent[i] == expected.parent[i] &&
                              a.depth[i] == expected.depth[i] && a.ancestors[i] == expected.ancestors[i] &&
                              a.save_slot[i] == expected.save_slot[i] && a.load_slot[i] == expected.load_slot[i],
                              "selector token, DFS order, ancestry or branch slots");
                        check(std::abs(a.probability[i] - expected.probability[i]) < 2e-6f,
                              "selector proposal probability");
                    }
                }
            }
            hip_ok(hipGraphExecDestroy(exec), "destroy selector exec");
            hip_ok(hipGraphDestroy(graph), "destroy selector graph");
        }
        hip_ok(hipStreamDestroy(stream), "destroy selector stream");
    };

    std::vector<uint16_t> pred_bf16(pred.size()), succ_bf16(succ.size());
    std::vector<float> pred_ref(pred.size()), succ_ref(succ.size());
    for (size_t i = 0; i < pred.size(); ++i) {
        pred_bf16[i] = host_f32_to_bf16(pred[i]);
        succ_bf16[i] = host_f32_to_bf16(succ[i]);
        pred_ref[i] = host_bf16_to_f32(pred_bf16[i]);
        succ_ref[i] = host_bf16_to_f32(succ_bf16[i]);
    }
    DevBuf<uint16_t> d_pred_bf16(pred.size()), d_succ_bf16(succ.size());
    d_pred_bf16.upload(pred_bf16);
    d_succ_bf16.upload(succ_bf16);
    run({d_pred_bf16.ptr, quant::GgmlType::BF16, Vocab, Rank, 1},
        {d_succ_bf16.ptr, quant::GgmlType::BF16, Vocab, Rank, 1}, pred_ref, succ_ref);
    const auto pred_q8 = host_quantize_q8_0(pred, Vocab, Rank);
    const auto succ_q8 = host_quantize_q8_0(succ, Vocab, Rank);
    DevBuf<quant::BlockQ8_0> d_pred_q8(pred_q8.size()), d_succ_q8(succ_q8.size());
    d_pred_q8.upload(pred_q8);
    d_succ_q8.upload(succ_q8);
    const auto dtype = quant::GgmlType::Q8_0;
    run({d_pred_q8.ptr, dtype, Vocab, Rank, 1}, {d_succ_q8.ptr, dtype, Vocab, Rank, 1},
        host_dequant_tensor(reinterpret_cast<const uint8_t*>(pred_q8.data()), dtype, Vocab, Rank),
        host_dequant_tensor(reinterpret_cast<const uint8_t*>(succ_q8.data()), dtype, Vocab, Rank));
    std::cout << "[PASS] GPU selector CPU parity and HIP Graph replay (BF16 + Q8_0, B=1..4)\n";
}

void test_gpu_tree_tap_gather() {
    constexpr int B = g4::kDFlash2MaxSessions;
    constexpr int N = 8;
    constexpr int K = g4::kDFlash2BlockSize;
    constexpr int H = g4::kDFlash2AuxInputDim;
    std::vector<float> aux(B * N * H);
    std::iota(aux.begin(), aux.end(), 1.0f);
    std::vector<float> sentinel(B * K * H, -1.0f);
    DevBuf<float> d_aux(aux.size()), d_compact(sentinel.size());
    DevBuf<int32_t> d_nodes(B * K), d_counts(B);
    d_aux.upload(aux);
    hipStream_t stream{};
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hip_ok(hipStreamCreate(&stream), "tap gather stream");
    hip_ok(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "capture tap gather");
    g4::dflash2_ops::gather_accepted_aux(d_aux.ptr, d_compact.ptr, d_nodes.ptr, d_counts.ptr, B, N, stream);
    hip_ok(hipStreamEndCapture(stream, &graph), "end tap gather capture");
    hip_ok(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate tap gather");

    const std::array paths{
        std::array<std::vector<int>, B>{{{0, 4, 5}, {}, {0, 1, 6, 7}, {0}}},
        std::array<std::vector<int>, B>{{{}, {0, 3, 7}, {0}, {0, 1, 3, 6}}}};
    for (const auto& replay : paths) {
        std::vector<int32_t> count(B), nodes(B * K, -1);
        auto expected = sentinel;
        int dst = 0;
        for (int s = 0; s < B; ++s) {
            count[s] = static_cast<int32_t>(replay[s].size());
            for (int i = 0; i < count[s]; ++i) {
                const int node = replay[s][i];
                nodes[s * K + i] = node;
                std::copy_n(aux.data() + (s * N + node) * H, H, expected.data() + dst++ * H);
            }
        }
        d_compact.upload(sentinel);
        d_nodes.upload(nodes);
        d_counts.upload(count);
        hip_ok(hipGraphLaunch(exec, stream), "replay tap gather");
        hip_ok(hipStreamSynchronize(stream), "synchronize tap gather");
        std::vector<float> got;
        d_compact.download(got);
        check(got == expected, "HIP Graph tap gather must copy only committed nodes");
    }
    hip_ok(hipGraphExecDestroy(exec), "destroy tap gather exec");
    hip_ok(hipGraphDestroy(graph), "destroy tap gather graph");
    hip_ok(hipStreamDestroy(stream), "destroy tap gather stream");
    std::cout << "[PASS] Winning-path mixed tap gather is exact across HIP Graph replays\n";
}

void test_gpu_kernels() {
    // 1. conv_2tap (side=0 + Q8_1, side=1 + residual)
    {
        constexpr int B = 8, H = 2048, G = 16, n_groups = H / G;
        std::vector<float> h_in(B * H), h_dyn(B * 4 * n_groups), h_base(4 * H), h_res(B * H);
        for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = deterministic_val(i + 10, 0.5f);
        for (size_t i = 0; i < h_dyn.size(); ++i) h_dyn[i] = deterministic_val(i + 20000, 0.2f);
        for (size_t i = 0; i < h_base.size(); ++i) h_base[i] = deterministic_val(i + 40000, 0.5f);
        for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = deterministic_val(i + 60000, 0.5f);

        DevBuf<float> d_in(h_in.size()), d_dyn(h_dyn.size()), d_base(h_base.size()),
                      d_res(h_res.size()), d_out(h_in.size());
        DevBuf<g4::quant::BlockQ8_1> d_q8(B * (H / 32));
        d_in.upload(h_in); d_dyn.upload(h_dyn); d_base.upload(h_base); d_res.upload(h_res);

        std::vector<float> ref(B * H), got(B * H);
        cpu_conv_2tap(h_in.data(), h_dyn.data(), h_base.data(), ref.data(), nullptr, B, H, G, 0);
        g4::dflash2_ops::conv_2tap(d_in.ptr, d_dyn.ptr, d_base.ptr, d_out.ptr, nullptr, d_q8.ptr, B, H, G, 0);
        hip_ok(hipDeviceSynchronize(), "conv_2tap s0");
        d_out.download(got);
        const float diff0 = max_abs_diff(ref.data(), got.data(), ref.size());
        check(diff0 < 1e-5f, "GPU conv_2tap side=0 diff=" + std::to_string(diff0));

        cpu_conv_2tap(h_in.data(), h_dyn.data(), h_base.data(), ref.data(), h_res.data(), B, H, G, 1);
        g4::dflash2_ops::conv_2tap(d_in.ptr, d_dyn.ptr, d_base.ptr, d_out.ptr, d_res.ptr, nullptr, B, H, G, 1);
        hip_ok(hipDeviceSynchronize(), "conv_2tap s1");
        d_out.download(got);
        const float diff1 = max_abs_diff(ref.data(), got.data(), ref.size());
        check(diff1 < 1e-5f, "GPU conv_2tap side=1 diff=" + std::to_string(diff1));
        std::cout << "[PASS] GPU conv_2tap parity: side0=" << diff0 << ", side1=" << diff1 << "\n";
    }

    // 2. kv_inject_ring + qk_norm_rope + causal_swa_attn (including wrapped W=2048 ring!)
    {
        constexpr int QH = 16, KVH = 2, D = 128, W = 2048, B = 8;
        constexpr int n_inject = 2060; // Wraps around W=2048!
        std::vector<float> h_k_raw(n_inject * KVH * D), h_v_raw(n_inject * KVH * D);
        std::vector<float> h_q_norm(D), h_k_norm(D);
        for (size_t i = 0; i < h_k_raw.size(); ++i) {
            h_k_raw[i] = deterministic_val(i + 100, 0.3f);
            h_v_raw[i] = deterministic_val(i + 900000, 0.3f);
        }
        for (int d = 0; d < D; ++d) {
            h_q_norm[d] = 0.8f + deterministic_val(d + 5, 0.2f);
            h_k_norm[d] = 0.9f + deterministic_val(d + 500, 0.2f);
        }

        std::vector<uint16_t> h_k_ring_ref(KVH * W * D, 0), h_v_ring_ref(KVH * W * D, 0);
        cpu_kv_inject_ring(h_k_raw.data(), h_v_raw.data(), h_k_norm.data(),
                           h_k_ring_ref.data(), h_v_ring_ref.data(),
                           n_inject, 0, KVH, W, 1e-6f, 1e7);

        DevBuf<float> d_k_raw(h_k_raw.size()), d_v_raw(h_v_raw.size()),
                      d_q_norm(D), d_k_norm(D);
        DevBuf<uint16_t> d_k_ring(KVH * W * D), d_v_ring(KVH * W * D);
        d_k_raw.upload(h_k_raw); d_v_raw.upload(h_v_raw);
        d_q_norm.upload(h_q_norm); d_k_norm.upload(h_k_norm);
        hip_ok(hipMemset(d_k_ring.ptr, 0, d_k_ring.count * sizeof(uint16_t)), "zero k_ring");
        hip_ok(hipMemset(d_v_ring.ptr, 0, d_v_ring.count * sizeof(uint16_t)), "zero v_ring");

        g4::dflash2_ops::kv_inject_ring(d_k_raw.ptr, d_v_raw.ptr, d_k_norm.ptr,
                                        reinterpret_cast<__half*>(d_k_ring.ptr),
                                        reinterpret_cast<__half*>(d_v_ring.ptr),
                                        n_inject, 0, KVH, D, W, 1e-6f, 1e7);
        hip_ok(hipDeviceSynchronize(), "kv_inject_ring");

        std::vector<uint16_t> h_k_ring_got, h_v_ring_got;
        d_k_ring.download(h_k_ring_got);
        d_v_ring.download(h_v_ring_got);
        float max_k_ring_diff = 0.0f, max_v_ring_diff = 0.0f;
        for (size_t i = 0; i < h_k_ring_ref.size(); ++i) {
            max_k_ring_diff = std::max(max_k_ring_diff,
                std::abs(host_fp16_to_f32(h_k_ring_ref[i]) - host_fp16_to_f32(h_k_ring_got[i])));
            max_v_ring_diff = std::max(max_v_ring_diff,
                std::abs(host_fp16_to_f32(h_v_ring_ref[i]) - host_fp16_to_f32(h_v_ring_got[i])));
        }
        check(max_k_ring_diff < 5e-3f && max_v_ring_diff < 1e-4f, "kv_inject_ring diff too large");

        // Now run qk_norm_rope + causal_swa_attn at pos_start = 2060
        std::vector<float> h_q(B * QH * D), h_k(B * KVH * D), h_v(B * KVH * D);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = deterministic_val(i + 2000000, 0.3f);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = deterministic_val(i + 3000000, 0.3f);
            h_v[i] = deterministic_val(i + 4000000, 0.3f);
        }
        auto h_q_ref = h_q;
        auto h_k_ref = h_k;
        for (int t = 0; t < B; ++t) {
            for (int h = 0; h < QH; ++h)
                cpu_head_norm_rope_neox128(h_q_ref.data() + (t * QH + h) * D, h_q_norm.data(), n_inject + t, 1e-6f, 1e7);
            for (int h = 0; h < KVH; ++h)
                cpu_head_norm_rope_neox128(h_k_ref.data() + (t * KVH + h) * D, h_k_norm.data(), n_inject + t, 1e-6f, 1e7);
        }
        std::vector<float> h_attn_ref(B * QH * D);
        cpu_causal_swa_attn(h_q_ref.data(), h_k_ref.data(), h_v.data(),
                            h_k_ring_ref.data(), h_v_ring_ref.data(),
                            h_attn_ref.data(), B, n_inject, n_inject - W, QH, KVH, W);

        DevBuf<float> d_q(h_q.size()), d_k(h_k.size()), d_v(h_v.size()), d_out(B * QH * D);
        d_q.upload(h_q); d_k.upload(h_k); d_v.upload(h_v);
        g4::dflash2_ops::qk_norm_rope(d_q.ptr, d_k.ptr, d_q_norm.ptr, d_k_norm.ptr,
                                      B, n_inject, QH, KVH, D, 1e-6f, 1e7);
        g4::dflash2_ops::causal_swa_attn(d_q.ptr, d_k.ptr, d_v.ptr,
                                         reinterpret_cast<const __half*>(d_k_ring.ptr),
                                         reinterpret_cast<const __half*>(d_v_ring.ptr),
                                         d_out.ptr, B, n_inject, n_inject - W, QH, KVH, D, W);
        hip_ok(hipDeviceSynchronize(), "causal_swa_attn");
        std::vector<float> h_attn_got;
        d_out.download(h_attn_got);
        const float attn_diff = max_abs_diff(h_attn_ref.data(), h_attn_got.data(), h_attn_ref.size());
        check(attn_diff < 5e-4f, "GPU causal_swa_attn diff=" + std::to_string(attn_diff));
        std::cout << "[PASS] GPU kv_inject_ring + qk_norm_rope + causal_swa_attn parity: "
                  << "k_ring=" << max_k_ring_diff << ", attn=" << attn_diff << "\n";
    }

    // 3. B=8 GEMV parity (BF16, packed Q8_0, Row-Local SoA Q8_0, fused FFN gate+up+SiLU)
    {
        constexpr int B = 8, M = 512, K = 2048;
        std::vector<float> h_x(B * K), h_w1(M * K), h_w2(M * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = deterministic_val(i + 11, 0.25f);
        for (size_t i = 0; i < h_w1.size(); ++i) {
            h_w1[i] = deterministic_val(i + 50000, 0.1f);
            h_w2[i] = deterministic_val(i + 1500000, 0.1f);
        }

        // BF16 weights
        std::vector<uint16_t> h_w1_bf16(M * K), h_w2_bf16(M * K);
        std::vector<float> h_w1_bf16_f32(M * K), h_w2_bf16_f32(M * K);
        for (size_t i = 0; i < h_w1.size(); ++i) {
            h_w1_bf16[i] = host_f32_to_bf16(h_w1[i]);
            h_w2_bf16[i] = host_f32_to_bf16(h_w2[i]);
            h_w1_bf16_f32[i] = host_bf16_to_f32(h_w1_bf16[i]);
            h_w2_bf16_f32[i] = host_bf16_to_f32(h_w2_bf16[i]);
        }

        DevBuf<float> d_x(h_x.size()), d_y(B * M);
        DevBuf<uint16_t> d_w1_bf16(h_w1_bf16.size()), d_w2_bf16(h_w2_bf16.size());
        d_x.upload(h_x); d_w1_bf16.upload(h_w1_bf16); d_w2_bf16.upload(h_w2_bf16);

        g4::quant::TensorRef r1_bf16{d_w1_bf16.ptr, g4::quant::GgmlType::BF16, M, K, 1};
        g4::quant::TensorRef r2_bf16{d_w2_bf16.ptr, g4::quant::GgmlType::BF16, M, K, 1};

        std::vector<float> y_ref(B * M), y_got(B * M);
        cpu_matmul(h_x.data(), h_w1_bf16_f32.data(), y_ref.data(), B, M, K);
        g4::dflash2_ops::gemv_b8(r1_bf16, false, d_x.ptr, nullptr, d_y.ptr, B);
        hip_ok(hipDeviceSynchronize(), "gemv_b8 bf16");
        d_y.download(y_got);
        const float bf16_diff = max_abs_diff(y_ref.data(), y_got.data(), y_ref.size());
        check(bf16_diff < 1e-4f, "GPU BF16 gemv_b8 diff=" + std::to_string(bf16_diff));

        // Fused FFN gate+up+SiLU BF16
        std::vector<float> y2_ref(B * M), ffn_ref(B * M);
        cpu_matmul(h_x.data(), h_w2_bf16_f32.data(), y2_ref.data(), B, M, K);
        for (size_t i = 0; i < ffn_ref.size(); ++i) {
            ffn_ref[i] = (y_ref[i] / (1.0f + std::exp(-y_ref[i]))) * y2_ref[i];
        }
        g4::dflash2_ops::gemv_ffn_gate_up_silu_b8(r1_bf16, r2_bf16, false, d_x.ptr, nullptr, d_y.ptr, B);
        hip_ok(hipDeviceSynchronize(), "ffn bf16");
        d_y.download(y_got);
        const float ffn_bf16_diff = max_abs_diff(ffn_ref.data(), y_got.data(), ffn_ref.size());
        check(ffn_bf16_diff < 1e-4f, "GPU BF16 ffn_gate_up_silu diff=" + std::to_string(ffn_bf16_diff));

        // Q8_0 packed & Row-Local SoA
        auto h_w1_q8 = host_quantize_q8_0(h_w1, M, K);
        auto h_w1_q8_f32 = host_dequant_tensor(reinterpret_cast<const uint8_t*>(h_w1_q8.data()),
                                               g4::quant::GgmlType::Q8_0, M, K);
        DevBuf<g4::quant::BlockQ8_0> d_w1_q8(h_w1_q8.size());
        DevBuf<uint8_t> d_w1_soa(h_w1_q8.size() * sizeof(g4::quant::BlockQ8_0));
        DevBuf<g4::quant::BlockQ8_1> d_x_q8(B * (K / 32));
        d_w1_q8.upload(h_w1_q8);
        g4::quant::TensorRef r1_q8{d_w1_q8.ptr, g4::quant::GgmlType::Q8_0, M, K, 1};
        g4::quant::TensorRef r1_soa{d_w1_soa.ptr, g4::quant::GgmlType::Q8_0, M, K, 1};
        g4::quant::repack_q8_0_to_soa(r1_q8, d_w1_soa.ptr);
        g4::quant::quant_q8_1_vec(d_x.ptr, d_x_q8.ptr, B, K);

        cpu_matmul(h_x.data(), h_w1_q8_f32.data(), y_ref.data(), B, M, K);
        g4::dflash2_ops::gemv_b8(r1_q8, false, nullptr, d_x_q8.ptr, d_y.ptr, B);
        hip_ok(hipDeviceSynchronize(), "gemv_b8 q8_0 packed");
        d_y.download(y_got);
        const float q8_pack_diff = max_abs_diff(y_ref.data(), y_got.data(), y_ref.size());

        std::vector<float> y_soa_got(B * M);
        g4::dflash2_ops::gemv_b8(r1_soa, true, nullptr, d_x_q8.ptr, d_y.ptr, B);
        hip_ok(hipDeviceSynchronize(), "gemv_b8 q8_0 soa");
        d_y.download(y_soa_got);
        const float q8_soa_diff = max_abs_diff(y_got.data(), y_soa_got.data(), y_got.size());

        // Exact Q8_1-activation CPU parity check for gemv_b8(Q8_0)
        std::vector<float> y_q8_exact_ref(B * M);
        cpu_matmul_q8_1_act(h_x.data(), h_w1_q8_f32.data(), y_q8_exact_ref.data(), B, M, K);
        const float q8_exact_diff = max_abs_diff(y_q8_exact_ref.data(), y_got.data(), y_q8_exact_ref.size());

        // Fused FFN gate+up+SiLU Q8_0 SoA exact parity check
        auto h_w2_q8 = host_quantize_q8_0(h_w2, M, K);
        auto h_w2_q8_f32 = host_dequant_tensor(reinterpret_cast<const uint8_t*>(h_w2_q8.data()),
                                               g4::quant::GgmlType::Q8_0, M, K);
        DevBuf<g4::quant::BlockQ8_0> d_w2_q8(h_w2_q8.size());
        DevBuf<uint8_t> d_w2_soa(h_w2_q8.size() * sizeof(g4::quant::BlockQ8_0));
        d_w2_q8.upload(h_w2_q8);
        g4::quant::TensorRef r2_q8{d_w2_q8.ptr, g4::quant::GgmlType::Q8_0, M, K, 1};
        g4::quant::TensorRef r2_soa{d_w2_soa.ptr, g4::quant::GgmlType::Q8_0, M, K, 1};
        g4::quant::repack_q8_0_to_soa(r2_q8, d_w2_soa.ptr);
        std::vector<float> y2_q8_exact_ref(B * M), ffn_q8_ref(B * M), ffn_q8_got(B * M);
        cpu_matmul_q8_1_act(h_x.data(), h_w2_q8_f32.data(), y2_q8_exact_ref.data(), B, M, K);
        for (size_t i = 0; i < ffn_q8_ref.size(); ++i) {
            ffn_q8_ref[i] = (y_q8_exact_ref[i] / (1.0f + std::exp(-y_q8_exact_ref[i]))) * y2_q8_exact_ref[i];
        }
        g4::dflash2_ops::gemv_ffn_gate_up_silu_b8(r1_soa, r2_soa, true, nullptr, d_x_q8.ptr, d_y.ptr, B);
        hip_ok(hipDeviceSynchronize(), "ffn q8_0 soa");
        d_y.download(ffn_q8_got);
        const float ffn_q8_diff = max_abs_diff(ffn_q8_ref.data(), ffn_q8_got.data(), ffn_q8_ref.size());

        // Check rmsnorm + conv_2tap fused BlockQ8_1 emission matches standalone quant_q8_1_vec bit-for-bit
        DevBuf<g4::quant::BlockQ8_1> d_x_q8_ref(B * (K / 32));
        DevBuf<float> d_ones(K), d_rn_out(B * K);
        d_ones.upload(std::vector<float>(K, 1.0f));
        g4::dflash2_ops::rmsnorm(d_x.ptr, d_ones.ptr, d_rn_out.ptr, d_x_q8.ptr, B, K, 1e-6f);
        g4::quant::quant_q8_1_vec(d_rn_out.ptr, d_x_q8_ref.ptr, B, K);
        hip_ok(hipDeviceSynchronize(), "rmsnorm q8_1 parity");
        std::vector<g4::quant::BlockQ8_1> h_q8_a, h_q8_b;
        d_x_q8.download(h_q8_a);
        d_x_q8_ref.download(h_q8_b);
        check(std::memcmp(h_q8_a.data(), h_q8_b.data(), h_q8_a.size() * sizeof(g4::quant::BlockQ8_1)) == 0,
              "rmsnorm fused Q8_1 differs from quant_q8_1_vec");

        check(q8_pack_diff < 5e-2f && q8_soa_diff < 1e-5f && q8_exact_diff < 1e-4f && ffn_q8_diff < 1e-4f,
              "GPU Q8_0 gemv_b8 diff: pack=" + std::to_string(q8_pack_diff) +
              ", soa_vs_pack=" + std::to_string(q8_soa_diff) +
              ", exact_q8=" + std::to_string(q8_exact_diff) +
              ", ffn_q8=" + std::to_string(ffn_q8_diff));
        std::cout << "[PASS] GPU B=8 GEMV parity: bf16=" << bf16_diff
                  << ", ffn_bf16=" << ffn_bf16_diff
                  << ", q8_0_dp4a=" << q8_pack_diff
                  << ", q8_exact=" << q8_exact_diff
                  << ", ffn_q8_exact=" << ffn_q8_diff
                  << ", q8_soa_vs_pack=" << q8_soa_diff << "\n";
    }

    // 4. topk16 + selector_walk (both BF16 & Q8_0 codebooks, greedy & probabilistic)
    {
        constexpr int n_rows = 7, V = 248320, top_k = 16, rank = 256;
        std::vector<float> h_logits(static_cast<size_t>(n_rows) * V);
        for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = deterministic_val(i + 777, 10.0f);
        // Inject deterministic ties to verify tie-breaking (smaller ID wins)
        h_logits[0 * V + 100] = 25.0f;
        h_logits[0 * V + 200] = 25.0f;
        h_logits[0 * V + 50]  = 25.0f;

        std::vector<int32_t> ref_ids(n_rows * top_k);
        std::vector<float> ref_vals(n_rows * top_k);
        cpu_topk16(h_logits.data(), n_rows, V, 1.0f, ref_ids.data(), ref_vals.data());

        DevBuf<float> d_logits(h_logits.size());
        DevBuf<float> d_tk_vals(n_rows * g4::dflash2_ops::kTopK16Stage1Chunks * 16);
        DevBuf<int32_t> d_tk_ids(n_rows * g4::dflash2_ops::kTopK16Stage1Chunks * 16);
        DevBuf<int32_t> d_ids(n_rows * top_k);
        DevBuf<float> d_vals(n_rows * top_k);
        d_logits.upload(h_logits);

        g4::dflash2_ops::topk16(d_logits.ptr, n_rows, V, 1.0f,
                                d_tk_vals.ptr, d_tk_ids.ptr, d_ids.ptr, d_vals.ptr);
        hip_ok(hipDeviceSynchronize(), "topk16");

        std::vector<int32_t> got_ids;
        std::vector<float> got_vals;
        d_ids.download(got_ids);
        d_vals.download(got_vals);
        check(got_ids == ref_ids, "GPU topk16 candidate IDs mismatch");
        check(max_abs_diff(ref_vals.data(), got_vals.data(), ref_vals.size()) < 1e-6f,
              "GPU topk16 values mismatch");

        // Test selector_walk with synthetic compact vocab (only referenced rows need distinct values,
        // use V_sel = 2048 with candidate IDs remapped into [0, 2048))
        constexpr int V_sel = 2048;
        std::vector<int32_t> sel_cands(n_rows * top_k);
        for (int i = 0; i < n_rows * top_k; ++i) sel_cands[i] = ref_ids[i] % V_sel;
        // Deduplicate per row
        for (int s = 0; s < n_rows; ++s) {
            for (int k = 0; k < top_k; ++k) sel_cands[s * top_k + k] = (s * 37 + k * 97 + 13) % V_sel;
        }
        std::vector<float> h_gate(n_rows * rank);
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = deterministic_val(i + 555, 0.5f);
        std::vector<float> h_pred_f32(V_sel * rank), h_succ_f32(V_sel * rank);
        for (size_t i = 0; i < h_pred_f32.size(); ++i) {
            h_pred_f32[i] = deterministic_val(i + 1234, 0.3f);
            h_succ_f32[i] = deterministic_val(i + 987654, 0.3f);
        }

        // BF16 codebook test
        std::vector<uint16_t> h_pred_bf16(V_sel * rank), h_succ_bf16(V_sel * rank);
        std::vector<float> h_pred_bf16_f(V_sel * rank), h_succ_bf16_f(V_sel * rank);
        for (size_t i = 0; i < h_pred_f32.size(); ++i) {
            h_pred_bf16[i] = host_f32_to_bf16(h_pred_f32[i]);
            h_succ_bf16[i] = host_f32_to_bf16(h_succ_f32[i]);
            h_pred_bf16_f[i] = host_bf16_to_f32(h_pred_bf16[i]);
            h_succ_bf16_f[i] = host_bf16_to_f32(h_succ_bf16[i]);
        }

        DevBuf<int32_t> d_scands(sel_cands.size());
        DevBuf<float> d_gate(h_gate.size()), d_probs(n_rows * top_k);
        DevBuf<int> d_draft(n_rows);
        DevBuf<uint16_t> d_p_bf16(h_pred_bf16.size()), d_s_bf16(h_succ_bf16.size());
        d_scands.upload(sel_cands); d_gate.upload(h_gate);
        d_p_bf16.upload(h_pred_bf16); d_s_bf16.upload(h_succ_bf16);

        g4::quant::TensorRef rp_bf16{d_p_bf16.ptr, g4::quant::GgmlType::BF16, V_sel, rank, 1};
        g4::quant::TensorRef rs_bf16{d_s_bf16.ptr, g4::quant::GgmlType::BF16, V_sel, rank, 1};

        for (bool greedy : {true, false}) {
            std::vector<int> ref_draft(n_rows), got_draft(n_rows);
            std::vector<float> ref_probs(n_rows * top_k), got_probs(n_rows * top_k);
            cpu_selector_walk(7, sel_cands.data(), ref_vals.data(), h_gate.data(),
                              h_pred_bf16_f.data(), h_succ_bf16_f.data(),
                              ref_draft.data(), ref_probs.data(),
                              n_rows, top_k, rank, greedy, 0.8f, 9999ull);
            g4::dflash2_ops::selector_walk(7, d_scands.ptr, d_vals.ptr, d_gate.ptr,
                                           rp_bf16, rs_bf16, d_draft.ptr, d_probs.ptr,
                                           n_rows, top_k, rank, greedy, 0.8f, 9999ull);
            hip_ok(hipDeviceSynchronize(), "selector_walk bf16");
            d_draft.download(got_draft);
            d_probs.download(got_probs);
            check(got_draft == ref_draft, "GPU selector_walk(BF16) draft token mismatch");
            check(max_abs_diff(ref_probs.data(), got_probs.data(), ref_probs.size()) < 1e-5f,
                  "GPU selector_walk(BF16) probs mismatch");
        }

        // Q8_0 codebook test
        auto h_pred_q8 = host_quantize_q8_0(h_pred_f32, V_sel, rank);
        auto h_succ_q8 = host_quantize_q8_0(h_succ_f32, V_sel, rank);
        auto h_pred_q8_f = host_dequant_tensor(reinterpret_cast<const uint8_t*>(h_pred_q8.data()),
                                               g4::quant::GgmlType::Q8_0, V_sel, rank);
        auto h_succ_q8_f = host_dequant_tensor(reinterpret_cast<const uint8_t*>(h_succ_q8.data()),
                                               g4::quant::GgmlType::Q8_0, V_sel, rank);
        DevBuf<g4::quant::BlockQ8_0> d_p_q8(h_pred_q8.size()), d_s_q8(h_succ_q8.size());
        d_p_q8.upload(h_pred_q8); d_s_q8.upload(h_succ_q8);
        g4::quant::TensorRef rp_q8{d_p_q8.ptr, g4::quant::GgmlType::Q8_0, V_sel, rank, 1};
        g4::quant::TensorRef rs_q8{d_s_q8.ptr, g4::quant::GgmlType::Q8_0, V_sel, rank, 1};

        std::vector<int> ref_draft(n_rows), got_draft(n_rows);
        cpu_selector_walk(7, sel_cands.data(), ref_vals.data(), h_gate.data(),
                          h_pred_q8_f.data(), h_succ_q8_f.data(),
                          ref_draft.data(), nullptr,
                          n_rows, top_k, rank, true, 1.0f, 9999ull);
        g4::dflash2_ops::selector_walk(7, d_scands.ptr, d_vals.ptr, d_gate.ptr,
                                       rp_q8, rs_q8, d_draft.ptr, nullptr,
                                       n_rows, top_k, rank, true, 1.0f, 9999ull);
        hip_ok(hipDeviceSynchronize(), "selector_walk q8_0");
        d_draft.download(got_draft);
        check(got_draft == ref_draft, "GPU selector_walk(Q8_0) draft token mismatch");
        std::cout << "[PASS] GPU topk16 + selector_walk parity (BF16 + Q8_0, greedy + sampling: 100% exact)\n";
    }
}

void test_gpu_engine_end_to_end(const std::string& path, const char* label, bool run_cpu_full_parity) {
    g4::GgufReader r(path);
    g4::DFlash2Options opts{};
    opts.max_sessions = 2;
    g4::DFlash2Engine engine(r, opts);

    constexpr int H = static_cast<int>(g4::kDFlash2Hidden);
    constexpr int V = static_cast<int>(g4::kDFlash2VocabSize);
    constexpr int B = static_cast<int>(g4::kDFlash2BlockSize);
    constexpr int kDraft = static_cast<int>(g4::kDFlash2DraftTokens);
    constexpr int n_inj = 4;
    constexpr int anchor_id = 42;

    // Synthetic target embedding [V, H] F32 only needs rows 42 and 248077 populated (we allocate compact
    // BF16 [V, H] on GPU? BF16 [248320, 2048] is 970 MiB, totally fine on 24 GiB GPU! Even cleaner:
    // keep synthetic target_tok_embd in Q8_0 (517 MiB) or BF16? Let's use Q8_0 or BF16 via hipMalloc).
    // Actually for a lightweight synthetic embd, F16/BF16 is ~970 MiB; let's zero-init and fill ONLY
    // rows anchor_id and mask_token_id so host setup is instant (<1 ms)!
    DevBuf<uint16_t> d_embd(static_cast<size_t>(V) * H);
    hip_ok(hipMemset(d_embd.ptr, 0, d_embd.count * sizeof(uint16_t)), "zero synthetic embd");
    std::vector<uint16_t> row_anchor(H), row_mask(H);
    std::vector<float> row_anchor_f(H), row_mask_f(H);
    for (int d = 0; d < H; ++d) {
        row_anchor[d] = host_f32_to_bf16(deterministic_val(d + 1000, 0.25f));
        row_mask[d]   = host_f32_to_bf16(deterministic_val(d + 5000, 0.25f));
        row_anchor_f[d] = host_bf16_to_f32(row_anchor[d]);
        row_mask_f[d]   = host_bf16_to_f32(row_mask[d]);
    }
    hip_ok(hipMemcpy(d_embd.ptr + static_cast<size_t>(anchor_id) * H,
                     row_anchor.data(), H * sizeof(uint16_t), hipMemcpyHostToDevice), "upload anchor embd");
    hip_ok(hipMemcpy(d_embd.ptr + static_cast<size_t>(g4::kDFlash2MaskTokenId) * H,
                     row_mask.data(), H * sizeof(uint16_t), hipMemcpyHostToDevice), "upload mask embd");
    g4::quant::TensorRef embd_ref{d_embd.ptr, g4::quant::GgmlType::BF16, V, H, 1};

    // Synthetic aux_hidden [n_inj, 10240]
    std::vector<float> h_aux(static_cast<size_t>(n_inj) * g4::kDFlash2AuxInputDim);
    for (size_t i = 0; i < h_aux.size(); ++i) h_aux[i] = deterministic_val(i + 333, 0.2f);
    DevBuf<float> d_aux(h_aux.size());
    d_aux.upload(h_aux);

    // Deterministic synthetic LM head Top-16 callback (fast, exact, avoids 1 GiB extra synth LM head)
    std::vector<int32_t> h_cands(kDraft * 16);
    std::vector<float> h_unary(kDraft * 16);
    for (int s = 0; s < kDraft; ++s) {
        for (int k = 0; k < 16; ++k) {
            h_cands[s * 16 + k] = (s * 1009 + k * 7919 + 17) % V;
            h_unary[s * 16 + k] = 5.0f - 0.15f * static_cast<float>(k);
        }
    }
    DevBuf<int32_t> d_fixed_cands(h_cands.size());
    DevBuf<float> d_fixed_unary(h_unary.size());
    d_fixed_cands.upload(h_cands);
    d_fixed_unary.upload(h_unary);

    g4::DFlash2LmHeadTopKFn stub_lm_topk = [&](const float*, int n_rows,
                                               int32_t* out_ids, float* out_vals,
                                               hipStream_t stream) {
        hip_ok(hipMemcpyAsync(out_ids, d_fixed_cands.ptr,
                              static_cast<size_t>(n_rows) * 16 * sizeof(int32_t),
                              hipMemcpyDeviceToDevice, stream), "stub cands");
        hip_ok(hipMemcpyAsync(out_vals, d_fixed_unary.ptr,
                              static_cast<size_t>(n_rows) * 16 * sizeof(float),
                              hipMemcpyDeviceToDevice, stream), "stub unary");
    };

    DevBuf<int> d_draft_out(kDraft);
    engine.reset_session(0);
    engine.inject_target_hidden(0, d_aux.ptr, n_inj, 0);
    engine.draft_block(0, anchor_id, n_inj, embd_ref, stub_lm_topk,
                       d_draft_out.ptr, nullptr, true, 1.0f, 42ull);
    hip_ok(hipDeviceSynchronize(), "e2e draft_block");

    std::vector<float> h_gpu_hidden(B * H);
    hip_ok(hipMemcpy(h_gpu_hidden.data(), engine.last_hidden_device(),
                     h_gpu_hidden.size() * sizeof(float), hipMemcpyDeviceToHost), "copy last_hidden");
    std::vector<int> h_gpu_draft;
    d_draft_out.download(h_gpu_draft);

    if (run_cpu_full_parity) {
        // Exact FP32 CPU forward pass on the REAL GGUF checkpoint weights!
        auto load_mat_f32 = [&](const std::string& name, int rows, int cols) {
            const auto* ti = r.find_tensor(name);
            check(ti != nullptr, "missing tensor " + name);
            const auto raw = r.tensor_data(name);
            return host_dequant_tensor(reinterpret_cast<const uint8_t*>(raw.data()),
                                       g4::quant::ggml_type_from_u32(ti->dtype), rows, cols);
        };
        auto load_f32 = [&](const std::string& name) {
            const auto raw = r.tensor_data(name);
            std::vector<float> v(raw.size() / sizeof(float));
            std::memcpy(v.data(), raw.data(), raw.size());
            return v;
        };

        const bool is_q8 = (engine.inspection().primary_weight_dtype == g4::quant::GgmlType::Q8_0);
        auto run_mm = [&](const float* x, const float* w, float* y, int batch, int rows, int cols, bool quant_act) {
            if (quant_act) cpu_matmul_q8_1_act(x, w, y, batch, rows, cols);
            else           cpu_matmul(x, w, y, batch, rows, cols);
        };

        auto run_cpu_5l = [&](bool quant_act) {
            auto w_fc = load_mat_f32("fc.weight", H, g4::kDFlash2AuxInputDim);
            auto w_enc_norm = load_f32("enc.output_norm.weight");
            auto w_out_norm = load_f32("output_norm.weight");

            std::vector<float> c_inj(n_inj * H);
            run_mm(h_aux.data(), w_fc.data(), c_inj.data(), n_inj, H, g4::kDFlash2AuxInputDim, quant_act);
            cpu_rmsnorm(c_inj.data(), w_enc_norm.data(), c_inj.data(), n_inj, H, 1e-6f);

            std::vector<float> cur(B * H);
            std::memcpy(cur.data(), row_anchor_f.data(), H * sizeof(float));
            for (int t = 1; t < B; ++t) std::memcpy(cur.data() + t * H, row_mask_f.data(), H * sizeof(float));

            for (int il = 0; il < static_cast<int>(g4::kDFlash2Layers); ++il) {
                const std::string p = "blk." + std::to_string(il) + ".";
                auto wk = load_mat_f32(p + "attn_k.weight", 256, H);
                auto wv = load_mat_f32(p + "attn_v.weight", 256, H);
                auto kn = load_f32(p + "attn_k_norm.weight");

                std::vector<float> k_inj(n_inj * 256), v_inj(n_inj * 256);
                run_mm(c_inj.data(), wk.data(), k_inj.data(), n_inj, 256, H, quant_act);
                run_mm(c_inj.data(), wv.data(), v_inj.data(), n_inj, 256, H, quant_act);
                std::vector<uint16_t> k_ring(2 * 2048 * 128, 0), v_ring(2 * 2048 * 128, 0);
                cpu_kv_inject_ring(k_inj.data(), v_inj.data(), kn.data(),
                                   k_ring.data(), v_ring.data(), n_inj, 0, 2, 2048, 1e-6f, 1e7);

                auto an = load_f32(p + "attn_norm.weight");
                auto acb = load_f32(p + "attn_conv_base");
                auto acp = load_mat_f32(p + "attn_conv_proj.weight", 512, H);
                auto wq = load_mat_f32(p + "attn_q.weight", H, H);
                auto wo = load_mat_f32(p + "attn_output.weight", H, H);
                auto qn = load_f32(p + "attn_q_norm.weight");

                std::vector<float> norm(B * H), dyn(B * 512), conv_in(B * H);
                cpu_rmsnorm(cur.data(), an.data(), norm.data(), B, H, 1e-6f);
                run_mm(norm.data(), acp.data(), dyn.data(), B, 512, H, quant_act);
                cpu_conv_2tap(norm.data(), dyn.data(), acb.data(), conv_in.data(), nullptr, B, H, 16, 0);

                std::vector<float> qb(B * H), kb(B * 256), vb(B * 256);
                run_mm(conv_in.data(), wq.data(), qb.data(), B, H, H, quant_act);
                run_mm(conv_in.data(), wk.data(), kb.data(), B, 256, H, quant_act);
                run_mm(conv_in.data(), wv.data(), vb.data(), B, 256, H, quant_act);
                for (int t = 0; t < B; ++t) {
                    for (int h = 0; h < 16; ++h)
                        cpu_head_norm_rope_neox128(qb.data() + (t * 16 + h) * 128, qn.data(), n_inj + t, 1e-6f, 1e7);
                    for (int h = 0; h < 2; ++h)
                        cpu_head_norm_rope_neox128(kb.data() + (t * 2 + h) * 128, kn.data(), n_inj + t, 1e-6f, 1e7);
                }
                std::vector<float> aout(B * H), wo_out(B * H), ffn_inp(B * H);
                cpu_causal_swa_attn(qb.data(), kb.data(), vb.data(), k_ring.data(), v_ring.data(),
                                    aout.data(), B, n_inj, 0, 16, 2, 2048);
                run_mm(aout.data(), wo.data(), wo_out.data(), B, H, H, quant_act);
                cpu_conv_2tap(wo_out.data(), dyn.data(), acb.data(), ffn_inp.data(), cur.data(), B, H, 16, 1);

                auto fn = load_f32(p + "ffn_norm.weight");
                auto fcb = load_f32(p + "ffn_conv_base");
                auto fcp = load_mat_f32(p + "ffn_conv_proj.weight", 512, H);
                auto fg = load_mat_f32(p + "ffn_gate.weight", 6144, H);
                auto fu = load_mat_f32(p + "ffn_up.weight", 6144, H);
                auto fd = load_mat_f32(p + "ffn_down.weight", H, 6144);

                cpu_rmsnorm(ffn_inp.data(), fn.data(), norm.data(), B, H, 1e-6f);
                run_mm(norm.data(), fcp.data(), dyn.data(), B, 512, H, quant_act);
                cpu_conv_2tap(norm.data(), dyn.data(), fcb.data(), conv_in.data(), nullptr, B, H, 16, 0);

                std::vector<float> g_out(B * 6144), u_out(B * 6144), inter(B * 6144);
                run_mm(conv_in.data(), fg.data(), g_out.data(), B, 6144, H, quant_act);
                run_mm(conv_in.data(), fu.data(), u_out.data(), B, 6144, H, quant_act);
                for (size_t i = 0; i < inter.size(); ++i) {
                    inter[i] = (g_out[i] / (1.0f + std::exp(-g_out[i]))) * u_out[i];
                }
                run_mm(inter.data(), fd.data(), wo_out.data(), B, H, 6144, quant_act);
                cpu_conv_2tap(wo_out.data(), dyn.data(), fcb.data(), cur.data(), ffn_inp.data(), B, H, 16, 1);
            }

            std::vector<float> out_h(B * H);
            cpu_rmsnorm(cur.data(), w_out_norm.data(), out_h.data(), B, H, 1e-6f);
            return out_h;
        };

        std::vector<float> h_cpu_hidden = run_cpu_5l(false);
        const float h_diff_f32 = max_abs_diff(h_cpu_hidden.data(), h_gpu_hidden.data(), h_cpu_hidden.size());
        float max_ref_mag = 0.0f;
        double dot_rg = 0.0, n_r = 0.0, n_g = 0.0;
        for (size_t i = 0; i < h_cpu_hidden.size(); ++i) {
            max_ref_mag = std::max(max_ref_mag, std::abs(h_cpu_hidden[i]));
            dot_rg += static_cast<double>(h_cpu_hidden[i]) * h_gpu_hidden[i];
            n_r += static_cast<double>(h_cpu_hidden[i]) * h_cpu_hidden[i];
            n_g += static_cast<double>(h_gpu_hidden[i]) * h_gpu_hidden[i];
        }
        const double cos_f32 = dot_rg / (std::sqrt(n_r) * std::sqrt(n_g));
        float h_diff = h_diff_f32;
        if (is_q8) {
            auto h_cpu_q8 = run_cpu_5l(true);
            const float h_diff_q8 = max_abs_diff(h_cpu_q8.data(), h_gpu_hidden.data(), h_cpu_q8.size());
            double dot_qg = 0.0, n_q = 0.0;
            for (size_t i = 0; i < h_cpu_q8.size(); ++i) {
                dot_qg += static_cast<double>(h_cpu_q8[i]) * h_gpu_hidden[i];
                n_q += static_cast<double>(h_cpu_q8[i]) * h_cpu_q8[i];
            }
            const double cos_q8 = dot_qg / (std::sqrt(n_q) * std::sqrt(n_g));
            std::cout << "[INFO] Q8_0 5L stats: max_mag=" << std::setprecision(4) << max_ref_mag
                      << ", vs_fp32_act_diff=" << h_diff_f32
                      << " (cos=" << std::setprecision(6) << cos_f32 << ")"
                      << ", vs_q8_1_act_diff=" << std::setprecision(6) << h_diff_q8
                      << " (cos=" << std::setprecision(7) << cos_q8 << ")\n";
            h_diff = h_diff_q8;
            // Use exact Q8_1-activation CPU reference for selector gate parity as well
            h_cpu_hidden = std::move(h_cpu_q8);
            check(cos_q8 > 0.99999 && h_diff_q8 < 0.1f && cos_f32 > 0.998,
                  std::string("Full 5L ") + label + " hidden diff_q8=" + std::to_string(h_diff_q8) +
                  " cos_q8=" + std::to_string(cos_q8) + " cos_f32=" + std::to_string(cos_f32));
        } else {
            check(h_diff_f32 < 1e-3f, std::string("Full 5L ") + label + " hidden diff=" + std::to_string(h_diff_f32));
        }

        // Selector parity on real codebooks (dequant only the referenced rows for speed)
        auto w_sh = load_mat_f32("selector_hidden.weight", 256, H);
        std::vector<float> cpu_gate(kDraft * 256);
        run_mm(h_cpu_hidden.data() + H, w_sh.data(), cpu_gate.data(), kDraft, 256, H, is_q8);

        const auto* tp = r.find_tensor("selector_predecessor.weight");
        const auto* ts = r.find_tensor("selector_successor.weight");
        check(tp != nullptr && ts != nullptr && tp->dtype == ts->dtype, "selector codebook tensor check");
        const auto raw_p = r.tensor_data("selector_predecessor.weight");
        const auto raw_s = r.tensor_data("selector_successor.weight");
        const auto dt_cb = g4::quant::ggml_type_from_u32(tp->dtype);
        const size_t row_bytes = g4::quant::ggml_row_bytes(dt_cb, 256);

        int prev_id = anchor_id;
        std::vector<int> h_cpu_draft(kDraft);
        for (int s = 0; s < kDraft; ++s) {
            auto p_row = host_dequant_tensor(
                reinterpret_cast<const uint8_t*>(raw_p.data()) + static_cast<size_t>(prev_id) * row_bytes,
                dt_cb, 1, 256);
            int best_k = 0;
            float max_sc = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < 16; ++k) {
                const int32_t cid = h_cands[s * 16 + k];
                auto s_row = host_dequant_tensor(
                    reinterpret_cast<const uint8_t*>(raw_s.data()) + static_cast<size_t>(cid) * row_bytes,
                    dt_cb, 1, 256);
                double dot = 0.0;
                for (int j = 0; j < 256; ++j) {
                    dot += static_cast<double>(s_row[j]) * (static_cast<double>(p_row[j]) * cpu_gate[s * 256 + j]);
                }
                const float sc = h_unary[s * 16 + k] + static_cast<float>(dot);
                if (sc > max_sc) { max_sc = sc; best_k = k; }
            }
            prev_id = h_cands[s * 16 + best_k];
            h_cpu_draft[s] = prev_id;
        }
        check(h_cpu_draft == h_gpu_draft, std::string("Full 5L ") + label + " selector draft tokens mismatch");
        std::cout << "[PASS] Full 5L E2E parity (" << label << "): max_abs_diff=" << h_diff
                  << ", selector tokens=7/7 exact\n";
    }

    // Check the fused callback's compact rows against the un-compacted backbone
    // output, including a batched replay with changed absolute positions.
    {
        constexpr int K = 4;
        constexpr int S = 2;
        constexpr int rows = S * (K - 1);
        DevBuf<float> d_compact_probe(rows * H);
        DevBuf<g4::DFlash2Proposal> d_proposals(S);
        hipStream_t stream{};
        hip_ok(hipStreamCreate(&stream), "draft callback stream");
        g4::DFlash2LmHeadTopKQ8Fn stub_q8 = [&](const float* fp32, const g4::quant::BlockQ8_1* q8,
                                              int count, int32_t* out_ids, float* out_vals, hipStream_t s) {
            check(q8 && fp32, "draft fused callback inputs");
            if (count == kDraft) {
                check(fp32 == engine.last_hidden_device() + H, "single fused callback skips anchor");
            } else {
                check(count == rows, "batch fused callback row count");
                hip_ok(hipMemcpyAsync(d_compact_probe.ptr, fp32, rows * H * sizeof(float),
                                      hipMemcpyDeviceToDevice, s), "copy compact callback input");
            }
            stub_lm_topk(fp32, count, out_ids, out_vals, s);
        };
        engine.draft_block(0, anchor_id, n_inj, embd_ref, stub_q8,
                           d_draft_out.ptr, nullptr, true, 1.0f, 42ull, stream);
        hip_ok(hipStreamSynchronize(stream), "sync fused callback single draft");

        std::array<g4::DFlash2BatchSessionInput, S> inputs{{
            {1, anchor_id, 0}, {0, anchor_id, n_inj}}};
        for (int replay = 0; replay < 2; ++replay) {
            engine.draft_block_batch(inputs.data(), S, K, embd_ref, stub_q8, nullptr, nullptr,
                                     stream, {d_proposals.ptr, 8, 0.0f, true});
            hip_ok(hipStreamSynchronize(stream), "sync fused callback batch draft");
            std::vector<float> compact, raw(S * K * H);
            d_compact_probe.download(compact);
            hip_ok(hipMemcpy(raw.data(), engine.last_hidden_device(),
                             raw.size() * sizeof(float), hipMemcpyDeviceToHost), "copy raw draft rows");
            for (int seq = 0; seq < S; ++seq) {
                check(std::equal(compact.data() + seq * (K - 1) * H,
                                 compact.data() + (seq + 1) * (K - 1) * H,
                                 raw.data() + (seq * K + 1) * H),
                      "batched fused callback FP32 rows align with compact draft rows");
            }
            std::vector<g4::DFlash2Proposal> proposals;
            d_proposals.download(proposals);
            for (const auto& proposal : proposals) {
                check(proposal.count == 8 && proposal.token[0] == anchor_id, "batched draft tree proposal");
            }
            for (auto& input : inputs) ++input.pos_start;
        }
        hip_ok(hipStreamDestroy(stream), "destroy draft callback stream");
        std::cout << "[PASS] Fused draft callback FP32 row alignment (" << label << ", single and batch)\n";
    }

    // 5-Trial GPU latency benchmark: inject(n=4) + 5L draft backbone + selector
    hipEvent_t ev0{}, ev1{};
    hip_ok(hipEventCreate(&ev0), "ev0");
    hip_ok(hipEventCreate(&ev1), "ev1");
    // Warmup
    for (int w = 0; w < 3; ++w) {
        engine.reset_session(0);
        engine.inject_target_hidden(0, d_aux.ptr, n_inj, 0);
        engine.draft_block(0, anchor_id, n_inj, embd_ref, stub_lm_topk,
                           d_draft_out.ptr, nullptr, true, 1.0f, 42ull);
    }
    hip_ok(hipDeviceSynchronize(), "warmup");

    std::array<float, 5> trials{};
    for (int tr = 0; tr < 5; ++tr) {
        engine.reset_session(0);
        hip_ok(hipEventRecord(ev0, nullptr), "ev0 rec");
        engine.inject_target_hidden(0, d_aux.ptr, n_inj, 0);
        engine.draft_block(0, anchor_id, n_inj, embd_ref, stub_lm_topk,
                           d_draft_out.ptr, nullptr, true, 1.0f, 42ull);
        hip_ok(hipEventRecord(ev1, nullptr), "ev1 rec");
        hip_ok(hipEventSynchronize(ev1), "ev1 sync");
        hip_ok(hipEventElapsedTime(&trials[tr], ev0, ev1), "elapsed");
    }
    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);

    float sum_ms = 0.0f;
    for (float ms : trials) sum_ms += ms;
    std::cout << "[BENCH] " << label << " 5-trial (inject4 + 5L draft + selector): mean="
              << std::fixed << std::setprecision(3) << (sum_ms / 5.0f) << " ms [";
    for (int i = 0; i < 5; ++i) std::cout << (i ? ", " : "") << trials[i];
    std::cout << "]\n";
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool explicit_bf16 = false;
    bool explicit_q8 = false;
    std::string bf16_path = kDefaultBf16Path;
    std::string q8_path = kDefaultQ8Path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cpu-only") {
            cpu_only = true;
        } else if (arg == "--bf16" && i + 1 < argc) {
            bf16_path = argv[++i];
            explicit_bf16 = true;
        } else if (arg == "--q8" && i + 1 < argc) {
            q8_path = argv[++i];
            explicit_q8 = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    try {
        const bool have_bf16 = !bf16_path.empty() && std::filesystem::exists(bf16_path);
        const bool have_q8 = !q8_path.empty() && std::filesystem::exists(q8_path);
        if (explicit_bf16 || have_bf16) {
            test_gguf_inspection(bf16_path, g4::quant::GgmlType::BF16);
        } else {
            std::cout << "[SKIP] Real DFlash2 BF16 GGUF not found; skipping GGUF inspection\n";
        }
        if (explicit_q8 || have_q8) {
            test_gguf_inspection(q8_path, g4::quant::GgmlType::Q8_0);
        } else {
            std::cout << "[SKIP] Real DFlash2 Q8_0 GGUF not found; skipping GGUF inspection\n";
        }
        test_cpu_analytical_references();
        test_tree_acceptance();

        if (cpu_only) {
            std::cout << "[PASS] qwen4_dflash2_unit_test (--cpu-only) ALL PASSED\n";
            return 0;
        }

        test_gpu_kernels();
        test_gpu_selector_tree();
        test_gpu_tree_tap_gather();
        if (explicit_bf16 || have_bf16) {
            test_gpu_engine_end_to_end(bf16_path, "BF16", true);
        }
        if (explicit_q8 || have_q8) {
            test_gpu_engine_end_to_end(q8_path, "Q8_0", true);
        }
        std::cout << "[PASS] qwen4_dflash2_unit_test (CPU + GPU) ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] Unhandled exception: " << e.what() << "\n";
        return 1;
    }
}
