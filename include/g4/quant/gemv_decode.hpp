#pragma once

// Tier 2 high-bandwidth fused decode GEMV & MoE Top-K GEMV across all 21 GGML types.
// Targets >= 780-830 GB/s effective weight BW on RX 7900 XTX (gfx1100) and full
// RDNA4 (gfx1201) compatibility with zero VGPR spills.

#include "g4/quant/types.hpp"
#include "g4/quant/soa_repack.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant {

enum class GemvActMode : uint8_t {
    // High-bandwidth legacy mode: on-the-fly block_q8_1 activation quantization +
    // RDNA3/RDNA4 native v_dot4_i32_iu8 (sudot4/dp4a). F16/BF16/F32 use direct FP32.
    q8_1_dp4a = 0,
    // Exact FP32-activation reference path (no activation quantization) for
    // numerical parity checks and ultra-sensitive layers.
    fp32_ref  = 1,
    // High-precision FP16-activation path using RDNA3/RDNA4 native v_dot2_f32_f16 (fdot2):
    // IEEE-754 RNE FP16 activations with FP32 accumulation (~-80% decode KLD vs q8_1_dp4a).
    f16_fdot2 = 2,
};

// Number of lock-free partial sum-of-squares slots per batch row emitted by HcCombineEpilogue
// (64 CTAs x 4 HC streams = 256 floats = 1 KiB; each CTA owns one 32-element block and also
// emits pre-inv_rms Q8 codes y_q8_qs[4, 2048] + FP32 scales y_q8_d[4, 64] = 9 KiB, zero atomics!).
constexpr int kHcPartialRmsSqSlots = 64;

// Optional fused Hyper-Connection (hc=4) in-place residual combine + lock-free partial sum-of-squares
// + pre-inv_rms Q8_1 quantization epilogue for decode GEMVs (ssm_out, attn_output, MoE-8 down, d_model=2048).
// When passed as nullptr (default), zero overhead and identical existing behavior.
// When non-null:
//   val = dot_out[b, d] (+ block_out2_opt[b, d] if non-null)
//   for c in 0..3:
//     r = res_hc[b, c, d] + val * (2.0f * sigmoid(inject[b, c]))
//     res_hc[b, c, d] = r
//     if partial_rms_sq_out != nullptr:
//       - writes 32-elem block partial sum of r^2 to partial_rms_sq_out[b, blk64, c] (64x4 floats = 1 KiB)
//       - computes y = r * w_norm[c, d] and quantizes the 32-elem block to (y_q8_qs_out, y_q8_d_out)
//         so the following single-barrier HC kernel skips Phase 0, L2 Barrier #1, and all Phase-1 res_hc reads!
// When hc_epilogue != nullptr on fused fast paths, `y`/`out` may be nullptr to skip d_block_out writes.
struct HcCombineEpilogue {
    float* res_hc = nullptr;               // [batch, 4, d_model] updated in-place
    const float* inject = nullptr;         // [batch, 4] pre-sigmoid injection logits
    const float* block_out2_opt = nullptr; // optional [batch, d_model] second residual (e.g. SharedExp)
    const float* w_norm = nullptr;         // optional [4, d_model] next HC RMSNorm weight (required if partial_rms_sq_out != nullptr)
    float* partial_rms_sq_out = nullptr;   // optional [batch, 64, 4] lock-free partial sum-of-squares
    int8_t* y_q8_qs_out = nullptr;         // optional [batch, 4, 2048] pre-inv_rms Q8 codes of (res_hc * w_norm)
    float* y_q8_d_out = nullptr;           // optional [batch, 4, 64] FP32 scales of (res_hc * w_norm)
};

// Standalone activation quantizer: FP32 x[rows, cols] -> BlockQ8_1 dst[rows, cols/32].
// cols must be a positive multiple of 32.
void quant_q8_1_vec(const float* x,
                    BlockQ8_1* dst,
                    int rows,
                    int cols,
                    hipStream_t stream = nullptr);

// Decode GEMV: y[batch, rows] = x[batch, cols] @ w[expert_idx, rows, cols]^T
// (or y += ... when add_residual is true). Supports all 21 GGML types.
void quant_gemv_decode(const TensorRef& w,
                       const float* x,
                       float* y,
                       int batch = 1,
                       hipStream_t stream = nullptr,
                       bool add_residual = false,
                       GemvActMode mode = GemvActMode::q8_1_dp4a,
                       int expert_idx = 0);

// Decode GEMV consuming pre-quantized BlockQ8_1 activations (for quantized types;
// rejects F32/F16/BF16 which take FP32 activations directly).
void quant_gemv_decode_q8_1(const TensorRef& w,
                            const BlockQ8_1* x_q8,
                            float* y,
                            int batch = 1,
                            hipStream_t stream = nullptr,
                            bool add_residual = false,
                            int expert_idx = 0,
                            bool non_temporal = false,
                            const HcCombineEpilogue* hc_epilogue = nullptr);

// Fused 3-matrix Q8_0 QKV decode GEMV sharing ONE pre-quantized BlockQ8_1 input x in 1 launch:
//   y_q[b, :] = x[b, :] @ w_q^T
//   y_k[b, :] = x[b, :] @ w_k^T
//   y_v[b, :] = x[b, :] @ w_v^T
// All three weights must have dtype == Q8_0 and identical cols (K).
void quant_gemv_decode_q8_0_qkv(const TensorRef& w_q,
                                const TensorRef& w_k,
                                const TensorRef& w_v,
                                const BlockQ8_1* x_q8,
                                float* y_q,
                                float* y_k,
                                float* y_v,
                                int batch = 1,
                                hipStream_t stream = nullptr,
                                bool non_temporal = false);

// Fused 3-matrix Q8_0 QKV decode GEMV taking FP32 input x in 1 launch (in-register / LDS q8_1
// quantization in q8_1_dp4a mode, or exact FP32 in fp32_ref mode).
void quant_gemv_decode_q8_0_qkv(const TensorRef& w_q,
                                const TensorRef& w_k,
                                const TensorRef& w_v,
                                const float* x,
                                float* y_q,
                                float* y_k,
                                float* y_v,
                                int batch = 1,
                                hipStream_t stream = nullptr,
                                GemvActMode mode = GemvActMode::q8_1_dp4a);

// Fused Q6_K + Q8_0 dual-projection decode GEMV sharing input x in 1 launch
// (e.g. Qwen4 GDN attn_qkv_gate [12288, 2048] Q6_K + ssm_beta_alpha [64, 2048] Q8_0).
void quant_gemv_decode_q6_K_q8_0_pair(const TensorRef& w_q6k,
                                      const TensorRef& w_q8_0,
                                      const float* x,
                                      float* y_q6k,
                                      float* y_q8_0,
                                      int batch = 1,
                                      hipStream_t stream = nullptr,
                                      GemvActMode mode = GemvActMode::q8_1_dp4a);

void quant_gemv_decode_q6_K_q8_0_pair_q8_1(const TensorRef& w_q6k,
                                           const TensorRef& w_q8_0,
                                           const BlockQ8_1* x_q8,
                                           float* y_q6k,
                                           float* y_q8_0,
                                           int batch = 1,
                                           hipStream_t stream = nullptr,
                                           bool non_temporal = false);

// Fused Q5_K + Q8_0 dual-projection decode GEMV sharing pre-quantized x_q8 in 1 launch
// (e.g. Qwen4 UD-IQ4_XS GDN attn_qkv_gate [12288, 2048] Q5_K + ssm_beta_alpha [64, 2048] Q8_0).
// Weight-shared across batch in 1..32 (StaticB=1,2,4,8 + tiled B=9..32); supports packed or SoA w_q8_0.
void quant_gemv_decode_q5_K_q8_0_pair_q8_1(const TensorRef& w_q5k,
                                           const TensorRef& w_q8_0,
                                           const BlockQ8_1* x_q8,
                                           float* y_q5k,
                                           float* y_q8_0,
                                           int batch = 1,
                                           hipStream_t stream = nullptr,
                                           bool non_temporal = false);

// Generalized 1-launch weight-shared dual-projection decode GEMV (B=1..32):
//   y_a[b, :] = x_q8[b, :] @ w_a^T,  y_b[b, :] = x_q8[b, :] @ w_b^T
// Fast 1-launch fused paths for w_a in {Q4_K, Q5_K, Q6_K (packed/SoA), Q8_0 (packed/SoA)}
// paired with w_b in {Q8_0 (packed/SoA)}; falls back cleanly to 2 weight-shared GEMVs for other pairs.
void quant_gemv_decode_pair_q8_1(const TensorRef& w_a,
                                 const TensorRef& w_b,
                                 const BlockQ8_1* x_q8,
                                 float* y_a,
                                 float* y_b,
                                 int batch = 1,
                                 hipStream_t stream = nullptr,
                                 bool non_temporal_a = false);

// Fused MoE gate + up + SiLU projection for top-k routed experts in 1 kernel launch:
//   For each b in [0, batch), k in [0, top_k), r in [0, d_ff):
//     e = expert_ids[b * top_k + k]
//     g = dot(w_gate[e, r], x[b])
//     u = dot(w_up[e, r],   x[b])
//     out[(b * top_k + k) * d_ff + r] = silu(g) * u
// Reads x[b] once per CTA. Supports all 21 GGML types.
void quant_moe_gate_up_silu(const TensorRef& w_gate,
                            const TensorRef& w_up,
                            const float* x,
                            const int32_t* expert_ids,
                            float* out,
                            int batch,
                            int top_k,
                            hipStream_t stream = nullptr,
                            GemvActMode mode = GemvActMode::q8_1_dp4a);

// Pre-quantized BlockQ8_1 variant of quant_moe_gate_up_silu (eliminates redundant x quantization;
// x_q8 has shape [batch, d_model/32]). Supports all 18 quantized GGML types.
// When out_q8_opt != nullptr, also fuses BlockQ8_1 quantization of the [batch * top_k, d_ff]
// SiLU(gate)*up output directly in the epilogue (bit-exact with quant_q8_1_vec, eliminating
// a standalone quant_q8_1_vec launch before quant_moe_down_weighted_sum_q8_1; out may be
// nullptr when out_q8_opt != nullptr, and d_ff must be a multiple of 32).
void quant_moe_gate_up_silu_q8_1(const TensorRef& w_gate,
                                 const TensorRef& w_up,
                                 const BlockQ8_1* x_q8,
                                 const int32_t* expert_ids,
                                 float* out,
                                 int batch,
                                 int top_k,
                                 hipStream_t stream = nullptr,
                                 BlockQ8_1* out_q8_opt = nullptr,
                                 bool non_temporal = false);

// Fused MoE down projection + weighted reduction across top-k routed experts in 1 kernel:
//   For each b in [0, batch), r in [0, d_model):
//     acc = sum_{k=0..top_k-1} expert_weights[b*top_k + k] *
//           dot(w_down[expert_ids[b*top_k + k], r], hidden[(b*top_k + k) * d_ff])
//     out[b * d_model + r] = add_residual ? (out[b * d_model + r] + acc) : acc
// An optional cold_outputs array provides unweighted [batch, top_k, d_model]
// projections for slots whose expert ID is -1.
// Zero intermediate [top_k, d_model] buffer and zero global atomics. Supports all 21 types.
void quant_moe_down_weighted_sum(const TensorRef& w_down,
                                 const float* hidden,
                                 const int32_t* expert_ids,
                                 const float* expert_weights,
                                 float* out,
                                 int batch,
                                 int top_k,
                                 hipStream_t stream = nullptr,
                                 bool add_residual = false,
                                 GemvActMode mode = GemvActMode::q8_1_dp4a,
                                 bool non_temporal = false,
                                 const HcCombineEpilogue* hc_epilogue = nullptr,
                                 const float* cold_outputs = nullptr);

// Pre-quantized BlockQ8_1 variant of quant_moe_down_weighted_sum (zero hidden quantization,
// zero h_lds; hidden_q8 has shape [batch * top_k, d_ff/32]). Supports all 18 quantized types.
void quant_moe_down_weighted_sum_q8_1(const TensorRef& w_down,
                                      const BlockQ8_1* hidden_q8,
                                      const int32_t* expert_ids,
                                      const float* expert_weights,
                                      float* out,
                                      int batch,
                                      int top_k,
                                      hipStream_t stream = nullptr,
                                      bool add_residual = false,
                                      const float* cold_outputs = nullptr);

// ============================================================================
// Tier 2 Single-Launch Fused Batched-MoE Quantized Prefill Kernels (ALL 21 Types)
// Processes all experts' active token buckets in 1 kernel launch per projection,
// unpacking each expert weight row ONCE per T_tile tokens in registers via sudot4.
// ============================================================================

// Single-launch batched-MoE gate + up + SiLU across ALL experts' active token buckets:
//   For each expert e in [0, w_gate.experts):
//     for each bucket slot s in [expert_offsets[e], expert_offsets[e + 1]):
//       t = bucket_token_ids[s]
//       g = dot(w_gate[e, r, :], x_q8[t, :])
//       u = dot(w_up[e, r, :],   x_q8[t, :])
//       val = silu(g) * u
//       if bucket_inter    != nullptr: bucket_inter[s * d_ff + r] = val
//       if bucket_inter_q8 != nullptr: quantizes val -> bucket_inter_q8[s, d_ff/32]
//
// All pointer arguments are device pointers matching build_moe_buckets layout:
//   x_q8:             [tokens, d_model/32] BlockQ8_1
//   expert_offsets:   [n_experts + 1] CSR offsets
//   bucket_token_ids: [total_assignments] token indices in [0, tokens)
//   bucket_inter:     [total_assignments, d_ff] FP32 output (optional if bucket_inter_q8 != nullptr)
//   bucket_inter_q8:  [total_assignments, d_ff/32] optional fused BlockQ8_1 output for prefill down
void quant_moe_prefill_gate_up_silu(const TensorRef& w_gate,
                                    const TensorRef& w_up,
                                    const BlockQ8_1* x_q8,
                                    const int32_t* expert_offsets,
                                    const int32_t* bucket_token_ids,
                                    float* bucket_inter,
                                    BlockQ8_1* bucket_inter_q8,
                                    int tokens,
                                    int total_assignments,
                                    hipStream_t stream = nullptr);

// Single-launch batched-MoE down projection across ALL experts' active token buckets:
//   Default (bucket_token_ids == nullptr):
//     writes bucket_out[s * d_model + r] = dot(w_down[e, r, :], bucket_inter_q8[s, :])
//     ready for deterministic moe_gather_weighted_sum.
//   Fused weighted scatter-add (bucket_token_ids != nullptr && bucket_weights != nullptr):
//     atomically accumulates bucket_weights[s] * dot(...) into bucket_out[bucket_token_ids[s] * d_model + r]
//     (zeroing [scatter_tokens, d_model] first when zero_scatter_out is true).
void quant_moe_prefill_down(const TensorRef& w_down,
                            const BlockQ8_1* bucket_inter_q8,
                            const int32_t* expert_offsets,
                            float* bucket_out,
                            int total_assignments,
                            hipStream_t stream = nullptr,
                            const int32_t* bucket_token_ids = nullptr,
                            const float* bucket_weights = nullptr,
                            int scatter_tokens = 0,
                            bool zero_scatter_out = false);

// Compact active-expert low-batch (B<=8) verify MoE:
//   - Launches only grid.y = max_active (<= total_assignments, e.g. 64 instead of 256) and early-exits
//     when blockIdx.y >= *d_num_active.
//   - Uses TTile=4 with uniform CTA active_t early-break (zero wasted dp4a for cnt=1..2 experts!).
//   - Keeps intermediate in FP32 and quantizes down inputs in-LDS with FP32 (d, s) scales, matching
//     B=1 PREQ=0 k_moe_down_wsum_par8 precision exactly (zero FP16 BlockQ8_1 scale truncation!).
void quant_moe_verify_gate_up_silu(const TensorRef& w_gate,
                                   const TensorRef& w_up,
                                   const BlockQ8_1* x_q8,
                                   const int32_t* expert_offsets,
                                   const int32_t* bucket_token_ids,
                                   const int32_t* active_experts,
                                   const int32_t* d_num_active,
                                   float* bucket_inter_f32,
                                   int max_active,
                                   hipStream_t stream = nullptr);

void quant_moe_verify_down_f32(const TensorRef& w_down,
                               const float* bucket_inter_f32,
                               const int32_t* expert_offsets,
                               const int32_t* active_experts,
                               const int32_t* d_num_active,
                               float* bucket_out,
                               int max_active,
                               hipStream_t stream = nullptr);

// Fused compact active-expert batched (B<=32) verify Down Projection + weighted scatter-add:
//   out[bucket_token_ids[s] * d_model + r] += bucket_weights[s] * dot(w_down[e, r, :], quant(bucket_inter_f32[s, :]))
// Eliminates the [B*top_k, d_model] bucket_out DRAM round-trip and separate moe_gather_weighted_sum launch.
// Uses strict MALL Non-Temporal weight loads across IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q4_K/Q5_K/Q6_K/Q8_0
// to preserve the Infinity Cache for HC/ShExp/GDN/QSA, and hardware FP32 L2 atomics (unsafeAtomicAdd).
// When zero_out is false, caller guarantees out[0..tokens*d_model) was already zeroed
// (e.g. via moe_build_buckets_gpu's zero_out_opt) or pre-populated (e.g. with shared-expert output).
void quant_moe_verify_down_gather_f32(const TensorRef& w_down,
                                      const float* bucket_inter_f32,
                                      const int32_t* expert_offsets,
                                      const int32_t* bucket_token_ids,
                                      const float* bucket_weights,
                                      const int32_t* active_experts,
                                      const int32_t* d_num_active,
                                      float* out,
                                      int tokens,
                                      int max_active,
                                      bool zero_out = true,
                                      hipStream_t stream = nullptr);

// ============================================================================
// Tier 2 FP16-X & FP16 bucket_inter Grouped WMMA Batched-MoE Prefill (ALL 21 Types)
// Consumes pre-converted FP16 x_f16 directly (zero Q8_1->FP16 unpack) and emits
// FP16 bucket_inter_f16 + per-(slot, 64-col K-tile) power-of-two float inter_scales
// (guaranteed zero FP16 overflow even for 1e6f intermediate activations!).
// ============================================================================

// Required number of float entries in inter_scales for (total_assignments, d_ff).
constexpr size_t quant_moe_prefill_f16_scale_count(int total_assignments, int d_ff) noexcept {
    return (total_assignments > 0 && d_ff > 0)
        ? static_cast<size_t>(total_assignments) * static_cast<size_t>((d_ff + 63) / 64)
        : 0u;
}

// Single-launch FP16-X grouped WMMA MoE gate + up + SiLU -> FP16 bucket_inter_f16 + inter_scales.
//   x_f16:            [tokens, d_model] row-major FP16 input
//   expert_offsets:   [n_experts + 1] CSR offsets
//   bucket_token_ids: [total_assignments] token indices in [0, tokens)
//   bucket_inter_f16: [total_assignments, d_ff] row-major FP16 output
//   inter_scales:     [total_assignments, ceil(d_ff / 64)] power-of-two FP32 scale per (slot, 64-col tile)
//                     (may be nullptr only if caller guarantees |silu(g)*u| <= 65504)
void quant_moe_prefill_gate_up_silu_f16(const TensorRef& w_gate,
                                        const TensorRef& w_up,
                                        const __half* x_f16,
                                        const int32_t* expert_offsets,
                                        const int32_t* bucket_token_ids,
                                        __half* bucket_inter_f16,
                                        float* inter_scales,
                                        int tokens,
                                        int total_assignments,
                                        hipStream_t stream = nullptr,
                                        bool weights_soa = false);

// Single-launch FP16 grouped WMMA MoE down projection consuming bucket_inter_f16 + inter_scales directly
// into WMMA (zero FP32->FP16 or Q8_1->FP16 conversion, halves bucket_inter memory traffic!).
void quant_moe_prefill_down_f16(const TensorRef& w_down,
                                const __half* bucket_inter_f16,
                                const float* inter_scales,
                                const int32_t* expert_offsets,
                                float* bucket_out,
                                int total_assignments,
                                hipStream_t stream = nullptr,
                                const int32_t* bucket_token_ids = nullptr,
                                const float* bucket_weights = nullptr,
                                int scatter_tokens = 0,
                                bool zero_scatter_out = false,
                                bool weights_soa = false);

// ============================================================================
// Tier 2 Lossless 16B-Aligned SoA Decode GEMVs (Q8_0 & Q6_K) + MALL Non-Temporal A/B
// Consumes weights repacked via repack_q8_0_to_soa / repack_q6_K_to_soa (0 B extra VRAM).
// ============================================================================

void quant_gemv_decode_q8_0_soa_q8_1(const TensorRef& w_soa,
                                     const BlockQ8_1* x_q8,
                                     float* y,
                                     int batch = 1,
                                     hipStream_t stream = nullptr,
                                     bool add_residual = false,
                                     int expert_idx = 0,
                                     bool non_temporal = false);

void quant_gemv_decode_q6_K_soa_q8_1(const TensorRef& w_soa,
                                     const BlockQ8_1* x_q8,
                                     float* y,
                                     int batch = 1,
                                     hipStream_t stream = nullptr,
                                     bool add_residual = false,
                                     int expert_idx = 0,
                                     bool non_temporal = false);

void quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(const TensorRef& w_q6k_soa,
                                               const TensorRef& w_q8_0_soa,
                                               const BlockQ8_1* x_q8,
                                               float* y_q6k,
                                               float* y_q8_0,
                                               int batch = 1,
                                               hipStream_t stream = nullptr,
                                               bool non_temporal_q6k = false);

void quant_gemv_decode_q8_0_soa_qkv(const TensorRef& w_q_soa,
                                    const TensorRef& w_k_soa,
                                    const TensorRef& w_v_soa,
                                    const BlockQ8_1* x_q8,
                                    float* y_q,
                                    float* y_k,
                                    float* y_v,
                                    int batch = 1,
                                    hipStream_t stream = nullptr,
                                    bool non_temporal = false);

// Aligned Row-Local SoA MoE-8 decode entry points for IQ3_XXS, IQ3_S, IQ4_XS (0 B extra VRAM,
// compatible with quant_moe_prefill_*_f16(..., weights_soa=true)).
void quant_moe_gate_up_silu_soa_q8_1(const TensorRef& w_gate_soa,
                                     const TensorRef& w_up_soa,
                                     const BlockQ8_1* x_q8,
                                     const int32_t* expert_ids,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream = nullptr,
                                     BlockQ8_1* out_q8_opt = nullptr,
                                     bool non_temporal = false);

void quant_moe_down_weighted_sum_soa(const TensorRef& w_down_soa,
                                     const float* hidden,
                                     const int32_t* expert_ids,
                                     const float* expert_weights,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream = nullptr,
                                     bool add_residual = false,
                                     bool non_temporal = false);

void quant_moe_down_weighted_sum_soa_q8_1(const TensorRef& w_down_soa,
                                          const BlockQ8_1* hidden_q8,
                                          const int32_t* expert_ids,
                                          const float* expert_weights,
                                          float* out,
                                          int batch,
                                          int top_k,
                                          hipStream_t stream = nullptr,
                                          bool add_residual = false,
                                          bool non_temporal = false);

// MALL Non-Temporal streaming-load A/B test entry points for MoE-8 decode
// (supports IQ3_XXS, IQ3_S, IQ4_XS, Q4_K for controlled A/B evaluation).
void quant_moe_gate_up_silu_q8_1_nt(const TensorRef& w_gate,
                                    const TensorRef& w_up,
                                    const BlockQ8_1* x_q8,
                                    const int32_t* expert_ids,
                                    float* out,
                                    int batch,
                                    int top_k,
                                    bool non_temporal,
                                    hipStream_t stream = nullptr,
                                    BlockQ8_1* out_q8_opt = nullptr);

void quant_moe_down_weighted_sum_q8_1_nt(const TensorRef& w_down,
                                         const BlockQ8_1* hidden_q8,
                                         const int32_t* expert_ids,
                                         const float* expert_weights,
                                         float* out,
                                         int batch,
                                         int top_k,
                                         bool non_temporal,
                                         hipStream_t stream = nullptr,
                                         bool add_residual = false,
                                         const float* cold_outputs = nullptr);

constexpr int kLoraFusedMaxRankPad = 256;

// B is [vocab, rank_pad], padded to a multiple of eight, and Z is [batch, rank_pad].
struct LoraOutputEpilogue {
    const void* lora_b = nullptr;
    const float* z = nullptr;
    int rank_pad = 0;
    GgmlType b_dtype = GgmlType::F16;
};

#if defined(__HIPCC__)
namespace detail {

__device__ __forceinline__ float lora_16_to_float(uint16_t bits, GgmlType dtype) {
    if (dtype == GgmlType::BF16) return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

struct LoraBVector {
    float values[8];
};

__device__ __forceinline__ LoraBVector lora_load_b8(const void* b, size_t at, GgmlType dtype) {
    if (dtype == GgmlType::F32) {
        const auto* p = reinterpret_cast<const float4*>(static_cast<const float*>(b) + at);
        const float4 lo = p[0];
        const float4 hi = p[1];
        return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
    }
    const auto packed = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(b) + at);
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    LoraBVector out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out.values[2 * j] = lora_16_to_float(static_cast<uint16_t>(words[j]), dtype);
        out.values[2 * j + 1] = lora_16_to_float(static_cast<uint16_t>(words[j] >> 16), dtype);
    }
    return out;
}

__device__ __forceinline__ float lora_dot_b8(const LoraBVector& weight, const float* z) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = __builtin_fmaf(weight.values[j], z[j], sum);
    return sum;
}

} // namespace detail
#endif

// Fused LM-head projection + exact descending top-16 selection for DFlash 2 draft (B <= 32).
// Supports Q6_K (SoA/packed), Q8_0 (SoA/packed), Q5_K, and Q4_K weights.
// Reads LM-head weights ONCE across all batch rows and never materializes the [batch, vocab] logit matrix.
// `workspace` must hold >= batch * 192 * 16 * (sizeof(float) + sizeof(int32_t)) bytes.
void quant_gemv_decode_q6_K_soa_q8_1_topk16(const TensorRef& w_soa,
                                            const BlockQ8_1* x_q8,
                                            int32_t* cand_ids_out,
                                            float* unary_vals_out,
                                            void* workspace,
                                            int batch,
                                            float logit_scale,
                                            hipStream_t stream = nullptr,
                                            bool non_temporal = false,
                                            const LoraOutputEpilogue* lora = nullptr);

// Dtype-general alias for quant_gemv_decode_q6_K_soa_q8_1_topk16 (Q6_K/Q8_0/Q5_K/Q4_K, B <= 32).
void quant_gemv_decode_lm_head_q8_1_topk16(const TensorRef& w,
                                           const BlockQ8_1* x_q8,
                                           int32_t* cand_ids_out,
                                           float* unary_vals_out,
                                           void* workspace,
                                           int batch,
                                           float logit_scale,
                                           hipStream_t stream = nullptr,
                                           bool non_temporal = false,
                                            const LoraOutputEpilogue* lora = nullptr);

// Fused LM-head projection + exact finite-checked greedy argmax (B <= 32).
// Supports Q6_K (SoA/packed), Q8_0 (SoA/packed), Q5_K, and Q4_K weights.
// Reads LM-head weights ONCE across all batch rows and never materializes the [batch, vocab] logit matrix.
// `workspace` must hold >= batch * 192 * (sizeof(float) + sizeof(int32_t)) bytes.
void quant_gemv_decode_q6_K_soa_q8_1_argmax(const TensorRef& w_soa,
                                            const BlockQ8_1* x_q8,
                                            int32_t* out_ids,
                                            void* workspace,
                                            int batch,
                                            hipStream_t stream = nullptr,
                                            bool non_temporal = false,
                                            const LoraOutputEpilogue* lora = nullptr);

// Dtype-general alias for quant_gemv_decode_q6_K_soa_q8_1_argmax (Q6_K/Q8_0/Q5_K/Q4_K, B <= 32).
void quant_gemv_decode_lm_head_q8_1_argmax(const TensorRef& w,
                                           const BlockQ8_1* x_q8,
                                           int32_t* out_ids,
                                           void* workspace,
                                           int batch,
                                           hipStream_t stream = nullptr,
                                           bool non_temporal = false,
                                            const LoraOutputEpilogue* lora = nullptr);

} // namespace g4::quant
