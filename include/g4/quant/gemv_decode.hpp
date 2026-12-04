#pragma once

// Tier 2 high-bandwidth fused decode GEMV & MoE Top-K GEMV across all 21 GGML types.
// Targets >= 780-830 GB/s effective weight BW on RX 7900 XTX (gfx1100) and full
// RDNA4 (gfx1201) compatibility with zero VGPR spills.

#include "g4/quant/types.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant {

enum class GemvActMode : uint8_t {
    // High-bandwidth default: on-the-fly block_q8_1 activation quantization +
    // RDNA3/RDNA4 native v_dot4_i32_iu8 (sudot4/dp4a). F16/BF16/F32 use direct FP32.
    q8_1_dp4a = 0,
    // Exact FP32-activation reference path (no activation quantization) for
    // numerical parity checks and ultra-sensitive layers.
    fp32_ref  = 1,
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
                            int expert_idx = 0);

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
                                hipStream_t stream = nullptr);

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
                                           hipStream_t stream = nullptr);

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
                                 BlockQ8_1* out_q8_opt = nullptr);

// Fused MoE down projection + weighted reduction across top-k routed experts in 1 kernel:
//   For each b in [0, batch), r in [0, d_model):
//     acc = sum_{k=0..top_k-1} expert_weights[b*top_k + k] *
//           dot(w_down[expert_ids[b*top_k + k], r], hidden[(b*top_k + k) * d_ff])
//     out[b * d_model + r] = add_residual ? (out[b * d_model + r] + acc) : acc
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
                                 GemvActMode mode = GemvActMode::q8_1_dp4a);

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
                                      bool add_residual = false);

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

} // namespace g4::quant
