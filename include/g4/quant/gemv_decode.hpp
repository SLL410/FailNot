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

} // namespace g4::quant
