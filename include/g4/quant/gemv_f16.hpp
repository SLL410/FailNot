#pragma once

// High-throughput FP16-activation v_dot2_f32_f16 (fdot2) Dense & LM-Head decode GEMV API
// for Qwen4-35B-A3B D5 precision (decode KLD 0.03429 -> 0.00694, -80%).
//
// Targets both RX 7900 XTX (gfx1100 v_dot2acc_f32_f16) and RDNA4 (gfx1201 v_dot2_f32_f16)
// with zero VGPR/SGPR/scratch spills, single-pass TileB=16 weight sharing for B<=16,
// and bit-exact B=1 == B=2..32 K-reduction order.

#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant {

// Optional fused Hyper-Connection (hc=4) in-place residual combine + lock-free partial sum-of-squares
// + pre-inv_rms FP16 emission epilogue for decode GEMVs (ssm_out, attn_output, MoE-8 down, d_model=2048).
// Mirrors HcCombineEpilogue in gemv_decode.hpp, replacing BlockQ8_1 (y_q8_qs_out/y_q8_d_out) with
// direct __float2half_rn(r * w_norm[c, d]) into y_f16_out (zero amax warp-shuffle/divide!).
// When hc_epilogue != nullptr on fused fast paths, `y`/`out` may be nullptr to skip d_block_out writes.
struct HcF16Epilogue {
    float* res_hc = nullptr;               // [batch, 4, d_model] updated in-place
    const float* inject = nullptr;         // [batch, 4] pre-sigmoid injection logits
    const float* block_out2_opt = nullptr; // optional [batch, d_model] second residual (e.g. SharedExp)
    const float* w_norm = nullptr;         // optional [4, d_model] next HC RMSNorm weight (required if y_f16_out != nullptr)
    float* partial_rms_sq_out = nullptr;   // optional [batch, 64, 4] lock-free partial sum-of-squares
    __half* y_f16_out = nullptr;           // optional [batch, 4, d_model] pre-inv_rms FP16 of (res_hc * w_norm)
};

#if defined(__HIPCC__)
namespace detail {

// Shared 4-wave fused HC combine + lock-free partial_rms_sq + y_f16 epilogue helper for 64-CTA
// (32 rows/CTA) decode GEMV & MoE-down kernels.
__device__ __forceinline__ void hc_combine_yf16_epilogue_wave(float val,
                                                              int row,
                                                              int rows,
                                                              int b,
                                                              int cta,
                                                              int c,
                                                              int lane,
                                                              float* __restrict__ hc_res,
                                                              const float* __restrict__ hc_inject,
                                                              const float* __restrict__ hc_bo2,
                                                              const float* __restrict__ hc_w_norm,
                                                              float* __restrict__ hc_partial_sq,
                                                              __half* __restrict__ hc_yf16) {
    const size_t stride = static_cast<size_t>(rows);
    const size_t idx_d = static_cast<size_t>(row);
    if (hc_bo2 != nullptr) {
        val += hc_bo2[static_cast<size_t>(b) * stride + idx_d];
    }
    const float inj = hc_inject[static_cast<size_t>(b) * 4u + static_cast<size_t>(c)];
    const float w_inj = 2.0f / (1.0f + expf(-inj));
    float* res_c = hc_res + (static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride;
    const float r = __builtin_fmaf(val, w_inj, res_c[idx_d]);
    res_c[idx_d] = r;

    if (hc_partial_sq != nullptr) {
        float sq = r * r;
        sq += __shfl_xor(sq, 16, 32);
        sq += __shfl_xor(sq, 8, 32);
        sq += __shfl_xor(sq, 4, 32);
        sq += __shfl_xor(sq, 2, 32);
        sq += __shfl_xor(sq, 1, 32);
        if (lane == 0) {
            hc_partial_sq[(static_cast<size_t>(b) * static_cast<size_t>(kHcPartialRmsSqSlots) +
                           static_cast<size_t>(cta)) * 4u + static_cast<size_t>(c)] = sq;
        }
    }
    if (hc_yf16 != nullptr) {
        const float y = r * hc_w_norm[static_cast<size_t>(c) * stride + idx_d];
        hc_yf16[(static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride + idx_d] = __float2half_rn(y);
    }
}

} // namespace detail
#endif // defined(__HIPCC__)

// Standalone vectorized FP32 -> FP16 activation caster (round-to-nearest-even __float2half_rn).
// Fast vectorized float4 -> uint2 path for cols % 8 == 0, with safe scalar tail for arbitrary cols.
void quant_f32_to_f16_vec(const float* x,
                          __half* dst,
                          int rows,
                          int cols,
                          hipStream_t stream = nullptr);

// Decode GEMV consuming pre-cast FP16 activations x_f16[batch, cols]:
//   y[batch, rows] = x_f16[batch, cols] @ w[expert_idx, rows, cols]^T
//   (or y += ... when add_residual is true).
// Supports: Q8_0 (packed + SoA/row-local SoA), Q6_K (packed + SoA/row-local SoA),
// Q5_K, Q4_K, IQ4_XS (packed + SoA), IQ4_NL, IQ3_XXS (packed + SoA), IQ3_S (packed + SoA),
// plus direct F16 / BF16 / F32 weight kernels reading x_f16.
// Single-pass TileB=16 weight sharing for B<=16 (non_temporal gated on gy == 1).
void quant_gemv_decode_f16(const TensorRef& w,
                           const __half* x_f16,
                           float* y,
                           int batch = 1,
                           hipStream_t stream = nullptr,
                           bool add_residual = false,
                           int expert_idx = 0,
                           bool non_temporal = false,
                           const HcF16Epilogue* hc_epilogue = nullptr);

// Generalized 1-launch weight-shared dual-projection decode GEMV consuming x_f16 (B=1..32):
//   y_a[b, :] = x_f16[b, :] @ w_a^T,  y_b[b, :] = x_f16[b, :] @ w_b^T
// 1-launch fused fast path for w_a in {Q4_K, Q5_K, Q6_K (packed/SoA), Q8_0 (packed/SoA)}
// paired with w_b in {Q8_0 (packed/SoA)} across B=1..32 (TileB=16 single-pass for B<=16);
// falls back cleanly to 2 calls for other pairs.
void quant_gemv_decode_pair_f16(const TensorRef& w_a,
                                const TensorRef& w_b,
                                const __half* x_f16,
                                float* y_a,
                                float* y_b,
                                int batch = 1,
                                hipStream_t stream = nullptr,
                                bool non_temporal_a = false);

// Fused 3-matrix Q8_0 QKV decode GEMV sharing ONE x_f16 input in 1 launch (B=1..32):
//   y_q[b, :] = x_f16[b, :] @ w_q^T
//   y_k[b, :] = x_f16[b, :] @ w_k^T
//   y_v[b, :] = x_f16[b, :] @ w_v^T
// Supports packed + SoA/row-local SoA Q8_0 weights with TileB=16 single-pass for B<=16.
void quant_gemv_decode_q8_0_qkv_f16(const TensorRef& w_q,
                                    const TensorRef& w_k,
                                    const TensorRef& w_v,
                                    const __half* x_f16,
                                    float* y_q,
                                    float* y_k,
                                    float* y_v,
                                    int batch = 1,
                                    hipStream_t stream = nullptr,
                                    bool non_temporal = false);

// Fused LM-head f16_fdot2 projection + exact finite-checked greedy argmax (B=1..32).
// Supports Q6_K (SoA/packed), Q8_0 (SoA/packed), Q5_K, and Q4_K weights, plus optional
// LoraOutputEpilogue (including rank_pad == 32 fast path and empty-chunk safety).
// Single-pass TileB=16 reads LM-head weights ONCE for B<=16 (non_temporal gated on gy == 1).
// `workspace` must hold >= batch * 192 * (sizeof(float) + sizeof(int32_t)) bytes.
void quant_gemv_decode_lm_head_f16_argmax(const TensorRef& w,
                                          const __half* x_f16,
                                          int32_t* out_ids,
                                          void* workspace,
                                          int batch,
                                          hipStream_t stream = nullptr,
                                          bool non_temporal = false,
                                          const LoraOutputEpilogue* lora = nullptr);

// Fused LM-head f16_fdot2 projection + exact descending top-16 selection for DFlash 2 (B=1..32).
// Supports Q6_K (SoA/packed), Q8_0 (SoA/packed), Q5_K, and Q4_K weights, plus optional
// LoraOutputEpilogue (including rank_pad == 32 fast path and empty-chunk safety).
// Single-pass TileB=16 reads LM-head weights ONCE for B<=16 (non_temporal gated on gy == 1).
// `workspace` must hold >= batch * 192 * 16 * (sizeof(float) + sizeof(int32_t)) bytes.
void quant_gemv_decode_lm_head_f16_topk16(const TensorRef& w,
                                          const __half* x_f16,
                                          int32_t* cand_ids_out,
                                          float* unary_vals_out,
                                          void* workspace,
                                          int batch,
                                          float logit_scale,
                                          hipStream_t stream = nullptr,
                                          bool non_temporal = false,
                                          const LoraOutputEpilogue* lora = nullptr);

} // namespace g4::quant
