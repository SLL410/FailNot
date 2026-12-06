#pragma once

// High-throughput FP16-activation v_dot2_f32_f16 (fdot2) MoE Decode & GPU-Bucketed
// Verify HIP kernels for Qwen4-35B-A3B D5 precision.
//
// Supported quantized weight dtypes:
//   IQ3_XXS (packed + SoA), IQ3_S (packed + SoA), IQ4_XS (packed + SoA),
//   IQ4_NL (packed), Q4_K (packed), Q5_K (packed),
//   Q6_K (packed + SoA), Q8_0 (packed + SoA).
//
// Guarantees:
//   - Dual-arch gfx1100 (v_dot2acc_f32_f16) & gfx1201 (v_dot2_f32_f16), zero spills.
//   - Strict MALL __builtin_nontemporal_load when non_temporal == true.
//   - Bit-exact (0.0e+00) K-reduction parity between B=1 decode and B=2..32 GPU-bucketed
//     verify + deterministic moe_gather_weighted_sum (zero atomics).
//   - Safe expert_id < 0 skip in gate+up and cold_outputs merge in down (CPU offload).

#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace g4::quant {

constexpr bool is_moe_f16_supported_dtype(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ3_S:
        case GgmlType::IQ4_XS:
        case GgmlType::IQ4_NL:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q8_0:
            return true;
        default:
            return false;
    }
}

// Fused MoE decode gate + up + SiLU consuming FP16 activations x_f16[batch, d_model]:
//   For each b in [0, batch), k in [0, top_k), r in [0, d_ff):
//     slot = b * top_k + k
//     e = expert_ids[slot]
//     if (e < 0 || e >= experts): writes 0 (skips weight reads safely for CPU offload)
//     else:
//       g = dot(w_gate[e, r, :], x_f16[b, :])
//       u = dot(w_up[e, r, :],   x_f16[b, :])
//       val = (g / (1.0f + expf(-g))) * u
//       if out_f32 != nullptr:     out_f32[slot * d_ff + r]     = val
//       if out_f16_opt != nullptr: out_f16_opt[slot * d_ff + r] = __float2half_rn(val)
// At least one of out_f32 / out_f16_opt must be non-null.
// Supports batch = 1..32, top_k = 1..16 (fast path top_k == 8).
void quant_moe_gate_up_silu_f16(const TensorRef& w_gate,
                                const TensorRef& w_up,
                                const __half* x_f16,
                                const int32_t* expert_ids,
                                float* out_f32,
                                int batch,
                                int top_k,
                                hipStream_t stream = nullptr,
                                __half* out_f16_opt = nullptr,
                                bool non_temporal = true);

// Fused MoE decode down projection + deterministic weighted reduction across top_k experts:
//   For each b in [0, batch), r in [0, d_model):
//     For each k in [0, top_k):
//       slot = b * top_k + k, e = expert_ids[slot]
//       contrib_k = (e < 0 && cold_outputs != nullptr)
//                     ? cold_outputs[slot * d_model + r] * expert_weights[slot]
//                     : (e >= 0 && e < experts)
//                         ? dot(w_down[e, r, :], hidden_f16[slot, :]) * expert_weights[slot]
//                         : 0.0f
//     sum = deterministic reduction over k = 0..top_k-1 (zero atomics; balanced pair tree for
//           top_k == 8 bit-exact with moe_gather_weighted_sum!)
//     if out != nullptr: out[b * d_model + r] = add_residual ? (out[...] + sum) : sum
//     if hc_epilogue != nullptr: fuses HC residual combine + partial_rms_sq_out + y_f16_out
//       (out may be nullptr on the fused top_k == 8, d_model == 2048, !add_residual path).
void quant_moe_down_weighted_sum_f16(const TensorRef& w_down,
                                     const __half* hidden_f16,
                                     const int32_t* expert_ids,
                                     const float* expert_weights,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream = nullptr,
                                     bool add_residual = false,
                                     bool non_temporal = true,
                                     const HcF16Epilogue* hc_epilogue = nullptr,
                                     const float* cold_outputs = nullptr);

// GPU-bucketed unique-expert verify Gate + Up + SiLU for B = 2..32 (DFlash 2 chain & tree):
//   Matches quant_moe_verify_gate_up_silu CSR args; consumes x_f16[tokens, d_model].
//   Hoists weight load + q -> f16x2 magic-bias unpack ONCE per active expert across all
//   tokens in its bucket tile. Emits optional bucket_inter_f32 and/or fused bucket_inter_f16_opt
//   (at least one must be non-null). Bit-exact (0.0e+00) with quant_moe_gate_up_silu_f16!
void quant_moe_verify_gate_up_silu_f16(const TensorRef& w_gate,
                                       const TensorRef& w_up,
                                       const __half* x_f16,
                                       const int32_t* expert_offsets,
                                       const int32_t* bucket_token_ids,
                                       const int32_t* active_experts,
                                       const int32_t* d_num_active,
                                       float* bucket_inter_f32,
                                       int max_active,
                                       hipStream_t stream = nullptr,
                                       __half* bucket_inter_f16_opt = nullptr,
                                       bool non_temporal = true);

// GPU-bucketed unique-expert verify Down projection for B = 2..32 (DFlash 2 chain & tree):
//   Matches quant_moe_verify_down_f32 CSR args; consumes bucket_inter_f16[total_assignments, d_ff]
//   and writes bucket_down_out[total_assignments, d_model] for deterministic moe_gather_weighted_sum
//   (zero atomics). Uses low-VGPR (<= 96 VGPRs) d_ff == 512 fast path and exact 16-lane K-reduction
//   matching B=1 quant_moe_down_weighted_sum_f16 (0.0e+00 bit-exact greedy verify parity!).
void quant_moe_verify_down_f16(const TensorRef& w_down,
                               const __half* bucket_inter_f16,
                               const int32_t* expert_offsets,
                               const int32_t* active_experts,
                               const int32_t* d_num_active,
                               float* bucket_down_out,
                               int max_active,
                               hipStream_t stream = nullptr,
                               bool non_temporal = true);

} // namespace g4::quant
