// High-throughput FP16-activation v_dot2_f32_f16 (fdot2) Dense & LM-Head decode GEMV kernels
// for Qwen4-35B-A3B D5 precision.
//
// Targets both gfx1100 (v_dot2acc_f32_f16) and gfx1201 (v_dot2_f32_f16) with:
//   - Zero VGPR/SGPR/scratch spills and zero compiler warnings (-Wall -Wextra)
//   - Single-pass TileB=16 weight sharing for B<=16 (halves B=16 LM-head DRAM reads)
//   - non_temporal gated on gy == 1 (keeps Infinity Cache warm when gy > 1 for B > 16)
//   - Dual-row-per-wave (2 rows/wave) + zero-bank-conflict RDNA3 v_dual_dot2acc_f32_f16 pairing
//     (balances 4-cycle ds_load_b128 against 4-cycle dual-issue fdot2, 2x less LDS BW)
//   - Bijective XOR bank-swizzled LDS x_f16 staging (0 extra bytes, 0 bank conflicts)
//   - Lane-distributed register argmax state (2 VGPRs total, zero LDS RMW inside vocab loop)
//   - Bit-exact 0.0e+00 B=1 == B=2..32 K-reduction order across every dtype and fused entrypoint

#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/fdot2_common.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace g4::quant {

namespace {

using namespace g4::quant::fdot2;

inline void hip_check_f16(hipError_t err, const char* ctx) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(err));
    }
}

static void validate_lora_epilogue_f16(const LoraOutputEpilogue* lora) {
    if (!lora) return;
    if (!lora->lora_b || !lora->z ||
        reinterpret_cast<uintptr_t>(lora->lora_b) % 16 != 0 ||
        lora->rank_pad < 8 || lora->rank_pad % 8 != 0 || lora->rank_pad > kLoraFusedMaxRankPad ||
        (lora->b_dtype != GgmlType::F16 && lora->b_dtype != GgmlType::BF16 && lora->b_dtype != GgmlType::F32)) {
        throw std::invalid_argument(
            "LM-head f16 LoRA epilogue requires aligned B, Z, supported dtype, and padded rank in 8..256");
    }
}

__device__ __forceinline__ bool f16_is_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum_f16(float v) {
#pragma unroll
    for (int off = Width / 2; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// ============================================================================
// Dual-Row & Single-Row Batch-Interleaved dot16 Helpers (Bit-Exact with B=1!)
// ============================================================================

// Zero-conflict RDNA3 dual-issue 2-row x 2-token dot16:
//   Pair A: (t00 += wf0[k] * x_b0) || (t11 += wf1[k] * x_b1)  (distinct dst, src0, src1!)
//   Pair B: (t10 += wf1[k] * x_b0) || (t01 += wf0[k] * x_b1)  (distinct dst, src0, src1!)
// Preserves exact ascending k=0..7 fdot2 order for EVERY (row, token) -> 0.0e+00 vs B=1!
template <int MaxB, bool ExactB, typename LoadX0Fn, typename LoadX1Fn>
__device__ __forceinline__ void accum_dot16_dual_row_batch(const f16x2 (&wf0)[8],
                                                           const f16x2 (&wf1)[8],
                                                           float scale0,
                                                           float scale1,
                                                           int rem_b,
                                                           float (&acc0)[MaxB],
                                                           float (&acc1)[MaxB],
                                                           LoadX0Fn&& load_x0,
                                                           LoadX1Fn&& load_x1) {
    if constexpr (ExactB && (MaxB % 2) == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; b += 2) {
            const uint4 a0 = load_x0(b + 0);
            const uint4 a1 = load_x0(b + 1);
            float t00 = 0.0f, t10 = 0.0f, t01 = 0.0f, t11 = 0.0f;

            t00 = dev_fdot2(wf0[0], u32_to_f16x2(a0.x), t00);
            t11 = dev_fdot2(wf1[0], u32_to_f16x2(a1.x), t11);
            t10 = dev_fdot2(wf1[0], u32_to_f16x2(a0.x), t10);
            t01 = dev_fdot2(wf0[0], u32_to_f16x2(a1.x), t01);

            t00 = dev_fdot2(wf0[1], u32_to_f16x2(a0.y), t00);
            t11 = dev_fdot2(wf1[1], u32_to_f16x2(a1.y), t11);
            t10 = dev_fdot2(wf1[1], u32_to_f16x2(a0.y), t10);
            t01 = dev_fdot2(wf0[1], u32_to_f16x2(a1.y), t01);

            t00 = dev_fdot2(wf0[2], u32_to_f16x2(a0.z), t00);
            t11 = dev_fdot2(wf1[2], u32_to_f16x2(a1.z), t11);
            t10 = dev_fdot2(wf1[2], u32_to_f16x2(a0.z), t10);
            t01 = dev_fdot2(wf0[2], u32_to_f16x2(a1.z), t01);

            t00 = dev_fdot2(wf0[3], u32_to_f16x2(a0.w), t00);
            t11 = dev_fdot2(wf1[3], u32_to_f16x2(a1.w), t11);
            t10 = dev_fdot2(wf1[3], u32_to_f16x2(a0.w), t10);
            t01 = dev_fdot2(wf0[3], u32_to_f16x2(a1.w), t01);

            const uint4 c0 = load_x1(b + 0);
            const uint4 c1 = load_x1(b + 1);

            t00 = dev_fdot2(wf0[4], u32_to_f16x2(c0.x), t00);
            t11 = dev_fdot2(wf1[4], u32_to_f16x2(c1.x), t11);
            t10 = dev_fdot2(wf1[4], u32_to_f16x2(c0.x), t10);
            t01 = dev_fdot2(wf0[4], u32_to_f16x2(c1.x), t01);

            t00 = dev_fdot2(wf0[5], u32_to_f16x2(c0.y), t00);
            t11 = dev_fdot2(wf1[5], u32_to_f16x2(c1.y), t11);
            t10 = dev_fdot2(wf1[5], u32_to_f16x2(c0.y), t10);
            t01 = dev_fdot2(wf0[5], u32_to_f16x2(c1.y), t01);

            t00 = dev_fdot2(wf0[6], u32_to_f16x2(c0.z), t00);
            t11 = dev_fdot2(wf1[6], u32_to_f16x2(c1.z), t11);
            t10 = dev_fdot2(wf1[6], u32_to_f16x2(c0.z), t10);
            t01 = dev_fdot2(wf0[6], u32_to_f16x2(c1.z), t01);

            t00 = dev_fdot2(wf0[7], u32_to_f16x2(c0.w), t00);
            t11 = dev_fdot2(wf1[7], u32_to_f16x2(c1.w), t11);
            t10 = dev_fdot2(wf1[7], u32_to_f16x2(c0.w), t10);
            t01 = dev_fdot2(wf0[7], u32_to_f16x2(c1.w), t01);

            acc0[b + 0] = __builtin_fmaf(scale0, t00, acc0[b + 0]);
            acc1[b + 0] = __builtin_fmaf(scale1, t10, acc1[b + 0]);
            acc0[b + 1] = __builtin_fmaf(scale0, t01, acc0[b + 1]);
            acc1[b + 1] = __builtin_fmaf(scale1, t11, acc1[b + 1]);
        }
    } else {
        for (int b = 0; b < MaxB; ++b) {
            if (!ExactB && b >= rem_b) break;
            const uint4 x0 = load_x0(b);
            const uint4 x1 = load_x1(b);
            float t0 = 0.0f, t1 = 0.0f;
            t0 = dev_fdot2(wf0[0], u32_to_f16x2(x0.x), t0);
            t1 = dev_fdot2(wf1[0], u32_to_f16x2(x0.x), t1);
            t0 = dev_fdot2(wf0[1], u32_to_f16x2(x0.y), t0);
            t1 = dev_fdot2(wf1[1], u32_to_f16x2(x0.y), t1);
            t0 = dev_fdot2(wf0[2], u32_to_f16x2(x0.z), t0);
            t1 = dev_fdot2(wf1[2], u32_to_f16x2(x0.z), t1);
            t0 = dev_fdot2(wf0[3], u32_to_f16x2(x0.w), t0);
            t1 = dev_fdot2(wf1[3], u32_to_f16x2(x0.w), t1);
            t0 = dev_fdot2(wf0[4], u32_to_f16x2(x1.x), t0);
            t1 = dev_fdot2(wf1[4], u32_to_f16x2(x1.x), t1);
            t0 = dev_fdot2(wf0[5], u32_to_f16x2(x1.y), t0);
            t1 = dev_fdot2(wf1[5], u32_to_f16x2(x1.y), t1);
            t0 = dev_fdot2(wf0[6], u32_to_f16x2(x1.z), t0);
            t1 = dev_fdot2(wf1[6], u32_to_f16x2(x1.z), t1);
            t0 = dev_fdot2(wf0[7], u32_to_f16x2(x1.w), t0);
            t1 = dev_fdot2(wf1[7], u32_to_f16x2(x1.w), t1);
            acc0[b] = __builtin_fmaf(scale0, t0, acc0[b]);
            acc1[b] = __builtin_fmaf(scale1, t1, acc1[b]);
        }
    }
}

template <int MaxB, bool ExactB, typename LoadX0Fn, typename LoadX1Fn, typename LoadXSumFn>
__device__ __forceinline__ void accum_dot16_dual_row_xsum_batch(const f16x2 (&wf0)[8],
                                                                const f16x2 (&wf1)[8],
                                                                float d_sc0, float neg_dm_m0,
                                                                float d_sc1, float neg_dm_m1,
                                                                int rem_b,
                                                                float (&acc0)[MaxB],
                                                                float (&acc1)[MaxB],
                                                                LoadX0Fn&& load_x0,
                                                                LoadX1Fn&& load_x1,
                                                                LoadXSumFn&& load_xsum) {
    if constexpr (ExactB && (MaxB % 2) == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; b += 2) {
            const uint4 a0 = load_x0(b + 0);
            const uint4 a1 = load_x0(b + 1);
            float t00 = 0.0f, t10 = 0.0f, t01 = 0.0f, t11 = 0.0f;
            t00 = dev_fdot2(wf0[0], u32_to_f16x2(a0.x), t00); t11 = dev_fdot2(wf1[0], u32_to_f16x2(a1.x), t11);
            t10 = dev_fdot2(wf1[0], u32_to_f16x2(a0.x), t10); t01 = dev_fdot2(wf0[0], u32_to_f16x2(a1.x), t01);
            t00 = dev_fdot2(wf0[1], u32_to_f16x2(a0.y), t00); t11 = dev_fdot2(wf1[1], u32_to_f16x2(a1.y), t11);
            t10 = dev_fdot2(wf1[1], u32_to_f16x2(a0.y), t10); t01 = dev_fdot2(wf0[1], u32_to_f16x2(a1.y), t01);
            t00 = dev_fdot2(wf0[2], u32_to_f16x2(a0.z), t00); t11 = dev_fdot2(wf1[2], u32_to_f16x2(a1.z), t11);
            t10 = dev_fdot2(wf1[2], u32_to_f16x2(a0.z), t10); t01 = dev_fdot2(wf0[2], u32_to_f16x2(a1.z), t01);
            t00 = dev_fdot2(wf0[3], u32_to_f16x2(a0.w), t00); t11 = dev_fdot2(wf1[3], u32_to_f16x2(a1.w), t11);
            t10 = dev_fdot2(wf1[3], u32_to_f16x2(a0.w), t10); t01 = dev_fdot2(wf0[3], u32_to_f16x2(a1.w), t01);

            const uint4 c0 = load_x1(b + 0);
            const uint4 c1 = load_x1(b + 1);
            t00 = dev_fdot2(wf0[4], u32_to_f16x2(c0.x), t00); t11 = dev_fdot2(wf1[4], u32_to_f16x2(c1.x), t11);
            t10 = dev_fdot2(wf1[4], u32_to_f16x2(c0.x), t10); t01 = dev_fdot2(wf0[4], u32_to_f16x2(c1.x), t01);
            t00 = dev_fdot2(wf0[5], u32_to_f16x2(c0.y), t00); t11 = dev_fdot2(wf1[5], u32_to_f16x2(c1.y), t11);
            t10 = dev_fdot2(wf1[5], u32_to_f16x2(c0.y), t10); t01 = dev_fdot2(wf0[5], u32_to_f16x2(c1.y), t01);
            t00 = dev_fdot2(wf0[6], u32_to_f16x2(c0.z), t00); t11 = dev_fdot2(wf1[6], u32_to_f16x2(c1.z), t11);
            t10 = dev_fdot2(wf1[6], u32_to_f16x2(c0.z), t10); t01 = dev_fdot2(wf0[6], u32_to_f16x2(c1.z), t01);
            t00 = dev_fdot2(wf0[7], u32_to_f16x2(c0.w), t00); t11 = dev_fdot2(wf1[7], u32_to_f16x2(c1.w), t11);
            t10 = dev_fdot2(wf1[7], u32_to_f16x2(c0.w), t10); t01 = dev_fdot2(wf0[7], u32_to_f16x2(c1.w), t01);

            const float xs0 = load_xsum(b + 0, a0, c0);
            const float xs1 = load_xsum(b + 1, a1, c1);
            acc0[b + 0] = __builtin_fmaf(d_sc0, t00, __builtin_fmaf(neg_dm_m0, xs0, acc0[b + 0]));
            acc1[b + 0] = __builtin_fmaf(d_sc1, t10, __builtin_fmaf(neg_dm_m1, xs0, acc1[b + 0]));
            acc0[b + 1] = __builtin_fmaf(d_sc0, t01, __builtin_fmaf(neg_dm_m0, xs1, acc0[b + 1]));
            acc1[b + 1] = __builtin_fmaf(d_sc1, t11, __builtin_fmaf(neg_dm_m1, xs1, acc1[b + 1]));
        }
    } else {
        for (int b = 0; b < MaxB; ++b) {
            if (!ExactB && b >= rem_b) break;
            const uint4 x0 = load_x0(b);
            const uint4 x1 = load_x1(b);
            const float t0 = dot16_f16x2(wf0, x0, x1);
            const float t1 = dot16_f16x2(wf1, x0, x1);
            const float xs = load_xsum(b, x0, x1);
            acc0[b] = __builtin_fmaf(d_sc0, t0, __builtin_fmaf(neg_dm_m0, xs, acc0[b]));
            acc1[b] = __builtin_fmaf(d_sc1, t1, __builtin_fmaf(neg_dm_m1, xs, acc1[b]));
        }
    }
}

// Single-row staggered-wf batch helper (pairs distinct wf[k] vs wf[k-1] for RDNA3 dual-issue!).
template <int MaxB, bool ExactB, typename LoadX0Fn, typename LoadX1Fn>
__device__ __forceinline__ void accum_dot16_batch(const f16x2 (&wf)[8],
                                                  float scale,
                                                  int rem_b,
                                                  float (&acc)[MaxB],
                                                  LoadX0Fn&& load_x0,
                                                  LoadX1Fn&& load_x1) {
    if constexpr (ExactB && (MaxB % 2) == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; b += 2) {
            const uint4 a0 = load_x0(b + 0);
            const uint4 a1 = load_x0(b + 1);
            float d0 = 0.0f, d1 = 0.0f;
            d0 = dev_fdot2(wf[0], u32_to_f16x2(a0.x), d0);
            d0 = dev_fdot2(wf[1], u32_to_f16x2(a0.y), d0); d1 = dev_fdot2(wf[0], u32_to_f16x2(a1.x), d1);
            d0 = dev_fdot2(wf[2], u32_to_f16x2(a0.z), d0); d1 = dev_fdot2(wf[1], u32_to_f16x2(a1.y), d1);
            d0 = dev_fdot2(wf[3], u32_to_f16x2(a0.w), d0); d1 = dev_fdot2(wf[2], u32_to_f16x2(a1.z), d1);
            const uint4 c0 = load_x1(b + 0);
            const uint4 c1 = load_x1(b + 1);
            d0 = dev_fdot2(wf[4], u32_to_f16x2(c0.x), d0); d1 = dev_fdot2(wf[3], u32_to_f16x2(a1.w), d1);
            d0 = dev_fdot2(wf[5], u32_to_f16x2(c0.y), d0); d1 = dev_fdot2(wf[4], u32_to_f16x2(c1.x), d1);
            d0 = dev_fdot2(wf[6], u32_to_f16x2(c0.z), d0); d1 = dev_fdot2(wf[5], u32_to_f16x2(c1.y), d1);
            d0 = dev_fdot2(wf[7], u32_to_f16x2(c0.w), d0); d1 = dev_fdot2(wf[6], u32_to_f16x2(c1.z), d1);
            d1 = dev_fdot2(wf[7], u32_to_f16x2(c1.w), d1);
            acc[b + 0] = __builtin_fmaf(scale, d0, acc[b + 0]);
            acc[b + 1] = __builtin_fmaf(scale, d1, acc[b + 1]);
        }
    } else if constexpr (ExactB) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            const float dot = dot16_f16x2(wf, load_x0(b), load_x1(b));
            acc[b] = __builtin_fmaf(scale, dot, acc[b]);
        }
    } else {
        for (int b = 0; b < MaxB; ++b) {
            if (b >= rem_b) break;
            const float dot = dot16_f16x2(wf, load_x0(b), load_x1(b));
            acc[b] = __builtin_fmaf(scale, dot, acc[b]);
        }
    }
}

template <int MaxB, bool ExactB, typename LoadX0Fn, typename LoadX1Fn, typename LoadXSumFn>
__device__ __forceinline__ void accum_dot16_xsum_batch(const f16x2 (&wf)[8],
                                                       float d_sc,
                                                       float neg_dm_m,
                                                       int rem_b,
                                                       float (&acc)[MaxB],
                                                       LoadX0Fn&& load_x0,
                                                       LoadX1Fn&& load_x1,
                                                       LoadXSumFn&& load_xsum) {
    if constexpr (ExactB && (MaxB % 2) == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; b += 2) {
            const uint4 a0 = load_x0(b + 0);
            const uint4 a1 = load_x0(b + 1);
            float d0 = 0.0f, d1 = 0.0f;
            d0 = dev_fdot2(wf[0], u32_to_f16x2(a0.x), d0);
            d0 = dev_fdot2(wf[1], u32_to_f16x2(a0.y), d0); d1 = dev_fdot2(wf[0], u32_to_f16x2(a1.x), d1);
            d0 = dev_fdot2(wf[2], u32_to_f16x2(a0.z), d0); d1 = dev_fdot2(wf[1], u32_to_f16x2(a1.y), d1);
            d0 = dev_fdot2(wf[3], u32_to_f16x2(a0.w), d0); d1 = dev_fdot2(wf[2], u32_to_f16x2(a1.z), d1);
            const uint4 c0 = load_x1(b + 0);
            const uint4 c1 = load_x1(b + 1);
            d0 = dev_fdot2(wf[4], u32_to_f16x2(c0.x), d0); d1 = dev_fdot2(wf[3], u32_to_f16x2(a1.w), d1);
            d0 = dev_fdot2(wf[5], u32_to_f16x2(c0.y), d0); d1 = dev_fdot2(wf[4], u32_to_f16x2(c1.x), d1);
            d0 = dev_fdot2(wf[6], u32_to_f16x2(c0.z), d0); d1 = dev_fdot2(wf[5], u32_to_f16x2(c1.y), d1);
            d0 = dev_fdot2(wf[7], u32_to_f16x2(c0.w), d0); d1 = dev_fdot2(wf[6], u32_to_f16x2(c1.z), d1);
            d1 = dev_fdot2(wf[7], u32_to_f16x2(c1.w), d1);
            const float s0 = load_xsum(b + 0, a0, c0);
            const float s1 = load_xsum(b + 1, a1, c1);
            acc[b + 0] = __builtin_fmaf(d_sc, d0, __builtin_fmaf(neg_dm_m, s0, acc[b + 0]));
            acc[b + 1] = __builtin_fmaf(d_sc, d1, __builtin_fmaf(neg_dm_m, s1, acc[b + 1]));
        }
    } else if constexpr (ExactB) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            const uint4 x0 = load_x0(b);
            const uint4 x1 = load_x1(b);
            const float dot  = dot16_f16x2(wf, x0, x1);
            const float xsum = load_xsum(b, x0, x1);
            acc[b] = __builtin_fmaf(d_sc, dot, __builtin_fmaf(neg_dm_m, xsum, acc[b]));
        }
    } else {
        for (int b = 0; b < MaxB; ++b) {
            if (b >= rem_b) break;
            const uint4 x0 = load_x0(b);
            const uint4 x1 = load_x1(b);
            const float dot  = dot16_f16x2(wf, x0, x1);
            const float xsum = load_xsum(b, x0, x1);
            acc[b] = __builtin_fmaf(d_sc, dot, __builtin_fmaf(neg_dm_m, xsum, acc[b]));
        }
    }
}

// ============================================================================
// 1. Vectorized FP32 -> FP16 Activation Caster (RNE __float2half_rn)
// ============================================================================

__global__ __launch_bounds__(256)
void k_quant_f32_to_f16_vec8(const float* __restrict__ src,
                             __half* __restrict__ dst,
                             size_t n_vec8) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const float4* sp = reinterpret_cast<const float4*>(src) + idx * 2u;
    const float4 v0 = sp[0];
    const float4 v1 = sp[1];
    const __half2 h0 = __float22half2_rn(make_float2(v0.x, v0.y));
    const __half2 h1 = __float22half2_rn(make_float2(v0.z, v0.w));
    const __half2 h2 = __float22half2_rn(make_float2(v1.x, v1.y));
    const __half2 h3 = __float22half2_rn(make_float2(v1.z, v1.w));
    uint4 out;
    __builtin_memcpy(&out.x, &h0, 4);
    __builtin_memcpy(&out.y, &h1, 4);
    __builtin_memcpy(&out.z, &h2, 4);
    __builtin_memcpy(&out.w, &h3, 4);
    reinterpret_cast<uint4*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256)
void k_quant_f32_to_f16_vec4(const float* __restrict__ src,
                             __half* __restrict__ dst,
                             size_t n_vec4) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[idx];
    const __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
    const __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
    uint2 out;
    __builtin_memcpy(&out.x, &h0, 4);
    __builtin_memcpy(&out.y, &h1, 4);
    reinterpret_cast<uint2*>(dst)[idx] = out;
}

__global__ __launch_bounds__(256)
void k_quant_f32_to_f16_generic(const float* __restrict__ src,
                                __half* __restrict__ dst,
                                size_t n_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_elems) return;
    dst[idx] = __float2half_rn(src[idx]);
}

// ============================================================================
// 2. Hoisted-Pointer SoA View Helpers & Bijective XOR Bank Swizzles
// ============================================================================

__device__ __forceinline__ int swiz_q8_u4(int u4_idx) {
    return u4_idx ^ ((u4_idx >> 3) & 1);
}

__device__ __forceinline__ int swiz_q6_u4(int u4_idx) {
    return u4_idx ^ ((u4_idx >> 4) & 1);
}

__device__ __forceinline__ int swiz_q45_u4(int u4_idx) {
    return u4_idx ^ (((u4_idx >> 3) & 1) | (((u4_idx >> 4) & 1) << 2));
}

struct Q8SoaRowPtrs {
    const uint4* qs;
    const uint16_t* d;
};

__device__ __forceinline__ Q8SoaRowPtrs make_q8_soa_row_ptrs(const uint8_t* w_base,
                                                             const uint8_t* rp,
                                                             int row, int rows, int cols,
                                                             bool row_local) {
    const int num_blk32 = cols >> 5;
    if (row_local) {
        return {reinterpret_cast<const uint4*>(rp), reinterpret_cast<const uint16_t*>(rp + cols)};
    }
    return {
        reinterpret_cast<const uint4*>(w_base) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32 * 2),
        reinterpret_cast<const uint16_t*>(w_base + static_cast<size_t>(rows) * static_cast<size_t>(cols)) +
            static_cast<size_t>(row) * static_cast<size_t>(num_blk32)
    };
}

struct Q6SoaRowPtrs {
    const uint4* ql;
    const uint4* qh;
    const int8_t* sc;
    const uint16_t* d;
};

__device__ __forceinline__ Q6SoaRowPtrs make_q6_soa_row_ptrs(const uint8_t* w_base,
                                                             const uint8_t* rp,
                                                             int row, int rows, int num_sb,
                                                             bool row_local) {
    if (row_local) {
        return {
            reinterpret_cast<const uint4*>(rp),
            reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u),
            reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u),
            reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u)
        };
    }
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const size_t sb_base  = static_cast<size_t>(row) * static_cast<size_t>(num_sb);
    return {
        reinterpret_cast<const uint4*>(w_base) + sb_base * 8u,
        reinterpret_cast<const uint4*>(w_base + total_sb * 128u) + sb_base * 4u,
        reinterpret_cast<const int8_t*>(w_base + total_sb * 192u) + sb_base * 16u,
        reinterpret_cast<const uint16_t*>(w_base + total_sb * 208u) + sb_base
    };
}

template <bool IsSoA, bool NonTemporal>
__device__ __forceinline__ void load_q8_block_f16(const Q8SoaRowPtrs& sp,
                                                  const uint8_t* rp,
                                                  int bi, int sub2,
                                                  uint4& wv, float& wd) {
    if constexpr (IsSoA) {
        wv = ld_a16_u4<NonTemporal>(sp.qs + bi * 2 + sub2);
        wd = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(sp.d + bi));
    } else {
        const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
        wd = fp16_bits_to_f32(ld_u16<NonTemporal>(bp));
        wv = ld_u4<NonTemporal>(bp + 2 + sub2 * 16);
    }
}

template <bool IsSoA, bool NonTemporal>
__device__ __forceinline__ void load_q6_sb_f16(const Q6SoaRowPtrs& sp,
                                               const uint8_t* rp,
                                               int sb, int sub8, int qh_idx, int sc_lo_idx,
                                               uint4& ql_v, uint4& qh_v,
                                               float& d_lo, float& d_hi) {
    if constexpr (IsSoA) {
        ql_v = ld_a16_u4<NonTemporal>(sp.ql + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
        qh_v = ld_a16_u4<NonTemporal>(sp.qh + static_cast<size_t>(sb) * 4u + static_cast<size_t>(qh_idx));
        const int8_t* sc_p = sp.sc + static_cast<size_t>(sb) * 16u;
        const float d = fp16_bits_to_f32(ld_a2_u16<NonTemporal>(sp.d + sb));
        d_lo = d * static_cast<float>(sc_p[sc_lo_idx]);
        d_hi = d * static_cast<float>(sc_p[sc_lo_idx + 4]);
    } else {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockQ6_K);
        ql_v = ld_u4<NonTemporal>(bp + sub8 * 16);
        qh_v = ld_u4<NonTemporal>(bp + 128 + qh_idx * 16);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192);
        const float d = fp16_bits_to_f32(ld_u16<NonTemporal>(bp + 208));
        d_lo = d * static_cast<float>(sc_p[sc_lo_idx]);
        d_hi = d * static_cast<float>(sc_p[sc_lo_idx + 4]);
    }
}

// --- Single-Row Global Dot Helpers ---
template <bool IsSoA, bool NonTemporal, int MaxB, bool ExactB>
__device__ __forceinline__ void fdot2_q8_0_row_global(const uint8_t* __restrict__ w_base,
                                                      const uint8_t* __restrict__ rp,
                                                      const __half* __restrict__ x_f16,
                                                      int row, int rows, int cols,
                                                      bool row_local,
                                                      int lane, int t_base, int rem_b,
                                                      float (&acc)[MaxB]) {
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const int sub2 = lane & 1, blk_off = lane >> 1;
    const int num_blk32 = cols >> 5;
    Q8SoaRowPtrs sp{};
    if constexpr (IsSoA) sp = make_q8_soa_row_ptrs(w_base, rp, row, rows, cols, row_local);

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        uint4 wv; float wd;
        load_q8_block_f16<IsSoA, NonTemporal>(sp, rp, bi, sub2, wv, wd);
        f16x2 wf[8];
        unpack_i8x16_f16x2(wv, wf);
        const int x_off = bi * 32 + sub2 * 16;
        accum_dot16_batch<MaxB, ExactB>(
            wf, wd, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_off); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_off) + 1); });
    }
}

template <bool IsSoA, bool NonTemporal, int MaxB, bool ExactB>
__device__ __forceinline__ void fdot2_q6_K_row_global(const uint8_t* __restrict__ w_base,
                                                      const uint8_t* __restrict__ rp,
                                                      const __half* __restrict__ x_f16,
                                                      int row, int rows, int cols,
                                                      bool row_local,
                                                      int lane, int t_base, int rem_b,
                                                      float (&acc)[MaxB]) {
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const int num_sb = cols >> 8;
    const int sub8 = lane & 7, sb_off = lane >> 3;
    const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
    const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
    const int x_elem_lo = n_half * 128 + is_hi32 * 32 + half16 * 16;
    Q6SoaRowPtrs sp{};
    if constexpr (IsSoA) sp = make_q6_soa_row_ptrs(w_base, rp, row, rows, num_sb, row_local);

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        uint4 ql_v, qh_v; float d_lo, d_hi;
        load_q6_sb_f16<IsSoA, NonTemporal>(sp, rp, sb, sub8, qh_idx, sc_lo_idx, ql_v, qh_v, d_lo, d_hi);
        const int x_col_lo = sb * 256 + x_elem_lo;
        f16x2 wf[8];

        unpack_q6_lo_f16x2(ql_v, qh_v, is_hi32, wf);
        accum_dot16_batch<MaxB, ExactB>(
            wf, d_lo, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col_lo); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col_lo) + 1); });

        unpack_q6_hi_f16x2(ql_v, qh_v, is_hi32, wf);
        accum_dot16_batch<MaxB, ExactB>(
            wf, d_hi, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col_lo + 64); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col_lo + 64) + 1); });
    }
}

template <GgmlType Type, bool NonTemporal, int MaxB, bool ExactB>
__device__ __forceinline__ void fdot2_q45k_row_global(const uint8_t* __restrict__ rp,
                                                      const __half* __restrict__ x_f16,
                                                      int cols,
                                                      int lane, int t_base, int rem_b,
                                                      float (&acc)[MaxB]) {
    static_assert(Type == GgmlType::Q4_K || Type == GgmlType::Q5_K);
    constexpr int kBlkBytes = ggml_block_bytes(Type);
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const int num_sb = cols >> 8;
    const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
        const uint4 hdr = ld_a16_u4<NonTemporal>(bp);
        float d, dmin; uint32_t sc0, m0, sc1, m1;
        unpack_q4k_scales(hdr, g, d, dmin, sc0, m0, sc1, m1);

        const float d_sc0 = d * static_cast<float>(sc0), dm_m0 = -(dmin * static_cast<float>(m0));
        const float d_sc1 = d * static_cast<float>(sc1), dm_m1 = -(dmin * static_cast<float>(m1));
        uint4 qhv{}, qlv{};
        if constexpr (Type == GgmlType::Q5_K) {
            qhv = ld_a16_u4<NonTemporal>(bp + 16 + 16 * half);
            qlv = ld_a16_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
        } else {
            qlv = ld_a16_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
        }

        const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
        const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
        f16x2 wf[8];
        auto sum_inline = [&](int, uint4 a, uint4 c) -> float { return sum16_f16(a, c); };

        if constexpr (Type == GgmlType::Q5_K) unpack_q5_lo_f16x2(qlv, qhv, 2 * g, wf);
        else                                  unpack_q4_lo_f16x2(qlv, wf);
        accum_dot16_xsum_batch<MaxB, ExactB>(
            wf, d_sc0, dm_m0, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0) + 1); },
            sum_inline);

        if constexpr (Type == GgmlType::Q5_K) unpack_q5_hi_f16x2(qlv, qhv, 2 * g + 1, wf);
        else                                  unpack_q4_hi_f16x2(qlv, wf);
        accum_dot16_xsum_batch<MaxB, ExactB>(
            wf, d_sc1, dm_m1, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1) + 1); },
            sum_inline);
    }
}

// ============================================================================
// 3. Reworked Dual-Row-Per-Wave Dense Kernels (XOR-Swizzled LDS + TileB=16)
// ============================================================================

// Q8_0 Dense GEMV:
//   B == 1 (UseLdsX=false):            4 waves/CTA (128T), 1 row/wave = 4 rows/CTA, zero LDS.
//   UseLdsX=true, DualRow=true:        4 waves/CTA (128T), 2 rows/wave = 8 rows/CTA (B=2..8, rows>2048).
//   UseLdsX=true, DualRow=false:       8 waves/CTA (256T), 1 row/wave  = 8 rows/CTA (rows<=2048 or B>=12).
template <bool IsSoA, bool NonTemporal, int MaxB, bool ExactB, bool UseLdsX, bool DualRow>
__global__ __launch_bounds__((!UseLdsX || DualRow) ? 128 : 256)
void k_fdot2_q8_0_dense(const uint8_t* __restrict__ w,
                        const __half* __restrict__ x_f16,
                        float* __restrict__ y,
                        int rows, int cols,
                        int row_local_i,
                        int add_residual,
                        int runtime_batch) {
    constexpr int kThreads = (!UseLdsX || DualRow) ? 128 : 256;
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);

    if constexpr (!UseLdsX) {
        const int row = static_cast<int>(blockIdx.x) * 4 + wave;
        if (row >= rows) return;
        const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
        float acc[MaxB];
        fdot2_q8_0_row_global<IsSoA, NonTemporal, MaxB, ExactB>(
            w, rp, x_f16, row, rows, cols, row_local, lane, t_base, rem_b, acc);
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum = wave32_reduce_sum(acc[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                    *out = add_residual ? (*out + sum) : sum;
                }
            }
        }
        return;
    }

    __shared__ uint4 s_x[MaxB][64];
    const int sub2 = lane & 1, blk_off = lane >> 1;
    const int s_i0 = swiz_q8_u4(blk_off * 4 + sub2 * 2);
    const int s_i1 = swiz_q8_u4(blk_off * 4 + sub2 * 2 + 1);
    const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);

    if constexpr (!DualRow) {
        // 8 waves/CTA (256T), 1 row/wave = 8 rows/CTA (high occupancy 16 waves/CU)
        const int row = static_cast<int>(blockIdx.x) * 8 + wave;
        const bool valid = (row < rows);
        const uint8_t* rp = valid ? (w + static_cast<size_t>(row) * row_stride) : nullptr;
        Q8SoaRowPtrs sp{};
        if constexpr (IsSoA) {
            if (valid) sp = make_q8_soa_row_ptrs(w, rp, row, rows, cols, row_local);
        }
        float acc[MaxB];
#pragma unroll
        for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

        for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
            const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
            const int total_u4 = cur_b * tile_u4;
            for (int idx = tid; idx < total_u4; idx += kThreads) {
                const int lb = idx / tile_u4;
                const int lu = idx - lb * tile_u4;
                s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
            }
            __syncthreads();

            const int bi = bi_tile + blk_off;
            if (valid && bi < num_blk32) {
                uint4 wv; float wd;
                load_q8_block_f16<IsSoA, NonTemporal>(sp, rp, bi, sub2, wv, wd);
                f16x2 wf[8];
                unpack_i8x16_f16x2(wv, wf);
                accum_dot16_batch<MaxB, ExactB>(
                    wf, wd, rem_b, acc,
                    [&](int b) { return s_x[b][s_i0]; },
                    [&](int b) { return s_x[b][s_i1]; });
            }
            __syncthreads();
        }
        if (valid) {
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum = wave32_reduce_sum(acc[b]);
                    if (lane == 0) {
                        float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                        *out = add_residual ? (*out + sum) : sum;
                    }
                }
            }
        }
        return;
    }

    // Dual-row-per-wave LDS path: 4 waves x 2 rows = 8 rows/CTA
    const int row0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < rows);
    const bool valid1 = (row1 < rows);
    const uint8_t* rp0 = valid0 ? (w + static_cast<size_t>(row0) * row_stride) : nullptr;
    const uint8_t* rp1 = valid1 ? (w + static_cast<size_t>(row1) * row_stride) : nullptr;

    Q8SoaRowPtrs sp0{}, sp1{};
    if constexpr (IsSoA) {
        if (valid0) sp0 = make_q8_soa_row_ptrs(w, rp0, row0, rows, cols, row_local);
        if (valid1) sp1 = make_q8_soa_row_ptrs(w, rp1, row1, rows, cols, row_local);
    }

    float acc0[MaxB], acc1[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
        const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
        const int total_u4 = cur_b * tile_u4;
        for (int idx = tid; idx < total_u4; idx += kThreads) {
            const int lb = idx / tile_u4;
            const int lu = idx - lb * tile_u4;
            s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
        }
        __syncthreads();

        const int bi = bi_tile + blk_off;
        if (bi < num_blk32) {
            if (valid1) {
                uint4 wv0, wv1; float wd0, wd1;
                load_q8_block_f16<IsSoA, NonTemporal>(sp0, rp0, bi, sub2, wv0, wd0);
                load_q8_block_f16<IsSoA, NonTemporal>(sp1, rp1, bi, sub2, wv1, wd1);
                f16x2 wf0[8], wf1[8];
                unpack_i8x16_f16x2(wv0, wf0);
                unpack_i8x16_f16x2(wv1, wf1);
                accum_dot16_dual_row_batch<MaxB, ExactB>(
                    wf0, wf1, wd0, wd1, rem_b, acc0, acc1,
                    [&](int b) { return s_x[b][s_i0]; },
                    [&](int b) { return s_x[b][s_i1]; });
            } else if (valid0) {
                uint4 wv0; float wd0;
                load_q8_block_f16<IsSoA, NonTemporal>(sp0, rp0, bi, sub2, wv0, wd0);
                f16x2 wf0[8];
                unpack_i8x16_f16x2(wv0, wf0);
                accum_dot16_batch<MaxB, ExactB>(
                    wf0, wd0, rem_b, acc0,
                    [&](int b) { return s_x[b][s_i0]; },
                    [&](int b) { return s_x[b][s_i1]; });
            }
        }
        __syncthreads();
    }

    if (valid0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum0 = wave32_reduce_sum(acc0[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row0;
                    *out = add_residual ? (*out + sum0) : sum0;
                }
            }
        }
    }
    if (valid1) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum1 = wave32_reduce_sum(acc1[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row1;
                    *out = add_residual ? (*out + sum1) : sum1;
                }
            }
        }
    }
}

// Q6_K Dense GEMV:
//   B == 1 (UseLdsX=false): 4 waves/CTA (128T), 1 row/wave = 4 rows/CTA.
//   B >= 2 (UseLdsX=true):  8 waves/CTA (256T), 1 row/wave = 8 rows/CTA (<= 73 VGPRs, 16 waves/CU, dual-issue across b)!
template <bool IsSoA, bool NonTemporal, int MaxB, bool ExactB, bool UseLdsX>
__global__ __launch_bounds__(UseLdsX ? 256 : 128)
void k_fdot2_q6_K_dense(const uint8_t* __restrict__ w,
                        const __half* __restrict__ x_f16,
                        float* __restrict__ y,
                        int rows, int cols,
                        int row_local_i,
                        int add_residual,
                        int runtime_batch) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);

    if constexpr (!UseLdsX) {
        const int row = static_cast<int>(blockIdx.x) * 4 + wave;
        if (row >= rows) return;
        const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
        float acc[MaxB];
        fdot2_q6_K_row_global<IsSoA, NonTemporal, MaxB, ExactB>(
            w, rp, x_f16, row, rows, cols, row_local, lane, t_base, rem_b, acc);
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum = wave32_reduce_sum(acc[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                    *out = add_residual ? (*out + sum) : sum;
                }
            }
        }
        return;
    }

    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const bool valid = (row < rows);
    const uint8_t* rp = valid ? (w + static_cast<size_t>(row) * row_stride) : nullptr;
    Q6SoaRowPtrs sp{};
    if constexpr (IsSoA) {
        if (valid) sp = make_q6_soa_row_ptrs(w, rp, row, rows, num_sb, row_local);
    }

    __shared__ uint4 s_x[MaxB][128];
    const int sub8 = lane & 7, sb_off = lane >> 3;
    const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
    const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
    const int u4_lo = sb_off * 32 + n_half * 16 + is_hi32 * 4 + half16 * 2;
    const int s_lo0 = swiz_q6_u4(u4_lo),     s_lo1 = swiz_q6_u4(u4_lo + 1);
    const int s_hi0 = swiz_q6_u4(u4_lo + 8), s_hi1 = swiz_q6_u4(u4_lo + 9);

    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);
    for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
        const int tile_u4 = min(128, (num_sb - sb_tile) * 32);
        const int total_u4 = cur_b * tile_u4;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int lb = idx / tile_u4;
            const int lu = idx - lb * tile_u4;
            s_x[lb][swiz_q6_u4(lu)] = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lu * 8);
        }
        __syncthreads();

        const int sb = sb_tile + sb_off;
        if (valid && sb < num_sb) {
            uint4 ql, qh; float d_lo, d_hi;
            load_q6_sb_f16<IsSoA, NonTemporal>(sp, rp, sb, sub8, qh_idx, sc_lo_idx, ql, qh, d_lo, d_hi);
            f16x2 wf[8];
            unpack_q6_lo_f16x2(ql, qh, is_hi32, wf);
            accum_dot16_batch<MaxB, ExactB>(
                wf, d_lo, rem_b, acc,
                [&](int b) { return s_x[b][s_lo0]; },
                [&](int b) { return s_x[b][s_lo1]; });
            unpack_q6_hi_f16x2(ql, qh, is_hi32, wf);
            accum_dot16_batch<MaxB, ExactB>(
                wf, d_hi, rem_b, acc,
                [&](int b) { return s_x[b][s_hi0]; },
                [&](int b) { return s_x[b][s_hi1]; });
        }
        __syncthreads();
    }

    if (valid) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum = wave32_reduce_sum(acc[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                    *out = add_residual ? (*out + sum) : sum;
                }
            }
        }
    }
}

// Q5_K & Q4_K Dense GEMV: precomputed s_xsum + dual-row-per-wave (4 waves x 2 rows = 8 rows/CTA)!
template <GgmlType Type, bool NonTemporal, int MaxB, bool ExactB, int LdsMode>
__global__ __launch_bounds__(128)
void k_fdot2_q45k_dense(const uint8_t* __restrict__ w,
                        const __half* __restrict__ x_f16,
                        float* __restrict__ y,
                        int rows, int cols,
                        int add_residual,
                        int runtime_batch) {
    static_assert(Type == GgmlType::Q4_K || Type == GgmlType::Q5_K);
    constexpr int kBlkBytes = ggml_block_bytes(Type);
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;

    if constexpr (LdsMode == 0) {
        const int row = static_cast<int>(blockIdx.x) * 4 + wave;
        if (row >= rows) return;
        const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
        float acc[MaxB];
        fdot2_q45k_row_global<Type, NonTemporal, MaxB, ExactB>(rp, x_f16, cols, lane, t_base, rem_b, acc);
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum = wave32_reduce_sum(acc[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                    *out = add_residual ? (*out + sum) : sum;
                }
            }
        }
        return;
    }

    const int row0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < rows);
    const bool valid1 = (row1 < rows);
    const uint8_t* rp0 = valid0 ? (w + static_cast<size_t>(row0) * row_stride) : nullptr;
    const uint8_t* rp1 = valid1 ? (w + static_cast<size_t>(row1) * row_stride) : nullptr;

    __shared__ float s_xsum[MaxB][64];
    __shared__ uint4 s_x[LdsMode == 2 ? MaxB : 1][LdsMode == 2 ? 128 : 1];

    const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;
    const int chk0 = sb_off * 16 + (2 * g) * 2 + half;
    const int chk1 = sb_off * 16 + (2 * g + 1) * 2 + half;
    const int s0a = swiz_q45_u4(chk0 * 2), s0b = swiz_q45_u4(chk0 * 2 + 1);
    const int s1a = swiz_q45_u4(chk1 * 2), s1b = swiz_q45_u4(chk1 * 2 + 1);

    float acc0[MaxB], acc1[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);
    for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
        const int tile_chk = min(64, (num_sb - sb_tile) * 16);
        const int total_chk = cur_b * tile_chk;
        for (int idx = tid; idx < total_chk; idx += 128) {
            const int lb = idx / tile_chk;
            const int lc = idx - lb * tile_chk;
            const uint4* xp = reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lc * 16);
            const uint4 x0 = xp[0], x1 = xp[1];
            s_xsum[lb][lc] = sum16_f16(x0, x1);
            if constexpr (LdsMode == 2) {
                s_x[lb][swiz_q45_u4(lc * 2)]     = x0;
                s_x[lb][swiz_q45_u4(lc * 2 + 1)] = x1;
            }
        }
        __syncthreads();

        const int sb = sb_tile + sb_off;
        if (sb < num_sb) {
            const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
            const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
            auto ld0a = [&](int b) -> uint4 {
                if constexpr (LdsMode == 2) return s_x[b][s0a];
                else return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0);
            };
            auto ld0b = [&](int b) -> uint4 {
                if constexpr (LdsMode == 2) return s_x[b][s0b];
                else return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0) + 1);
            };
            auto ld1a = [&](int b) -> uint4 {
                if constexpr (LdsMode == 2) return s_x[b][s1a];
                else return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1);
            };
            auto ld1b = [&](int b) -> uint4 {
                if constexpr (LdsMode == 2) return s_x[b][s1b];
                else return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1) + 1);
            };
            auto sum0 = [&](int b, uint4, uint4) { return s_xsum[b][chk0]; };
            auto sum1 = [&](int b, uint4, uint4) { return s_xsum[b][chk1]; };

            if (valid1) {
                const uint8_t* bp0 = rp0 + static_cast<size_t>(sb) * kBlkBytes;
                const uint8_t* bp1 = rp1 + static_cast<size_t>(sb) * kBlkBytes;
                float d0, dm0, d1, dm1; uint32_t sc00, m00, sc01, m01, sc10, m10, sc11, m11;
                unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp0), g, d0, dm0, sc00, m00, sc01, m01);
                unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp1), g, d1, dm1, sc10, m10, sc11, m11);
                uint4 qh0{}, ql0{}, qh1{}, ql1{};
                if constexpr (Type == GgmlType::Q5_K) {
                    qh0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 16 * half);
                    ql0 = ld_a16_u4<NonTemporal>(bp0 + 48 + 32 * g + 16 * half);
                    qh1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 16 * half);
                    ql1 = ld_a16_u4<NonTemporal>(bp1 + 48 + 32 * g + 16 * half);
                } else {
                    ql0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 32 * g + 16 * half);
                    ql1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 32 * g + 16 * half);
                }
                f16x2 wf0[8], wf1[8];
                if constexpr (Type == GgmlType::Q5_K) {
                    unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf0);
                    unpack_q5_lo_f16x2(ql1, qh1, 2 * g, wf1);
                } else {
                    unpack_q4_lo_f16x2(ql0, wf0);
                    unpack_q4_lo_f16x2(ql1, wf1);
                }
                accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                    wf0, wf1,
                    d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)),
                    d1 * static_cast<float>(sc10), -(dm1 * static_cast<float>(m10)),
                    rem_b, acc0, acc1, ld0a, ld0b, sum0);

                if constexpr (Type == GgmlType::Q5_K) {
                    unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf0);
                    unpack_q5_hi_f16x2(ql1, qh1, 2 * g + 1, wf1);
                } else {
                    unpack_q4_hi_f16x2(ql0, wf0);
                    unpack_q4_hi_f16x2(ql1, wf1);
                }
                accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                    wf0, wf1,
                    d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)),
                    d1 * static_cast<float>(sc11), -(dm1 * static_cast<float>(m11)),
                    rem_b, acc0, acc1, ld1a, ld1b, sum1);
            } else if (valid0) {
                const uint8_t* bp0 = rp0 + static_cast<size_t>(sb) * kBlkBytes;
                float d0, dm0; uint32_t sc00, m00, sc01, m01;
                unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp0), g, d0, dm0, sc00, m00, sc01, m01);
                uint4 qh0{}, ql0{};
                if constexpr (Type == GgmlType::Q5_K) {
                    qh0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 16 * half);
                    ql0 = ld_a16_u4<NonTemporal>(bp0 + 48 + 32 * g + 16 * half);
                } else {
                    ql0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 32 * g + 16 * half);
                }
                f16x2 wf0[8];
                if constexpr (Type == GgmlType::Q5_K) unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf0);
                else                                  unpack_q4_lo_f16x2(ql0, wf0);
                accum_dot16_xsum_batch<MaxB, ExactB>(
                    wf0, d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)),
                    rem_b, acc0, ld0a, ld0b, sum0);
                if constexpr (Type == GgmlType::Q5_K) unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf0);
                else                                  unpack_q4_hi_f16x2(ql0, wf0);
                accum_dot16_xsum_batch<MaxB, ExactB>(
                    wf0, d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)),
                    rem_b, acc0, ld1a, ld1b, sum1);
            }
        }
        __syncthreads();
    }

    if (valid0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum0 = wave32_reduce_sum(acc0[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row0;
                    *out = add_residual ? (*out + sum0) : sum0;
                }
            }
        }
    }
    if (valid1) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum1 = wave32_reduce_sum(acc1[b]);
                if (lane == 0) {
                    float* out = y + static_cast<size_t>(t_base + b) * rows + row1;
                    *out = add_residual ? (*out + sum1) : sum1;
                }
            }
        }
    }
}

// ============================================================================
// 4. IQ4_XS, IQ4_NL, IQ3_XXS, IQ3_S, F16, BF16, F32 Dense GEMVs (TileB=16)
// ============================================================================

template <bool IsSoA, int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_fdot2_iq4_xs_dense(const uint8_t* __restrict__ w,
                          const __half* __restrict__ x_f16,
                          float* __restrict__ y,
                          int rows, int cols,
                          int row_local_i,
                          int add_residual,
                          int runtime_batch) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ4_XS);
    const size_t total_sb   = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const uint8_t* qs_row = nullptr;
    const uint8_t* hdr_row = nullptr;
    if constexpr (IsSoA) {
        const size_t sb_base = static_cast<size_t>(row) * static_cast<size_t>(num_sb);
        qs_row  = row_local ? rp                                        : (w + sb_base * 128u);
        hdr_row = row_local ? (rp + static_cast<size_t>(num_sb) * 128u) : (w + total_sb * 128u + sb_base * 8u);
    }

    const int sub8 = lane & 7, sb_off = lane >> 3;
    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        uint4 qv; uint2 hdr;
        if constexpr (IsSoA) {
            qv  = ld_a16_u4<false>(qs_row  + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u);
            hdr = ld_a8_u2<false>(hdr_row + static_cast<size_t>(sb) * 8u);
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockIQ4_XS);
            hdr = ld_a4_u2<false>(bp);
            qv  = ld_a4_u4<false>(bp + 8 + static_cast<size_t>(sub8) * 16u);
        }
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16, scales_l = hdr.y;
        const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);

        const int2 v0 = iq4nl_perm_pair(qv.x), v1 = iq4nl_perm_pair(qv.y);
        const int2 v2 = iq4nl_perm_pair(qv.z), v3 = iq4nl_perm_pair(qv.w);
        const int x_col = sb * 256 + sub8 * 32;

        f16x2 wf[8];
        unpack_i8x4_f16x2(static_cast<uint32_t>(v0.x), wf[0], wf[1]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v1.x), wf[2], wf[3]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v2.x), wf[4], wf[5]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v3.x), wf[6], wf[7]);
        accum_dot16_batch<MaxB, ExactB>(
            wf, dl, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 1); });

        unpack_i8x4_f16x2(static_cast<uint32_t>(v0.y), wf[0], wf[1]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v1.y), wf[2], wf[3]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v2.y), wf[4], wf[5]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v3.y), wf[6], wf[7]);
        accum_dot16_batch<MaxB, ExactB>(
            wf, dl, rem_b, acc,
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 2); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 3); });
    }

#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (ExactB || b < rem_b) {
            const float sum = wave32_reduce_sum(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

template <int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_fdot2_iq4_nl_dense(const uint8_t* __restrict__ w,
                          const __half* __restrict__ x_f16,
                          float* __restrict__ y,
                          int rows, int cols,
                          int add_residual,
                          int runtime_batch) {
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockIQ4_NL);
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int bi = lane; bi < num_blk32; bi += 32) {
        const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockIQ4_NL);
        const float d = fp16_bits_to_f32(ld_u16<false>(bp));
        const uint4 qv = ld_u4<false>(bp + 2);
        const int2 v0 = iq4nl_perm_pair(qv.x), v1 = iq4nl_perm_pair(qv.y);
        const int2 v2 = iq4nl_perm_pair(qv.z), v3 = iq4nl_perm_pair(qv.w);
        const int x_col = bi * 32;

        f16x2 wf[8];
        unpack_i8x4_f16x2(static_cast<uint32_t>(v0.x), wf[0], wf[1]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v1.x), wf[2], wf[3]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v2.x), wf[4], wf[5]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v3.x), wf[6], wf[7]);
        accum_dot16_batch<MaxB, ExactB>(
            wf, d, rem_b, acc,
            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 1); });

        unpack_i8x4_f16x2(static_cast<uint32_t>(v0.y), wf[0], wf[1]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v1.y), wf[2], wf[3]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v2.y), wf[4], wf[5]);
        unpack_i8x4_f16x2(static_cast<uint32_t>(v3.y), wf[6], wf[7]);
        accum_dot16_batch<MaxB, ExactB>(
            wf, d, rem_b, acc,
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 2); },
            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col) + 3); });
    }

#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (ExactB || b < rem_b) {
            const float sum = wave32_reduce_sum(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

template <bool IsSoA, int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_fdot2_iq3_xxs_dense(const uint8_t* __restrict__ w,
                           const __half* __restrict__ x_f16,
                           const uint32_t* __restrict__ iq3xxs_grid_global,
                           float* __restrict__ y,
                           int rows, int cols,
                           int row_local_i,
                           int add_residual,
                           int runtime_batch) {
    __shared__ uint32_t grid_lds[kIq3xxsGridSize];
    load_lut_to_lds<uint32_t, kIq3xxsGridSize>(grid_lds, iq3xxs_grid_global);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_XXS);
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const uint8_t *qs_row = nullptr, *aux_row = nullptr, *d_row = nullptr;
    if constexpr (IsSoA) {
        const size_t sb_base = static_cast<size_t>(row) * static_cast<size_t>(num_sb);
        qs_row  = row_local ? rp                                       : (w + sb_base * 64u);
        aux_row = row_local ? (rp + static_cast<size_t>(num_sb) * 64u) : (w + total_sb * 64u + sb_base * 32u);
        d_row   = row_local ? (rp + static_cast<size_t>(num_sb) * 96u) : (w + total_sb * 96u + sb_base * 2u);
    }

    const int sub8 = lane & 7, sb_off = lane >> 3;
    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        uint2 q0123; uint32_t aux32; float d;
        if constexpr (IsSoA) {
            q0123 = ld_a4_u2<false>(qs_row  + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
            aux32 = ld_a4_u32<false>(aux_row + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
            d = fp16_bits_to_f32(ld_a2_u16<false>(d_row + static_cast<size_t>(sb) * 2u));
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockIQ3_XXS);
            d = fp16_bits_to_f32(ld_u16<false>(bp));
            q0123 = ld_u2<false>(bp + 2 + 8 * sub8);
            aux32 = ld_u32<false>(bp + 66 + 4 * sub8);
        }
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const int x_base = sb * 256 + sub8 * 32;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t g1 = grid_lds[qw & 0xFFu], g2 = grid_lds[(qw >> 8) & 0xFFu];
            const uint32_t s8 = unpack_signs_7bit(aux32 >> (7 * l));
            const uint32_t v1 = apply_signs_4b(g1, s8), v2 = apply_signs_4b(g2, s8 >> 4);
            f16x2 w01, w23, w45, w67;
            unpack_i8x4_f16x2(v1, w01, w23);
            unpack_i8x4_f16x2(v2, w45, w67);
            const int x_off = x_base + l * 8;
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + b) * cols + x_off);
                acc[b] = __builtin_fmaf(db, dot8_f16x2(w01, w23, w45, w67, xv), acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (ExactB || b < rem_b) {
            const float sum = wave32_reduce_sum(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

template <bool IsSoA, int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_fdot2_iq3_s_dense(const uint8_t* __restrict__ w,
                         const __half* __restrict__ x_f16,
                         const uint32_t* __restrict__ iq3s_grid_global,
                         float* __restrict__ y,
                         int rows, int cols,
                         int row_local_i,
                         int add_residual,
                         int runtime_batch) {
    __shared__ uint32_t grid_lds[kIq3sGridSize];
    load_lut_to_lds<uint32_t, kIq3sGridSize>(grid_lds, iq3s_grid_global);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_S);
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const uint8_t *qs_row = nullptr, *s4_row = nullptr, *qh_row = nullptr, *sc_row = nullptr, *d_row = nullptr;
    if constexpr (IsSoA) {
        const size_t sb_base = static_cast<size_t>(row) * static_cast<size_t>(num_sb);
        qs_row = row_local ? rp                                        : (w + sb_base * 64u);
        s4_row = row_local ? (rp + static_cast<size_t>(num_sb) * 64u)  : (w + total_sb * 64u + sb_base * 32u);
        qh_row = row_local ? (rp + static_cast<size_t>(num_sb) * 96u)  : (w + total_sb * 96u + sb_base * 8u);
        sc_row = row_local ? (rp + static_cast<size_t>(num_sb) * 104u) : (w + total_sb * 104u + sb_base * 4u);
        d_row  = row_local ? (rp + static_cast<size_t>(num_sb) * 108u) : (w + total_sb * 108u + sb_base * 2u);
    }

    const int sub8 = lane & 7, sb_off = lane >> 3;
    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        uint2 q0123; uint32_t s4, qh; uint8_t sc; float d;
        if constexpr (IsSoA) {
            q0123 = ld_a4_u2<false>(qs_row + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
            s4    = ld_a4_u32<false>(s4_row + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
            qh    = ld_u8<false>(qh_row + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
            sc    = ld_u8<false>(sc_row + static_cast<size_t>(sb) * 4u + static_cast<size_t>(sub8 >> 1));
            d     = fp16_bits_to_f32(ld_a2_u16<false>(d_row + static_cast<size_t>(sb) * 2u));
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockIQ3_S);
            d     = fp16_bits_to_f32(ld_u16<false>(bp));
            q0123 = ld_u2<false>(bp + 2 + 8 * sub8);
            qh    = ld_u8<false>(bp + 66 + sub8);
            s4    = ld_u32<false>(bp + 74 + 4 * sub8);
            sc    = ld_u8<false>(bp + 106 + (sub8 >> 1));
        }
        const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
        const float db = d * static_cast<float>(1u + 2u * ls);
        const int x_base = sb * 256 + sub8 * 32;

#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            const uint32_t v1 = apply_signs_4b(grid_lds[idx1], s8), v2 = apply_signs_4b(grid_lds[idx2], s8 >> 4);
            f16x2 w01, w23, w45, w67;
            unpack_i8x4_f16x2(v1, w01, w23);
            unpack_i8x4_f16x2(v2, w45, w67);
            const int x_off = x_base + l * 8;
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + b) * cols + x_off);
                acc[b] = __builtin_fmaf(db, dot8_f16x2(w01, w23, w45, w67, xv), acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (ExactB || b < rem_b) {
            const float sum = wave32_reduce_sum(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

template <GgmlType Type, int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_fdot2_unquant_dense(const uint8_t* __restrict__ w,
                           const __half* __restrict__ x_f16,
                           float* __restrict__ y,
                           int rows, int cols,
                           int add_residual,
                           int runtime_batch) {
    static_assert(Type == GgmlType::F16 || Type == GgmlType::BF16 || Type == GgmlType::F32);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b = runtime_batch - t_base;
    if (rem_b <= 0) return;

    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    if constexpr (Type == GgmlType::F16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * cols;
        const bool aligned16 =
            ((cols & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
        const int vec8_cols = aligned16 ? cols : 0;
        for (int c = lane * 8; c < vec8_cols; c += 256) {
            const uint4 wv = ld_a16_u4<false>(wr + c);
            const f16x2 w0 = u32_to_f16x2(wv.x), w1 = u32_to_f16x2(wv.y);
            const f16x2 w2 = u32_to_f16x2(wv.z), w3 = u32_to_f16x2(wv.w);
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + b) * cols + c);
                acc[b] = dot8_f16x2(w0, w1, w2, w3, xv, acc[b]);
            }
        }
        for (int c = vec8_cols + lane; c < cols; c += 32) {
            const float wv = fp16_bits_to_f32(wr[c]);
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                acc[b] = __builtin_fmaf(wv, __half2float(x_f16[static_cast<size_t>(t_base + b) * cols + c]), acc[b]);
            }
        }
    } else if constexpr (Type == GgmlType::BF16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * cols;
        const bool aligned16 =
            ((cols & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);
        const int vec8_cols = aligned16 ? cols : 0;
        for (int c = lane * 8; c < vec8_cols; c += 256) {
            const uint4 wv = ld_a16_u4<false>(wr + c);
            const float wf0 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
            const float wf1 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
            const float wf2 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
            const float wf3 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));
            const float wf4 = bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu));
            const float wf5 = bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16));
            const float wf6 = bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu));
            const float wf7 = bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16));
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + b) * cols + c);
                float a = acc[b];
                a = __builtin_fmaf(wf0, fp16_bits_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu)), a);
                a = __builtin_fmaf(wf1, fp16_bits_to_f32(static_cast<uint16_t>(xv.x >> 16)), a);
                a = __builtin_fmaf(wf2, fp16_bits_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu)), a);
                a = __builtin_fmaf(wf3, fp16_bits_to_f32(static_cast<uint16_t>(xv.y >> 16)), a);
                a = __builtin_fmaf(wf4, fp16_bits_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu)), a);
                a = __builtin_fmaf(wf5, fp16_bits_to_f32(static_cast<uint16_t>(xv.z >> 16)), a);
                a = __builtin_fmaf(wf6, fp16_bits_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu)), a);
                a = __builtin_fmaf(wf7, fp16_bits_to_f32(static_cast<uint16_t>(xv.w >> 16)), a);
                acc[b] = a;
            }
        }
        for (int c = vec8_cols + lane; c < cols; c += 32) {
            const float wv = bf16_bits_to_f32(wr[c]);
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                acc[b] = __builtin_fmaf(wv, __half2float(x_f16[static_cast<size_t>(t_base + b) * cols + c]), acc[b]);
            }
        }
    } else {
        const float* wr = reinterpret_cast<const float*>(w) + static_cast<size_t>(row) * cols;
        for (int c = lane; c < cols; c += 32) {
            const float wv = wr[c];
            for (int b = 0; b < MaxB; ++b) {
                if (!ExactB && b >= rem_b) break;
                acc[b] = __builtin_fmaf(wv, __half2float(x_f16[static_cast<size_t>(t_base + b) * cols + c]), acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (ExactB || b < rem_b) {
            const float sum = wave32_reduce_sum(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// ============================================================================
// 5. HcF16Epilogue Kernels (Fused Q8_0 64-CTA Row32 Fast Path + General Fallback)
// ============================================================================

__global__ __launch_bounds__(128)
void k_hc_combine_yf16_fallback(const float* __restrict__ block_out,
                                float* __restrict__ hc_res,
                                const float* __restrict__ hc_inject,
                                const float* __restrict__ hc_bo2,
                                const float* __restrict__ hc_w_norm,
                                float* __restrict__ hc_partial_sq,
                                __half* __restrict__ hc_yf16,
                                int rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 5, lane = tid & 31;
    const int cta = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    const int row_stride = static_cast<int>(gridDim.x) * 32;
    const size_t stride = static_cast<size_t>(rows);
    const float inj = hc_inject[static_cast<size_t>(b) * 4u + static_cast<size_t>(c)];
    const float w_inj = 2.0f / (1.0f + expf(-inj));
    float* res_c = hc_res + (static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride;

    float sq = 0.0f;
    for (int row = cta * 32 + lane; row < rows; row += row_stride) {
        const size_t idx_d = static_cast<size_t>(row);
        float val = block_out[static_cast<size_t>(b) * stride + idx_d];
        if (hc_bo2 != nullptr) {
            val += hc_bo2[static_cast<size_t>(b) * stride + idx_d];
        }
        const float r = __builtin_fmaf(val, w_inj, res_c[idx_d]);
        res_c[idx_d] = r;
        if (hc_partial_sq != nullptr) {
            sq = __builtin_fmaf(r, r, sq);
        }
        if (hc_yf16 != nullptr) {
            const float y = r * hc_w_norm[static_cast<size_t>(c) * stride + idx_d];
            hc_yf16[(static_cast<size_t>(b) * 4u + static_cast<size_t>(c)) * stride + idx_d] = __float2half_rn(y);
        }
    }
    if (hc_partial_sq != nullptr && cta < kHcPartialRmsSqSlots) {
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
}

template <bool RowLocalSoa, int MaxB, bool ExactB>
__global__ __launch_bounds__(512)
void k_fdot2_q8_0_row32_hc_epi(const uint8_t* __restrict__ w,
                               const __half* __restrict__ x_f16,
                               float* __restrict__ y_opt,
                               int rows, int cols,
                               int runtime_batch,
                               float* __restrict__ hc_res,
                               const float* __restrict__ hc_inject,
                               const float* __restrict__ hc_bo2,
                               const float* __restrict__ hc_w_norm,
                               float* __restrict__ hc_partial_sq,
                               __half* __restrict__ hc_yf16) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;
    const int cta = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int base_row_cta = cta * 32;
    const int r0 = base_row_cta + wave * 2;
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* w_r0 = w + static_cast<size_t>(r0) * row_stride;
    const uint8_t* w_r1 = w_r0 + row_stride;

    float acc0[MaxB], acc1[MaxB];
    fdot2_q8_0_row_global<RowLocalSoa, false, MaxB, ExactB>(
        w, w_r0, x_f16, r0, rows, cols, true, lane, t_base, rem_b, acc0);
    fdot2_q8_0_row_global<RowLocalSoa, false, MaxB, ExactB>(
        w, w_r1, x_f16, r0 + 1, rows, cols, true, lane, t_base, rem_b, acc1);

    __shared__ float s_val[32];
    for (int b = 0; b < MaxB; ++b) {
        if (!ExactB && b >= rem_b) break;
        const float sum0 = wave32_reduce_sum(acc0[b]);
        const float sum1 = wave32_reduce_sum(acc1[b]);
        if (lane == 0) {
            s_val[wave * 2 + 0] = sum0;
            s_val[wave * 2 + 1] = sum1;
            if (y_opt != nullptr) {
                y_opt[static_cast<size_t>(t_base + b) * rows + r0 + 0] = sum0;
                y_opt[static_cast<size_t>(t_base + b) * rows + r0 + 1] = sum1;
            }
        }
        __syncthreads();
        if (wave < 4) {
            g4::quant::detail::hc_combine_yf16_epilogue_wave(s_val[lane], base_row_cta + lane, rows,
                                                             t_base + b, cta, wave, lane,
                                                             hc_res, hc_inject, hc_bo2, hc_w_norm,
                                                             hc_partial_sq, hc_yf16);
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. 1-Launch Dual-Row Fused Pair & Q8_0 QKV Kernels (TileB=16)
// ============================================================================

// Pair kernel:
//   MaxB == 1 (!UseLdsX):      4 waves/CTA (128T), 1 row/wave = 4 rows/CTA.
//   MaxB in 2..8 (kDualRow):   4 waves/CTA (128T), 2 rows/wave = 8 rows/CTA (0 spills, max ILP).
//   MaxB >= 12 (!kDualRow):    8 waves/CTA (256T), 1 row/wave  = 8 rows/CTA (0 VGPR/SGPR spills!).
template <GgmlType TypeA, bool IsSoAA, bool NTA, int MaxB, bool ExactB, bool UseLdsX>
__global__ __launch_bounds__((!UseLdsX || MaxB <= 8) ? 128 : 256)
void k_fdot2_pair_dense(const uint8_t* __restrict__ w_a,
                        const uint8_t* __restrict__ w_b,
                        const __half* __restrict__ x_f16,
                        float* __restrict__ y_a,
                        float* __restrict__ y_b,
                        int rows_a, int rows_b, int cols,
                        int a_rl_i, int b_soa_i, int b_rl_i,
                        int ctas_a, int runtime_batch) {
    constexpr bool kDualRow   = (UseLdsX && MaxB <= 8);
    constexpr int kThreads    = (!UseLdsX || kDualRow) ? 128 : 256;
    constexpr int kRowsPerCta = UseLdsX ? 8 : 4;
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int bx = static_cast<int>(blockIdx.x);
    if (bx < ctas_a) {
        const bool a_rl = (a_rl_i != 0);
        if constexpr (!UseLdsX) {
            const int row = bx * 4 + wave;
            if (row >= rows_a) return;
            float acc[MaxB];
            const size_t row_stride = ggml_row_bytes(TypeA, cols);
            const uint8_t* rp = w_a + static_cast<size_t>(row) * row_stride;
            if constexpr (TypeA == GgmlType::Q8_0) {
                fdot2_q8_0_row_global<IsSoAA, NTA, MaxB, ExactB>(w_a, rp, x_f16, row, rows_a, cols, a_rl, lane, t_base, rem_b, acc);
            } else if constexpr (TypeA == GgmlType::Q6_K) {
                fdot2_q6_K_row_global<IsSoAA, NTA, MaxB, ExactB>(w_a, rp, x_f16, row, rows_a, cols, a_rl, lane, t_base, rem_b, acc);
            } else {
                fdot2_q45k_row_global<TypeA, NTA, MaxB, ExactB>(rp, x_f16, cols, lane, t_base, rem_b, acc);
            }
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum = wave32_reduce_sum(acc[b]);
                    if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row] = sum;
                }
            }
            return;
        }

        const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);
        const size_t row_stride = ggml_row_bytes(TypeA, cols);

        if constexpr (!kDualRow) {
            // Single-row-per-wave (8 waves/CTA = 256T, 8 rows/CTA): zero spills at MaxB=12, 16!
            const int row = bx * 8 + wave;
            const bool valid = (row < rows_a);
            const uint8_t* rp = valid ? (w_a + static_cast<size_t>(row) * row_stride) : nullptr;
            float acc[MaxB];
#pragma unroll
            for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

            if constexpr (TypeA == GgmlType::Q8_0) {
                const int num_blk32 = cols >> 5;
                __shared__ uint4 s_x[MaxB][64];
                const int sub2 = lane & 1, blk_off = lane >> 1;
                const int s_i0 = swiz_q8_u4(blk_off * 4 + sub2 * 2), s_i1 = swiz_q8_u4(blk_off * 4 + sub2 * 2 + 1);
                Q8SoaRowPtrs sp{};
                if constexpr (IsSoAA) { if (valid) sp = make_q8_soa_row_ptrs(w_a, rp, row, rows_a, cols, a_rl); }
                for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
                    const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
                    for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
                        const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
                        s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
                    }
                    __syncthreads();
                    const int bi = bi_tile + blk_off;
                    if (valid && bi < num_blk32) {
                        uint4 wv; float wd;
                        load_q8_block_f16<IsSoAA, NTA>(sp, rp, bi, sub2, wv, wd);
                        f16x2 wf[8]; unpack_i8x16_f16x2(wv, wf);
                        accum_dot16_batch<MaxB, ExactB>(wf, wd, rem_b, acc,
                                                        [&](int b) { return s_x[b][s_i0]; },
                                                        [&](int b) { return s_x[b][s_i1]; });
                    }
                    __syncthreads();
                }
            } else if constexpr (TypeA == GgmlType::Q6_K) {
                const int num_sb = cols >> 8;
                __shared__ uint4 s_x[MaxB][128];
                const int sub8 = lane & 7, sb_off = lane >> 3;
                const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
                const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
                const int u4_lo = sb_off * 32 + n_half * 16 + is_hi32 * 4 + half16 * 2;
                const int s_lo0 = swiz_q6_u4(u4_lo),     s_lo1 = swiz_q6_u4(u4_lo + 1);
                const int s_hi0 = swiz_q6_u4(u4_lo + 8), s_hi1 = swiz_q6_u4(u4_lo + 9);
                Q6SoaRowPtrs sp{};
                if constexpr (IsSoAA) { if (valid) sp = make_q6_soa_row_ptrs(w_a, rp, row, rows_a, num_sb, a_rl); }
                for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
                    const int tile_u4 = min(128, (num_sb - sb_tile) * 32);
                    for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
                        const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
                        s_x[lb][swiz_q6_u4(lu)] = *reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lu * 8);
                    }
                    __syncthreads();
                    const int sb = sb_tile + sb_off;
                    if (valid && sb < num_sb) {
                        uint4 ql, qh; float d_lo, d_hi;
                        load_q6_sb_f16<IsSoAA, NTA>(sp, rp, sb, sub8, qh_idx, sc_lo_idx, ql, qh, d_lo, d_hi);
                        f16x2 wf[8];
                        unpack_q6_lo_f16x2(ql, qh, is_hi32, wf);
                        accum_dot16_batch<MaxB, ExactB>(wf, d_lo, rem_b, acc,
                                                        [&](int b) { return s_x[b][s_lo0]; },
                                                        [&](int b) { return s_x[b][s_lo1]; });
                        unpack_q6_hi_f16x2(ql, qh, is_hi32, wf);
                        accum_dot16_batch<MaxB, ExactB>(wf, d_hi, rem_b, acc,
                                                        [&](int b) { return s_x[b][s_hi0]; },
                                                        [&](int b) { return s_x[b][s_hi1]; });
                    }
                    __syncthreads();
                }
            } else {
                constexpr int kBlkBytes = ggml_block_bytes(TypeA);
                const int num_sb = cols >> 8;
                __shared__ float s_xsum[MaxB][64];
                const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;
                const int chk0 = sb_off * 16 + (2 * g) * 2 + half;
                const int chk1 = sb_off * 16 + (2 * g + 1) * 2 + half;
                for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
                    const int tile_chk = min(64, (num_sb - sb_tile) * 16);
                    for (int idx = tid; idx < cur_b * tile_chk; idx += kThreads) {
                        const int lb = idx / tile_chk, lc = idx - lb * tile_chk;
                        const uint4* xp = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lc * 16);
                        s_xsum[lb][lc] = sum16_f16(xp[0], xp[1]);
                    }
                    __syncthreads();
                    const int sb = sb_tile + sb_off;
                    if (valid && sb < num_sb) {
                        const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
                        float d0, dm0; uint32_t sc00, m00, sc01, m01;
                        unpack_q4k_scales(ld_a16_u4<NTA>(bp), g, d0, dm0, sc00, m00, sc01, m01);
                        uint4 qh0{}, ql0{};
                        if constexpr (TypeA == GgmlType::Q5_K) { qh0 = ld_a16_u4<NTA>(bp + 16 + 16 * half); ql0 = ld_a16_u4<NTA>(bp + 48 + 32 * g + 16 * half); }
                        else                                   { ql0 = ld_a16_u4<NTA>(bp + 16 + 32 * g + 16 * half); }
                        const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
                        const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
                        f16x2 wf[8];
                        if constexpr (TypeA == GgmlType::Q5_K) unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf);
                        else                                   unpack_q4_lo_f16x2(ql0, wf);
                        accum_dot16_xsum_batch<MaxB, ExactB>(
                            wf, d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)), rem_b, acc,
                            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0); },
                            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0) + 1); },
                            [&](int b, uint4, uint4) { return s_xsum[b][chk0]; });
                        if constexpr (TypeA == GgmlType::Q5_K) unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf);
                        else                                   unpack_q4_hi_f16x2(ql0, wf);
                        accum_dot16_xsum_batch<MaxB, ExactB>(
                            wf, d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)), rem_b, acc,
                            [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1); },
                            [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1) + 1); },
                            [&](int b, uint4, uint4) { return s_xsum[b][chk1]; });
                    }
                    __syncthreads();
                }
            }
            if (valid) {
#pragma unroll
                for (int b = 0; b < MaxB; ++b) {
                    if (ExactB || b < rem_b) {
                        const float sum = wave32_reduce_sum(acc[b]);
                        if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row] = sum;
                    }
                }
            }
            return;
        }

        // Dual-row-per-wave (4 waves/CTA = 128T, 8 rows/CTA, MaxB <= 8)
        const int row0 = bx * 8 + wave * 2;
        const int row1 = row0 + 1;
        const bool valid0 = (row0 < rows_a), valid1 = (row1 < rows_a);
        const uint8_t* rp0 = valid0 ? (w_a + static_cast<size_t>(row0) * row_stride) : nullptr;
        const uint8_t* rp1 = valid1 ? (w_a + static_cast<size_t>(row1) * row_stride) : nullptr;
        float acc0[MaxB], acc1[MaxB];
#pragma unroll
        for (int b = 0; b < MaxB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

        if constexpr (TypeA == GgmlType::Q8_0) {
            const int num_blk32 = cols >> 5;
            __shared__ uint4 s_x[MaxB][64];
            const int sub2 = lane & 1, blk_off = lane >> 1;
            const int s_i0 = swiz_q8_u4(blk_off * 4 + sub2 * 2), s_i1 = swiz_q8_u4(blk_off * 4 + sub2 * 2 + 1);
            Q8SoaRowPtrs sp0{}, sp1{};
            if constexpr (IsSoAA) {
                if (valid0) sp0 = make_q8_soa_row_ptrs(w_a, rp0, row0, rows_a, cols, a_rl);
                if (valid1) sp1 = make_q8_soa_row_ptrs(w_a, rp1, row1, rows_a, cols, a_rl);
            }
            for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
                const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
                for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
                    const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
                    s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
                }
                __syncthreads();
                const int bi = bi_tile + blk_off;
                if (bi < num_blk32) {
                    if (valid1) {
                        uint4 wv0, wv1; float wd0, wd1;
                        load_q8_block_f16<IsSoAA, NTA>(sp0, rp0, bi, sub2, wv0, wd0);
                        load_q8_block_f16<IsSoAA, NTA>(sp1, rp1, bi, sub2, wv1, wd1);
                        f16x2 wf0[8], wf1[8];
                        unpack_i8x16_f16x2(wv0, wf0); unpack_i8x16_f16x2(wv1, wf1);
                        accum_dot16_dual_row_batch<MaxB, ExactB>(wf0, wf1, wd0, wd1, rem_b, acc0, acc1,
                                                                 [&](int b) { return s_x[b][s_i0]; },
                                                                 [&](int b) { return s_x[b][s_i1]; });
                    } else if (valid0) {
                        uint4 wv0; float wd0;
                        load_q8_block_f16<IsSoAA, NTA>(sp0, rp0, bi, sub2, wv0, wd0);
                        f16x2 wf0[8]; unpack_i8x16_f16x2(wv0, wf0);
                        accum_dot16_batch<MaxB, ExactB>(wf0, wd0, rem_b, acc0,
                                                        [&](int b) { return s_x[b][s_i0]; },
                                                        [&](int b) { return s_x[b][s_i1]; });
                    }
                }
                __syncthreads();
            }
        } else if constexpr (TypeA == GgmlType::Q6_K) {
            const int num_sb = cols >> 8;
            __shared__ uint4 s_x[MaxB][128];
            const int sub8 = lane & 7, sb_off = lane >> 3;
            const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
            const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
            const int u4_lo = sb_off * 32 + n_half * 16 + is_hi32 * 4 + half16 * 2;
            const int s_lo0 = swiz_q6_u4(u4_lo),     s_lo1 = swiz_q6_u4(u4_lo + 1);
            const int s_hi0 = swiz_q6_u4(u4_lo + 8), s_hi1 = swiz_q6_u4(u4_lo + 9);
            Q6SoaRowPtrs sp0{}, sp1{};
            if constexpr (IsSoAA) {
                if (valid0) sp0 = make_q6_soa_row_ptrs(w_a, rp0, row0, rows_a, num_sb, a_rl);
                if (valid1) sp1 = make_q6_soa_row_ptrs(w_a, rp1, row1, rows_a, num_sb, a_rl);
            }
            for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
                const int tile_u4 = min(128, (num_sb - sb_tile) * 32);
                for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
                    const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
                    s_x[lb][swiz_q6_u4(lu)] = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lu * 8);
                }
                __syncthreads();
                const int sb = sb_tile + sb_off;
                if (sb < num_sb) {
                    if (valid1) {
                        uint4 ql0, qh0, ql1, qh1; float d_lo0, d_hi0, d_lo1, d_hi1;
                        load_q6_sb_f16<IsSoAA, NTA>(sp0, rp0, sb, sub8, qh_idx, sc_lo_idx, ql0, qh0, d_lo0, d_hi0);
                        load_q6_sb_f16<IsSoAA, NTA>(sp1, rp1, sb, sub8, qh_idx, sc_lo_idx, ql1, qh1, d_lo1, d_hi1);
                        f16x2 wf0[8], wf1[8];
                        unpack_q6_lo_f16x2(ql0, qh0, is_hi32, wf0); unpack_q6_lo_f16x2(ql1, qh1, is_hi32, wf1);
                        accum_dot16_dual_row_batch<MaxB, ExactB>(wf0, wf1, d_lo0, d_lo1, rem_b, acc0, acc1,
                                                                 [&](int b) { return s_x[b][s_lo0]; },
                                                                 [&](int b) { return s_x[b][s_lo1]; });
                        unpack_q6_hi_f16x2(ql0, qh0, is_hi32, wf0); unpack_q6_hi_f16x2(ql1, qh1, is_hi32, wf1);
                        accum_dot16_dual_row_batch<MaxB, ExactB>(wf0, wf1, d_hi0, d_hi1, rem_b, acc0, acc1,
                                                                 [&](int b) { return s_x[b][s_hi0]; },
                                                                 [&](int b) { return s_x[b][s_hi1]; });
                    } else if (valid0) {
                        uint4 ql0, qh0; float d_lo0, d_hi0;
                        load_q6_sb_f16<IsSoAA, NTA>(sp0, rp0, sb, sub8, qh_idx, sc_lo_idx, ql0, qh0, d_lo0, d_hi0);
                        f16x2 wf0[8];
                        unpack_q6_lo_f16x2(ql0, qh0, is_hi32, wf0);
                        accum_dot16_batch<MaxB, ExactB>(wf0, d_lo0, rem_b, acc0,
                                                        [&](int b) { return s_x[b][s_lo0]; },
                                                        [&](int b) { return s_x[b][s_lo1]; });
                        unpack_q6_hi_f16x2(ql0, qh0, is_hi32, wf0);
                        accum_dot16_batch<MaxB, ExactB>(wf0, d_hi0, rem_b, acc0,
                                                        [&](int b) { return s_x[b][s_hi0]; },
                                                        [&](int b) { return s_x[b][s_hi1]; });
                    }
                }
                __syncthreads();
            }
        } else {
            constexpr int kBlkBytes = ggml_block_bytes(TypeA);
            const int num_sb = cols >> 8;
            __shared__ float s_xsum[MaxB][64];
            const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;
            const int chk0 = sb_off * 16 + (2 * g) * 2 + half;
            const int chk1 = sb_off * 16 + (2 * g + 1) * 2 + half;
            for (int sb_tile = 0; sb_tile < num_sb; sb_tile += 4) {
                const int tile_chk = min(64, (num_sb - sb_tile) * 16);
                for (int idx = tid; idx < cur_b * tile_chk; idx += kThreads) {
                    const int lb = idx / tile_chk, lc = idx - lb * tile_chk;
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(t_base + lb) * cols + sb_tile * 256 + lc * 16);
                    s_xsum[lb][lc] = sum16_f16(xp[0], xp[1]);
                }
                __syncthreads();
                const int sb = sb_tile + sb_off;
                if (sb < num_sb) {
                    const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
                    const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
                    auto ld0a = [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0); };
                    auto ld0b = [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col0) + 1); };
                    auto ld1a = [&](int b) { return *reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1); };
                    auto ld1b = [&](int b) { return *(reinterpret_cast<const uint4*>(x_f16 + static_cast<size_t>(t_base + b) * cols + x_col1) + 1); };
                    auto sum0 = [&](int b, uint4, uint4) { return s_xsum[b][chk0]; };
                    auto sum1 = [&](int b, uint4, uint4) { return s_xsum[b][chk1]; };
                    if (valid1) {
                        const uint8_t* bp0 = rp0 + static_cast<size_t>(sb) * kBlkBytes;
                        const uint8_t* bp1 = rp1 + static_cast<size_t>(sb) * kBlkBytes;
                        float d0, dm0, d1, dm1; uint32_t sc00, m00, sc01, m01, sc10, m10, sc11, m11;
                        unpack_q4k_scales(ld_a16_u4<NTA>(bp0), g, d0, dm0, sc00, m00, sc01, m01);
                        unpack_q4k_scales(ld_a16_u4<NTA>(bp1), g, d1, dm1, sc10, m10, sc11, m11);
                        uint4 qh0{}, ql0{}, qh1{}, ql1{};
                        if constexpr (TypeA == GgmlType::Q5_K) {
                            qh0 = ld_a16_u4<NTA>(bp0 + 16 + 16 * half); ql0 = ld_a16_u4<NTA>(bp0 + 48 + 32 * g + 16 * half);
                            qh1 = ld_a16_u4<NTA>(bp1 + 16 + 16 * half); ql1 = ld_a16_u4<NTA>(bp1 + 48 + 32 * g + 16 * half);
                        } else {
                            ql0 = ld_a16_u4<NTA>(bp0 + 16 + 32 * g + 16 * half);
                            ql1 = ld_a16_u4<NTA>(bp1 + 16 + 32 * g + 16 * half);
                        }
                        f16x2 wf0[8], wf1[8];
                        if constexpr (TypeA == GgmlType::Q5_K) { unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf0); unpack_q5_lo_f16x2(ql1, qh1, 2 * g, wf1); }
                        else                                   { unpack_q4_lo_f16x2(ql0, wf0); unpack_q4_lo_f16x2(ql1, wf1); }
                        accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                            wf0, wf1, d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)),
                            d1 * static_cast<float>(sc10), -(dm1 * static_cast<float>(m10)),
                            rem_b, acc0, acc1, ld0a, ld0b, sum0);
                        if constexpr (TypeA == GgmlType::Q5_K) { unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf0); unpack_q5_hi_f16x2(ql1, qh1, 2 * g + 1, wf1); }
                        else                                   { unpack_q4_hi_f16x2(ql0, wf0); unpack_q4_hi_f16x2(ql1, wf1); }
                        accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                            wf0, wf1, d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)),
                            d1 * static_cast<float>(sc11), -(dm1 * static_cast<float>(m11)),
                            rem_b, acc0, acc1, ld1a, ld1b, sum1);
                    } else if (valid0) {
                        const uint8_t* bp0 = rp0 + static_cast<size_t>(sb) * kBlkBytes;
                        float d0, dm0; uint32_t sc00, m00, sc01, m01;
                        unpack_q4k_scales(ld_a16_u4<NTA>(bp0), g, d0, dm0, sc00, m00, sc01, m01);
                        uint4 qh0{}, ql0{};
                        if constexpr (TypeA == GgmlType::Q5_K) { qh0 = ld_a16_u4<NTA>(bp0 + 16 + 16 * half); ql0 = ld_a16_u4<NTA>(bp0 + 48 + 32 * g + 16 * half); }
                        else                                   { ql0 = ld_a16_u4<NTA>(bp0 + 16 + 32 * g + 16 * half); }
                        f16x2 wf0[8];
                        if constexpr (TypeA == GgmlType::Q5_K) unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf0);
                        else                                   unpack_q4_lo_f16x2(ql0, wf0);
                        accum_dot16_xsum_batch<MaxB, ExactB>(wf0, d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)), rem_b, acc0, ld0a, ld0b, sum0);
                        if constexpr (TypeA == GgmlType::Q5_K) unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf0);
                        else                                   unpack_q4_hi_f16x2(ql0, wf0);
                        accum_dot16_xsum_batch<MaxB, ExactB>(wf0, d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)), rem_b, acc0, ld1a, ld1b, sum1);
                    }
                }
                __syncthreads();
            }
        }

        if (valid0) {
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum0 = wave32_reduce_sum(acc0[b]);
                    if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row0] = sum0;
                }
            }
        }
        if (valid1) {
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum1 = wave32_reduce_sum(acc1[b]);
                    if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row1] = sum1;
                }
            }
        }
    } else {
        const int base_row = (bx - ctas_a) * kRowsPerCta + (kDualRow ? wave * 2 : wave);
        const int n_r = kDualRow ? 2 : 1;
        const int num_blk32 = cols >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
        for (int dr = 0; dr < n_r; ++dr) {
            const int row = base_row + dr;
            if (row >= rows_b) break;
            const uint8_t* rp = w_b + static_cast<size_t>(row) * row_stride;
            float acc[MaxB];
            if (b_soa_i != 0) {
                fdot2_q8_0_row_global<true, false, MaxB, ExactB>(
                    w_b, rp, x_f16, row, rows_b, cols, b_rl_i != 0, lane, t_base, rem_b, acc);
            } else {
                fdot2_q8_0_row_global<false, false, MaxB, ExactB>(
                    w_b, rp, x_f16, row, rows_b, cols, false, lane, t_base, rem_b, acc);
            }
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum = wave32_reduce_sum(acc[b]);
                    if (lane == 0) y_b[static_cast<size_t>(t_base + b) * rows_b + row] = sum;
                }
            }
        }
    }
}

template <bool IsSoA, bool NonTemporal, int MaxB, bool ExactB, bool UseLdsX>
__global__ __launch_bounds__((!UseLdsX || MaxB <= 8) ? 128 : 256)
void k_fdot2_q8_0_qkv_dense(const uint8_t* __restrict__ w_q,
                            const uint8_t* __restrict__ w_k,
                            const uint8_t* __restrict__ w_v,
                            const __half* __restrict__ x_f16,
                            float* __restrict__ y_q,
                            float* __restrict__ y_k,
                            float* __restrict__ y_v,
                            int rows_q, int rows_k, int rows_v, int cols,
                            int row_local_i,
                            int ctas_q, int ctas_qk, int runtime_batch) {
    constexpr bool kDualRow = (UseLdsX && MaxB <= 8);
    constexpr int kThreads  = (!UseLdsX || kDualRow) ? 128 : 256;
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int bx = static_cast<int>(blockIdx.x);
    const uint8_t* w_cur;
    float* y_cur;
    int rows_cur, local_cta;
    if (bx < ctas_q) {
        w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_cta = bx;
    } else if (bx < ctas_qk) {
        w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_cta = bx - ctas_q;
    } else {
        w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_cta = bx - ctas_qk;
    }

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);

    if constexpr (!UseLdsX) {
        const int row = local_cta * 4 + wave;
        if (row >= rows_cur) return;
        const uint8_t* rp = w_cur + static_cast<size_t>(row) * row_stride;
        float acc[MaxB];
        fdot2_q8_0_row_global<IsSoA, NonTemporal, MaxB, ExactB>(
            w_cur, rp, x_f16, row, rows_cur, cols, row_local, lane, t_base, rem_b, acc);
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum = wave32_reduce_sum(acc[b]);
                if (lane == 0) y_cur[static_cast<size_t>(t_base + b) * rows_cur + row] = sum;
            }
        }
        return;
    }

    __shared__ uint4 s_x[MaxB][64];
    const int sub2 = lane & 1, blk_off = lane >> 1;
    const int s_i0 = swiz_q8_u4(blk_off * 4 + sub2 * 2), s_i1 = swiz_q8_u4(blk_off * 4 + sub2 * 2 + 1);
    const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);

    if constexpr (!kDualRow) {
        const int row = local_cta * 8 + wave;
        const bool valid = (row < rows_cur);
        const uint8_t* rp = valid ? (w_cur + static_cast<size_t>(row) * row_stride) : nullptr;
        Q8SoaRowPtrs sp{};
        if constexpr (IsSoA) {
            if (valid) sp = make_q8_soa_row_ptrs(w_cur, rp, row, rows_cur, cols, row_local);
        }
        float acc[MaxB];
#pragma unroll
        for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

        for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
            const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
            for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
                const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
                s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
            }
            __syncthreads();
            const int bi = bi_tile + blk_off;
            if (valid && bi < num_blk32) {
                uint4 wv; float wd;
                load_q8_block_f16<IsSoA, NonTemporal>(sp, rp, bi, sub2, wv, wd);
                f16x2 wf[8]; unpack_i8x16_f16x2(wv, wf);
                accum_dot16_batch<MaxB, ExactB>(wf, wd, rem_b, acc,
                                                [&](int b) { return s_x[b][s_i0]; },
                                                [&](int b) { return s_x[b][s_i1]; });
            }
            __syncthreads();
        }
        if (valid) {
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const float sum = wave32_reduce_sum(acc[b]);
                    if (lane == 0) y_cur[static_cast<size_t>(t_base + b) * rows_cur + row] = sum;
                }
            }
        }
        return;
    }

    const int row0 = local_cta * 8 + wave * 2;
    const int row1 = row0 + 1;
    const bool valid0 = (row0 < rows_cur), valid1 = (row1 < rows_cur);
    const uint8_t* rp0 = valid0 ? (w_cur + static_cast<size_t>(row0) * row_stride) : nullptr;
    const uint8_t* rp1 = valid1 ? (w_cur + static_cast<size_t>(row1) * row_stride) : nullptr;
    Q8SoaRowPtrs sp0{}, sp1{};
    if constexpr (IsSoA) {
        if (valid0) sp0 = make_q8_soa_row_ptrs(w_cur, rp0, row0, rows_cur, cols, row_local);
        if (valid1) sp1 = make_q8_soa_row_ptrs(w_cur, rp1, row1, rows_cur, cols, row_local);
    }

    float acc0[MaxB], acc1[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    for (int bi_tile = 0; bi_tile < num_blk32; bi_tile += 16) {
        const int tile_u4 = min(64, (num_blk32 - bi_tile) * 4);
        for (int idx = tid; idx < cur_b * tile_u4; idx += kThreads) {
            const int lb = idx / tile_u4, lu = idx - lb * tile_u4;
            s_x[lb][swiz_q8_u4(lu)] = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + bi_tile * 32 + lu * 8);
        }
        __syncthreads();
        const int bi = bi_tile + blk_off;
        if (bi < num_blk32) {
            if (valid1) {
                uint4 wv0, wv1; float wd0, wd1;
                load_q8_block_f16<IsSoA, NonTemporal>(sp0, rp0, bi, sub2, wv0, wd0);
                load_q8_block_f16<IsSoA, NonTemporal>(sp1, rp1, bi, sub2, wv1, wd1);
                f16x2 wf0[8], wf1[8];
                unpack_i8x16_f16x2(wv0, wf0); unpack_i8x16_f16x2(wv1, wf1);
                accum_dot16_dual_row_batch<MaxB, ExactB>(wf0, wf1, wd0, wd1, rem_b, acc0, acc1,
                                                         [&](int b) { return s_x[b][s_i0]; },
                                                         [&](int b) { return s_x[b][s_i1]; });
            } else if (valid0) {
                uint4 wv0; float wd0;
                load_q8_block_f16<IsSoA, NonTemporal>(sp0, rp0, bi, sub2, wv0, wd0);
                f16x2 wf0[8]; unpack_i8x16_f16x2(wv0, wf0);
                accum_dot16_batch<MaxB, ExactB>(wf0, wd0, rem_b, acc0,
                                                [&](int b) { return s_x[b][s_i0]; },
                                                [&](int b) { return s_x[b][s_i1]; });
            }
        }
        __syncthreads();
    }

    if (valid0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum0 = wave32_reduce_sum(acc0[b]);
                if (lane == 0) y_cur[static_cast<size_t>(t_base + b) * rows_cur + row0] = sum0;
            }
        }
    }
    if (valid1) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                const float sum1 = wave32_reduce_sum(acc1[b]);
                if (lane == 0) y_cur[static_cast<size_t>(t_base + b) * rows_cur + row1] = sum1;
            }
        }
    }
}

// ============================================================================
// 7. Fused LM-Head f16_fdot2 Argmax & TopK16 (Dual-Row + Union LDS + Lane Best)
// ============================================================================

struct LoraF16Rank32 : LoraOutputEpilogue {};

template <int FixedRankPad>
__device__ __forceinline__ g4::quant::detail::LoraBVector lm_head_f16_load_lora_b(
        const LoraOutputEpilogue& lora, int row, int lane) {
    const int rank_pad = FixedRankPad ? FixedRankPad : lora.rank_pad;
    const int rank_start = 8 * lane;
    if (rank_start >= rank_pad) return {};
    return g4::quant::detail::lora_load_b8(lora.lora_b, static_cast<size_t>(row) * rank_pad + rank_start,
                                           lora.b_dtype);
}

template <int FixedRankPad>
__device__ __forceinline__ float lm_head_f16_lora_delta_bcast(
        const LoraOutputEpilogue& lora, const g4::quant::detail::LoraBVector& b, int token, int lane) {
    const int rank_pad = FixedRankPad ? FixedRankPad : lora.rank_pad;
    const int rank_start = 8 * lane;
    float sum = 0.0f;
    if (rank_start < rank_pad) {
        sum = g4::quant::detail::lora_dot_b8(b, lora.z + static_cast<size_t>(token) * rank_pad + rank_start);
    }
    if constexpr (FixedRankPad == 32) {
        sum = subwarp_reduce_sum_f16<4>(sum);
        return __shfl(sum, 0, 32); // broadcast to all 32 lanes (needed for lane == b argmax!)
    } else {
        return subwarp_reduce_sum_f16<32>(sum);
    }
}

// Single-row LM-head dot helper (supports pure LDS, pure global, and hybrid LdsB < MaxB).
template <GgmlType Type, bool IsSoA, bool NonTemporal, int MaxB, bool ExactB, int LdsB>
__device__ __forceinline__ void lm_head_f16_dot_row_b(const uint8_t* __restrict__ w,
                                                      const uint8_t* __restrict__ rp,
                                                      const __half* __restrict__ x_f16,
                                                      const uint4* __restrict__ s_x_base,
                                                      int s_x_stride_u4,
                                                      int row, int rows, int cols,
                                                      bool row_local,
                                                      int lane, int t_base, int rem_b,
                                                      float (&acc)[MaxB]) {
    if constexpr (LdsB <= 0) {
        if constexpr (Type == GgmlType::Q6_K) {
            fdot2_q6_K_row_global<IsSoA, NonTemporal, MaxB, ExactB>(w, rp, x_f16, row, rows, cols, row_local, lane, t_base, rem_b, acc);
        } else if constexpr (Type == GgmlType::Q8_0) {
            fdot2_q8_0_row_global<IsSoA, NonTemporal, MaxB, ExactB>(w, rp, x_f16, row, rows, cols, row_local, lane, t_base, rem_b, acc);
        } else {
            fdot2_q45k_row_global<Type, NonTemporal, MaxB, ExactB>(rp, x_f16, cols, lane, t_base, rem_b, acc);
        }
    } else {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;
        const __half* x_base = x_f16 + static_cast<size_t>(t_base) * cols;

        if constexpr (Type == GgmlType::Q6_K) {
            const int num_sb = cols >> 8;
            const int sub8 = lane & 7, sb_off = lane >> 3;
            const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
            const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
            const int elem_u4_lo = n_half * 16 + is_hi32 * 4 + half16 * 2;
            const int x_elem_lo  = n_half * 128 + is_hi32 * 32 + half16 * 16;
            Q6SoaRowPtrs sp{};
            if constexpr (IsSoA) sp = make_q6_soa_row_ptrs(w, rp, row, rows, num_sb, row_local);
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                uint4 ql_v, qh_v; float d_lo, d_hi;
                load_q6_sb_f16<IsSoA, NonTemporal>(sp, rp, sb, sub8, qh_idx, sc_lo_idx, ql_v, qh_v, d_lo, d_hi);
                const int u4_lo = sb * 32 + elem_u4_lo;
                const int s_lo0 = swiz_q6_u4(u4_lo),     s_lo1 = swiz_q6_u4(u4_lo + 1);
                const int s_hi0 = swiz_q6_u4(u4_lo + 8), s_hi1 = swiz_q6_u4(u4_lo + 9);
                const int x_col_lo = sb * 256 + x_elem_lo;
                f16x2 wf[8];
                unpack_q6_lo_f16x2(ql_v, qh_v, is_hi32, wf);
                accum_dot16_batch<MaxB, ExactB>(
                    wf, d_lo, rem_b, acc,
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s_lo0];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_lo0]
                                               : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo);
                    },
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s_lo1];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_lo1]
                                               : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo) + 1);
                    });
                unpack_q6_hi_f16x2(ql_v, qh_v, is_hi32, wf);
                accum_dot16_batch<MaxB, ExactB>(
                    wf, d_hi, rem_b, acc,
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s_hi0];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_hi0]
                                               : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64);
                    },
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s_hi1];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_hi1]
                                               : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64) + 1);
                    });
            }
        } else if constexpr (Type == GgmlType::Q8_0) {
            const int sub2 = lane & 1, blk_off = lane >> 1;
            const int num_blk32 = cols >> 5;
            Q8SoaRowPtrs sp{};
            if constexpr (IsSoA) sp = make_q8_soa_row_ptrs(w, rp, row, rows, cols, row_local);
            for (int bi = blk_off; bi < num_blk32; bi += 16) {
                uint4 wv; float wd;
                load_q8_block_f16<IsSoA, NonTemporal>(sp, rp, bi, sub2, wv, wd);
                f16x2 wf[8]; unpack_i8x16_f16x2(wv, wf);
                const int u4_idx = bi * 4 + sub2 * 2;
                const int s0 = swiz_q8_u4(u4_idx), s1 = swiz_q8_u4(u4_idx + 1);
                const int x_off = bi * 32 + sub2 * 16;
                accum_dot16_batch<MaxB, ExactB>(
                    wf, wd, rem_b, acc,
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s0];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0]
                                               : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off);
                    },
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s1];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1]
                                               : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off) + 1);
                    });
            }
        } else {
            constexpr int kBlkBytes = ggml_block_bytes(Type);
            const int num_sb = cols >> 8;
            const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
                float d, dmin; uint32_t sc0, m0, sc1, m1;
                unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);
                const float d_sc0 = d * static_cast<float>(sc0), dm_m0 = -(dmin * static_cast<float>(m0));
                const float d_sc1 = d * static_cast<float>(sc1), dm_m1 = -(dmin * static_cast<float>(m1));
                uint4 qhv{}, qlv{};
                if constexpr (Type == GgmlType::Q5_K) {
                    qhv = ld_a16_u4<NonTemporal>(bp + 16 + 16 * half);
                    qlv = ld_a16_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
                } else {
                    qlv = ld_a16_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
                }
                const int u4_0 = sb * 32 + (2 * g) * 4 + half * 2;
                const int u4_1 = sb * 32 + (2 * g + 1) * 4 + half * 2;
                const int s0a = swiz_q45_u4(u4_0), s0b = swiz_q45_u4(u4_0 + 1);
                const int s1a = swiz_q45_u4(u4_1), s1b = swiz_q45_u4(u4_1 + 1);
                const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
                const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
                f16x2 wf[8];
                auto sum_inline = [&](int, uint4 a, uint4 c) -> float { return sum16_f16(a, c); };
                if constexpr (Type == GgmlType::Q5_K) unpack_q5_lo_f16x2(qlv, qhv, 2 * g, wf);
                else                                  unpack_q4_lo_f16x2(qlv, wf);
                accum_dot16_xsum_batch<MaxB, ExactB>(
                    wf, d_sc0, dm_m0, rem_b, acc,
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s0a];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0a]
                                               : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0);
                    },
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s0b];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0b]
                                               : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0) + 1);
                    }, sum_inline);
                if constexpr (Type == GgmlType::Q5_K) unpack_q5_hi_f16x2(qlv, qhv, 2 * g + 1, wf);
                else                                  unpack_q4_hi_f16x2(qlv, wf);
                accum_dot16_xsum_batch<MaxB, ExactB>(
                    wf, d_sc1, dm_m1, rem_b, acc,
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s1a];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1a]
                                               : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1);
                    },
                    [&](int b) -> uint4 {
                        if constexpr (LdsB >= MaxB) return s_x_base[b * s_x_stride_u4 + s1b];
                        else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1b]
                                               : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1) + 1);
                    }, sum_inline);
            }
        }
    }
}

// Dual-row LM-head dot helper: loads x_f16 ONCE for rows (row0, row0+1), 100% RDNA3 dual-issue fdot2!
// Supports pure LDS (LdsB >= MaxB), pure global (LdsB == 0), and Hybrid (0 < LdsB < MaxB: 2 CTAs/CU!).
template <GgmlType Type, bool IsSoA, bool NonTemporal, int MaxB, bool ExactB, int LdsB>
__device__ __forceinline__ void lm_head_f16_dot_2rows_b(const uint8_t* __restrict__ w,
                                                        const uint8_t* __restrict__ rp0,
                                                        const uint8_t* __restrict__ rp1,
                                                        const __half* __restrict__ x_f16,
                                                        const uint4* __restrict__ s_x_base,
                                                        int s_x_stride_u4,
                                                        int row0, int rows, int cols,
                                                        bool row_local,
                                                        int lane, int t_base, int rem_b,
                                                        float (&acc0)[MaxB],
                                                        float (&acc1)[MaxB]) {
#pragma unroll
    for (int b = 0; b < MaxB; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }
    const __half* x_base = x_f16 + static_cast<size_t>(t_base) * cols;

    if constexpr (Type == GgmlType::Q6_K) {
        const int num_sb = cols >> 8;
        const int sub8 = lane & 7, sb_off = lane >> 3;
        const int n_half = sub8 >> 2, is_hi32 = (sub8 >> 1) & 1, half16 = sub8 & 1;
        const int qh_idx = (n_half << 1) | half16, sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int elem_u4_lo = n_half * 16 + is_hi32 * 4 + half16 * 2;
        const int x_elem_lo  = n_half * 128 + is_hi32 * 32 + half16 * 16;
        Q6SoaRowPtrs sp0{}, sp1{};
        if constexpr (IsSoA) {
            sp0 = make_q6_soa_row_ptrs(w, rp0, row0,     rows, num_sb, row_local);
            sp1 = make_q6_soa_row_ptrs(w, rp1, row0 + 1, rows, num_sb, row_local);
        }
        for (int sb = sb_off; sb < num_sb; sb += 4) {
            uint4 ql0, qh0, ql1, qh1; float d_lo0, d_hi0, d_lo1, d_hi1;
            load_q6_sb_f16<IsSoA, NonTemporal>(sp0, rp0, sb, sub8, qh_idx, sc_lo_idx, ql0, qh0, d_lo0, d_hi0);
            load_q6_sb_f16<IsSoA, NonTemporal>(sp1, rp1, sb, sub8, qh_idx, sc_lo_idx, ql1, qh1, d_lo1, d_hi1);
            const int u4_lo = sb * 32 + elem_u4_lo;
            const int s_lo0 = swiz_q6_u4(u4_lo),     s_lo1 = swiz_q6_u4(u4_lo + 1);
            const int s_hi0 = swiz_q6_u4(u4_lo + 8), s_hi1 = swiz_q6_u4(u4_lo + 9);
            const int x_col_lo = sb * 256 + x_elem_lo;
            f16x2 wf0[8], wf1[8];
            unpack_q6_lo_f16x2(ql0, qh0, is_hi32, wf0); unpack_q6_lo_f16x2(ql1, qh1, is_hi32, wf1);
            accum_dot16_dual_row_batch<MaxB, ExactB>(
                wf0, wf1, d_lo0, d_lo1, rem_b, acc0, acc1,
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s_lo0];
                    else if constexpr (LdsB <= 0)   return *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_lo0]
                                           : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo);
                },
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s_lo1];
                    else if constexpr (LdsB <= 0)   return *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo) + 1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_lo1]
                                           : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo) + 1);
                });
            unpack_q6_hi_f16x2(ql0, qh0, is_hi32, wf0); unpack_q6_hi_f16x2(ql1, qh1, is_hi32, wf1);
            accum_dot16_dual_row_batch<MaxB, ExactB>(
                wf0, wf1, d_hi0, d_hi1, rem_b, acc0, acc1,
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s_hi0];
                    else if constexpr (LdsB <= 0)   return *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_hi0]
                                           : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64);
                },
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s_hi1];
                    else if constexpr (LdsB <= 0)   return *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64) + 1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s_hi1]
                                           : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col_lo + 64) + 1);
                });
        }
    } else if constexpr (Type == GgmlType::Q8_0) {
        const int sub2 = lane & 1, blk_off = lane >> 1;
        const int num_blk32 = cols >> 5;
        Q8SoaRowPtrs sp0{}, sp1{};
        if constexpr (IsSoA) {
            sp0 = make_q8_soa_row_ptrs(w, rp0, row0,     rows, cols, row_local);
            sp1 = make_q8_soa_row_ptrs(w, rp1, row0 + 1, rows, cols, row_local);
        }
        for (int bi = blk_off; bi < num_blk32; bi += 16) {
            uint4 wv0, wv1; float wd0, wd1;
            load_q8_block_f16<IsSoA, NonTemporal>(sp0, rp0, bi, sub2, wv0, wd0);
            load_q8_block_f16<IsSoA, NonTemporal>(sp1, rp1, bi, sub2, wv1, wd1);
            f16x2 wf0[8], wf1[8];
            unpack_i8x16_f16x2(wv0, wf0); unpack_i8x16_f16x2(wv1, wf1);
            const int u4_idx = bi * 4 + sub2 * 2;
            const int s0 = swiz_q8_u4(u4_idx), s1 = swiz_q8_u4(u4_idx + 1);
            const int x_off = bi * 32 + sub2 * 16;
            accum_dot16_dual_row_batch<MaxB, ExactB>(
                wf0, wf1, wd0, wd1, rem_b, acc0, acc1,
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s0];
                    else if constexpr (LdsB <= 0)   return *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0]
                                           : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off);
                },
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s1];
                    else if constexpr (LdsB <= 0)   return *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off) + 1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1]
                                           : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_off) + 1);
                });
        }
    } else {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const int num_sb = cols >> 8;
        const int sub8 = lane & 7, sb_off = lane >> 3, g = sub8 >> 1, half = sub8 & 1;
        auto sum_inline = [&](int, uint4 a, uint4 c) -> float { return sum16_f16(a, c); };
        for (int sb = sb_off; sb < num_sb; sb += 4) {
            const uint8_t* bp0 = rp0 + static_cast<size_t>(sb) * kBlkBytes;
            const uint8_t* bp1 = rp1 + static_cast<size_t>(sb) * kBlkBytes;
            float d0, dm0, d1, dm1; uint32_t sc00, m00, sc01, m01, sc10, m10, sc11, m11;
            unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp0), g, d0, dm0, sc00, m00, sc01, m01);
            unpack_q4k_scales(ld_a16_u4<NonTemporal>(bp1), g, d1, dm1, sc10, m10, sc11, m11);
            uint4 qh0{}, ql0{}, qh1{}, ql1{};
            if constexpr (Type == GgmlType::Q5_K) {
                qh0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 16 * half); ql0 = ld_a16_u4<NonTemporal>(bp0 + 48 + 32 * g + 16 * half);
                qh1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 16 * half); ql1 = ld_a16_u4<NonTemporal>(bp1 + 48 + 32 * g + 16 * half);
            } else {
                ql0 = ld_a16_u4<NonTemporal>(bp0 + 16 + 32 * g + 16 * half);
                ql1 = ld_a16_u4<NonTemporal>(bp1 + 16 + 32 * g + 16 * half);
            }
            const int u4_0 = sb * 32 + (2 * g) * 4 + half * 2;
            const int u4_1 = sb * 32 + (2 * g + 1) * 4 + half * 2;
            const int s0a = swiz_q45_u4(u4_0), s0b = swiz_q45_u4(u4_0 + 1);
            const int s1a = swiz_q45_u4(u4_1), s1b = swiz_q45_u4(u4_1 + 1);
            const int x_col0 = sb * 256 + (2 * g) * 32 + half * 16;
            const int x_col1 = sb * 256 + (2 * g + 1) * 32 + half * 16;
            f16x2 wf0[8], wf1[8];
            if constexpr (Type == GgmlType::Q5_K) { unpack_q5_lo_f16x2(ql0, qh0, 2 * g, wf0); unpack_q5_lo_f16x2(ql1, qh1, 2 * g, wf1); }
            else                                  { unpack_q4_lo_f16x2(ql0, wf0); unpack_q4_lo_f16x2(ql1, wf1); }
            accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                wf0, wf1, d0 * static_cast<float>(sc00), -(dm0 * static_cast<float>(m00)),
                d1 * static_cast<float>(sc10), -(dm1 * static_cast<float>(m10)), rem_b, acc0, acc1,
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s0a];
                    else if constexpr (LdsB <= 0)   return *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0a]
                                           : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0);
                },
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s0b];
                    else if constexpr (LdsB <= 0)   return *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0) + 1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s0b]
                                           : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col0) + 1);
                }, sum_inline);
            if constexpr (Type == GgmlType::Q5_K) { unpack_q5_hi_f16x2(ql0, qh0, 2 * g + 1, wf0); unpack_q5_hi_f16x2(ql1, qh1, 2 * g + 1, wf1); }
            else                                  { unpack_q4_hi_f16x2(ql0, wf0); unpack_q4_hi_f16x2(ql1, wf1); }
            accum_dot16_dual_row_xsum_batch<MaxB, ExactB>(
                wf0, wf1, d0 * static_cast<float>(sc01), -(dm0 * static_cast<float>(m01)),
                d1 * static_cast<float>(sc11), -(dm1 * static_cast<float>(m11)), rem_b, acc0, acc1,
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s1a];
                    else if constexpr (LdsB <= 0)   return *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1a]
                                           : *reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1);
                },
                [&](int b) -> uint4 {
                    if constexpr (LdsB >= MaxB)     return s_x_base[b * s_x_stride_u4 + s1b];
                    else if constexpr (LdsB <= 0)   return *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1) + 1);
                    else return (b < LdsB) ? s_x_base[b * s_x_stride_u4 + s1b]
                                           : *(reinterpret_cast<const uint4*>(x_base + static_cast<size_t>(b) * cols + x_col1) + 1);
                }, sum_inline);
        }
    }
}

// Stage 1 Argmax:
//   - Lane-distributed best_v/best_i in 2 VGPRs (if (lane == b)) -> ZERO LDS RMW in row loop!
//   - Hybrid Union LDS { s_x[LdsB][256]; red{wv, wi}; } capped at LdsB <= 8 (<= 32 KiB -> 2 CTAs/CU = 16 waves/CU)!
//   - Single-row-per-wave for MaxB <= 2 (max DRAM latency hiding), Dual-row-per-wave for MaxB >= 4!
template <GgmlType Type, bool IsSoA, bool NonTemporal, int MaxB, bool ExactB,
          int LdsB, bool HasLora = false, typename... Epilogue>
__global__ __launch_bounds__(256)
void k_fdot2_lm_head_argmax_stage1(const uint8_t* __restrict__ w,
                                   const __half* __restrict__ x_f16,
                                   float* __restrict__ partial_vals,
                                   int32_t* __restrict__ partial_ids,
                                   int rows, int cols,
                                   int row_local_i,
                                   int runtime_batch, Epilogue... epilogue) {
    constexpr int kChunks = 192;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..7
    const int lane = tid & 31;

    constexpr int kLdsMaxU4 = (LdsB > 0) ? 256 : 1;
    union SmemUnion {
        uint4 s_x[LdsB > 0 ? LdsB : 1][kLdsMaxU4];
        struct {
            float   wv[MaxB][8];
            int32_t wi[MaxB][8];
        } red;
    };
    __shared__ SmemUnion smem;

    if constexpr (LdsB > 0) {
        const int cols_u4 = cols >> 3;
        const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);
        const int lds_b = (LdsB < cur_b) ? LdsB : cur_b;
        const int total_u4 = lds_b * cols_u4;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int lb = idx / cols_u4;
            const int lu = idx - lb * cols_u4;
            int dst_u;
            if constexpr (Type == GgmlType::Q6_K)      dst_u = swiz_q6_u4(lu);
            else if constexpr (Type == GgmlType::Q8_0) dst_u = swiz_q8_u4(lu);
            else                                       dst_u = swiz_q45_u4(lu);
            smem.s_x[lb][dst_u] = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + lu * 8);
        }
        __syncthreads();
    }

    // Lane b holds best_v / best_i for token b in registers (2 VGPRs total regardless of MaxB!)
    float   lane_best_v = -INFINITY;
    int32_t lane_best_i = INT32_MAX;

    const int chunk_size = (rows + kChunks - 1) / kChunks;
    const int chunk_beg  = chunk * chunk_size;
    const int chunk_end  = min(chunk_beg + chunk_size, rows);
    const size_t row_stride = ggml_row_bytes(Type, cols);
    constexpr int rank_pad = (std::is_same_v<Epilogue, LoraF16Rank32> || ...) ? 32 : 0;
    const LoraOutputEpilogue lora{epilogue...};

    auto update_lane_best = [&](int b, int row_id, float sum) {
        if (lane == b) {
            if (!isfinite(sum)) {
                lane_best_v = NAN;
                lane_best_i = -1;
            } else if (lane_best_i != -1 && f16_is_better_cand(sum, row_id, lane_best_v, lane_best_i)) {
                lane_best_v = sum;
                lane_best_i = row_id;
            }
        }
    };

    if constexpr (MaxB >= 4) {
        int row = chunk_beg + wave * 2;
        for (; row + 1 < chunk_end; row += 16) {
            const uint8_t* rp0 = w + static_cast<size_t>(row) * row_stride;
            const uint8_t* rp1 = rp0 + row_stride;
            float acc0[MaxB], acc1[MaxB];
            lm_head_f16_dot_2rows_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp0, rp1, x_f16, &smem.s_x[0][0], kLdsMaxU4, row, rows, cols, row_local,
                lane, t_base, rem_b, acc0, acc1);

            g4::quant::detail::LoraBVector lora_b0, lora_b1;
            if constexpr (HasLora) {
                lora_b0 = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
                lora_b1 = lm_head_f16_load_lora_b<rank_pad>(lora, row + 1, lane);
            }
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float s0 = wave32_reduce_sum(acc0[b]);
                    float s1 = wave32_reduce_sum(acc1[b]);
                    if constexpr (HasLora) {
                        s0 += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b0, t_base + b, lane);
                        s1 += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b1, t_base + b, lane);
                    }
                    update_lane_best(b, row,     s0);
                    update_lane_best(b, row + 1, s1);
                }
            }
        }
        if (row < chunk_end) {
            const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
            float acc[MaxB];
            lm_head_f16_dot_row_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp, x_f16, &smem.s_x[0][0], kLdsMaxU4, row, rows, cols, row_local, lane, t_base, rem_b, acc);
            g4::quant::detail::LoraBVector lora_b;
            if constexpr (HasLora) lora_b = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float sum = wave32_reduce_sum(acc[b]);
                    if constexpr (HasLora) sum += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b, t_base + b, lane);
                    update_lane_best(b, row, sum);
                }
            }
        }
    } else {
        for (int row = chunk_beg + wave; row < chunk_end; row += 8) {
            const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
            float acc[MaxB];
            lm_head_f16_dot_row_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp, x_f16, &smem.s_x[0][0], kLdsMaxU4, row, rows, cols, row_local, lane, t_base, rem_b, acc);
            g4::quant::detail::LoraBVector lora_b;
            if constexpr (HasLora) lora_b = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float sum = wave32_reduce_sum(acc[b]);
                    if constexpr (HasLora) sum += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b, t_base + b, lane);
                    update_lane_best(b, row, sum);
                }
            }
        }
    }

    if constexpr (LdsB > 0) __syncthreads(); // ensure all waves finished reading smem.s_x before writing smem.red
    if (lane < MaxB && (ExactB || lane < rem_b)) {
        smem.red.wv[lane][wave] = lane_best_v;
        smem.red.wi[lane][wave] = lane_best_i;
    }
    __syncthreads();

    for (int b = wave; b < MaxB; b += 8) {
        if (ExactB || b < rem_b) {
            float wv = (lane < 8) ? smem.red.wv[b][lane] : -INFINITY;
            int32_t wi = (lane < 8) ? smem.red.wi[b][lane] : INT32_MAX;
            bool bad = (wi == -1);
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(wv, off, 32);
                const int32_t oi = __shfl_xor(wi, off, 32);
                const bool ob = (__shfl_xor(bad ? 1 : 0, off, 32) != 0);
                if (ob) {
                    bad = true; wi = -1; wv = NAN;
                } else if (!bad && f16_is_better_cand(ov, oi, wv, wi)) {
                    wv = ov; wi = oi;
                }
            }
            if (lane == 0) {
                if (!bad && wi == INT32_MAX) wv = -FLT_MAX;
                partial_vals[static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)] = wv;
                partial_ids[static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)]  = bad ? -1 : wi;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_fdot2_argmax_stage2(const float* __restrict__ partial_vals,
                           const int32_t* __restrict__ partial_ids,
                           int32_t* __restrict__ out_ids) {
    constexpr int kChunks = 192;
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;

    float v = (tid < kChunks) ? partial_vals[static_cast<size_t>(b) * kChunks + static_cast<size_t>(tid)] : -INFINITY;
    int32_t id = (tid < kChunks) ? partial_ids[static_cast<size_t>(b) * kChunks + static_cast<size_t>(tid)] : INT32_MAX;
    bool bad = (tid < kChunks) && (id == -1 || !isfinite(v));

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        const bool ob = (__shfl_xor(bad ? 1 : 0, off, 32) != 0);
        if (ob) { bad = true; id = -1; v = NAN; }
        else if (!bad && f16_is_better_cand(ov, oi, v, id)) { v = ov; id = oi; }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[wave] = v; s_i[wave] = bad ? -1 : id; }
    __syncthreads();

    if (wave == 0) {
        float wv = (lane < 8) ? s_v[lane] : -INFINITY;
        int32_t wi = (lane < 8) ? s_i[lane] : INT32_MAX;
        bool wbad = (wi == -1);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 32);
            const int32_t oi = __shfl_xor(wi, off, 32);
            const bool ob = (__shfl_xor(wbad ? 1 : 0, off, 32) != 0);
            if (ob) { wbad = true; wi = -1; wv = NAN; }
            else if (!wbad && f16_is_better_cand(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out_ids[b] = wbad ? -1 : wi;
    }
}

// Stage 1 TopK16 (Hybrid LDS <= 32 KiB for 2 CTAs/CU + Dual-row-per-wave for MaxB >= 4!)
template <GgmlType Type, bool IsSoA, bool NonTemporal, int MaxB, bool ExactB,
          int LdsB, bool HasLora = false, typename... Epilogue>
__global__ __launch_bounds__(256)
void k_fdot2_lm_head_topk16_stage1(const uint8_t* __restrict__ w,
                                   const __half* __restrict__ x_f16,
                                   float* __restrict__ partial_vals,
                                   int32_t* __restrict__ partial_ids,
                                   int rows, int cols,
                                   int row_local_i,
                                   float logit_scale,
                                   int runtime_batch, Epilogue... epilogue) {
    constexpr int kChunks = 192;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const bool row_local = (row_local_i != 0);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;

    constexpr int kLdsMaxU4 = (LdsB > 0) ? 256 : 1;
    __shared__ uint4 s_x[LdsB > 0 ? LdsB : 1][kLdsMaxU4];
    if constexpr (LdsB > 0) {
        const int cols_u4 = cols >> 3;
        const int cur_b = ExactB ? MaxB : min(MaxB, rem_b);
        const int lds_b = (LdsB < cur_b) ? LdsB : cur_b;
        const int total_u4 = lds_b * cols_u4;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int lb = idx / cols_u4, lu = idx - lb * cols_u4;
            int dst_u;
            if constexpr (Type == GgmlType::Q6_K)      dst_u = swiz_q6_u4(lu);
            else if constexpr (Type == GgmlType::Q8_0) dst_u = swiz_q8_u4(lu);
            else                                       dst_u = swiz_q45_u4(lu);
            s_x[lb][dst_u] = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(t_base + lb) * cols + lu * 8);
        }
    }

    __shared__ float   s_top_v[8][MaxB][16];
    __shared__ int32_t s_top_i[8][MaxB][16];
    __shared__ float   s_min_v[8][MaxB];
    __shared__ int32_t s_min_i[8][MaxB];
    __shared__ int32_t s_min_p[8][MaxB];

    if (lane < 16) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            s_top_v[wave][b][lane] = -INFINITY;
            s_top_i[wave][b][lane] = INT32_MAX;
        }
    }
    if (lane < MaxB) {
        s_min_v[wave][lane] = -INFINITY;
        s_min_i[wave][lane] = INT32_MAX;
        s_min_p[wave][lane] = 0;
    }
    __syncthreads();

    const int chunk_size = (rows + kChunks - 1) / kChunks;
    const int chunk_beg  = chunk * chunk_size;
    const int chunk_end  = min(chunk_beg + chunk_size, rows);
    const size_t row_stride = ggml_row_bytes(Type, cols);
    constexpr int rank_pad = (std::is_same_v<Epilogue, LoraF16Rank32> || ...) ? 32 : 0;
    const LoraOutputEpilogue lora{epilogue...};

    auto push_topk = [&](int b, int row_id, float val) {
        int hit = 0;
        if (lane == 0) hit = f16_is_better_cand(val, row_id, s_min_v[wave][b], s_min_i[wave][b]) ? 1 : 0;
        if (__shfl(hit, 0, 32) != 0) {
            if (lane == 0) {
                const int mp = s_min_p[wave][b];
                s_top_v[wave][b][mp] = val;
                s_top_i[wave][b][mp] = row_id;
            }
            float mv = (lane < 16) ? s_top_v[wave][b][lane] : INFINITY;
            int32_t mi = (lane < 16) ? s_top_i[wave][b][lane] : -1;
            int32_t mp = lane;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor(mv, off, 32);
                const int32_t oi = __shfl_xor(mi, off, 32);
                const int32_t op = __shfl_xor(mp, off, 32);
                if (f16_is_better_cand(mv, mi, ov, oi)) { mv = ov; mi = oi; mp = op; }
            }
            if (lane == 0) { s_min_v[wave][b] = mv; s_min_i[wave][b] = mi; s_min_p[wave][b] = mp; }
        }
    };

    if constexpr (MaxB >= 4) {
        int row = chunk_beg + wave * 2;
        for (; row + 1 < chunk_end; row += 16) {
            const uint8_t* rp0 = w + static_cast<size_t>(row) * row_stride;
            const uint8_t* rp1 = rp0 + row_stride;
            float acc0[MaxB], acc1[MaxB];
            lm_head_f16_dot_2rows_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp0, rp1, x_f16, &s_x[0][0], kLdsMaxU4, row, rows, cols, row_local,
                lane, t_base, rem_b, acc0, acc1);
            g4::quant::detail::LoraBVector lora_b0, lora_b1;
            if constexpr (HasLora) {
                lora_b0 = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
                lora_b1 = lm_head_f16_load_lora_b<rank_pad>(lora, row + 1, lane);
            }
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float s0 = wave32_reduce_sum(acc0[b]);
                    float s1 = wave32_reduce_sum(acc1[b]);
                    if constexpr (HasLora) {
                        s0 += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b0, t_base + b, lane);
                        s1 += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b1, t_base + b, lane);
                    }
                    push_topk(b, row,     s0 * logit_scale);
                    push_topk(b, row + 1, s1 * logit_scale);
                }
            }
        }
        if (row < chunk_end) {
            const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
            float acc[MaxB];
            lm_head_f16_dot_row_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp, x_f16, &s_x[0][0], kLdsMaxU4, row, rows, cols, row_local, lane, t_base, rem_b, acc);
            g4::quant::detail::LoraBVector lora_b;
            if constexpr (HasLora) lora_b = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float sum = wave32_reduce_sum(acc[b]);
                    if constexpr (HasLora) sum += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b, t_base + b, lane);
                    push_topk(b, row, sum * logit_scale);
                }
            }
        }
    } else {
        for (int row = chunk_beg + wave; row < chunk_end; row += 8) {
            const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;
            float acc[MaxB];
            lm_head_f16_dot_row_b<Type, IsSoA, NonTemporal, MaxB, ExactB, LdsB>(
                w, rp, x_f16, &s_x[0][0], kLdsMaxU4, row, rows, cols, row_local, lane, t_base, rem_b, acc);
            g4::quant::detail::LoraBVector lora_b;
            if constexpr (HasLora) lora_b = lm_head_f16_load_lora_b<rank_pad>(lora, row, lane);
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    float sum = wave32_reduce_sum(acc[b]);
                    if constexpr (HasLora) sum += lm_head_f16_lora_delta_bcast<rank_pad>(lora, lora_b, t_base + b, lane);
                    push_topk(b, row, sum * logit_scale);
                }
            }
        }
    }

    __syncthreads();

    for (int b = wave; b < MaxB; b += 8) {
        if (ExactB || b < rem_b) {
            float cv[4]; int32_t ci[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = i * 32 + lane;
                cv[i] = s_top_v[idx >> 4][b][idx & 15];
                ci[i] = s_top_i[idx >> 4][b][idx & 15];
            }
            const size_t out_base = (static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)) * 16u;
            for (int rank = 0; rank < 16; ++rank) {
                float bv = cv[0]; int32_t bi = ci[0], b_slot = 0;
#pragma unroll
                for (int i = 1; i < 4; ++i) {
                    if (f16_is_better_cand(cv[i], ci[i], bv, bi)) { bv = cv[i]; bi = ci[i]; b_slot = i; }
                }
                int32_t b_tag = (lane << 2) | b_slot;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 32);
                    const int32_t oi = __shfl_xor(bi, off, 32);
                    const int32_t ot = __shfl_xor(b_tag, off, 32);
                    if (f16_is_better_cand(ov, oi, bv, bi)) { bv = ov; bi = oi; b_tag = ot; }
                }
                const int32_t win_tag = __shfl(b_tag, 0, 32);
                if (lane == 0) {
                    partial_vals[out_base + static_cast<size_t>(rank)] = bv;
                    partial_ids[out_base + static_cast<size_t>(rank)]  = bi;
                }
                if ((win_tag >> 2) == lane) {
                    const int ws = win_tag & 3;
                    if (ws == 0)      { cv[0] = -INFINITY; ci[0] = INT32_MAX; }
                    else if (ws == 1) { cv[1] = -INFINITY; ci[1] = INT32_MAX; }
                    else if (ws == 2) { cv[2] = -INFINITY; ci[2] = INT32_MAX; }
                    else              { cv[3] = -INFINITY; ci[3] = INT32_MAX; }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_fdot2_topk16_stage2(const float* __restrict__ partial_vals,
                           const int32_t* __restrict__ partial_ids,
                           int32_t* __restrict__ out_cand_ids,
                           float* __restrict__ out_unary_vals) {
    constexpr int kTotal = 192 * 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, wave = tid >> 5;

    __shared__ float s_val[kTotal];
    __shared__ int32_t s_id[kTotal];
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_wpos[8];
    __shared__ int32_t s_win_pos;

    const size_t in_off = static_cast<size_t>(row) * kTotal;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int idx = i * 256 + tid;
        s_val[idx] = partial_vals[in_off + idx];
        s_id[idx]  = partial_ids[in_off + idx];
    }
    __syncthreads();

    const size_t out_off = static_cast<size_t>(row) * 16u;
    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY; int32_t best_id = INT32_MAX, best_pos = -1;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int idx = i * 256 + tid;
            const float cv = s_val[idx]; const int32_t ci = s_id[idx];
            if (f16_is_better_cand(cv, ci, best_v, best_id)) { best_v = cv; best_id = ci; best_pos = idx; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_id, off, 32);
            const int32_t op = __shfl_xor(best_pos, off, 32);
            if (f16_is_better_cand(ov, oi, best_v, best_id)) { best_v = ov; best_id = oi; best_pos = op; }
        }
        if (lane == 0) { s_wval[wave] = best_v; s_wid[wave] = best_id; s_wpos[wave] = best_pos; }
        __syncthreads();
        if (wave == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? s_wid[lane] : INT32_MAX;
            int32_t wp = (lane < 8) ? s_wpos[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(wv, off, 32);
                const int32_t oi = __shfl_xor(wi, off, 32);
                const int32_t op = __shfl_xor(wp, off, 32);
                if (f16_is_better_cand(ov, oi, wv, wi)) { wv = ov; wi = oi; wp = op; }
            }
            if (lane == 0) { out_cand_ids[out_off + k] = wi; out_unary_vals[out_off + k] = wv; s_win_pos = wp; }
        }
        __syncthreads();
        if (tid == 0 && s_win_pos >= 0) s_val[s_win_pos] = -INFINITY;
        __syncthreads();
    }
}

// ============================================================================
// 8. Lean Dispatch Helpers (TileB=16, non_temporal Gated on gy == 1)
// ============================================================================

template <typename Fn>
void dispatch_hot_b16(int batch, bool non_temporal, Fn&& fn) {
    const bool nt1 = non_temporal && (batch <= 16);
    auto run_nt = [&]<int MaxB, bool ExactB>(unsigned gy) {
        if (nt1 && gy == 1u) fn.template operator()<MaxB, ExactB, true>(gy);
        else                 fn.template operator()<MaxB, ExactB, false>(gy);
    };
    if (batch == 1)       run_nt.template operator()<1,  true>(1u);
    else if (batch == 2)  run_nt.template operator()<2,  true>(1u);
    else if (batch == 4)  run_nt.template operator()<4,  true>(1u);
    else if (batch == 8)  run_nt.template operator()<8,  true>(1u);
    else if (batch == 12) run_nt.template operator()<12, true>(1u);
    else if (batch == 16) run_nt.template operator()<16, true>(1u);
    else if ((batch & 15) == 0) {
        fn.template operator()<16, true, false>(static_cast<unsigned>(batch >> 4));
    } else {
        fn.template operator()<16, false, false>(static_cast<unsigned>((batch + 15) / 16));
    }
}

template <typename Fn>
void dispatch_lean_b16(int batch, Fn&& fn) {
    if (batch == 1) fn.template operator()<1, true>(1u);
    else            fn.template operator()<16, false>(static_cast<unsigned>((batch + 15) / 16));
}

} // namespace

// ============================================================================
// Public API Entry Points
// ============================================================================

void quant_f32_to_f16_vec(const float* x,
                          __half* dst,
                          int rows,
                          int cols,
                          hipStream_t stream) {
    if (!x || !dst) throw std::invalid_argument("quant_f32_to_f16_vec: null pointer");
    if (rows <= 0 || cols <= 0) throw std::invalid_argument("quant_f32_to_f16_vec: non-positive dimensions");

    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    const bool aligned8  = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);

    if ((n & 7u) == 0u && aligned16) {
        const size_t n8 = n >> 3;
        hipLaunchKernelGGL(k_quant_f32_to_f16_vec8, dim3(static_cast<unsigned>((n8 + 255u) / 256u)), dim3(256u), 0, stream, x, dst, n8);
    } else if ((n & 3u) == 0u && aligned8) {
        const size_t n4 = n >> 2;
        hipLaunchKernelGGL(k_quant_f32_to_f16_vec4, dim3(static_cast<unsigned>((n4 + 255u) / 256u)), dim3(256u), 0, stream, x, dst, n4);
    } else {
        hipLaunchKernelGGL(k_quant_f32_to_f16_generic, dim3(static_cast<unsigned>((n + 255u) / 256u)), dim3(256u), 0, stream, x, dst, n);
    }
    hip_check_f16(hipGetLastError(), "quant_f32_to_f16_vec");
}

void quant_gemv_decode_f16(const TensorRef& w,
                           const __half* x_f16,
                           float* y,
                           int batch,
                           hipStream_t stream,
                           bool add_residual,
                           int expert_idx,
                           bool non_temporal,
                           const HcF16Epilogue* hc_epilogue) {
    validate_tensor_ref(w, "quant_gemv_decode_f16");
    if (!x_f16) throw std::invalid_argument("quant_gemv_decode_f16: null x_f16 pointer");
    if (hc_epilogue == nullptr && !y) throw std::invalid_argument("quant_gemv_decode_f16: null y pointer");
    if (hc_epilogue != nullptr) {
        if (!hc_epilogue->res_hc || !hc_epilogue->inject) {
            throw std::invalid_argument("quant_gemv_decode_f16: null hc_epilogue res_hc/inject");
        }
        if (hc_epilogue->y_f16_out != nullptr && !hc_epilogue->w_norm) {
            throw std::invalid_argument("quant_gemv_decode_f16: hc_epilogue y_f16_out requires w_norm");
        }
    }
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_f16: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w.experts) {
        throw std::invalid_argument("quant_gemv_decode_f16: expert_idx out of range");
    }

    const uint8_t* wp = w.expert_ptr(expert_idx);
    const int add_res = add_residual ? 1 : 0;

    if (hc_epilogue != nullptr && !add_residual &&
        w.dtype == GgmlType::Q8_0 && w.rows == 2048 &&
        (!w.is_soa || soa_q8_0_is_row_local(w.cols))) {
        const bool rl_soa = w.is_soa && soa_q8_0_is_row_local(w.cols);
        auto run_epi = [&]<bool RL, int MaxB, bool ExactB>(unsigned gy) {
            hipLaunchKernelGGL((k_fdot2_q8_0_row32_hc_epi<RL, MaxB, ExactB>),
                               dim3(64u, gy), dim3(512u), 0, stream,
                               wp, x_f16, y, w.rows, w.cols, batch,
                               hc_epilogue->res_hc, hc_epilogue->inject,
                               hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                               hc_epilogue->partial_rms_sq_out, hc_epilogue->y_f16_out);
        };
        auto disp_epi = [&]<bool RL>() {
            if (batch == 1)      run_epi.template operator()<RL, 1,  true>(1u);
            else if (batch == 4) run_epi.template operator()<RL, 4,  true>(1u);
            else                 run_epi.template operator()<RL, 16, false>(static_cast<unsigned>((batch + 15) / 16));
        };
        if (rl_soa) disp_epi.template operator()<true>();
        else        disp_epi.template operator()<false>();
        hip_check_f16(hipGetLastError(), "quant_gemv_decode_f16(hc_epilogue)");
        return;
    }

    if (hc_epilogue != nullptr && !y) {
        throw std::invalid_argument("quant_gemv_decode_f16: fallback hc_epilogue requires non-null y");
    }

    switch (w.dtype) {
        case GgmlType::Q8_0: {
            const int rl = (w.is_soa && soa_q8_0_is_row_local(w.cols)) ? 1 : 0;
            const bool many_rows = (w.rows > 2048);
            auto run = [&]<bool IsSoA>() {
                dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
                    constexpr bool kUseLds = (MaxB >= 2);
                    constexpr int kRowsPerCta = kUseLds ? 8 : 4;
                    const unsigned gx = static_cast<unsigned>((w.rows + kRowsPerCta - 1) / kRowsPerCta);
                    if constexpr (!kUseLds) {
                        hipLaunchKernelGGL((k_fdot2_q8_0_dense<IsSoA, NT, MaxB, ExactB, false, false>),
                                           dim3(gx, gy), dim3(128u), 0, stream,
                                           wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                    } else if constexpr (MaxB <= 8) {
                        if (many_rows) {
                            hipLaunchKernelGGL((k_fdot2_q8_0_dense<IsSoA, NT, MaxB, ExactB, true, true>),
                                               dim3(gx, gy), dim3(128u), 0, stream,
                                               wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                        } else {
                            hipLaunchKernelGGL((k_fdot2_q8_0_dense<IsSoA, NT, MaxB, ExactB, true, false>),
                                               dim3(gx, gy), dim3(256u), 0, stream,
                                               wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                        }
                    } else {
                        hipLaunchKernelGGL((k_fdot2_q8_0_dense<IsSoA, NT, MaxB, ExactB, true, false>),
                                           dim3(gx, gy), dim3(256u), 0, stream,
                                           wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                    }
                });
            };
            if (w.is_soa) run.template operator()<true>();
            else          run.template operator()<false>();
            break;
        }
        case GgmlType::Q6_K: {
            const int rl = (w.is_soa && soa_q6_K_is_row_local(w.cols)) ? 1 : 0;
            auto run = [&]<bool IsSoA>() {
                dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
                    constexpr bool kUseLds = (MaxB >= 2);
                    constexpr int kRowsPerCta = kUseLds ? 8 : 4;
                    constexpr unsigned kThreads = kUseLds ? 256u : 128u;
                    hipLaunchKernelGGL((k_fdot2_q6_K_dense<IsSoA, NT, MaxB, ExactB, kUseLds>),
                                       dim3(static_cast<unsigned>((w.rows + kRowsPerCta - 1) / kRowsPerCta), gy),
                                       dim3(kThreads), 0, stream,
                                       wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                });
            };
            if (w.is_soa) run.template operator()<true>();
            else          run.template operator()<false>();
            break;
        }
        case GgmlType::Q5_K:
            dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
                constexpr int kLdsMode = (MaxB == 1) ? 0 : ((MaxB <= 12) ? 2 : 1);
                constexpr int kRowsPerCta = (kLdsMode > 0) ? 8 : 4;
                hipLaunchKernelGGL((k_fdot2_q45k_dense<GgmlType::Q5_K, NT, MaxB, ExactB, kLdsMode>),
                                   dim3(static_cast<unsigned>((w.rows + kRowsPerCta - 1) / kRowsPerCta), gy),
                                   dim3(128u), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        case GgmlType::Q4_K:
            dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
                constexpr int kLdsMode = (MaxB == 1) ? 0 : ((MaxB <= 12) ? 2 : 1);
                constexpr int kRowsPerCta = (kLdsMode > 0) ? 8 : 4;
                hipLaunchKernelGGL((k_fdot2_q45k_dense<GgmlType::Q4_K, NT, MaxB, ExactB, kLdsMode>),
                                   dim3(static_cast<unsigned>((w.rows + kRowsPerCta - 1) / kRowsPerCta), gy),
                                   dim3(128u), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        case GgmlType::IQ4_XS: {
            const int rl = (w.is_soa && soa_iq4_xs_is_row_local(w.cols)) ? 1 : 0;
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                const unsigned gx = static_cast<unsigned>((w.rows + 3) / 4);
                if (w.is_soa) hipLaunchKernelGGL((k_fdot2_iq4_xs_dense<true,  MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
                else          hipLaunchKernelGGL((k_fdot2_iq4_xs_dense<false, MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, y, w.rows, w.cols, rl, add_res, batch);
            });
            break;
        }
        case GgmlType::IQ4_NL:
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                hipLaunchKernelGGL((k_fdot2_iq4_nl_dense<MaxB, ExactB>),
                                   dim3(static_cast<unsigned>((w.rows + 3) / 4), gy), dim3(128), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        case GgmlType::IQ3_XXS: {
            const int rl = (w.is_soa && soa_iq3_xxs_is_row_local(w.cols)) ? 1 : 0;
            const uint32_t* grid_ptr = get_device_luts().iq3xxs_grid;
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                const unsigned gx = static_cast<unsigned>((w.rows + 3) / 4);
                if (w.is_soa) hipLaunchKernelGGL((k_fdot2_iq3_xxs_dense<true,  MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, grid_ptr, y, w.rows, w.cols, rl, add_res, batch);
                else          hipLaunchKernelGGL((k_fdot2_iq3_xxs_dense<false, MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, grid_ptr, y, w.rows, w.cols, rl, add_res, batch);
            });
            break;
        }
        case GgmlType::IQ3_S: {
            const int rl = (w.is_soa && soa_iq3_s_is_row_local(w.cols)) ? 1 : 0;
            const uint32_t* grid_ptr = get_device_luts().iq3s_grid;
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                const unsigned gx = static_cast<unsigned>((w.rows + 3) / 4);
                if (w.is_soa) hipLaunchKernelGGL((k_fdot2_iq3_s_dense<true,  MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, grid_ptr, y, w.rows, w.cols, rl, add_res, batch);
                else          hipLaunchKernelGGL((k_fdot2_iq3_s_dense<false, MaxB, ExactB>), dim3(gx, gy), dim3(128), 0, stream, wp, x_f16, grid_ptr, y, w.rows, w.cols, rl, add_res, batch);
            });
            break;
        }
        case GgmlType::F16:
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                hipLaunchKernelGGL((k_fdot2_unquant_dense<GgmlType::F16, MaxB, ExactB>),
                                   dim3(static_cast<unsigned>((w.rows + 3) / 4), gy), dim3(128), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        case GgmlType::BF16:
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                hipLaunchKernelGGL((k_fdot2_unquant_dense<GgmlType::BF16, MaxB, ExactB>),
                                   dim3(static_cast<unsigned>((w.rows + 3) / 4), gy), dim3(128), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        case GgmlType::F32:
            dispatch_lean_b16(batch, [&]<int MaxB, bool ExactB>(unsigned gy) {
                hipLaunchKernelGGL((k_fdot2_unquant_dense<GgmlType::F32, MaxB, ExactB>),
                                   dim3(static_cast<unsigned>((w.rows + 3) / 4), gy), dim3(128), 0, stream,
                                   wp, x_f16, y, w.rows, w.cols, add_res, batch);
            });
            break;
        default:
            throw std::invalid_argument(std::string("quant_gemv_decode_f16: unsupported dtype ") + ggml_type_name(w.dtype));
    }
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_f16");

    if (hc_epilogue != nullptr) {
        const unsigned slots = (hc_epilogue->partial_rms_sq_out != nullptr)
            ? static_cast<unsigned>(kHcPartialRmsSqSlots)
            : static_cast<unsigned>((w.rows + 31) / 32);
        hipLaunchKernelGGL(k_hc_combine_yf16_fallback, dim3(slots, static_cast<unsigned>(batch)), dim3(128u), 0, stream,
                           y, hc_epilogue->res_hc, hc_epilogue->inject,
                           hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                           hc_epilogue->partial_rms_sq_out, hc_epilogue->y_f16_out, w.rows);
        hip_check_f16(hipGetLastError(), "quant_gemv_decode_f16(hc_epilogue_fallback)");
    }
}

void quant_gemv_decode_pair_f16(const TensorRef& w_a,
                                const TensorRef& w_b,
                                const __half* x_f16,
                                float* y_a,
                                float* y_b,
                                int batch,
                                hipStream_t stream,
                                bool non_temporal_a) {
    validate_tensor_ref(w_a, "quant_gemv_decode_pair_f16(a)");
    validate_tensor_ref(w_b, "quant_gemv_decode_pair_f16(b)");
    if (!x_f16 || !y_a || !y_b) throw std::invalid_argument("quant_gemv_decode_pair_f16: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_pair_f16: batch must be > 0");
    if (w_a.cols != w_b.cols) throw std::invalid_argument("quant_gemv_decode_pair_f16: cols mismatch");

    const bool fast_a = (w_a.dtype == GgmlType::Q4_K || w_a.dtype == GgmlType::Q5_K ||
                         w_a.dtype == GgmlType::Q6_K || w_a.dtype == GgmlType::Q8_0);
    const bool fast_b = (w_b.dtype == GgmlType::Q8_0);
    if (!fast_a || !fast_b || batch > 32) {
        quant_gemv_decode_f16(w_a, x_f16, y_a, batch, stream, false, 0, non_temporal_a);
        quant_gemv_decode_f16(w_b, x_f16, y_b, batch, stream, false, 0, false);
        return;
    }

    const auto* wa = static_cast<const uint8_t*>(w_a.ptr);
    const auto* wb = static_cast<const uint8_t*>(w_b.ptr);
    const int b_soa = w_b.is_soa ? 1 : 0;
    const int b_rl  = (w_b.is_soa && soa_q8_0_is_row_local(w_b.cols)) ? 1 : 0;

    auto launch_a = [&]<GgmlType TypeA, bool IsSoAA>(int a_rl) {
        dispatch_hot_b16(batch, non_temporal_a, [&]<int MaxB, bool ExactB, bool NTA>(unsigned gy) {
            constexpr bool kUseLds = (MaxB >= 2);
            constexpr int kRowsPerCta = kUseLds ? 8 : 4;
            constexpr unsigned kThreads = (!kUseLds || MaxB <= 8) ? 128u : 256u;
            const int ctas_a = (w_a.rows + kRowsPerCta - 1) / kRowsPerCta;
            const int ctas_b = (w_b.rows + kRowsPerCta - 1) / kRowsPerCta;
            hipLaunchKernelGGL((k_fdot2_pair_dense<TypeA, IsSoAA, NTA, MaxB, ExactB, kUseLds>),
                               dim3(static_cast<unsigned>(ctas_a + ctas_b), gy), dim3(kThreads), 0, stream,
                               wa, wb, x_f16, y_a, y_b, w_a.rows, w_b.rows, w_a.cols,
                               a_rl, b_soa, b_rl, ctas_a, batch);
        });
    };

    if (w_a.dtype == GgmlType::Q4_K) {
        launch_a.template operator()<GgmlType::Q4_K, false>(0);
    } else if (w_a.dtype == GgmlType::Q5_K) {
        launch_a.template operator()<GgmlType::Q5_K, false>(0);
    } else if (w_a.dtype == GgmlType::Q6_K) {
        const int a_rl = (w_a.is_soa && soa_q6_K_is_row_local(w_a.cols)) ? 1 : 0;
        if (w_a.is_soa) launch_a.template operator()<GgmlType::Q6_K, true >(a_rl);
        else            launch_a.template operator()<GgmlType::Q6_K, false>(0);
    } else {
        const int a_rl = (w_a.is_soa && soa_q8_0_is_row_local(w_a.cols)) ? 1 : 0;
        if (w_a.is_soa) launch_a.template operator()<GgmlType::Q8_0, true >(a_rl);
        else            launch_a.template operator()<GgmlType::Q8_0, false>(0);
    }
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_pair_f16");
}

void quant_gemv_decode_q8_0_qkv_f16(const TensorRef& w_q,
                                    const TensorRef& w_k,
                                    const TensorRef& w_v,
                                    const __half* x_f16,
                                    float* y_q,
                                    float* y_k,
                                    float* y_v,
                                    int batch,
                                    hipStream_t stream,
                                    bool non_temporal) {
    validate_tensor_ref(w_q, "quant_gemv_decode_q8_0_qkv_f16(q)");
    validate_tensor_ref(w_k, "quant_gemv_decode_q8_0_qkv_f16(k)");
    validate_tensor_ref(w_v, "quant_gemv_decode_q8_0_qkv_f16(v)");
    if (!x_f16 || !y_q || !y_k || !y_v) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv_f16: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv_f16: batch must be > 0");
    if (w_q.dtype != GgmlType::Q8_0 || w_k.dtype != GgmlType::Q8_0 || w_v.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv_f16: all weights must be Q8_0");
    }
    if (w_q.cols != w_k.cols || w_q.cols != w_v.cols) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv_f16: cols mismatch");
    }
    if (w_q.is_soa != w_k.is_soa || w_q.is_soa != w_v.is_soa || batch > 32) {
        quant_gemv_decode_f16(w_q, x_f16, y_q, batch, stream, false, 0, non_temporal);
        quant_gemv_decode_f16(w_k, x_f16, y_k, batch, stream, false, 0, non_temporal);
        quant_gemv_decode_f16(w_v, x_f16, y_v, batch, stream, false, 0, non_temporal);
        return;
    }

    const auto* wq = static_cast<const uint8_t*>(w_q.ptr);
    const auto* wk = static_cast<const uint8_t*>(w_k.ptr);
    const auto* wv = static_cast<const uint8_t*>(w_v.ptr);
    const int rl = (w_q.is_soa && soa_q8_0_is_row_local(w_q.cols)) ? 1 : 0;

    auto launch_qkv = [&]<bool IsSoA>() {
        dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
            constexpr bool kUseLds = (MaxB >= 2);
            constexpr int kRowsPerCta = kUseLds ? 8 : 4;
            constexpr unsigned kThreads = (!kUseLds || MaxB <= 8) ? 128u : 256u;
            const int ctas_q  = (w_q.rows + kRowsPerCta - 1) / kRowsPerCta;
            const int ctas_k  = (w_k.rows + kRowsPerCta - 1) / kRowsPerCta;
            const int ctas_v  = (w_v.rows + kRowsPerCta - 1) / kRowsPerCta;
            const int ctas_qk = ctas_q + ctas_k;
            hipLaunchKernelGGL((k_fdot2_q8_0_qkv_dense<IsSoA, NT, MaxB, ExactB, kUseLds>),
                               dim3(static_cast<unsigned>(ctas_qk + ctas_v), gy), dim3(kThreads), 0, stream,
                               wq, wk, wv, x_f16, y_q, y_k, y_v,
                               w_q.rows, w_k.rows, w_v.rows, w_q.cols, rl, ctas_q, ctas_qk, batch);
        });
    };

    if (w_q.is_soa) launch_qkv.template operator()<true>();
    else            launch_qkv.template operator()<false>();
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_q8_0_qkv_f16");
}

void quant_gemv_decode_lm_head_f16_argmax(const TensorRef& w,
                                          const __half* x_f16,
                                          int32_t* out_ids,
                                          void* workspace,
                                          int batch,
                                          hipStream_t stream,
                                          bool non_temporal,
                                          const LoraOutputEpilogue* lora) {
    validate_tensor_ref(w, "quant_gemv_decode_lm_head_f16_argmax");
    if (w.dtype != GgmlType::Q6_K && w.dtype != GgmlType::Q8_0 &&
        w.dtype != GgmlType::Q5_K && w.dtype != GgmlType::Q4_K) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_argmax: weight must be Q6_K, Q8_0, Q5_K, or Q4_K");
    }
    if (!x_f16 || !out_ids || !workspace) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_argmax: null pointer");
    }
    if (batch < 1 || batch > 32) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_argmax: requires batch in 1..32");
    }
    const int k_req = (w.dtype == GgmlType::Q8_0) ? 32 : 256;
    if ((w.cols % k_req) != 0) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_argmax: cols not aligned to block size");
    }
    validate_lora_epilogue_f16(lora);

    const auto* wp = static_cast<const uint8_t*>(w.ptr);
    const size_t part_elems = static_cast<size_t>(batch) * 192u;
    auto* p_vals = static_cast<float*>(workspace);
    auto* p_ids  = reinterpret_cast<int32_t*>(p_vals + part_elems);
    const bool can_lds_x = (w.cols <= 2048);

    auto launch_typed = [&]<GgmlType Type, bool IsSoA>(int rl) {
        if (lora) {
            auto launch_lora = [&]<typename Epilogue>(Epilogue epilogue) {
                if (batch == 1) {
                    hipLaunchKernelGGL(
                        (k_fdot2_lm_head_argmax_stage1<Type, IsSoA, true, 1, true, 0, true, Epilogue>),
                        dim3(192u, 1u), dim3(256u), 0, stream,
                        wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, batch, epilogue);
                } else {
                    const unsigned gy = static_cast<unsigned>((batch + 15) / 16);
                    hipLaunchKernelGGL(
                        (k_fdot2_lm_head_argmax_stage1<Type, IsSoA, false, 16, false, 0, true, Epilogue>),
                        dim3(192u, gy), dim3(256u), 0, stream,
                        wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, batch, epilogue);
                }
            };
            if (lora->rank_pad == 32) launch_lora(LoraF16Rank32{*lora});
            else                      launch_lora(*lora);
            return;
        }

        if (!can_lds_x) {
            const unsigned gy = static_cast<unsigned>((batch + 15) / 16);
            hipLaunchKernelGGL(
                (k_fdot2_lm_head_argmax_stage1<Type, IsSoA, false, 16, false, 0>),
                dim3(192u, gy), dim3(256u), 0, stream,
                wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, batch);
            return;
        }
        // Hybrid Union LDS capped at LdsB <= 8 (<= 32.0 KiB exact -> 2 CTAs/CU = 16 waves/CU for ALL B=1..16!)
        dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
            constexpr int kLdsB = (MaxB <= 8) ? MaxB : 8;
            hipLaunchKernelGGL(
                (k_fdot2_lm_head_argmax_stage1<Type, IsSoA, NT, MaxB, ExactB, kLdsB>),
                dim3(192u, gy), dim3(256u), 0, stream,
                wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, batch);
        });
    };

    if (w.dtype == GgmlType::Q6_K) {
        const int rl = (w.is_soa && soa_q6_K_is_row_local(w.cols)) ? 1 : 0;
        if (w.is_soa) launch_typed.template operator()<GgmlType::Q6_K, true >(rl);
        else          launch_typed.template operator()<GgmlType::Q6_K, false>(0);
    } else if (w.dtype == GgmlType::Q8_0) {
        const int rl = (w.is_soa && soa_q8_0_is_row_local(w.cols)) ? 1 : 0;
        if (w.is_soa) launch_typed.template operator()<GgmlType::Q8_0, true >(rl);
        else          launch_typed.template operator()<GgmlType::Q8_0, false>(0);
    } else if (w.dtype == GgmlType::Q5_K) {
        launch_typed.template operator()<GgmlType::Q5_K, false>(0);
    } else {
        launch_typed.template operator()<GgmlType::Q4_K, false>(0);
    }
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_lm_head_f16_argmax(stage1)");

    hipLaunchKernelGGL(k_fdot2_argmax_stage2, dim3(static_cast<unsigned>(batch)), dim3(256u), 0, stream,
                       p_vals, p_ids, out_ids);
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_lm_head_f16_argmax(stage2)");
}

void quant_gemv_decode_lm_head_f16_topk16(const TensorRef& w,
                                          const __half* x_f16,
                                          int32_t* cand_ids_out,
                                          float* unary_vals_out,
                                          void* workspace,
                                          int batch,
                                          float logit_scale,
                                          hipStream_t stream,
                                          bool non_temporal,
                                          const LoraOutputEpilogue* lora) {
    validate_tensor_ref(w, "quant_gemv_decode_lm_head_f16_topk16");
    if (w.dtype != GgmlType::Q6_K && w.dtype != GgmlType::Q8_0 &&
        w.dtype != GgmlType::Q5_K && w.dtype != GgmlType::Q4_K) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_topk16: weight must be Q6_K, Q8_0, Q5_K, or Q4_K");
    }
    if (!x_f16 || !cand_ids_out || !unary_vals_out || !workspace) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_topk16: null pointer");
    }
    if (batch < 1 || batch > 32) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_topk16: requires batch in 1..32");
    }
    const int k_req = (w.dtype == GgmlType::Q8_0) ? 32 : 256;
    if ((w.cols % k_req) != 0) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_f16_topk16: cols not aligned to block size");
    }
    validate_lora_epilogue_f16(lora);

    const auto* wp = static_cast<const uint8_t*>(w.ptr);
    const size_t part_elems = static_cast<size_t>(batch) * 192u * 16u;
    auto* p_vals = static_cast<float*>(workspace);
    auto* p_ids  = reinterpret_cast<int32_t*>(p_vals + part_elems);
    const bool can_lds_x = (w.cols <= 2048);

    auto launch_typed = [&]<GgmlType Type, bool IsSoA>(int rl) {
        if (lora) {
            auto launch_lora = [&]<typename Epilogue>(Epilogue epilogue) {
                if (batch == 1) {
                    hipLaunchKernelGGL(
                        (k_fdot2_lm_head_topk16_stage1<Type, IsSoA, true, 1, true, 0, true, Epilogue>),
                        dim3(192u, 1u), dim3(256u), 0, stream,
                        wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, logit_scale, batch, epilogue);
                } else {
                    const unsigned gy = static_cast<unsigned>((batch + 15) / 16);
                    hipLaunchKernelGGL(
                        (k_fdot2_lm_head_topk16_stage1<Type, IsSoA, false, 16, false, 0, true, Epilogue>),
                        dim3(192u, gy), dim3(256u), 0, stream,
                        wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, logit_scale, batch, epilogue);
                }
            };
            if (lora->rank_pad == 32) launch_lora(LoraF16Rank32{*lora});
            else                      launch_lora(*lora);
            return;
        }

        if (!can_lds_x) {
            const unsigned gy = static_cast<unsigned>((batch + 15) / 16);
            hipLaunchKernelGGL(
                (k_fdot2_lm_head_topk16_stage1<Type, IsSoA, false, 16, false, 0>),
                dim3(192u, gy), dim3(256u), 0, stream,
                wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, logit_scale, batch);
            return;
        }
        // Hybrid LDS capped so (s_x + s_top) <= 32 KiB -> 2 CTAs/CU = 16 waves/CU for ALL B=1..16!
        dispatch_hot_b16(batch, non_temporal, [&]<int MaxB, bool ExactB, bool NT>(unsigned gy) {
            constexpr int kLdsB = (MaxB <= 4) ? MaxB : ((MaxB <= 12) ? 4 : 2);
            hipLaunchKernelGGL(
                (k_fdot2_lm_head_topk16_stage1<Type, IsSoA, NT, MaxB, ExactB, kLdsB>),
                dim3(192u, gy), dim3(256u), 0, stream,
                wp, x_f16, p_vals, p_ids, w.rows, w.cols, rl, logit_scale, batch);
        });
    };

    if (w.dtype == GgmlType::Q6_K) {
        const int rl = (w.is_soa && soa_q6_K_is_row_local(w.cols)) ? 1 : 0;
        if (w.is_soa) launch_typed.template operator()<GgmlType::Q6_K, true >(rl);
        else          launch_typed.template operator()<GgmlType::Q6_K, false>(0);
    } else if (w.dtype == GgmlType::Q8_0) {
        const int rl = (w.is_soa && soa_q8_0_is_row_local(w.cols)) ? 1 : 0;
        if (w.is_soa) launch_typed.template operator()<GgmlType::Q8_0, true >(rl);
        else          launch_typed.template operator()<GgmlType::Q8_0, false>(0);
    } else if (w.dtype == GgmlType::Q5_K) {
        launch_typed.template operator()<GgmlType::Q5_K, false>(0);
    } else {
        launch_typed.template operator()<GgmlType::Q4_K, false>(0);
    }
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_lm_head_f16_topk16(stage1)");

    hipLaunchKernelGGL(k_fdot2_topk16_stage2, dim3(static_cast<unsigned>(batch)), dim3(256u), 0, stream,
                       p_vals, p_ids, cand_ids_out, unary_vals_out);
    hip_check_f16(hipGetLastError(), "quant_gemv_decode_lm_head_f16_topk16(stage2)");
}

} // namespace g4::quant
