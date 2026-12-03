#include "g4/models/gemma4_31b_wmma.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx11/wmma_31b_gfx11.hpp"
#include "arch/gfx12/wmma_31b_gfx12.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

// Dedicated Gemma 4 31B WMMA runtime dispatch + high-BW B=1..4 vectorized GEMV / QKV /
// Gate+Up+GeGLU / Fused Verify LM-Head+Argmax & Batched Top-2 Softmax kernels.
// Strictly isolated from 26B; all dimensions (M, N, K) are runtime-parameterized.
// Dispatch checks active HIP device per call (safe for heterogeneous RDNA3+RDNA4 processes).
namespace g4::gpu::m31b {
namespace {

void check_hip(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("gemma4_31b_wmma HIP: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) {
        throw std::invalid_argument(std::string("gemma4_31b_wmma: ") + msg);
    }
}

g4::gpu_arch::WmmaArch require_wmma_arch() {
    const auto arch = g4::gpu_arch::current_device_wmma_arch();
    if (arch != g4::gpu_arch::WmmaArch::rdna3 && arch != g4::gpu_arch::WmmaArch::rdna4) {
        throw std::runtime_error("gemma4_31b_wmma: requires RDNA3 (gfx11*) or RDNA4 (gfx12*) wave32 GPU");
    }
    return arch;
}

inline bool is_aligned4(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

// ============================================================================
// High-BW Vectorized B = 1..4 Q4_0 Helpers (RDNA3 & RDNA4 portable HIP)
//   Lean VGPR footprint (<= 64 VGPRs -> high occupancy, 0 LDS!)
// ============================================================================

using u32x4_a4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float gelu_tanh_b1(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

template <bool NonTemporal>
__device__ __forceinline__ void load_q4_pair_36b(
    const unsigned char* __restrict__ p, uint4& v0, uint4& v1, uint32_t& d8) {
    const auto* dw = reinterpret_cast<const uint32_t*>(__builtin_assume_aligned(p, 4));
    if constexpr (NonTemporal) {
        const u32x4_a4 t0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_a4*>(dw));
        const u32x4_a4 t1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4_a4*>(dw + 4));
        v0 = {t0[0], t0[1], t0[2], t0[3]};
        v1 = {t1[0], t1[1], t1[2], t1[3]};
        d8 = __builtin_nontemporal_load(dw + 8);
    } else {
        __builtin_memcpy(&v0, dw, 16);
        __builtin_memcpy(&v1, dw + 4, 16);
        d8 = dw[8];
    }
}

__device__ __forceinline__ float dot_q4_block_f32(
    uint16_t scale_bits, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const float* __restrict__ xp) {
    const float d = __half2float(__ushort_as_half(scale_bits));
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const uint32_t ws[4] = {w0, w1, w2, w3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t qs = ws[j] ^ 0x88888888u;
        float4 lo, hi;
        __builtin_memcpy(&lo, xp + j * 4, 16);
        __builtin_memcpy(&hi, xp + 16 + j * 4, 16);
        s0 = __builtin_fmaf(float(int32_t(qs << 28) >> 28), lo.x, s0);
        s1 = __builtin_fmaf(float(int32_t(qs << 20) >> 28), lo.y, s1);
        s2 = __builtin_fmaf(float(int32_t(qs << 12) >> 28), lo.z, s2);
        s3 = __builtin_fmaf(float(int32_t(qs << 4)  >> 28), lo.w, s3);
        s0 = __builtin_fmaf(float(int32_t(qs << 24) >> 28), hi.x, s0);
        s1 = __builtin_fmaf(float(int32_t(qs << 16) >> 28), hi.y, s1);
        s2 = __builtin_fmaf(float(int32_t(qs << 8)  >> 28), hi.z, s2);
        s3 = __builtin_fmaf(float(int32_t(qs)       >> 28), hi.w, s3);
    }
    return d * ((s0 + s1) + (s2 + s3));
}

__device__ __forceinline__ float dot_q4_pair_f32(
    uint4 v0, uint4 v1, uint32_t d8, const float* __restrict__ xp) {
    const uint16_t sc0 = uint16_t(v0.x);
    const uint32_t w0 = (v0.x >> 16) | (v0.y << 16);
    const uint32_t w1 = (v0.y >> 16) | (v0.z << 16);
    const uint32_t w2 = (v0.z >> 16) | (v0.w << 16);
    const uint32_t w3 = (v0.w >> 16) | (v1.x << 16);
    const float r0 = dot_q4_block_f32(sc0, w0, w1, w2, w3, xp);
    const uint16_t sc1 = uint16_t(v1.x >> 16);
    const float r1 = dot_q4_block_f32(sc1, v1.y, v1.z, v1.w, d8, xp + 32);
    return r0 + r1;
}

// Dual-row dot product reusing each loaded float4 of X across TWO rows simultaneously.
__device__ __forceinline__ void dot_q4_block_dual_f32(
    uint16_t sc_a, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint16_t sc_b, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    const float* __restrict__ xp, float& out_a, float& out_b) {
    const float da = __half2float(__ushort_as_half(sc_a));
    const float db = __half2float(__ushort_as_half(sc_b));
    float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
    float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
    const uint32_t wa[4] = {a0, a1, a2, a3};
    const uint32_t wb[4] = {b0, b1, b2, b3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t qa = wa[j] ^ 0x88888888u;
        const uint32_t qb = wb[j] ^ 0x88888888u;
        float4 lo, hi;
        __builtin_memcpy(&lo, xp + j * 4, 16);
        __builtin_memcpy(&hi, xp + 16 + j * 4, 16);
        sa0 = __builtin_fmaf(float(int32_t(qa << 28) >> 28), lo.x, sa0);
        sa1 = __builtin_fmaf(float(int32_t(qa << 20) >> 28), lo.y, sa1);
        sa2 = __builtin_fmaf(float(int32_t(qa << 12) >> 28), lo.z, sa2);
        sa3 = __builtin_fmaf(float(int32_t(qa << 4)  >> 28), lo.w, sa3);
        sa0 = __builtin_fmaf(float(int32_t(qa << 24) >> 28), hi.x, sa0);
        sa1 = __builtin_fmaf(float(int32_t(qa << 16) >> 28), hi.y, sa1);
        sa2 = __builtin_fmaf(float(int32_t(qa << 8)  >> 28), hi.z, sa2);
        sa3 = __builtin_fmaf(float(int32_t(qa)       >> 28), hi.w, sa3);

        sb0 = __builtin_fmaf(float(int32_t(qb << 28) >> 28), lo.x, sb0);
        sb1 = __builtin_fmaf(float(int32_t(qb << 20) >> 28), lo.y, sb1);
        sb2 = __builtin_fmaf(float(int32_t(qb << 12) >> 28), lo.z, sb2);
        sb3 = __builtin_fmaf(float(int32_t(qb << 4)  >> 28), lo.w, sb3);
        sb0 = __builtin_fmaf(float(int32_t(qb << 24) >> 28), hi.x, sb0);
        sb1 = __builtin_fmaf(float(int32_t(qb << 16) >> 28), hi.y, sb1);
        sb2 = __builtin_fmaf(float(int32_t(qb << 8)  >> 28), hi.z, sb2);
        sb3 = __builtin_fmaf(float(int32_t(qb)       >> 28), hi.w, sb3);
    }
    out_a += da * ((sa0 + sa1) + (sa2 + sa3));
    out_b += db * ((sb0 + sb1) + (sb2 + sb3));
}

__device__ __forceinline__ void dot_q4_pair_dual_f32(
    uint4 av0, uint4 av1, uint32_t ad8,
    uint4 bv0, uint4 bv1, uint32_t bd8,
    const float* __restrict__ xp, float& out_a, float& out_b) {
    dot_q4_block_dual_f32(
        uint16_t(av0.x), (av0.x >> 16) | (av0.y << 16), (av0.y >> 16) | (av0.z << 16),
        (av0.z >> 16) | (av0.w << 16), (av0.w >> 16) | (av1.x << 16),
        uint16_t(bv0.x), (bv0.x >> 16) | (bv0.y << 16), (bv0.y >> 16) | (bv0.z << 16),
        (bv0.z >> 16) | (bv0.w << 16), (bv0.w >> 16) | (bv1.x << 16),
        xp, out_a, out_b);
    dot_q4_block_dual_f32(
        uint16_t(av1.x >> 16), av1.y, av1.z, av1.w, ad8,
        uint16_t(bv1.x >> 16), bv1.y, bv1.z, bv1.w, bd8,
        xp + 32, out_a, out_b);
}

__device__ __forceinline__ float dot_q4_single_unaligned_f32(
    const unsigned char* __restrict__ p, const float* __restrict__ xp) {
    uint16_t sc;
    uint4 qw;
    __builtin_memcpy(&sc, p, 2);
    __builtin_memcpy(&qw, p + 2, 16);
    return dot_q4_block_f32(sc, qw.x, qw.y, qw.z, qw.w, xp);
}

// Multi-batch (BN = 2..4) register-resident Q4_0 block dot product:
// Unpacks each 8-weight group ONCE and FMAs against all BN activation vectors in registers.
template <int BN, bool UseFp16X>
__device__ __forceinline__ void dot_q4_block_bn_f32(
    uint16_t scale_bits, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    const float* __restrict__ x, const _Float16* __restrict__ x_fp16,
    int K, size_t k_off, float acc[BN]) {
    const float d = __half2float(__ushort_as_half(scale_bits));
    float s[BN][2];
    #pragma unroll
    for (int b = 0; b < BN; ++b) { s[b][0] = 0.0f; s[b][1] = 0.0f; }
    const uint32_t ws[4] = {w0, w1, w2, w3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t qs = ws[j] ^ 0x88888888u;
        const float q0 = float(int32_t(qs << 28) >> 28);
        const float q1 = float(int32_t(qs << 20) >> 28);
        const float q2 = float(int32_t(qs << 12) >> 28);
        const float q3 = float(int32_t(qs << 4)  >> 28);
        const float q4 = float(int32_t(qs << 24) >> 28);
        const float q5 = float(int32_t(qs << 16) >> 28);
        const float q6 = float(int32_t(qs << 8)  >> 28);
        const float q7 = float(int32_t(qs)       >> 28);
        #pragma unroll
        for (int b = 0; b < BN; ++b) {
            float4 lo, hi;
            if constexpr (UseFp16X) {
                const _Float16* xp = x_fp16 + size_t(b) * K + k_off;
                _Float16 hlo[4], hhi[4];
                __builtin_memcpy(hlo, xp + j * 4, 8);
                __builtin_memcpy(hhi, xp + 16 + j * 4, 8);
                lo = {float(hlo[0]), float(hlo[1]), float(hlo[2]), float(hlo[3])};
                hi = {float(hhi[0]), float(hhi[1]), float(hhi[2]), float(hhi[3])};
            } else {
                const float* xp = x + size_t(b) * K + k_off;
                __builtin_memcpy(&lo, xp + j * 4, 16);
                __builtin_memcpy(&hi, xp + 16 + j * 4, 16);
            }
            s[b][0] = __builtin_fmaf(q0, lo.x, s[b][0]);
            s[b][1] = __builtin_fmaf(q1, lo.y, s[b][1]);
            s[b][0] = __builtin_fmaf(q2, lo.z, s[b][0]);
            s[b][1] = __builtin_fmaf(q3, lo.w, s[b][1]);
            s[b][0] = __builtin_fmaf(q4, hi.x, s[b][0]);
            s[b][1] = __builtin_fmaf(q5, hi.y, s[b][1]);
            s[b][0] = __builtin_fmaf(q6, hi.z, s[b][0]);
            s[b][1] = __builtin_fmaf(q7, hi.w, s[b][1]);
        }
    }
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        acc[b] = __builtin_fmaf(d, s[b][0] + s[b][1], acc[b]);
    }
}

template <int BN, bool UseFp16X>
__device__ __forceinline__ void dot_q4_pair_bn_f32(
    uint4 v0, uint4 v1, uint32_t d8,
    const float* __restrict__ x, const _Float16* __restrict__ x_fp16,
    int K, size_t k_off, float acc[BN]) {
    const uint16_t sc0 = uint16_t(v0.x);
    const uint32_t w0 = (v0.x >> 16) | (v0.y << 16);
    const uint32_t w1 = (v0.y >> 16) | (v0.z << 16);
    const uint32_t w2 = (v0.z >> 16) | (v0.w << 16);
    const uint32_t w3 = (v0.w >> 16) | (v1.x << 16);
    dot_q4_block_bn_f32<BN, UseFp16X>(sc0, w0, w1, w2, w3, x, x_fp16, K, k_off, acc);
    const uint16_t sc1 = uint16_t(v1.x >> 16);
    dot_q4_block_bn_f32<BN, UseFp16X>(sc1, v1.y, v1.z, v1.w, d8, x, x_fp16, K, k_off + 32, acc);
}

template <int SubWidth>
__device__ __forceinline__ float subwave_sum(float v) {
    #pragma unroll
    for (int off = SubWidth >> 1; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

// 4-block-unrolled uint4 single-row B=1 dot product (2 pairs = 4 Q4_0 blocks in flight).
template <int SubWidth, bool Aligned4, bool NonTemporal>
__device__ __forceinline__ float row_dot_b1_u4(
    const unsigned char* __restrict__ row_ptr, const float* __restrict__ x,
    int blocks, int k_lane) {
    float acc = 0.0f;
    if constexpr (Aligned4) {
        const int pairs = blocks >> 1;
        int p_idx = k_lane;
        for (; p_idx + SubWidth < pairs; p_idx += SubWidth * 2) {
            uint4 a0, a1, b0, b1;
            uint32_t ad8, bd8;
            load_q4_pair_36b<NonTemporal>(row_ptr + size_t(p_idx) * 36, a0, a1, ad8);
            load_q4_pair_36b<NonTemporal>(row_ptr + size_t(p_idx + SubWidth) * 36, b0, b1, bd8);
            acc += dot_q4_pair_f32(a0, a1, ad8, x + size_t(p_idx) * 64);
            acc += dot_q4_pair_f32(b0, b1, bd8, x + size_t(p_idx + SubWidth) * 64);
        }
        if (p_idx < pairs) {
            uint4 a0, a1;
            uint32_t ad8;
            load_q4_pair_36b<NonTemporal>(row_ptr + size_t(p_idx) * 36, a0, a1, ad8);
            acc += dot_q4_pair_f32(a0, a1, ad8, x + size_t(p_idx) * 64);
        }
    } else {
        for (int qb = k_lane; qb < blocks; qb += SubWidth) {
            acc += dot_q4_single_unaligned_f32(row_ptr + size_t(qb) * 18, x + size_t(qb) * 32);
        }
    }
    return subwave_sum<SubWidth>(acc);
}

// Multi-batch BN in {2, 3, 4} register-resident SubWidth=16 dot product (1x weight read, 0 LDS!).
template <int BN, int SubWidth, bool Aligned4, bool NonTemporal, bool UseFp16X = false>
__device__ __forceinline__ void row_dot_bn_u4(
    const unsigned char* __restrict__ row_ptr,
    const float* __restrict__ x, const _Float16* __restrict__ x_fp16,
    int K, int blocks, int k_lane, float out[BN]) {
    float acc[BN];
    #pragma unroll
    for (int b = 0; b < BN; ++b) acc[b] = 0.0f;

    if constexpr (Aligned4) {
        const int pairs = blocks >> 1;
        #pragma unroll 1
        for (int p_idx = k_lane; p_idx < pairs; p_idx += SubWidth) {
            uint4 a0, a1;
            uint32_t ad8;
            load_q4_pair_36b<NonTemporal>(row_ptr + size_t(p_idx) * 36, a0, a1, ad8);
            dot_q4_pair_bn_f32<BN, UseFp16X>(a0, a1, ad8, x, x_fp16, K, size_t(p_idx) * 64, acc);
        }
    } else {
        for (int qb = k_lane; qb < blocks; qb += SubWidth) {
            const unsigned char* p = row_ptr + size_t(qb) * 18;
            uint16_t sc;
            uint4 qw;
            __builtin_memcpy(&sc, p, 2);
            __builtin_memcpy(&qw, p + 2, 16);
            dot_q4_block_bn_f32<BN, UseFp16X>(sc, qw.x, qw.y, qw.z, qw.w, x, x_fp16, K, size_t(qb) * 32, acc);
        }
    }
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        out[b] = subwave_sum<SubWidth>(acc[b]);
    }
}

// 4-block dual-row B=1 dot product (keeps VGPRs <= 64, shares X across 2 rows).
template <int SubWidth, bool Aligned4, bool NonTemporal>
__device__ __forceinline__ void row2_dot_b1_u4(
    const unsigned char* __restrict__ row0_ptr,
    const unsigned char* __restrict__ row1_ptr,
    const float* __restrict__ x, int blocks, int k_lane,
    float& out0, float& out1) {
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (Aligned4) {
        const int pairs = blocks >> 1;
        #pragma unroll 2
        for (int p_idx = k_lane; p_idx < pairs; p_idx += SubWidth) {
            uint4 r0a0, r0a1, r1a0, r1a1;
            uint32_t r0ad8, r1ad8;
            const size_t off_a = size_t(p_idx) * 36;
            load_q4_pair_36b<NonTemporal>(row0_ptr + off_a, r0a0, r0a1, r0ad8);
            load_q4_pair_36b<NonTemporal>(row1_ptr + off_a, r1a0, r1a1, r1ad8);
            dot_q4_pair_dual_f32(r0a0, r0a1, r0ad8, r1a0, r1a1, r1ad8,
                                 x + size_t(p_idx) * 64, acc0, acc1);
        }
    } else {
        for (int qb = k_lane; qb < blocks; qb += SubWidth) {
            const float* xp = x + size_t(qb) * 32;
            acc0 += dot_q4_single_unaligned_f32(row0_ptr + size_t(qb) * 18, xp);
            acc1 += dot_q4_single_unaligned_f32(row1_ptr + size_t(qb) * 18, xp);
        }
    }
    out0 = subwave_sum<SubWidth>(acc0);
    out1 = subwave_sum<SubWidth>(acc1);
}

// ============================================================================
// High-BW B = 1 GEMV / Fused QKV / Fused Gate+Up+GeGLU Kernels
// ============================================================================

__device__ __forceinline__ void dot_q4_block_quad_f32(
    uint16_t s0, uint32_t q00, uint32_t q01, uint32_t q02, uint32_t q03,
    uint16_t s1, uint32_t q10, uint32_t q11, uint32_t q12, uint32_t q13,
    uint16_t s2, uint32_t q20, uint32_t q21, uint32_t q22, uint32_t q23,
    uint16_t s3, uint32_t q30, uint32_t q31, uint32_t q32, uint32_t q33,
    const float* __restrict__ xp,
    float& out0, float& out1, float& out2, float& out3) {
    const uint32_t w0[4] = {q00, q01, q02, q03};
    const uint32_t w1[4] = {q10, q11, q12, q13};
    const uint32_t w2[4] = {q20, q21, q22, q23};
    const uint32_t w3[4] = {q30, q31, q32, q33};
    float a0 = 0.0f, b0 = 0.0f;
    float a1 = 0.0f, b1 = 0.0f;
    float a2 = 0.0f, b2 = 0.0f;
    float a3 = 0.0f, b3 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 lo = *reinterpret_cast<const float4*>(xp + j * 4);
        const float4 hi = *reinterpret_cast<const float4*>(xp + 16 + j * 4);
        auto accum = [&](uint32_t raw_q, float& sa, float& sb) {
            const uint32_t q = raw_q ^ 0x88888888u;
            sa = __builtin_fmaf(float(int32_t(q << 28) >> 28), lo.x, sa);
            sb = __builtin_fmaf(float(int32_t(q << 20) >> 28), lo.y, sb);
            sa = __builtin_fmaf(float(int32_t(q << 12) >> 28), lo.z, sa);
            sb = __builtin_fmaf(float(int32_t(q << 4)  >> 28), lo.w, sb);
            sa = __builtin_fmaf(float(int32_t(q << 24) >> 28), hi.x, sa);
            sb = __builtin_fmaf(float(int32_t(q << 16) >> 28), hi.y, sb);
            sa = __builtin_fmaf(float(int32_t(q << 8)  >> 28), hi.z, sa);
            sb = __builtin_fmaf(float(int32_t(q)       >> 28), hi.w, sb);
        };
        accum(w0[j], a0, b0);
        accum(w1[j], a1, b1);
        accum(w2[j], a2, b2);
        accum(w3[j], a3, b3);
    }
    out0 += __half2float(__ushort_as_half(s0)) * (a0 + b0);
    out1 += __half2float(__ushort_as_half(s1)) * (a1 + b1);
    out2 += __half2float(__ushort_as_half(s2)) * (a2 + b2);
    out3 += __half2float(__ushort_as_half(s3)) * (a3 + b3);
}

template <bool Aligned4>
__global__ __launch_bounds__(128)
void q4_gemv_b1_u4_quadrow_kernel(const unsigned char* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  int M, int K) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row0 = int(blockIdx.x) * 16 + wave * 4;
    if (row0 >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    if constexpr (Aligned4) {
        if (__builtin_expect(row0 + 3 < M, 1)) {
            const unsigned char* p0 = w + size_t(row0) * row_bytes;
            const unsigned char* p1 = p0 + row_bytes;
            const unsigned char* p2 = p1 + row_bytes;
            const unsigned char* p3 = p2 + row_bytes;
            const int pairs = blocks >> 1;
            const int num_chunks = (pairs + 31) >> 5;
            const int chunk_shift = (num_chunks > 1) ? (int(blockIdx.x) % num_chunks) : 0;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int c = 0; c < num_chunks; ++c) {
                int chunk = c + chunk_shift;
                if (chunk >= num_chunks) chunk -= num_chunks;
                const int p_idx = (chunk << 5) + lane;
                if (p_idx >= pairs) continue;
                const size_t off = size_t(p_idx) * 36;
                uint4 a0, b0, a1, b1, a2, b2, a3, b3;
                uint32_t d0, d1, d2, d3;
                load_q4_pair_36b<false>(p0 + off, a0, b0, d0);
                load_q4_pair_36b<false>(p1 + off, a1, b1, d1);
                load_q4_pair_36b<false>(p2 + off, a2, b2, d2);
                load_q4_pair_36b<false>(p3 + off, a3, b3, d3);
                const float* xp = x + size_t(p_idx) * 64;
                dot_q4_block_quad_f32(
                    uint16_t(a0.x), (a0.x >> 16) | (a0.y << 16), (a0.y >> 16) | (a0.z << 16), (a0.z >> 16) | (a0.w << 16), (a0.w >> 16) | (b0.x << 16),
                    uint16_t(a1.x), (a1.x >> 16) | (a1.y << 16), (a1.y >> 16) | (a1.z << 16), (a1.z >> 16) | (a1.w << 16), (a1.w >> 16) | (b1.x << 16),
                    uint16_t(a2.x), (a2.x >> 16) | (a2.y << 16), (a2.y >> 16) | (a2.z << 16), (a2.z >> 16) | (a2.w << 16), (a2.w >> 16) | (b2.x << 16),
                    uint16_t(a3.x), (a3.x >> 16) | (a3.y << 16), (a3.y >> 16) | (a3.z << 16), (a3.z >> 16) | (a3.w << 16), (a3.w >> 16) | (b3.x << 16),
                    xp, acc0, acc1, acc2, acc3);
                dot_q4_block_quad_f32(
                    uint16_t(b0.x >> 16), b0.y, b0.z, b0.w, d0,
                    uint16_t(b1.x >> 16), b1.y, b1.z, b1.w, d1,
                    uint16_t(b2.x >> 16), b2.y, b2.z, b2.w, d2,
                    uint16_t(b3.x >> 16), b3.y, b3.z, b3.w, d3,
                    xp + 32, acc0, acc1, acc2, acc3);
            }
            acc0 = subwave_sum<32>(acc0);
            acc1 = subwave_sum<32>(acc1);
            acc2 = subwave_sum<32>(acc2);
            acc3 = subwave_sum<32>(acc3);
            if (lane == 0) {
                y[row0 + 0] = acc0;
                y[row0 + 1] = acc1;
                y[row0 + 2] = acc2;
                y[row0 + 3] = acc3;
            }
            return;
        }
    }
    for (int r = row0; r < min(row0 + 4, M); ++r) {
        const float v = row_dot_b1_u4<32, Aligned4, false>(
            w + size_t(r) * row_bytes, x, blocks, lane);
        if (lane == 0) y[r] = v;
    }
}

template <int SubWidth, bool Aligned4>
__global__ __launch_bounds__(128)
void q4_gemv_b1_u4_kernel(const unsigned char* __restrict__ w,
                          const float* __restrict__ x,
                          float* __restrict__ y,
                          int M, int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 4 * kSubPerWave;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(blockIdx.x) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const float v = row_dot_b1_u4<SubWidth, Aligned4, false>(
        w + size_t(row) * row_bytes, x, blocks, k_lane);
    if (k_lane == 0) y[row] = v;
}

struct QkvDescB1 {
    const unsigned char* weights[3]{};
    float* output[3]{};
    int rows[3]{};
    uint32_t tile_ends[3]{};
    int count = 0;
};

template <int SubWidth, bool Aligned4>
__global__ __launch_bounds__(128)
void q4_qkv_b1_u4_kernel(QkvDescB1 desc, const float* __restrict__ x, int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 4 * kSubPerWave;
    const uint32_t tile = blockIdx.x;
    int p = 0;
    uint32_t local_tile = tile;
    if (tile >= desc.tile_ends[0]) {
        if (desc.count > 2 && tile >= desc.tile_ends[1]) {
            p = 2;
            local_tile = tile - desc.tile_ends[1];
        } else {
            p = 1;
            local_tile = tile - desc.tile_ends[0];
        }
    }
    const int M = desc.rows[p];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(local_tile) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const float v = row_dot_b1_u4<SubWidth, Aligned4, false>(
        desc.weights[p] + size_t(row) * row_bytes, x, blocks, k_lane);
    if (k_lane == 0) desc.output[p][row] = v;
}

template <int SubWidth, bool Aligned4>
__global__ __launch_bounds__(128)
void q4_gate_up_gelu_b1_u4_kernel(const unsigned char* __restrict__ w_gate,
                                  const unsigned char* __restrict__ w_up,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  _Float16* __restrict__ out_fp16,
                                  int M, int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 4 * kSubPerWave;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(blockIdx.x) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const float g = row_dot_b1_u4<SubWidth, Aligned4, false>(
        w_gate + size_t(row) * row_bytes, x, blocks, k_lane);
    const float u = row_dot_b1_u4<SubWidth, Aligned4, false>(
        w_up + size_t(row) * row_bytes, x, blocks, k_lane);
    if (k_lane == 0) {
        const float v = gelu_tanh_b1(g) * u;
        if (y) y[row] = v;
        if (out_fp16) out_fp16[row] = _Float16(v);
    }
}

// ============================================================================
// Register-Resident B = 2..4 GEMV / QKV / Gate+Up+GeGLU (SubWidth=16, 0 LDS!)
//   64 threads/CTA (4 rows/CTA -> 256 CTAs for M=1024, saturating all 96 CUs!)
// ============================================================================

template <int BN, int SubWidth, bool Aligned4, bool UseFp16X>
__global__ __launch_bounds__(64)
void q4_gemv_bn_u4_kernel(const unsigned char* __restrict__ w,
                          const float* __restrict__ x,
                          const _Float16* __restrict__ x_fp16,
                          float* __restrict__ y,
                          int M, int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 2 * kSubPerWave; // 64 threads = 2 waves -> 4 rows/CTA
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(blockIdx.x) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    float out[BN];
    row_dot_bn_u4<BN, SubWidth, Aligned4, false, UseFp16X>(
        w + size_t(row) * row_bytes, x, x_fp16, K, blocks, k_lane, out);
    if (k_lane == 0) {
        #pragma unroll
        for (int b = 0; b < BN; ++b) {
            y[size_t(b) * M + row] = out[b];
        }
    }
}

template <int BN, int SubWidth, bool Aligned4, bool UseFp16X>
__global__ __launch_bounds__(64)
void q4_qkv_bn_u4_kernel(QkvDescB1 desc,
                         const float* __restrict__ x,
                         const _Float16* __restrict__ x_fp16,
                         int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 2 * kSubPerWave;
    const uint32_t tile = blockIdx.x;
    int p = 0;
    uint32_t local_tile = tile;
    if (tile >= desc.tile_ends[0]) {
        if (desc.count > 2 && tile >= desc.tile_ends[1]) {
            p = 2;
            local_tile = tile - desc.tile_ends[1];
        } else {
            p = 1;
            local_tile = tile - desc.tile_ends[0];
        }
    }
    const int M = desc.rows[p];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(local_tile) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    float out[BN];
    row_dot_bn_u4<BN, SubWidth, Aligned4, false, UseFp16X>(
        desc.weights[p] + size_t(row) * row_bytes, x, x_fp16, K, blocks, k_lane, out);
    if (k_lane == 0) {
        #pragma unroll
        for (int b = 0; b < BN; ++b) {
            desc.output[p][size_t(b) * M + row] = out[b];
        }
    }
}

template <int BN, int SubWidth, bool Aligned4, bool UseFp16X>
__global__ __launch_bounds__(64)
void q4_gate_up_gelu_bn_u4_kernel(const unsigned char* __restrict__ w_gate,
                                  const unsigned char* __restrict__ w_up,
                                  const float* __restrict__ x,
                                  const _Float16* __restrict__ x_fp16,
                                  float* __restrict__ y,
                                  _Float16* __restrict__ out_fp16,
                                  int M, int K) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 2 * kSubPerWave;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int row = int(blockIdx.x) * kRowsPerCTA + wave * kSubPerWave + sub;
    if (row >= M) return;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    float g[BN], u[BN];
    row_dot_bn_u4<BN, SubWidth, Aligned4, false, UseFp16X>(
        w_gate + size_t(row) * row_bytes, x, x_fp16, K, blocks, k_lane, g);
    row_dot_bn_u4<BN, SubWidth, Aligned4, false, UseFp16X>(
        w_up + size_t(row) * row_bytes, x, x_fp16, K, blocks, k_lane, u);
    if (k_lane == 0) {
        #pragma unroll
        for (int b = 0; b < BN; ++b) {
            const float v = gelu_tanh_b1(g[b]) * u[b];
            const size_t out_idx = size_t(b) * M + row;
            if (y) y[out_idx] = v;
            if (out_fp16) out_fp16[out_idx] = _Float16(v);
        }
    }
}

// ============================================================================
// Fused Q4_0 LM Head + Argmax + Online Log-Sum-Exp MaxProb (B=1)
// ============================================================================

struct alignas(16) LmPartial31B {
    float max_v;
    int32_t best_id;
    float sum_exp;
    uint32_t bad;
};

struct alignas(16) LmArgmaxPartialLocal31B {
    float max_v;
    int32_t best_id;
    uint32_t bad;
    uint32_t pad;
};
static_assert(sizeof(LmArgmaxPartialLocal31B) == sizeof(arch_gfx11::LmArgmaxPartial31B));
static_assert(sizeof(LmArgmaxPartialLocal31B) == sizeof(arch_gfx12::LmArgmaxPartial31B));

struct alignas(16) LmTop2Partial31B {
    float v0;
    int32_t i0;
    float v1;
    int32_t i1;
    float sum_exp;
    uint32_t bad;
    uint32_t pad[2];
};
static_assert(sizeof(LmTop2Partial31B) == 32);

// Exact binary layout matching g4::gpu::Top2Prob31B.
struct alignas(16) Top2ProbOut31B {
    int32_t id0;
    float prob0;
    int32_t id1;
    float prob1;
    uint32_t bad;
    uint32_t pad[3];
};
static_assert(sizeof(Top2ProbOut31B) == 32);

constexpr int kLmHeadMaxBlocks = 1024;

__device__ __forceinline__ void lse_combine(
    float& mv, int32_t& bi, float& se, uint32_t& bad,
    float omv, int32_t obi, float ose, uint32_t obad, bool compute_prob) {
    bad |= obad;
    if (obi < 0) return;
    if (bi < 0) {
        mv = omv;
        bi = obi;
        se = ose;
        return;
    }
    const bool other_better = (omv > mv) || (omv == mv && obi < bi);
    if (compute_prob) {
        if (other_better) {
            const float diff = mv - omv;
            se = (diff > -24.0f ? se * __expf(diff) : 0.0f) + ose;
            mv = omv;
            bi = obi;
        } else {
            const float diff = omv - mv;
            if (diff > -24.0f) {
                se += ose * __expf(diff);
            }
        }
    } else if (other_better) {
        mv = omv;
        bi = obi;
    }
}

template <int SubWidth, bool Aligned4, bool NonTemporal, bool ComputeProb>
__global__ __launch_bounds__(128)
void q4_lm_head_argmax_stage1_kernel(const unsigned char* __restrict__ w_embd,
                                     const float* __restrict__ x,
                                     int vocab, int K,
                                     float softcap,
                                     float* __restrict__ out_logits,
                                     LmPartial31B* __restrict__ partials) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 4 * kSubPerWave * 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    float sum_exp = 0.0f;
    uint32_t bad = 0u;

    auto absorb = [&](int row_id, float raw) {
        if (__builtin_expect(!__builtin_isfinite(raw), 0)) {
            bad = 1u;
            if (out_logits) out_logits[row_id] = raw;
            return;
        }
        const float val = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
        if (out_logits) out_logits[row_id] = val;
        if (__builtin_expect(best_i < 0, 0)) {
            best_v = val;
            best_i = row_id;
            sum_exp = 1.0f;
            return;
        }
        if (val > best_v || (val == best_v && row_id < best_i)) {
            if constexpr (ComputeProb) {
                const float diff = best_v - val;
                sum_exp = (diff > -24.0f ? sum_exp * __expf(diff) : 0.0f) + 1.0f;
            }
            best_v = val;
            best_i = row_id;
        } else if constexpr (ComputeProb) {
            const float diff = val - best_v;
            if (diff > -24.0f) {
                sum_exp += __expf(diff);
            }
        }
    };

    const int stride_rows = int(gridDim.x) * kRowsPerCTA;
    const int sub_row_off = (wave * kSubPerWave + sub) * 2;
    for (int base_row = int(blockIdx.x) * kRowsPerCTA + sub_row_off;
         base_row < vocab; base_row += stride_rows) {
        if (__builtin_expect(base_row + 1 < vocab, 1)) {
            float v0, v1;
            row2_dot_b1_u4<SubWidth, Aligned4, NonTemporal>(
                w_embd + size_t(base_row) * row_bytes,
                w_embd + size_t(base_row + 1) * row_bytes,
                x, blocks, k_lane, v0, v1);
            if (k_lane == 0) {
                absorb(base_row, v0);
                absorb(base_row + 1, v1);
            }
        } else {
            const float v0 = row_dot_b1_u4<SubWidth, Aligned4, NonTemporal>(
                w_embd + size_t(base_row) * row_bytes, x, blocks, k_lane);
            if (k_lane == 0) {
                absorb(base_row, v0);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        const float ose = __shfl_xor(sum_exp, off, 32);
        const uint32_t ob = __shfl_xor(bad, off, 32);
        lse_combine(best_v, best_i, sum_exp, bad, ov, oi, ose, ob, ComputeProb);
    }

    __shared__ LmPartial31B s_w[4];
    if (lane == 0) {
        s_w[wave] = LmPartial31B{best_v, best_i, sum_exp, bad};
    }
    __syncthreads();

    if (wave == 0) {
        if (lane < 4) {
            const LmPartial31B p = s_w[lane];
            best_v = p.max_v;
            best_i = p.best_id;
            sum_exp = p.sum_exp;
            bad = p.bad;
        } else {
            best_v = -INFINITY;
            best_i = -1;
            sum_exp = 0.0f;
            bad = 0u;
        }
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const float ose = __shfl_xor(sum_exp, off, 32);
            const uint32_t ob = __shfl_xor(bad, off, 32);
            lse_combine(best_v, best_i, sum_exp, bad, ov, oi, ose, ob, ComputeProb);
        }
        if (lane == 0) {
            partials[blockIdx.x] = LmPartial31B{best_v, best_i, sum_exp, bad};
        }
    }
}

template <bool ComputeProb>
__global__ __launch_bounds__(256)
void q4_lm_head_argmax_stage2_kernel(const LmPartial31B* __restrict__ partials,
                                     int num_partials,
                                     int32_t* __restrict__ out_id,
                                     float* __restrict__ out_max_logit,
                                     float* __restrict__ out_max_prob) {
    const int tid = threadIdx.x;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    float sum_exp = 0.0f;
    uint32_t bad = 0u;

    for (int i = tid; i < num_partials; i += 256) {
        const LmPartial31B p = partials[i];
        lse_combine(best_v, best_i, sum_exp, bad, p.max_v, p.best_id, p.sum_exp, p.bad, ComputeProb);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        const float ose = __shfl_xor(sum_exp, off, 32);
        const uint32_t ob = __shfl_xor(bad, off, 32);
        lse_combine(best_v, best_i, sum_exp, bad, ov, oi, ose, ob, ComputeProb);
    }

    __shared__ LmPartial31B s_w[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        s_w[wave] = LmPartial31B{best_v, best_i, sum_exp, bad};
    }
    __syncthreads();

    if (wave == 0) {
        if (lane < 8) {
            const LmPartial31B p = s_w[lane];
            best_v = p.max_v;
            best_i = p.best_id;
            sum_exp = p.sum_exp;
            bad = p.bad;
        } else {
            best_v = -INFINITY;
            best_i = -1;
            sum_exp = 0.0f;
            bad = 0u;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const float ose = __shfl_xor(sum_exp, off, 32);
            const uint32_t ob = __shfl_xor(bad, off, 32);
            lse_combine(best_v, best_i, sum_exp, bad, ov, oi, ose, ob, ComputeProb);
        }
        if (lane == 0) {
            if (bad || best_i < 0) {
                out_id[0] = -1;
                if (out_max_logit) out_max_logit[0] = NAN;
                if (out_max_prob) out_max_prob[0] = NAN;
            } else {
                out_id[0] = best_i;
                if (out_max_logit) out_max_logit[0] = best_v;
                if (out_max_prob) {
                    if constexpr (ComputeProb) {
                        out_max_prob[0] = (sum_exp > 0.0f && __builtin_isfinite(sum_exp))
                                              ? (1.0f / sum_exp)
                                              : 0.0f;
                    } else {
                        out_max_prob[0] = 1.0f;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Batched Fused Verify LM Head + Softcap + Tie-Safe Argmax (B = 2..4 GEMV & Stage 2)
// ============================================================================

template <int BN, int SubWidth, bool Aligned4, bool NonTemporal>
__global__ __launch_bounds__(128)
void q4_verify_lm_head_argmax_bn_stage1_kernel(
    const unsigned char* __restrict__ w_embd,
    const float* __restrict__ x,
    int vocab, int K,
    float softcap,
    LmArgmaxPartialLocal31B* __restrict__ partials) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = 4 * kSubPerWave;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;

    float best_v[BN];
    int32_t best_i[BN];
    uint32_t bad[BN];
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = -1;
        bad[b] = 0u;
    }

    const int stride_rows = int(gridDim.x) * kRowsPerCTA;
    const int row_off = wave * kSubPerWave + sub;
    for (int row = int(blockIdx.x) * kRowsPerCTA + row_off; row < vocab; row += stride_rows) {
        float vals[BN];
        row_dot_bn_u4<BN, SubWidth, Aligned4, NonTemporal, false>(
            w_embd + size_t(row) * row_bytes, x, nullptr, K, blocks, k_lane, vals);
        if (k_lane == 0) {
            #pragma unroll
            for (int b = 0; b < BN; ++b) {
                const float raw = vals[b];
                if (__builtin_expect(!__builtin_isfinite(raw), 0)) {
                    bad[b] = 1u;
                } else {
                    const float val = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
                    if (best_i[b] < 0 || val > best_v[b] || (val == best_v[b] && row < best_i[b])) {
                        best_v[b] = val;
                        best_i[b] = row;
                    }
                }
            }
        }
    }

    __shared__ LmArgmaxPartialLocal31B s_w[4][BN];
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        float bv = best_v[b];
        int32_t bi = best_i[b];
        uint32_t bd = bad[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            const uint32_t ob = __shfl_xor(bd, off, 32);
            bd |= ob;
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_w[wave][b] = LmArgmaxPartialLocal31B{bv, bi, bd, 0u};
        }
    }
    __syncthreads();

    if (tid < BN) {
        LmArgmaxPartialLocal31B acc = s_w[0][tid];
        #pragma unroll
        for (int wv = 1; wv < 4; ++wv) {
            const LmArgmaxPartialLocal31B o = s_w[wv][tid];
            acc.bad |= o.bad;
            if (o.best_id >= 0 &&
                (acc.best_id < 0 || o.max_v > acc.max_v ||
                 (o.max_v == acc.max_v && o.best_id < acc.best_id))) {
                acc.max_v = o.max_v;
                acc.best_id = o.best_id;
            }
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = acc;
    }
}

// ============================================================================
// 24-Bit FP32-Exact Dual-Issue (v_dual_fmac_f32 + s_load_b128) Q4_0 Helpers
//   - Hoisted AMDGPU constant addrspace(4) pointer + 32-bit offsets -> s_load_b128
//     via Scalar L0 K$ (0 VGPRs for X, 32x less L0 vector cache traffic).
//   - Skewed (2p, 2p+1) / (gate, up) VOPD pairing -> ~100% v_dual_fmac_f32 on
//     BOTH RDNA3 (gfx1100) & RDNA4 (gfx1201) with 0 VGPR/SGPR spills.
// ============================================================================

using f32x4_a4_31b = float __attribute__((ext_vector_type(4), aligned(4)));
using f32_const_ptr_31b = const __attribute__((address_space(4))) float*;
using f32x4_const_ptr_31b = const __attribute__((address_space(4))) f32x4_a4_31b*;

__device__ __forceinline__ f32_const_ptr_31b make_uniform_const_ptr_31b(const float* p) {
    const uint64_t addr = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32));
    return reinterpret_cast<f32_const_ptr_31b>((uint64_t(hi) << 32) | uint64_t(lo));
}

__device__ __forceinline__ void flag_status_31b(uint32_t bits, uint32_t* status) {
    if (status && bits) atomicOr(status, bits);
}

__device__ __forceinline__ void decode_q4_from_lds_31b(
    const uint32_t* p_dw, int blk_in_pair, uint16_t& sc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3) {
    if (blk_in_pair == 0) {
        const uint32_t d0 = p_dw[0];
        const uint32_t d1 = p_dw[1];
        const uint32_t d2 = p_dw[2];
        const uint32_t d3 = p_dw[3];
        const uint32_t d4 = p_dw[4];
        sc = uint16_t(d0);
        w0 = (d0 >> 16) | (d1 << 16);
        w1 = (d1 >> 16) | (d2 << 16);
        w2 = (d2 >> 16) | (d3 << 16);
        w3 = (d3 >> 16) | (d4 << 16);
    } else {
        sc = uint16_t(p_dw[4] >> 16);
        w0 = p_dw[5];
        w1 = p_dw[6];
        w2 = p_dw[7];
        w3 = p_dw[8];
    }
}

template <int ChunkB, bool FixedB>
__device__ __forceinline__ void fma4_skewed_dual_31b(
    float q0, float q1, float q2, float q3,
    const f32x4_a4_31b xv[ChunkB], int rem_b, float* s, float& s_odd) {
    constexpr int Pairs = ChunkB / 2;
    #pragma unroll
    for (int p = 0; p < Pairs; ++p) {
        const int b0 = 2 * p;
        const int b1 = 2 * p + 1;
        s[b0] = __builtin_fmaf(xv[b0][0], q0, s[b0]);
        s[b1] = __builtin_fmaf(xv[b1][1], q1, s[b1]);
    }
    #pragma unroll
    for (int p = 0; p < Pairs; ++p) {
        const int b0 = 2 * p;
        const int b1 = 2 * p + 1;
        s[b0] = __builtin_fmaf(xv[b0][1], q1, s[b0]);
        s[b1] = __builtin_fmaf(xv[b1][0], q0, s[b1]);
    }
    #pragma unroll
    for (int p = 0; p < Pairs; ++p) {
        const int b0 = 2 * p;
        const int b1 = 2 * p + 1;
        s[b0] = __builtin_fmaf(xv[b0][2], q2, s[b0]);
        s[b1] = __builtin_fmaf(xv[b1][3], q3, s[b1]);
    }
    #pragma unroll
    for (int p = 0; p < Pairs; ++p) {
        const int b0 = 2 * p;
        const int b1 = 2 * p + 1;
        s[b0] = __builtin_fmaf(xv[b0][3], q3, s[b0]);
        s[b1] = __builtin_fmaf(xv[b1][2], q2, s[b1]);
    }
    if constexpr ((ChunkB & 1) != 0) {
        constexpr int last = ChunkB - 1;
        if (FixedB || last < rem_b) {
            s[last] = __builtin_fmaf(xv[last][0], q0, s[last]);
            s_odd   = __builtin_fmaf(xv[last][1], q1, s_odd);
            s[last] = __builtin_fmaf(xv[last][2], q2, s[last]);
            s_odd   = __builtin_fmaf(xv[last][3], q3, s_odd);
        }
    }
}

template <int MaxB, bool FixedB, int ChunkB = 8>
__device__ __forceinline__ void dot_q4_block_dual_f32_31b(
    uint16_t scale_bits, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    f32_const_ptr_31b x_c, uint32_t K, int B, uint32_t k_off, float acc[MaxB]) {
    const float d = __half2float(__ushort_as_half(scale_bits));
    const uint32_t qs[4] = {
        w0 ^ 0x88888888u, w1 ^ 0x88888888u, w2 ^ 0x88888888u, w3 ^ 0x88888888u
    };

    auto run_chunk = [&](auto chunk_tag, auto fixed_tag, f32_const_ptr_31b xc_base,
                         int rem_b, float* acc_sub) {
        constexpr int CB = decltype(chunk_tag)::value;
        constexpr bool FB = decltype(fixed_tag)::value;
        float s[CB];
        #pragma unroll
        for (int b = 0; b < CB; ++b) s[b] = 0.0f;
        float s_odd = 0.0f;

        #pragma unroll 1
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t q = qs[j];
            const uint32_t x_lo_off = k_off + (j << 2);
            {
                f32x4_a4_31b xv[CB];
                #pragma unroll
                for (int b = 0; b < CB; ++b) {
                    if (FB || b < rem_b) {
                        xv[b] = *reinterpret_cast<f32x4_const_ptr_31b>(
                            xc_base + (static_cast<uint32_t>(b) * K + x_lo_off));
                    } else {
                        xv[b] = f32x4_a4_31b{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
                const float q0 = float(int32_t(q << 28) >> 28);
                const float q1 = float(int32_t(q << 20) >> 28);
                const float q2 = float(int32_t(q << 12) >> 28);
                const float q3 = float(int32_t(q << 4)  >> 28);
                __builtin_amdgcn_sched_barrier(0);
                fma4_skewed_dual_31b<CB, FB>(q0, q1, q2, q3, xv, rem_b, s, s_odd);
                __builtin_amdgcn_sched_barrier(0);
            }
            {
                f32x4_a4_31b xv[CB];
                #pragma unroll
                for (int b = 0; b < CB; ++b) {
                    if (FB || b < rem_b) {
                        xv[b] = *reinterpret_cast<f32x4_const_ptr_31b>(
                            xc_base + (static_cast<uint32_t>(b) * K + x_lo_off + 16u));
                    } else {
                        xv[b] = f32x4_a4_31b{0.0f, 0.0f, 0.0f, 0.0f};
                    }
                }
                const float q4 = float(int32_t(q << 24) >> 28);
                const float q5 = float(int32_t(q << 16) >> 28);
                const float q6 = float(int32_t(q << 8)  >> 28);
                const float q7 = float(int32_t(q)       >> 28);
                __builtin_amdgcn_sched_barrier(0);
                fma4_skewed_dual_31b<CB, FB>(q4, q5, q6, q7, xv, rem_b, s, s_odd);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if constexpr ((CB & 1) != 0) {
            if (FB || (CB - 1) < rem_b) s[CB - 1] += s_odd;
        }
        #pragma unroll
        for (int b = 0; b < CB; ++b) {
            if (FB || b < rem_b) acc_sub[b] = __builtin_fmaf(d, s[b], acc_sub[b]);
        }
    };

    if constexpr (MaxB <= ChunkB) {
        run_chunk(std::integral_constant<int, MaxB>{}, std::bool_constant<FixedB>{}, x_c, B, acc);
    } else if constexpr (FixedB) {
        if constexpr (MaxB <= 2 * ChunkB) {
            run_chunk(std::integral_constant<int, ChunkB>{}, std::true_type{}, x_c, ChunkB, acc);
            __builtin_amdgcn_sched_barrier(0);
            run_chunk(std::integral_constant<int, MaxB - ChunkB>{}, std::true_type{},
                      x_c + size_t(ChunkB) * size_t(K), MaxB - ChunkB, acc + ChunkB);
        } else {
            static_assert(MaxB == 16 && ChunkB == 4, "Unsupported MaxB/ChunkB split");
            run_chunk(std::integral_constant<int, 4>{}, std::true_type{}, x_c, 4, acc);
            __builtin_amdgcn_sched_barrier(0);
            run_chunk(std::integral_constant<int, 4>{}, std::true_type{},
                      x_c + size_t(4) * size_t(K), 4, acc + 4);
            __builtin_amdgcn_sched_barrier(0);
            run_chunk(std::integral_constant<int, 4>{}, std::true_type{},
                      x_c + size_t(8) * size_t(K), 4, acc + 8);
            __builtin_amdgcn_sched_barrier(0);
            run_chunk(std::integral_constant<int, 4>{}, std::true_type{},
                      x_c + size_t(12) * size_t(K), 4, acc + 12);
        }
    } else {
        #pragma unroll 1
        for (int cb = 0; cb < MaxB; cb += ChunkB) {
            if (cb < B) {
                run_chunk(std::integral_constant<int, ChunkB>{}, std::false_type{},
                          x_c + size_t(cb) * size_t(K), B - cb, acc + cb);
            }
        }
    }
}

template <int MaxB, bool FixedB>
__device__ __forceinline__ void dot_q4_block_gu_dual_f32_31b(
    uint16_t sc_g, uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3,
    uint16_t sc_u, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    f32_const_ptr_31b x_c, uint32_t K, int B, uint32_t k_off,
    float acc_g[MaxB], float acc_u[MaxB]) {
    constexpr int kChunk = (MaxB <= 6) ? MaxB : 4;
    dot_q4_block_dual_f32_31b<MaxB, FixedB, kChunk>(sc_g, g0, g1, g2, g3, x_c, K, B, k_off, acc_g);
    __builtin_amdgcn_sched_barrier(0);
    dot_q4_block_dual_f32_31b<MaxB, FixedB, kChunk>(sc_u, u0, u1, u2, u3, x_c, K, B, k_off, acc_u);
}

// ============================================================================
// Pipelined Dual-Issue 24-Bit FP32 Verify GEMM / QKV / Gate+Up+GeGLU (B = 3..8)
//   - 32 rows/CTA, KWaves in {4, 8} along K, coalesced 16B uint4 register prefetch
//     into bank-free s_w[32][kLdsStride] (4.74 / 9.34 KiB LDS) + union s_red.
//   - ExactTile=true removes tail code for K%512==0 (TB=16) and K%256==0 (TB=8),
//     keeping VGPR<=48 & SGPR<=96 for full RDNA3/4 occupancy with 0 spills!
// ============================================================================

template <int MaxB, bool FixedB, int KWaves, int TileBlocks, bool Aligned4, bool ExactTile>
__global__ __launch_bounds__(KWaves * 32)
void q4_verify_gemm_dual_f32_31b_kernel(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, int B,
    uint32_t* __restrict__ status) {
    constexpr int kThreads = KWaves * 32;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kTotalU4 = 32 * kU4PerRow;
    constexpr int kRegs = (kTotalU4 + kThreads - 1) / kThreads;
    constexpr int kBlksPerWave = TileBlocks / KWaves;

    __shared__ union {
        uint32_t s_w[Aligned4 ? 32 : 1][Aligned4 ? kLdsStride : 1];
        float s_red[KWaves][32][MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int m0 = int(blockIdx.x) * 32;
    const int wr = m0 + lane;
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18u;

    float acc[MaxB];
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const f32_const_ptr_31b x_c = make_uniform_const_ptr_31b(x);
    const uint32_t Ku = static_cast<uint32_t>(K);

    if constexpr (Aligned4) {
        const int num_full_tiles = blocks / TileBlocks;
        const int rem_blocks = blocks - num_full_tiles * TileBlocks;

        uint32_t load_off[kRegs];
        uint16_t lds_off[kRegs];
        uint8_t load_row[kRegs];
        #pragma unroll
        for (int i = 0; i < kRegs; ++i) {
            const int idx = tid + i * kThreads;
            if (idx < kTotalU4) {
                const int r = idx / kU4PerRow;
                const int u4 = idx - r * kU4PerRow;
                load_row[i] = static_cast<uint8_t>(r);
                load_off[i] = static_cast<uint32_t>(r) * static_cast<uint32_t>(row_bytes) +
                              static_cast<uint32_t>(u4 * 16);
                lds_off[i] = static_cast<uint16_t>(r * kLdsStride + u4 * 4);
            } else {
                load_row[i] = 255;
                load_off[i] = 0u;
                lds_off[i] = 0u;
            }
        }

        uint32_t* sw_flat = &smem.s_w[0][0];
        const uint32_t* row_dw = &smem.s_w[lane][0];
        const unsigned char* base_m = w + size_t(m0) * row_bytes;
        const bool full32 = (m0 + 32 <= M);

        auto load_regs = [&](int tile_idx, uint4 regs[kRegs]) {
            const unsigned char* wp = base_m + size_t(tile_idx) * size_t(TileBlocks * 18);
            if (__builtin_expect(full32, 1)) {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    if (tid + i * kThreads < kTotalU4) {
                        __builtin_memcpy(&regs[i], __builtin_assume_aligned(wp + load_off[i], 4), 16);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    uint4 v{0u, 0u, 0u, 0u};
                    if (tid + i * kThreads < kTotalU4 && m0 + int(load_row[i]) < M) {
                        __builtin_memcpy(&v, __builtin_assume_aligned(wp + load_off[i], 4), 16);
                    }
                    regs[i] = v;
                }
            }
        };
        auto store_lds = [&](const uint4 regs[kRegs]) {
            #pragma unroll
            for (int i = 0; i < kRegs; ++i) {
                if (tid + i * kThreads < kTotalU4) {
                    uint32_t* dst = sw_flat + lds_off[i];
                    dst[0] = regs[i].x; dst[1] = regs[i].y; dst[2] = regs[i].z; dst[3] = regs[i].w;
                }
            }
        };

        if (num_full_tiles > 0) {
            int cur_tile = int(blockIdx.x) % num_full_tiles;
            uint4 w_regs[kRegs];
            load_regs(cur_tile, w_regs);
            store_lds(w_regs);
            __syncthreads();

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                if (has_next) load_regs(next_tile, w_regs);

                const int blk0 = wave * kBlksPerWave;
                const uint32_t tile_k0 = static_cast<uint32_t>(cur_tile * TileBlocks) * 32u;
                #pragma unroll 1
                for (int ib = 0; ib < kBlksPerWave; ++ib) {
                    const int blk = blk0 + ib;
                    uint16_t sc; uint32_t w0, w1, w2, w3;
                    decode_q4_from_lds_31b(row_dw + (blk >> 1) * 9, blk & 1, sc, w0, w1, w2, w3);
                    dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                        sc, w0, w1, w2, w3, x_c, Ku, B, tile_k0 + static_cast<uint32_t>(blk) * 32u, acc);
                }
                if (has_next) {
                    __syncthreads();
                    store_lds(w_regs);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if constexpr (!ExactTile) {
            const int blk_start = num_full_tiles * TileBlocks;
            if (__builtin_expect(rem_blocks > 0, 0) && wr < M) {
                const unsigned char* row_base = w + size_t(wr) * row_bytes;
                for (int qb = wave; qb < rem_blocks; qb += KWaves) {
                    const unsigned char* p = row_base + size_t(blk_start + qb) * 18u;
                    uint16_t sc; uint4 qw;
                    __builtin_memcpy(&sc, p, 2);
                    __builtin_memcpy(&qw, p + 2, 16);
                    dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                        sc, qw.x, qw.y, qw.z, qw.w, x_c, Ku, B,
                        static_cast<uint32_t>(blk_start + qb) * 32u, acc);
                }
            }
        }
    } else if (wr < M) {
        const unsigned char* row_base = w + size_t(wr) * row_bytes;
        #pragma unroll 1
        for (int qb = wave; qb < blocks; qb += KWaves) {
            const unsigned char* p = row_base + size_t(qb) * 18u;
            uint16_t sc; uint4 qw;
            __builtin_memcpy(&sc, p, 2);
            __builtin_memcpy(&qw, p + 2, 16);
            dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                sc, qw.x, qw.y, qw.z, qw.w, x_c, Ku, B, static_cast<uint32_t>(qb) * 32u, acc);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (FixedB || b < B) smem.s_red[wave][lane][b] = acc[b];
    }
    __syncthreads();

    uint32_t err_bits = 0u;
    const int total_out = 32 * (FixedB ? MaxB : B);
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int b = idx >> 5;
        const int r = idx & 31;
        if (m0 + r < M) {
            float sum = smem.s_red[0][r][b];
            #pragma unroll
            for (int kw = 1; kw < KWaves; ++kw) sum += smem.s_red[kw][r][b];
            if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
            y[size_t(b) * M + m0 + r] = sum;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status_31b(err_bits, status);
}

template <int MaxB, bool FixedB, int KWaves, int TileBlocks, bool Aligned4, bool ExactTile>
__global__ __launch_bounds__(KWaves * 32)
void q4_verify_qkv_dual_f32_31b_kernel(
    QkvDescB1 desc,
    const float* __restrict__ x,
    int K, int B,
    uint32_t* __restrict__ status) {
    constexpr int kThreads = KWaves * 32;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kTotalU4 = 32 * kU4PerRow;
    constexpr int kRegs = (kTotalU4 + kThreads - 1) / kThreads;
    constexpr int kBlksPerWave = TileBlocks / KWaves;

    const uint32_t tile = blockIdx.x;
    int proj = 0;
    uint32_t local_tile = tile;
    if (tile >= desc.tile_ends[0]) {
        if (desc.count > 2 && tile >= desc.tile_ends[1]) {
            proj = 2;
            local_tile = tile - desc.tile_ends[1];
        } else {
            proj = 1;
            local_tile = tile - desc.tile_ends[0];
        }
    }
    const unsigned char* __restrict__ w = desc.weights[proj];
    float* __restrict__ y = desc.output[proj];
    const int M = desc.rows[proj];

    __shared__ union {
        uint32_t s_w[Aligned4 ? 32 : 1][Aligned4 ? kLdsStride : 1];
        float s_red[KWaves][32][MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int m0 = int(local_tile) * 32;
    const int wr = m0 + lane;
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18u;

    float acc[MaxB];
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    const f32_const_ptr_31b x_c = make_uniform_const_ptr_31b(x);
    const uint32_t Ku = static_cast<uint32_t>(K);

    if constexpr (Aligned4) {
        const int num_full_tiles = blocks / TileBlocks;
        const int rem_blocks = blocks - num_full_tiles * TileBlocks;

        uint32_t load_off[kRegs];
        uint16_t lds_off[kRegs];
        uint8_t load_row[kRegs];
        #pragma unroll
        for (int i = 0; i < kRegs; ++i) {
            const int idx = tid + i * kThreads;
            if (idx < kTotalU4) {
                const int r = idx / kU4PerRow;
                const int u4 = idx - r * kU4PerRow;
                load_row[i] = static_cast<uint8_t>(r);
                load_off[i] = static_cast<uint32_t>(r) * static_cast<uint32_t>(row_bytes) +
                              static_cast<uint32_t>(u4 * 16);
                lds_off[i] = static_cast<uint16_t>(r * kLdsStride + u4 * 4);
            } else {
                load_row[i] = 255;
                load_off[i] = 0u;
                lds_off[i] = 0u;
            }
        }

        uint32_t* sw_flat = &smem.s_w[0][0];
        const uint32_t* row_dw = &smem.s_w[lane][0];
        const unsigned char* base_m = w + size_t(m0) * row_bytes;
        const bool full32 = (m0 + 32 <= M);

        auto load_regs = [&](int tile_idx, uint4 regs[kRegs]) {
            const unsigned char* wp = base_m + size_t(tile_idx) * size_t(TileBlocks * 18);
            if (__builtin_expect(full32, 1)) {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    if (tid + i * kThreads < kTotalU4) {
                        __builtin_memcpy(&regs[i], __builtin_assume_aligned(wp + load_off[i], 4), 16);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    uint4 v{0u, 0u, 0u, 0u};
                    if (tid + i * kThreads < kTotalU4 && m0 + int(load_row[i]) < M) {
                        __builtin_memcpy(&v, __builtin_assume_aligned(wp + load_off[i], 4), 16);
                    }
                    regs[i] = v;
                }
            }
        };
        auto store_lds = [&](const uint4 regs[kRegs]) {
            #pragma unroll
            for (int i = 0; i < kRegs; ++i) {
                if (tid + i * kThreads < kTotalU4) {
                    uint32_t* dst = sw_flat + lds_off[i];
                    dst[0] = regs[i].x; dst[1] = regs[i].y; dst[2] = regs[i].z; dst[3] = regs[i].w;
                }
            }
        };

        if (num_full_tiles > 0) {
            int cur_tile = int(tile) % num_full_tiles;
            uint4 w_regs[kRegs];
            load_regs(cur_tile, w_regs);
            store_lds(w_regs);
            __syncthreads();

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                if (has_next) load_regs(next_tile, w_regs);

                const int blk0 = wave * kBlksPerWave;
                const uint32_t tile_k0 = static_cast<uint32_t>(cur_tile * TileBlocks) * 32u;
                #pragma unroll 1
                for (int ib = 0; ib < kBlksPerWave; ++ib) {
                    const int blk = blk0 + ib;
                    uint16_t sc; uint32_t w0, w1, w2, w3;
                    decode_q4_from_lds_31b(row_dw + (blk >> 1) * 9, blk & 1, sc, w0, w1, w2, w3);
                    dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                        sc, w0, w1, w2, w3, x_c, Ku, B, tile_k0 + static_cast<uint32_t>(blk) * 32u, acc);
                }
                if (has_next) {
                    __syncthreads();
                    store_lds(w_regs);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if constexpr (!ExactTile) {
            const int blk_start = num_full_tiles * TileBlocks;
            if (__builtin_expect(rem_blocks > 0, 0) && wr < M) {
                const unsigned char* row_base = w + size_t(wr) * row_bytes;
                for (int qb = wave; qb < rem_blocks; qb += KWaves) {
                    const unsigned char* p = row_base + size_t(blk_start + qb) * 18u;
                    uint16_t sc; uint4 qw;
                    __builtin_memcpy(&sc, p, 2);
                    __builtin_memcpy(&qw, p + 2, 16);
                    dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                        sc, qw.x, qw.y, qw.z, qw.w, x_c, Ku, B,
                        static_cast<uint32_t>(blk_start + qb) * 32u, acc);
                }
            }
        }
    } else if (wr < M) {
        const unsigned char* row_base = w + size_t(wr) * row_bytes;
        #pragma unroll 1
        for (int qb = wave; qb < blocks; qb += KWaves) {
            const unsigned char* p = row_base + size_t(qb) * 18u;
            uint16_t sc; uint4 qw;
            __builtin_memcpy(&sc, p, 2);
            __builtin_memcpy(&qw, p + 2, 16);
            dot_q4_block_dual_f32_31b<MaxB, FixedB>(
                sc, qw.x, qw.y, qw.z, qw.w, x_c, Ku, B, static_cast<uint32_t>(qb) * 32u, acc);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (FixedB || b < B) smem.s_red[wave][lane][b] = acc[b];
    }
    __syncthreads();

    uint32_t err_bits = 0u;
    const int total_out = 32 * (FixedB ? MaxB : B);
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int b = idx >> 5;
        const int r = idx & 31;
        if (m0 + r < M) {
            float sum = smem.s_red[0][r][b];
            #pragma unroll
            for (int kw = 1; kw < KWaves; ++kw) sum += smem.s_red[kw][r][b];
            if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
            y[size_t(b) * M + m0 + r] = sum;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status_31b(err_bits, status);
}

template <int MaxB, bool FixedB, int KWaves, int TileBlocks, bool Aligned4, bool ExactTile>
__global__ __launch_bounds__(KWaves * 32)
void q4_verify_gate_up_gelu_dual_f32_31b_kernel(
    const unsigned char* __restrict__ w_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ y,
    _Float16* __restrict__ out_fp16,
    int M, int K, int B,
    uint32_t* __restrict__ status) {
    constexpr int kThreads = KWaves * 32;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kTotalU4 = 32 * kU4PerRow;
    constexpr int kRegs = (kTotalU4 + kThreads - 1) / kThreads;
    constexpr int kBlksPerWave = TileBlocks / KWaves;

    __shared__ union {
        struct {
            uint32_t g[Aligned4 ? 32 : 1][Aligned4 ? kLdsStride : 1];
            uint32_t u[Aligned4 ? 32 : 1][Aligned4 ? kLdsStride : 1];
        } s_w;
        struct {
            float g[KWaves][32][MaxB];
            float u[KWaves][32][MaxB];
        } s_red;
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int m0 = int(blockIdx.x) * 32;
    const int wr = m0 + lane;
    const int blocks = K >> 5;
    const uint32_t row_bytes = static_cast<uint32_t>(blocks) * 18u;

    float acc_g[MaxB], acc_u[MaxB];
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

    const f32_const_ptr_31b x_c = make_uniform_const_ptr_31b(x);
    const uint32_t Ku = static_cast<uint32_t>(K);

    if constexpr (Aligned4) {
        const int num_full_tiles = blocks / TileBlocks;
        const int rem_blocks = blocks - num_full_tiles * TileBlocks;

        uint32_t load_off[kRegs];
        uint16_t lds_off[kRegs];
        #pragma unroll
        for (int i = 0; i < kRegs; ++i) {
            const int idx = tid + i * kThreads;
            if (idx < kTotalU4) {
                const int r = idx / kU4PerRow;
                const int u4 = idx - r * kU4PerRow;
                load_off[i] = static_cast<uint32_t>(r) * row_bytes + static_cast<uint32_t>(u4 * 16);
                lds_off[i] = static_cast<uint16_t>(r * kLdsStride + u4 * 4);
            } else {
                load_off[i] = 0u;
                lds_off[i] = 0u;
            }
        }

        uint32_t* sg_flat = &smem.s_w.g[0][0];
        uint32_t* su_flat = &smem.s_w.u[0][0];
        const uint32_t* row_g = &smem.s_w.g[lane][0];
        const uint32_t* row_u = &smem.s_w.u[lane][0];
        const unsigned char* base_g = w_gate + size_t(m0) * size_t(row_bytes);
        const unsigned char* base_u = w_up + size_t(m0) * size_t(row_bytes);
        const bool full32 = (m0 + 32 <= M);

        auto load_pair = [&](int tile_idx, uint4 rg[kRegs], uint4 ru[kRegs]) {
            const uint32_t t_off = static_cast<uint32_t>(tile_idx * (TileBlocks * 18));
            const unsigned char* pg = base_g + t_off;
            const unsigned char* pu = base_u + t_off;
            if (__builtin_expect(full32, 1)) {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    if (tid + i * kThreads < kTotalU4) {
                        __builtin_memcpy(&rg[i], __builtin_assume_aligned(pg + load_off[i], 4), 16);
                        __builtin_memcpy(&ru[i], __builtin_assume_aligned(pu + load_off[i], 4), 16);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    uint4 vg{0u, 0u, 0u, 0u}, vu{0u, 0u, 0u, 0u};
                    const int idx = tid + i * kThreads;
                    if (idx < kTotalU4 && m0 + (idx / kU4PerRow) < M) {
                        __builtin_memcpy(&vg, __builtin_assume_aligned(pg + load_off[i], 4), 16);
                        __builtin_memcpy(&vu, __builtin_assume_aligned(pu + load_off[i], 4), 16);
                    }
                    rg[i] = vg;
                    ru[i] = vu;
                }
            }
        };
        auto store_pair = [&](const uint4 rg[kRegs], const uint4 ru[kRegs]) {
            #pragma unroll
            for (int i = 0; i < kRegs; ++i) {
                if (tid + i * kThreads < kTotalU4) {
                    uint32_t* dg = sg_flat + lds_off[i];
                    uint32_t* du = su_flat + lds_off[i];
                    dg[0] = rg[i].x; dg[1] = rg[i].y; dg[2] = rg[i].z; dg[3] = rg[i].w;
                    du[0] = ru[i].x; du[1] = ru[i].y; du[2] = ru[i].z; du[3] = ru[i].w;
                }
            }
        };

        if (num_full_tiles > 0) {
            int cur_tile = int(blockIdx.x) % num_full_tiles;
            uint4 rg[kRegs], ru[kRegs];
            load_pair(cur_tile, rg, ru);
            store_pair(rg, ru);
            __syncthreads();

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                if (has_next) load_pair(next_tile, rg, ru);

                const int blk0 = wave * kBlksPerWave;
                const uint32_t tile_k0 = static_cast<uint32_t>(cur_tile * TileBlocks) * 32u;
                #pragma unroll 1
                for (int ib = 0; ib < kBlksPerWave; ++ib) {
                    const int blk = blk0 + ib;
                    uint16_t scg, scu;
                    uint32_t g0, g1, g2, g3, u0, u1, u2, u3;
                    decode_q4_from_lds_31b(row_g + (blk >> 1) * 9, blk & 1, scg, g0, g1, g2, g3);
                    decode_q4_from_lds_31b(row_u + (blk >> 1) * 9, blk & 1, scu, u0, u1, u2, u3);
                    dot_q4_block_gu_dual_f32_31b<MaxB, FixedB>(
                        scg, g0, g1, g2, g3, scu, u0, u1, u2, u3,
                        x_c, Ku, B, tile_k0 + static_cast<uint32_t>(blk) * 32u, acc_g, acc_u);
                }
                if (has_next) {
                    __syncthreads();
                    store_pair(rg, ru);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if constexpr (!ExactTile) {
            const int blk_start = num_full_tiles * TileBlocks;
            if (__builtin_expect(rem_blocks > 0, 0) && wr < M) {
                const unsigned char* pg_base = w_gate + size_t(wr) * row_bytes;
                const unsigned char* pu_base = w_up + size_t(wr) * row_bytes;
                for (int qb = wave; qb < rem_blocks; qb += KWaves) {
                    const unsigned char* pg = pg_base + size_t(blk_start + qb) * 18u;
                    const unsigned char* pu = pu_base + size_t(blk_start + qb) * 18u;
                    uint16_t scg, scu; uint4 qg_w, qu_w;
                    __builtin_memcpy(&scg, pg, 2); __builtin_memcpy(&qg_w, pg + 2, 16);
                    __builtin_memcpy(&scu, pu, 2); __builtin_memcpy(&qu_w, pu + 2, 16);
                    dot_q4_block_gu_dual_f32_31b<MaxB, FixedB>(
                        scg, qg_w.x, qg_w.y, qg_w.z, qg_w.w,
                        scu, qu_w.x, qu_w.y, qu_w.z, qu_w.w,
                        x_c, Ku, B, static_cast<uint32_t>(blk_start + qb) * 32u, acc_g, acc_u);
                }
            }
        }
    } else if (wr < M) {
        const unsigned char* pg_base = w_gate + size_t(wr) * row_bytes;
        const unsigned char* pu_base = w_up + size_t(wr) * row_bytes;
        #pragma unroll 1
        for (int qb = wave; qb < blocks; qb += KWaves) {
            const unsigned char* pg = pg_base + size_t(qb) * 18u;
            const unsigned char* pu = pu_base + size_t(qb) * 18u;
            uint16_t scg, scu; uint4 qg_w, qu_w;
            __builtin_memcpy(&scg, pg, 2); __builtin_memcpy(&qg_w, pg + 2, 16);
            __builtin_memcpy(&scu, pu, 2); __builtin_memcpy(&qu_w, pu + 2, 16);
            dot_q4_block_gu_dual_f32_31b<MaxB, FixedB>(
                scg, qg_w.x, qg_w.y, qg_w.z, qg_w.w,
                scu, qu_w.x, qu_w.y, qu_w.z, qu_w.w,
                x_c, Ku, B, static_cast<uint32_t>(qb) * 32u, acc_g, acc_u);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (FixedB || b < B) {
            smem.s_red.g[wave][lane][b] = acc_g[b];
            smem.s_red.u[wave][lane][b] = acc_u[b];
        }
    }
    __syncthreads();

    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);
    const int total_out = 32 * (FixedB ? MaxB : B);
    for (int idx = tid; idx < total_out; idx += kThreads) {
        const int b = idx >> 5;
        const int r = idx & 31;
        if (m0 + r < M) {
            float sg = smem.s_red.g[0][r][b];
            float su = smem.s_red.u[0][r][b];
            #pragma unroll
            for (int kw = 1; kw < KWaves; ++kw) {
                sg += smem.s_red.g[kw][r][b];
                su += smem.s_red.u[kw][r][b];
            }
            const float v = gelu_tanh_b1(sg) * su;
            const bool v_finite = __builtin_isfinite(v);
            if (__builtin_expect(!v_finite, 0)) err_bits |= kStatusNonFinite;
            const size_t out_idx = size_t(b) * M + m0 + r;
            if (y) y[out_idx] = v;
            if (out_fp16) {
                const _Float16 h = static_cast<_Float16>(v);
                if (__builtin_expect(check_status && !__builtin_isfinite(static_cast<float>(h)), 0)) {
                    err_bits |= (v_finite ? kStatusHalfOverflow : kStatusNonFinite);
                }
                out_fp16[out_idx] = h;
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status_31b(err_bits, status);
}

// ============================================================================
// 24-Bit FP32-Exact Wave-Independent 32-Row 16B GEMV Verify LM Head (B = 5..16, two_pass)
//   - 4 independent wave32s/CTA (ZERO __syncthreads() in K or vocab loops!).
//   - Uses hoisted addrspace(4) s_load_b128 + 100% v_dual_fmac_f32 exact 24-bit FP32!
// ============================================================================

template <int MaxB, bool FixedB>
__device__ __forceinline__ void dot_q4_block_wave32_f32_31b(
    uint16_t scale_bits, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    f32_const_ptr_31b x_c, int K, int B, size_t k_off, float acc[MaxB]) {
    constexpr int kChunk = (MaxB <= 6) ? MaxB : 4;
    dot_q4_block_dual_f32_31b<MaxB, FixedB, kChunk>(
        scale_bits, w0, w1, w2, w3, x_c, static_cast<uint32_t>(K), B,
        static_cast<uint32_t>(k_off), acc);
}

template <int MaxB, bool FixedB, bool Aligned4, bool NonTemporal>
__global__ __launch_bounds__(128)
void q4_verify_lm_head_argmax_f32_nt_stage1_kernel(
    const unsigned char* __restrict__ w_embd,
    const float* __restrict__ x,
    int vocab, int K, int B,
    float softcap,
    LmArgmaxPartialLocal31B* __restrict__ partials) {
    constexpr int kRowsPerWave = 32;
    constexpr int kRowsPerCTA = 4 * kRowsPerWave; // 128
    constexpr int TileBlocks = 8;
    constexpr int kLdsStride = 37; // 9*4 + 1 -> odd, 0 bank conflicts

    __shared__ union {
        uint32_t s_w[4][Aligned4 ? kRowsPerWave : 1][Aligned4 ? kLdsStride : 1];
        LmArgmaxPartialLocal31B s_red[4][MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18u;
    const int num_full_tiles = blocks / TileBlocks;
    const int rem_blocks = blocks - num_full_tiles * TileBlocks;

    uint32_t load_off[9];
    uint16_t lds_off[9];
    uint8_t load_row[9];
    if constexpr (Aligned4) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int idx = lane + i * 32;
            const int r = (idx * 7282) >> 16; // exact idx / 9 for idx in [0..287]
            const int u4 = idx - r * 9;
            load_row[i] = static_cast<uint8_t>(r);
            load_off[i] = static_cast<uint32_t>(r) * static_cast<uint32_t>(row_bytes) + static_cast<uint32_t>(u4 * 16);
            lds_off[i] = static_cast<uint16_t>(r * kLdsStride + u4 * 4);
        }
    }

    float best_v[MaxB];
    float best_raw[MaxB];
    int32_t best_i[MaxB];
    uint32_t bad_mask = 0u;
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        best_v[b] = -INFINITY;
        best_raw[b] = -INFINITY;
        best_i[b] = -1;
    }

    uint32_t* wave_sw_flat = &smem.s_w[wave][0][0];
    const uint32_t* row_dw = &smem.s_w[wave][lane][0];
    const f32_const_ptr_31b x_c = make_uniform_const_ptr_31b(x);
    const int stride_m = int(gridDim.x) * kRowsPerCTA;
    const int first_m0 = int(blockIdx.x) * kRowsPerCTA + wave * kRowsPerWave;

    for (int m0 = first_m0; m0 < vocab; m0 += stride_m) {
        const int wr = m0 + lane;
        float acc[MaxB];
        #pragma unroll
        for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

        if constexpr (Aligned4) {
            const unsigned char* __restrict__ base_m = w_embd + size_t(m0) * row_bytes;
            const bool full32 = (m0 + 32 <= vocab);

            #pragma unroll 1
            for (int tile = 0; tile < num_full_tiles; ++tile) {
                const unsigned char* wp = base_m + size_t(tile) * 144u;
                // Keep 144B tile loads cached (no slc/dlc) so boundary 128B cache lines
                // shared between consecutive tiles stay hot in L0/L1/L2 (avoiding 1.5-1.8x
                // HBM read amplification), while X streams via separate scalar K$.
                (void)NonTemporal;
                if (__builtin_expect(full32, 1)) {
                    #pragma unroll
                    for (int i = 0; i < 9; ++i) {
                        uint4 v;
                        const unsigned char* p = wp + load_off[i];
                        __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 16);
                        uint32_t* dst = wave_sw_flat + lds_off[i];
                        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 9; ++i) {
                        uint4 v{0u, 0u, 0u, 0u};
                        if (m0 + int(load_row[i]) < vocab) {
                            const unsigned char* p = wp + load_off[i];
                            __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 16);
                        }
                        uint32_t* dst = wave_sw_flat + lds_off[i];
                        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
                    }
                }
                __builtin_amdgcn_wave_barrier();

                const size_t tile_k0 = size_t(tile * TileBlocks) * 32u;
                #pragma unroll 1
                for (int blk = 0; blk < 8; ++blk) {
                    const uint32_t* p_dw = row_dw + (blk >> 1) * 9;
                    uint16_t sc;
                    uint32_t w0, w1, w2, w3;
                    if ((blk & 1) == 0) {
                        const uint32_t d0 = p_dw[0];
                        const uint32_t d1 = p_dw[1];
                        const uint32_t d2 = p_dw[2];
                        const uint32_t d3 = p_dw[3];
                        const uint32_t d4 = p_dw[4];
                        sc = uint16_t(d0);
                        w0 = (d0 >> 16) | (d1 << 16);
                        w1 = (d1 >> 16) | (d2 << 16);
                        w2 = (d2 >> 16) | (d3 << 16);
                        w3 = (d3 >> 16) | (d4 << 16);
                    } else {
                        sc = uint16_t(p_dw[4] >> 16);
                        w0 = p_dw[5];
                        w1 = p_dw[6];
                        w2 = p_dw[7];
                        w3 = p_dw[8];
                    }
                    dot_q4_block_wave32_f32_31b<MaxB, FixedB>(
                        sc, w0, w1, w2, w3, x_c, K, B, tile_k0 + size_t(blk) * 32u, acc);
                }
                __builtin_amdgcn_wave_barrier();
            }
            if (__builtin_expect(rem_blocks > 0, 0)) {
                const int blk_start = num_full_tiles * TileBlocks;
                const unsigned char* __restrict__ row_base = (wr < vocab) ? (w_embd + size_t(wr) * row_bytes) : nullptr;
                #pragma unroll 1
                for (int qb = 0; qb < rem_blocks; ++qb) {
                    if (row_base != nullptr) {
                        const unsigned char* p = row_base + size_t(blk_start + qb) * 18u;
                        uint16_t sc;
                        uint4 qw;
                        __builtin_memcpy(&sc, p, 2);
                        __builtin_memcpy(&qw, p + 2, 16);
                        dot_q4_block_wave32_f32_31b<MaxB, FixedB>(
                            sc, qw.x, qw.y, qw.z, qw.w, x_c, K, B, size_t(blk_start + qb) * 32u, acc);
                    }
                }
            }
        } else {
            const unsigned char* __restrict__ row_base = (wr < vocab) ? (w_embd + size_t(wr) * row_bytes) : nullptr;
            #pragma unroll 1
            for (int qb = 0; qb < blocks; ++qb) {
                if (row_base != nullptr) {
                    const unsigned char* p = row_base + size_t(qb) * 18u;
                    uint16_t sc;
                    uint4 qw;
                    __builtin_memcpy(&sc, p, 2);
                    __builtin_memcpy(&qw, p + 2, 16);
                    dot_q4_block_wave32_f32_31b<MaxB, FixedB>(
                        sc, qw.x, qw.y, qw.z, qw.w, x_c, K, B, size_t(qb) * 32u, acc);
                }
            }
        }

        if (wr < vocab) {
            #pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (FixedB || b < B) {
                    const float raw = acc[b];
                    if (__builtin_expect(!__builtin_isfinite(raw), 0)) {
                        bad_mask |= (1u << b);
                    } else if (__builtin_expect(best_i[b] < 0, 0)) {
                        best_raw[b] = raw;
                        best_v[b] = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
                        best_i[b] = wr;
                    } else if (raw > best_raw[b]) {
                        if (softcap > 0.0f) {
                            const float val = softcap * tanhf(raw / softcap);
                            if (val > best_v[b]) {
                                best_v[b] = val;
                                best_raw[b] = raw;
                                best_i[b] = wr;
                            } else {
                                best_raw[b] = (val >= softcap) ? INFINITY : raw;
                            }
                        } else {
                            best_v[b] = raw;
                            best_raw[b] = raw;
                            best_i[b] = wr;
                        }
                    }
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        if (FixedB || b < B) {
            float bv = best_v[b];
            int32_t bi = best_i[b];
            uint32_t bd = (bad_mask >> b) & 1u;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                const uint32_t ob = __shfl_xor(bd, off, 32);
                bd |= ob;
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                smem.s_red[wave][b] = LmArgmaxPartialLocal31B{bv, bi, bd, 0u};
            }
        }
    }
    __syncthreads();

    if (tid < B) {
        LmArgmaxPartialLocal31B acc = smem.s_red[0][tid];
        #pragma unroll
        for (int wv = 1; wv < 4; ++wv) {
            const LmArgmaxPartialLocal31B o = smem.s_red[wv][tid];
            acc.bad |= o.bad;
            if (o.best_id >= 0 &&
                (acc.best_id < 0 || o.max_v > acc.max_v ||
                 (o.max_v == acc.max_v && o.best_id < acc.best_id))) {
                acc.max_v = o.max_v;
                acc.best_id = o.best_id;
            }
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = acc;
    }
}

__global__ __launch_bounds__(256)
void q4_verify_lm_head_argmax_stage2_kernel(
    const LmArgmaxPartialLocal31B* __restrict__ partials,
    int num_partials,
    int32_t* __restrict__ out_ids) {
    const int b = int(blockIdx.x);
    const int tid = threadIdx.x;
    const LmArgmaxPartialLocal31B* row = partials + size_t(b) * num_partials;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    uint32_t bad = 0u;
    for (int i = tid; i < num_partials; i += 256) {
        const LmArgmaxPartialLocal31B p = row[i];
        bad |= p.bad;
        if (p.best_id >= 0 &&
            (best_i < 0 || p.max_v > best_v || (p.max_v == best_v && p.best_id < best_i))) {
            best_v = p.max_v;
            best_i = p.best_id;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        const uint32_t ob = __shfl_xor(bad, off, 32);
        bad |= ob;
        if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ LmArgmaxPartialLocal31B s_w[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) s_w[wave] = LmArgmaxPartialLocal31B{best_v, best_i, bad, 0u};
    __syncthreads();

    if (wave == 0) {
        if (lane < 8) {
            const LmArgmaxPartialLocal31B p = s_w[lane];
            best_v = p.max_v; best_i = p.best_id; bad = p.bad;
        } else {
            best_v = -INFINITY; best_i = -1; bad = 0u;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const uint32_t ob = __shfl_xor(bad, off, 32);
            bad |= ob;
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            out_ids[b] = (bad || best_i < 0) ? -1 : best_i;
        }
    }
}

// ============================================================================
// Batched Fused Q4_0 LM Head + Exact Top-2 Softmax Probabilities (B = 1..4+)
//   Matches g4::gpu::top2_softmax_batch_31b semantics & 32-byte Top2Prob31B layout!
// ============================================================================

__device__ __forceinline__ bool top2_better_31b(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void top2_insert_31b(
    float& v0, int32_t& i0, float& v1, int32_t& i1, float v, int32_t id) {
    if (id < 0 || id == i0 || id == i1) return;
    if (top2_better_31b(v, id, v0, i0)) {
        v1 = v0; i1 = i0;
        v0 = v;  i0 = id;
    } else if (top2_better_31b(v, id, v1, i1)) {
        v1 = v;  i1 = id;
    }
}

__device__ __forceinline__ void top2_merge_31b(
    float& v0, int32_t& i0, float& v1, int32_t& i1, float& se, uint32_t& bad,
    float ov0, int32_t oi0, float ov1, int32_t oi1, float ose, uint32_t obad) {
    bad |= obad;
    if (oi0 < 0) return;
    if (i0 < 0) {
        v0 = ov0; i0 = oi0; v1 = ov1; i1 = oi1; se = ose;
        return;
    }
    const bool other_wins = top2_better_31b(ov0, oi0, v0, i0);
    if (other_wins) {
        const float diff = v0 - ov0;
        se = (diff > -30.0f ? se * __expf(diff) : 0.0f) + ose;
    } else {
        const float diff = ov0 - v0;
        if (diff > -30.0f) {
            se += ose * __expf(diff);
        }
    }
    top2_insert_31b(v0, i0, v1, i1, ov0, oi0);
    top2_insert_31b(v0, i0, v1, i1, ov1, oi1);
}

template <int BN, int SubWidth, bool Aligned4, bool NonTemporal>
__global__ __launch_bounds__(128)
void q4_lm_head_top2_stage1_kernel(const unsigned char* __restrict__ w_embd,
                                   const float* __restrict__ x,
                                   int vocab, int K,
                                   LmTop2Partial31B* __restrict__ partials) {
    constexpr int kSubPerWave = 32 / SubWidth;
    constexpr int kRowsPerCTA = (BN == 1) ? (4 * kSubPerWave * 2) : (4 * kSubPerWave);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int sub = lane / SubWidth;
    const int k_lane = lane & (SubWidth - 1);
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;

    float v0[BN], v1[BN], se[BN];
    int32_t i0[BN], i1[BN];
    uint32_t bad[BN];
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        v0[b] = -INFINITY; i0[b] = -1;
        v1[b] = -INFINITY; i1[b] = -1;
        se[b] = 0.0f; bad[b] = 0u;
    }

    auto absorb_b = [&](int b, int row_id, float val) {
        if (__builtin_expect(!__builtin_isfinite(val), 0)) {
            bad[b] = 1u;
            return;
        }
        if (__builtin_expect(i0[b] < 0, 0)) {
            v0[b] = val; i0[b] = row_id; se[b] = 1.0f;
            return;
        }
        if (top2_better_31b(val, row_id, v0[b], i0[b])) {
            const float diff = v0[b] - val;
            se[b] = (diff > -30.0f ? se[b] * __expf(diff) : 0.0f) + 1.0f;
            v1[b] = v0[b]; i1[b] = i0[b];
            v0[b] = val;   i0[b] = row_id;
        } else {
            const float diff = val - v0[b];
            if (diff > -30.0f) {
                se[b] += __expf(diff);
            }
            if (top2_better_31b(val, row_id, v1[b], i1[b])) {
                v1[b] = val; i1[b] = row_id;
            }
        }
    };

    const int stride_rows = int(gridDim.x) * kRowsPerCTA;
    if constexpr (BN == 1) {
        const int sub_row_off = (wave * kSubPerWave + sub) * 2;
        for (int base_row = int(blockIdx.x) * kRowsPerCTA + sub_row_off;
             base_row < vocab; base_row += stride_rows) {
            if (__builtin_expect(base_row + 1 < vocab, 1)) {
                float r0, r1;
                row2_dot_b1_u4<SubWidth, Aligned4, NonTemporal>(
                    w_embd + size_t(base_row) * row_bytes,
                    w_embd + size_t(base_row + 1) * row_bytes,
                    x, blocks, k_lane, r0, r1);
                if (k_lane == 0) {
                    absorb_b(0, base_row, r0);
                    absorb_b(0, base_row + 1, r1);
                }
            } else {
                const float r0 = row_dot_b1_u4<SubWidth, Aligned4, NonTemporal>(
                    w_embd + size_t(base_row) * row_bytes, x, blocks, k_lane);
                if (k_lane == 0) absorb_b(0, base_row, r0);
            }
        }
    } else {
        const int row_off = wave * kSubPerWave + sub;
        for (int row = int(blockIdx.x) * kRowsPerCTA + row_off; row < vocab; row += stride_rows) {
            float vals[BN];
            row_dot_bn_u4<BN, SubWidth, Aligned4, NonTemporal, false>(
                w_embd + size_t(row) * row_bytes, x, nullptr, K, blocks, k_lane, vals);
            if (k_lane == 0) {
                #pragma unroll
                for (int b = 0; b < BN; ++b) absorb_b(b, row, vals[b]);
            }
        }
    }

    __shared__ LmTop2Partial31B s_w[4][BN];
    #pragma unroll
    for (int b = 0; b < BN; ++b) {
        float lv0 = v0[b], lv1 = v1[b], lse = se[b];
        int32_t li0 = i0[b], li1 = i1[b];
        uint32_t lbad = bad[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor(lv0, off, 32);
            const int32_t oi0 = __shfl_xor(li0, off, 32);
            const float ov1 = __shfl_xor(lv1, off, 32);
            const int32_t oi1 = __shfl_xor(li1, off, 32);
            const float ose = __shfl_xor(lse, off, 32);
            const uint32_t obad = __shfl_xor(lbad, off, 32);
            top2_merge_31b(lv0, li0, lv1, li1, lse, lbad, ov0, oi0, ov1, oi1, ose, obad);
        }
        if (lane == 0) {
            s_w[wave][b] = LmTop2Partial31B{lv0, li0, lv1, li1, lse, lbad, {0u, 0u}};
        }
    }
    __syncthreads();

    if (tid < BN) {
        LmTop2Partial31B acc = s_w[0][tid];
        #pragma unroll
        for (int wv = 1; wv < 4; ++wv) {
            const LmTop2Partial31B o = s_w[wv][tid];
            top2_merge_31b(acc.v0, acc.i0, acc.v1, acc.i1, acc.sum_exp, acc.bad,
                           o.v0, o.i0, o.v1, o.i1, o.sum_exp, o.bad);
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = acc;
    }
}

__global__ __launch_bounds__(256)
void q4_lm_head_top2_stage2_kernel(const LmTop2Partial31B* __restrict__ partials,
                                   int num_partials,
                                   Top2ProbOut31B* __restrict__ out) {
    const int b = int(blockIdx.x);
    const int tid = threadIdx.x;
    const LmTop2Partial31B* row = partials + size_t(b) * num_partials;

    float v0 = -INFINITY;
    int32_t i0 = -1;
    float v1 = -INFINITY;
    int32_t i1 = -1;
    float se = 0.0f;
    uint32_t bad = 0u;

    for (int i = tid; i < num_partials; i += 256) {
        const LmTop2Partial31B p = row[i];
        top2_merge_31b(v0, i0, v1, i1, se, bad, p.v0, p.i0, p.v1, p.i1, p.sum_exp, p.bad);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov0 = __shfl_xor(v0, off, 32);
        const int32_t oi0 = __shfl_xor(i0, off, 32);
        const float ov1 = __shfl_xor(v1, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32);
        const float ose = __shfl_xor(se, off, 32);
        const uint32_t obad = __shfl_xor(bad, off, 32);
        top2_merge_31b(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
    }

    __shared__ LmTop2Partial31B s_w[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        s_w[wave] = LmTop2Partial31B{v0, i0, v1, i1, se, bad, {0u, 0u}};
    }
    __syncthreads();

    if (wave == 0) {
        if (lane < 8) {
            const LmTop2Partial31B p = s_w[lane];
            v0 = p.v0; i0 = p.i0; v1 = p.v1; i1 = p.i1; se = p.sum_exp; bad = p.bad;
        } else {
            v0 = -INFINITY; i0 = -1; v1 = -INFINITY; i1 = -1; se = 0.0f; bad = 0u;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor(v0, off, 32);
            const int32_t oi0 = __shfl_xor(i0, off, 32);
            const float ov1 = __shfl_xor(v1, off, 32);
            const int32_t oi1 = __shfl_xor(i1, off, 32);
            const float ose = __shfl_xor(se, off, 32);
            const uint32_t obad = __shfl_xor(bad, off, 32);
            top2_merge_31b(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
        }
        if (lane == 0) {
            Top2ProbOut31B res{};
            res.pad[0] = 0u; res.pad[1] = 0u; res.pad[2] = 0u;
            if (bad || i0 < 0) {
                res.id0 = -1;
                res.prob0 = NAN;
                res.id1 = -1;
                res.prob1 = NAN;
                res.bad = 1u;
            } else {
                const bool ok_se = (se > 0.0f && __builtin_isfinite(se));
                res.id0 = i0;
                res.prob0 = ok_se ? (1.0f / se) : 0.0f;
                res.id1 = i1;
                if (i1 >= 0 && ok_se) {
                    const float diff = v1 - v0;
                    res.prob1 = (diff > -30.0f) ? (__expf(diff) / se) : 0.0f;
                } else {
                    res.prob1 = 0.0f;
                }
                res.bad = 0u;
            }
            out[b] = res;
        }
    }
}

// ============================================================================
// Internal Arch-Dispatched Launchers
// ============================================================================

template <bool TwoPass, int BM, int BN, bool Aligned4>
void launch_prefill_gemm_arch(bool is_rdna4, const unsigned char* w, const float* x, float* y,
                              int M, int N, int K, uint32_t* status, hipStream_t stream) {
    constexpr int kThreads = (BM / 16) * 32;
    const uint32_t tiles_m = static_cast<uint32_t>((M + BM - 1) / BM);
    const uint32_t tiles_n = static_cast<uint32_t>((N + BN - 1) / BN);
    const dim3 grid(tiles_m * tiles_n);
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::prefill_gemm_gfx12<TwoPass, BM, BN, Aligned4>),
                           grid, dim3(kThreads), 0, stream, w, x, y, M, N, K, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::prefill_gemm_gfx11<TwoPass, BM, BN, Aligned4>),
                           grid, dim3(kThreads), 0, stream, w, x, y, M, N, K, status);
    }
}

template <bool TwoPass, int BM, int BN, bool Aligned4>
void launch_prefill_qkv_arch(bool is_rdna4, const QkvProj31B& qkv, int count,
                             const float* x, int N, int K,
                             uint32_t* status, hipStream_t stream) {
    constexpr int kThreads = (BM / 16) * 32;
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};
    const uint32_t tiles_n = static_cast<uint32_t>((N + BN - 1) / BN);
    uint32_t acc_m_tiles = 0;

    if (is_rdna4) {
        arch_gfx12::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i];
            d.rows[i] = rs[i];
            acc_m_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_m_tiles;
        }
        hipLaunchKernelGGL((arch_gfx12::prefill_qkv_gfx12<TwoPass, BM, BN, Aligned4>),
                           dim3(acc_m_tiles * tiles_n), dim3(kThreads), 0, stream,
                           d, x, N, K, status);
    } else {
        arch_gfx11::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i];
            d.rows[i] = rs[i];
            acc_m_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_m_tiles;
        }
        hipLaunchKernelGGL((arch_gfx11::prefill_qkv_gfx11<TwoPass, BM, BN, Aligned4>),
                           dim3(acc_m_tiles * tiles_n), dim3(kThreads), 0, stream,
                           d, x, N, K, status);
    }
}

template <bool TwoPass, int BM, int BN, bool Aligned4>
void launch_prefill_gu_arch(bool is_rdna4, const unsigned char* wg, const unsigned char* wu,
                            const float* x, float* y, int M, int N, int K,
                            uint32_t* status, hipStream_t stream) {
    constexpr int kThreads = (BM / 16) * 32;
    const uint32_t tiles_m = static_cast<uint32_t>((M + BM - 1) / BM);
    const uint32_t tiles_n = static_cast<uint32_t>((N + BN - 1) / BN);
    const dim3 grid(tiles_m * tiles_n);
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::prefill_gate_up_gelu_gfx12<TwoPass, BM, BN, Aligned4>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, y, M, N, K, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::prefill_gate_up_gelu_gfx11<TwoPass, BM, BN, Aligned4>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, y, M, N, K, status);
    }
}

template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
void launch_verify_gemm_arch(bool is_rdna4, const unsigned char* w,
                             const float* x, const _Float16* x_fp16, float* y,
                             int M, int K, int B, uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const dim3 grid(static_cast<uint32_t>((M + BM - 1) / BM));
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_gemm_gfx12<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           grid, dim3(kThreads), 0, stream, w, x, x_fp16, y, M, K, B, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_gemm_gfx11<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           grid, dim3(kThreads), 0, stream, w, x, x_fp16, y, M, K, B, status);
    }
}

template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
void launch_verify_qkv_arch(bool is_rdna4, const QkvProj31B& qkv, int count,
                            const float* x, const _Float16* x_fp16,
                            int K, int B, size_t batch_off,
                            uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};
    uint32_t acc_tiles = 0;

    if (is_rdna4) {
        arch_gfx12::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i] + batch_off * size_t(rs[i]);
            d.rows[i] = rs[i];
            acc_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_tiles;
        }
        hipLaunchKernelGGL((arch_gfx12::verify_qkv_gfx12<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           dim3(acc_tiles), dim3(kThreads), 0, stream, d, x, x_fp16, K, B, status);
    } else {
        arch_gfx11::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i] + batch_off * size_t(rs[i]);
            d.rows[i] = rs[i];
            acc_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_tiles;
        }
        hipLaunchKernelGGL((arch_gfx11::verify_qkv_gfx11<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           dim3(acc_tiles), dim3(kThreads), 0, stream, d, x, x_fp16, K, B, status);
    }
}

template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
void launch_verify_gu_arch(bool is_rdna4, const unsigned char* wg, const unsigned char* wu,
                           const float* x, const _Float16* x_fp16,
                           float* y, _Float16* out_fp16,
                           int M, int K, int B,
                           uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const dim3 grid(static_cast<uint32_t>((M + BM - 1) / BM));
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_gate_up_gelu_gfx12<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, x_fp16, y, out_fp16, M, K, B, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_gate_up_gelu_gfx11<TwoPass, MWaves, KWaves, TileBlocks, MaxB, Aligned4>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, x_fp16, y, out_fp16, M, K, B, status);
    }
}

template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
void launch_verify_gemm_fast_dx_arch(bool is_rdna4, const unsigned char* w,
                                     const float* x, const _Float16* x_fp16, float* y,
                                     int M, int K, int B, uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const dim3 grid(static_cast<uint32_t>((M + BM - 1) / BM));
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_gemm_fast_dx_gfx12<MWaves, KWaves, TileBlocks, UseFp16X>),
                           grid, dim3(kThreads), 0, stream, w, x, x_fp16, y, M, K, B, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_gemm_fast_dx_gfx11<MWaves, KWaves, TileBlocks, UseFp16X>),
                           grid, dim3(kThreads), 0, stream, w, x, x_fp16, y, M, K, B, status);
    }
}

template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
void launch_verify_qkv_fast_dx_arch(bool is_rdna4, const QkvProj31B& qkv, int count,
                                    const float* x, const _Float16* x_fp16,
                                    int K, int B, size_t batch_off,
                                    uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};
    uint32_t acc_tiles = 0;

    if (is_rdna4) {
        arch_gfx12::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i] + batch_off * size_t(rs[i]);
            d.rows[i] = rs[i];
            acc_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_tiles;
        }
        hipLaunchKernelGGL((arch_gfx12::verify_qkv_fast_dx_gfx12<MWaves, KWaves, TileBlocks, UseFp16X>),
                           dim3(acc_tiles), dim3(kThreads), 0, stream, d, x, x_fp16, K, B, status);
    } else {
        arch_gfx11::QkvDesc31B d{};
        d.count = count;
        for (int i = 0; i < count; ++i) {
            d.weights[i] = static_cast<const unsigned char*>(ws[i]);
            d.output[i] = ys[i] + batch_off * size_t(rs[i]);
            d.rows[i] = rs[i];
            acc_tiles += static_cast<uint32_t>((rs[i] + BM - 1) / BM);
            d.tile_ends[i] = acc_tiles;
        }
        hipLaunchKernelGGL((arch_gfx11::verify_qkv_fast_dx_gfx11<MWaves, KWaves, TileBlocks, UseFp16X>),
                           dim3(acc_tiles), dim3(kThreads), 0, stream, d, x, x_fp16, K, B, status);
    }
}

template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
void launch_verify_gu_fast_dx_arch(bool is_rdna4, const unsigned char* wg, const unsigned char* wu,
                                   const float* x, const _Float16* x_fp16,
                                   float* y, _Float16* out_fp16,
                                   int M, int K, int B,
                                   uint32_t* status, hipStream_t stream) {
    constexpr int BM = MWaves * 16;
    constexpr int kThreads = MWaves * KWaves * 32;
    const dim3 grid(static_cast<uint32_t>((M + BM - 1) / BM));
    if (is_rdna4) {
        hipLaunchKernelGGL((arch_gfx12::verify_gate_up_gelu_fast_dx_gfx12<MWaves, KWaves, TileBlocks, UseFp16X>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, x_fp16, y, out_fp16, M, K, B, status);
    } else {
        hipLaunchKernelGGL((arch_gfx11::verify_gate_up_gelu_fast_dx_gfx11<MWaves, KWaves, TileBlocks, UseFp16X>),
                           grid, dim3(kThreads), 0, stream, wg, wu, x, x_fp16, y, out_fp16, M, K, B, status);
    }
}

template <int BN, bool Aligned4, bool UseFp16X>
void launch_gemv_bn_kernel(const unsigned char* wb, const float* x, const _Float16* x_fp16,
                           float* y, int M, int K, hipStream_t stream) {
    constexpr int kRowsPerCTA = 4; // 64T, SubWidth=16 -> 4 rows/CTA
    const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
    hipLaunchKernelGGL((q4_gemv_bn_u4_kernel<BN, 16, Aligned4, UseFp16X>),
                       grid, dim3(64), 0, stream, wb, x, x_fp16, y, M, K);
}

template <int BN, bool Aligned4, bool UseFp16X>
void launch_qkv_bn_kernel(const QkvProj31B& qkv, int count,
                          const float* x, const _Float16* x_fp16,
                          int K, size_t batch_off, hipStream_t stream) {
    constexpr int kRowsPerCTA = 4;
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};
    QkvDescB1 d{};
    d.count = count;
    uint32_t acc_tiles = 0;
    for (int i = 0; i < count; ++i) {
        d.weights[i] = static_cast<const unsigned char*>(ws[i]);
        d.output[i] = ys[i] + batch_off * size_t(rs[i]);
        d.rows[i] = rs[i];
        acc_tiles += static_cast<uint32_t>((rs[i] + kRowsPerCTA - 1) / kRowsPerCTA);
        d.tile_ends[i] = acc_tiles;
    }
    hipLaunchKernelGGL((q4_qkv_bn_u4_kernel<BN, 16, Aligned4, UseFp16X>),
                       dim3(acc_tiles), dim3(64), 0, stream, d, x, x_fp16, K);
}

template <int BN, bool Aligned4, bool UseFp16X>
void launch_gu_bn_kernel(const unsigned char* wg, const unsigned char* wu,
                         const float* x, const _Float16* x_fp16,
                         float* y, _Float16* out_fp16,
                         int M, int K, hipStream_t stream) {
    constexpr int kRowsPerCTA = 4;
    const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
    hipLaunchKernelGGL((q4_gate_up_gelu_bn_u4_kernel<BN, 16, Aligned4, UseFp16X>),
                       grid, dim3(64), 0, stream, wg, wu, x, x_fp16, y, out_fp16, M, K);
}

} // namespace

// ============================================================================
// Public Runtime Architecture Helpers (per-active-device, mixed-GPU safe)
// ============================================================================

bool is_gfx11_device() noexcept {
    return g4::gpu_arch::current_device_is_rdna3();
}

bool is_gfx12_device() noexcept {
    return g4::gpu_arch::current_device_is_rdna4();
}

// ============================================================================
// 1. 31B Prefill Fused Register-Dequant Q4_0 -> FP16 WMMA Public Entry Points
// ============================================================================

void q4_prefill_gemm_31b(const void* w, const float* x, float* y,
                         int M, int N, int K,
                         const Prefill31BOptions& opts,
                         hipStream_t stream) {
    require(w && x && y, "q4_prefill_gemm_31b: null pointer");
    require(M > 0 && N >= 1 && K > 0 && (K % 32) == 0, "q4_prefill_gemm_31b: invalid shape");
    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);
    const bool two_pass = (opts.precision == WmmaPrecision31B::two_pass);
    const bool aligned4 = is_aligned4(w) && (((K >> 5) & 1) == 0);
    const auto* wb = static_cast<const unsigned char*>(w);

    auto dispatch_tile = [&](auto tp_tag, auto a4_tag) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if (N <= 16) {
            if (M <= 8192) launch_prefill_gemm_arch<TP, 64, 16, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gemm_arch<TP, 128, 16, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
        } else if (N <= 32) {
            if (M <= 8192) launch_prefill_gemm_arch<TP, 64, 32, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gemm_arch<TP, 128, 32, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
        } else if (N <= 64) {
            if (M <= 8192) launch_prefill_gemm_arch<TP, 64, 64, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gemm_arch<TP, 128, 64, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
        } else if (M <= 8192 && N <= 512) {
            if constexpr (TP) {
                launch_prefill_gemm_arch<TP, 64, 64, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            } else if (N <= 128) {
                launch_prefill_gemm_arch<TP, 64, 64, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            } else {
                // For PF_down [5376, N=256..512, 21504] 1-pass: BM=64, BN=128 gives 336 CTAs & 2x weight reuse!
                launch_prefill_gemm_arch<TP, 64, 128, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
            }
        } else if constexpr (TP) {
            launch_prefill_gemm_arch<TP, 128, 64, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
        } else {
            launch_prefill_gemm_arch<TP, 128, 128, A4>(is_rdna4, wb, x, y, M, N, K, opts.status, stream);
        }
    };

    if (two_pass) {
        if (aligned4) dispatch_tile(std::true_type{}, std::true_type{});
        else dispatch_tile(std::true_type{}, std::false_type{});
    } else {
        if (aligned4) dispatch_tile(std::false_type{}, std::true_type{});
        else dispatch_tile(std::false_type{}, std::false_type{});
    }
    check_hip(hipGetLastError());
}

void q4_prefill_qkv_31b(const QkvProj31B& proj, const float* x,
                        int N, int K,
                        const Prefill31BOptions& opt,
                        hipStream_t stream) {
    require(x && proj.w_q && proj.y_q && proj.rows_q > 0, "q4_prefill_qkv_31b: invalid Q projection");
    require(proj.w_k && proj.y_k && proj.rows_k > 0, "q4_prefill_qkv_31b: invalid K projection");
    const bool has_v = (proj.rows_v > 0);
    if (has_v) {
        require(proj.w_v && proj.y_v, "q4_prefill_qkv_31b: invalid V projection");
    } else {
        require(proj.w_v == nullptr && proj.y_v == nullptr, "q4_prefill_qkv_31b: non-null V with rows_v == 0");
    }
    require(N >= 1 && K > 0 && (K % 32) == 0, "q4_prefill_qkv_31b: invalid shape");

    const int count = has_v ? 3 : 2;
    const int total_m = proj.rows_q + proj.rows_k + (has_v ? proj.rows_v : 0);
    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);
    const bool two_pass = (opt.precision == WmmaPrecision31B::two_pass);
    const bool aligned4 = is_aligned4(proj.w_q) && is_aligned4(proj.w_k) &&
                          (!has_v || is_aligned4(proj.w_v)) && (((K >> 5) & 1) == 0);

    auto dispatch_tile = [&](auto tp_tag, auto a4_tag) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if (N <= 16) {
            if (total_m <= 8192) launch_prefill_qkv_arch<TP, 64, 16, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            else launch_prefill_qkv_arch<TP, 128, 16, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
        } else if (N <= 32) {
            if (total_m <= 8192) launch_prefill_qkv_arch<TP, 64, 32, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            else launch_prefill_qkv_arch<TP, 128, 32, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
        } else if (N <= 64) {
            if (total_m <= 8192) launch_prefill_qkv_arch<TP, 64, 64, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            else launch_prefill_qkv_arch<TP, 128, 64, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
        } else if (total_m <= 8192) {
            if constexpr (TP) {
                launch_prefill_qkv_arch<TP, 64, 64, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            } else if (N <= 512) {
                launch_prefill_qkv_arch<TP, 64, 64, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            } else {
                launch_prefill_qkv_arch<TP, 64, 128, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
            }
        } else if constexpr (TP) {
            launch_prefill_qkv_arch<TP, 128, 64, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
        } else {
            launch_prefill_qkv_arch<TP, 128, 128, A4>(is_rdna4, proj, count, x, N, K, opt.status, stream);
        }
    };

    if (two_pass) {
        if (aligned4) dispatch_tile(std::true_type{}, std::true_type{});
        else dispatch_tile(std::true_type{}, std::false_type{});
    } else {
        if (aligned4) dispatch_tile(std::false_type{}, std::true_type{});
        else dispatch_tile(std::false_type{}, std::false_type{});
    }
    check_hip(hipGetLastError());
}

void q4_prefill_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                                 const float* x, float* y,
                                 int M, int N, int K,
                                 const Prefill31BOptions& opts,
                                 hipStream_t stream) {
    require(w_gate && w_up && x && y, "q4_prefill_gate_up_gelu_31b: null pointer");
    require(M > 0 && N >= 1 && K > 0 && (K % 32) == 0, "q4_prefill_gate_up_gelu_31b: invalid shape");
    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);
    const bool two_pass = (opts.precision == WmmaPrecision31B::two_pass);
    const bool aligned4 = is_aligned4(w_gate) && is_aligned4(w_up) && (((K >> 5) & 1) == 0);
    const auto* wg = static_cast<const unsigned char*>(w_gate);
    const auto* wu = static_cast<const unsigned char*>(w_up);

    auto dispatch_tile = [&](auto tp_tag, auto a4_tag) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if (N <= 16) {
            if (M <= 8192) launch_prefill_gu_arch<TP, 64, 16, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gu_arch<TP, 128, 16, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
        } else if (N <= 32) {
            if (M <= 8192) launch_prefill_gu_arch<TP, 64, 32, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gu_arch<TP, 128, 32, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
        } else if constexpr (TP) {
            if (M <= 8192) launch_prefill_gu_arch<TP, 64, 32, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gu_arch<TP, 128, 32, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
        } else {
            if (M <= 8192 && N <= 128) launch_prefill_gu_arch<TP, 64, 64, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
            else launch_prefill_gu_arch<TP, 128, 64, A4>(is_rdna4, wg, wu, x, y, M, N, K, opts.status, stream);
        }
    };

    if (two_pass) {
        if (aligned4) dispatch_tile(std::true_type{}, std::true_type{});
        else dispatch_tile(std::true_type{}, std::false_type{});
    } else {
        if (aligned4) dispatch_tile(std::false_type{}, std::true_type{});
        else dispatch_tile(std::false_type{}, std::false_type{});
    }
    check_hip(hipGetLastError());
}

// ============================================================================
// 2. 31B MTP Verify Fused Register-Dequant Q4_0 -> FP16 WMMA & Dual-FP32 (B = 1..16+)
// ============================================================================

template <bool Aligned4>
void launch_verify_gemm_dual_f32_31b(
    const unsigned char* w, const float* x, float* y,
    int M, int K, int B, uint32_t* status, hipStream_t stream) {
    const dim3 grid(static_cast<uint32_t>((M + 31) / 32));
    const int blocks = K >> 5;
    auto disp_b = [&](auto kw_t, auto tb_t, auto ex_t) {
        constexpr int KW = decltype(kw_t)::value;
        constexpr int TB = decltype(tb_t)::value;
        constexpr bool EX = decltype(ex_t)::value;
        const dim3 block(static_cast<uint32_t>(KW * 32));
        switch (B) {
            case 3:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<3, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
            case 4:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<4, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
            case 5:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<5, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
            case 6:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<6, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
            case 7:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<7, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
            default:
                hipLaunchKernelGGL((q4_verify_gemm_dual_f32_31b_kernel<8, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w, x, y, M, K, B, status);
                break;
        }
    };
    if constexpr (Aligned4) {
        if ((blocks % 16) == 0) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::true_type{});
        } else if ((blocks % 8) == 0) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::true_type{});
        } else if (blocks >= 8) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::false_type{});
        } else {
            disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
        }
    } else {
        disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
    }
}

template <bool Aligned4>
void launch_verify_qkv_dual_f32_31b(
    const QkvProj31B& qkv, int count, const float* x,
    int K, int B, size_t batch_off, uint32_t* status, hipStream_t stream) {
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};
    QkvDescB1 d{};
    d.count = count;
    uint32_t acc_tiles = 0;
    for (int i = 0; i < count; ++i) {
        d.weights[i] = static_cast<const unsigned char*>(ws[i]);
        d.output[i] = ys[i] + batch_off * size_t(rs[i]);
        d.rows[i] = rs[i];
        acc_tiles += static_cast<uint32_t>((rs[i] + 31) / 32);
        d.tile_ends[i] = acc_tiles;
    }
    const dim3 grid(acc_tiles);
    const int blocks = K >> 5;
    auto disp_b = [&](auto kw_t, auto tb_t, auto ex_t) {
        constexpr int KW = decltype(kw_t)::value;
        constexpr int TB = decltype(tb_t)::value;
        constexpr bool EX = decltype(ex_t)::value;
        const dim3 block(static_cast<uint32_t>(KW * 32));
        switch (B) {
            case 3:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<3, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
            case 4:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<4, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
            case 5:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<5, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
            case 6:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<6, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
            case 7:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<7, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
            default:
                hipLaunchKernelGGL((q4_verify_qkv_dual_f32_31b_kernel<8, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, d, x, K, B, status);
                break;
        }
    };
    if constexpr (Aligned4) {
        if ((blocks % 16) == 0) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 16>{}, std::true_type{});
        } else if ((blocks % 8) == 0) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::true_type{});
        } else if (blocks >= 8) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::false_type{});
        } else {
            disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
        }
    } else {
        disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
    }
}

template <bool Aligned4>
void launch_verify_gu_dual_f32_31b(
    const unsigned char* w_gate, const unsigned char* w_up,
    const float* x, float* y, _Float16* out_fp16,
    int M, int K, int B, uint32_t* status, hipStream_t stream) {
    const dim3 grid(static_cast<uint32_t>((M + 31) / 32));
    const int blocks = K >> 5;
    auto disp_b = [&](auto kw_t, auto tb_t, auto ex_t) {
        constexpr int KW = decltype(kw_t)::value;
        constexpr int TB = decltype(tb_t)::value;
        constexpr bool EX = decltype(ex_t)::value;
        const dim3 block(static_cast<uint32_t>(KW * 32));
        switch (B) {
            case 3:
                hipLaunchKernelGGL((q4_verify_gate_up_gelu_dual_f32_31b_kernel<3, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w_gate, w_up, x, y, out_fp16, M, K, B, status);
                break;
            case 4:
                hipLaunchKernelGGL((q4_verify_gate_up_gelu_dual_f32_31b_kernel<4, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w_gate, w_up, x, y, out_fp16, M, K, B, status);
                break;
            case 5:
                hipLaunchKernelGGL((q4_verify_gate_up_gelu_dual_f32_31b_kernel<5, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w_gate, w_up, x, y, out_fp16, M, K, B, status);
                break;
            default:
                hipLaunchKernelGGL((q4_verify_gate_up_gelu_dual_f32_31b_kernel<6, true, KW, TB, Aligned4, EX>),
                                   grid, block, 0, stream, w_gate, w_up, x, y, out_fp16, M, K, B, status);
                break;
        }
    };
    if constexpr (Aligned4) {
        if ((blocks % 8) == 0) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::true_type{});
        } else if (blocks >= 8) {
            disp_b(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, std::false_type{});
        } else {
            disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
        }
    } else {
        disp_b(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, std::false_type{});
    }
}

void q4_gemv_bn_31b(const void* w, const float* x, float* y,
                    int M, int K, int B,
                    hipStream_t stream,
                    const _Float16* x_fp16) {
    require(w && (x || x_fp16) && y, "q4_gemv_bn_31b: null pointer");
    require(M > 0 && K > 0 && (K % 32) == 0 && B >= 1, "q4_gemv_bn_31b: invalid shape");
    if (B == 1 && x_fp16 == nullptr) {
        q4_gemv_b1_31b(w, x, y, M, K, stream);
        return;
    }
    const bool aligned4 = is_aligned4(w) && (((K >> 5) & 1) == 0);
    const bool use_fp16x = (x_fp16 != nullptr);
    const auto* wb = static_cast<const unsigned char*>(w);

    auto launch_slice = [&](int cur, size_t off) {
        const float* xb = (!use_fp16x && x) ? (x + off * size_t(K)) : nullptr;
        const _Float16* xhb = use_fp16x ? (x_fp16 + off * size_t(K)) : nullptr;
        float* yb = y + off * size_t(M);
        auto disp = [&](auto a4_t, auto fp16_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool FP16X = decltype(fp16_t)::value;
            switch (cur) {
                case 1: launch_gemv_bn_kernel<1, A4, FP16X>(wb, xb, xhb, yb, M, K, stream); break;
                case 2: launch_gemv_bn_kernel<2, A4, FP16X>(wb, xb, xhb, yb, M, K, stream); break;
                case 3: launch_gemv_bn_kernel<3, A4, FP16X>(wb, xb, xhb, yb, M, K, stream); break;
                default: launch_gemv_bn_kernel<4, A4, FP16X>(wb, xb, xhb, yb, M, K, stream); break;
            }
        };
        if (aligned4) {
            if (use_fp16x) disp(std::true_type{}, std::true_type{});
            else disp(std::true_type{}, std::false_type{});
        } else {
            if (use_fp16x) disp(std::false_type{}, std::true_type{});
            else disp(std::false_type{}, std::false_type{});
        }
    };

    for (int off = 0; off < B; off += 4) {
        launch_slice(std::min(4, B - off), size_t(off));
    }
    check_hip(hipGetLastError());
}

void q4_verify_gemm_31b(const void* w, const float* x, float* y,
                        int M, int K, int B,
                        const Verify31BOptions& opts,
                        hipStream_t stream,
                        const _Float16* x_fp16) {
    const bool two_pass = (opts.precision == WmmaPrecision31B::two_pass);
    const bool have_x = two_pass ? (x != nullptr) : (x != nullptr || x_fp16 != nullptr);
    require(w && have_x && y, "q4_verify_gemm_31b: null pointer");
    require(M > 0 && K > 0 && (K % 32) == 0 && B >= 1, "q4_verify_gemm_31b: invalid shape");
    if (B == 1 && opts.status == nullptr) {
        if (!two_pass && x_fp16 != nullptr) {
            q4_gemv_bn_31b(w, nullptr, y, M, K, 1, stream, x_fp16);
        } else {
            q4_gemv_b1_31b(w, x, y, M, K, stream);
        }
        return;
    }

    // Auto-dispatch register-resident SubWidth=16 0-LDS GEMV when measured faster:
    // - fast_fp16: untouched (M <= 4096 at B <= 4, or B == 2 without x_fp16).
    // - two_pass: B == 2 (25.5 ms) and tiny M <= 1024; B = 3..8 uses Dual-FP32 below.
    if (B <= 4 && opts.status == nullptr &&
        ((!two_pass && (M <= 4096 || (B == 2 && x_fp16 == nullptr))) ||
         (two_pass && (B == 2 || M <= 1024)))) {
        const bool use_fp16x = (!two_pass && x_fp16 != nullptr);
        q4_gemv_bn_31b(w, use_fp16x ? nullptr : x, y, M, K, B, stream, use_fp16x ? x_fp16 : nullptr);
        return;
    }

    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);
    const bool aligned4 = is_aligned4(w) && (((K >> 5) & 1) == 0);
    const auto* wb = static_cast<const unsigned char*>(w);

    auto dispatch_cfg = [&](auto tp_tag, auto a4_tag, const float* xb, const _Float16* xhb, float* yb, int cur_b) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if constexpr (TP) {
            // Strict promotion boundary (5-trial RX 7900 XTX verified):
            // Dual-FP32 wins all shapes for B=3..6, and M<=8192 (dn/og/ol) at B=7..8;
            // two_pass WMMA remains faster on M>8192 at B>=7 (up [21504x5376]) and all B>=9.
            if ((cur_b >= 3 && cur_b <= 6) || (cur_b >= 7 && cur_b <= 8 && M <= 8192)) {
                launch_verify_gemm_dual_f32_31b<A4>(wb, xb, yb, M, K, cur_b, opts.status, stream);
                return;
            }
        }
        if constexpr (!TP) {
            if (xhb != nullptr) {
                if (K >= 1024) {
                    launch_verify_gemm_fast_dx_arch<1, 8, 32, true>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
                } else {
                    launch_verify_gemm_fast_dx_arch<1, 4, 16, true>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
                }
                return;
            }
            if (K >= 1024 && cur_b <= 8) {
                launch_verify_gemm_fast_dx_arch<1, 8, 32, false>(is_rdna4, wb, xb, nullptr, yb, M, K, cur_b, opts.status, stream);
                return;
            }
        }
        // High-occupancy 128-thread (4 waves/CTA) coalesced s_w + s_xh (+ s_xl) WMMA configs:
        if (cur_b <= 8) {
            if (M <= 8192 && K >= 8192) {
                launch_verify_gemm_arch<TP, 1, 4, 16, 8, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            } else if (M <= 8192) {
                launch_verify_gemm_arch<TP, 2, 2, 8, 8, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            } else {
                launch_verify_gemm_arch<TP, 4, 1, 8, 8, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            }
        } else {
            if (M <= 8192 && K >= 8192) {
                launch_verify_gemm_arch<TP, 1, 4, 8, 16, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            } else if (M <= 8192) {
                launch_verify_gemm_arch<TP, 2, 2, 8, 16, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            } else {
                launch_verify_gemm_arch<TP, 4, 1, 8, 16, A4>(is_rdna4, wb, xb, xhb, yb, M, K, cur_b, opts.status, stream);
            }
        }
    };

    for (int off = 0; off < B; off += 16) {
        const int cur = std::min(16, B - off);
        const float* xb = x ? (x + size_t(off) * K) : nullptr;
        const _Float16* xhb = x_fp16 ? (x_fp16 + size_t(off) * K) : nullptr;
        float* yb = y + size_t(off) * M;
        if (two_pass) {
            if (aligned4) dispatch_cfg(std::true_type{}, std::true_type{}, xb, nullptr, yb, cur);
            else dispatch_cfg(std::true_type{}, std::false_type{}, xb, nullptr, yb, cur);
        } else {
            if (aligned4) dispatch_cfg(std::false_type{}, std::true_type{}, xb, xhb, yb, cur);
            else dispatch_cfg(std::false_type{}, std::false_type{}, xb, xhb, yb, cur);
        }
    }
    check_hip(hipGetLastError());
}

void q4_verify_qkv_31b(const QkvProj31B& qkv, const float* x,
                       int K, int B,
                       const Verify31BOptions& opts,
                       hipStream_t stream,
                       const _Float16* x_fp16) {
    const bool two_pass = (opts.precision == WmmaPrecision31B::two_pass);
    const bool have_x = two_pass ? (x != nullptr) : (x != nullptr || x_fp16 != nullptr);
    require(have_x && qkv.w_q && qkv.y_q && qkv.rows_q > 0, "q4_verify_qkv_31b: invalid Q projection");
    require(qkv.w_k && qkv.y_k && qkv.rows_k > 0, "q4_verify_qkv_31b: invalid K projection");
    const bool has_v = (qkv.rows_v > 0);
    if (has_v) {
        require(qkv.w_v && qkv.y_v, "q4_verify_qkv_31b: invalid V projection");
    } else {
        require(qkv.w_v == nullptr && qkv.y_v == nullptr, "q4_verify_qkv_31b: non-null V with rows_v == 0");
    }
    require(K > 0 && (K % 32) == 0 && B >= 1, "q4_verify_qkv_31b: invalid shape");
    const int count = has_v ? 3 : 2;
    const int total_m = qkv.rows_q + qkv.rows_k + (has_v ? qkv.rows_v : 0);
    const bool aligned4 = is_aligned4(qkv.w_q) && is_aligned4(qkv.w_k) &&
                          (!has_v || is_aligned4(qkv.w_v)) && (((K >> 5) & 1) == 0);

    if (B == 1 && opts.status == nullptr) {
        if (!two_pass && x_fp16 != nullptr) {
            if (aligned4) launch_qkv_bn_kernel<1, true, true>(qkv, count, nullptr, x_fp16, K, 0, stream);
            else launch_qkv_bn_kernel<1, false, true>(qkv, count, nullptr, x_fp16, K, 0, stream);
            check_hip(hipGetLastError());
        } else {
            q4_qkv_b1_31b(qkv, x, K, stream);
        }
        return;
    }

    if (B <= 4 && opts.status == nullptr &&
        ((!two_pass && (total_m <= 4096 || (B == 2 && x_fp16 == nullptr))) ||
         (two_pass && (B == 2 || total_m <= 1024)))) {
        const bool use_fp16x = (!two_pass && x_fp16 != nullptr);
        auto disp = [&](auto a4_t, auto fp16_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool FP16X = decltype(fp16_t)::value;
            switch (B) {
                case 1: launch_qkv_bn_kernel<1, A4, FP16X>(qkv, count, x, x_fp16, K, 0, stream); break;
                case 2: launch_qkv_bn_kernel<2, A4, FP16X>(qkv, count, x, x_fp16, K, 0, stream); break;
                case 3: launch_qkv_bn_kernel<3, A4, FP16X>(qkv, count, x, x_fp16, K, 0, stream); break;
                default: launch_qkv_bn_kernel<4, A4, FP16X>(qkv, count, x, x_fp16, K, 0, stream); break;
            }
        };
        if (aligned4) {
            if (use_fp16x) disp(std::true_type{}, std::true_type{});
            else disp(std::true_type{}, std::false_type{});
        } else {
            if (use_fp16x) disp(std::false_type{}, std::true_type{});
            else disp(std::false_type{}, std::false_type{});
        }
        check_hip(hipGetLastError());
        return;
    }

    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);

    auto dispatch_cfg = [&](auto tp_tag, auto a4_tag, const float* xb, const _Float16* xhb, int cur_b, size_t off) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if constexpr (TP) {
            if (cur_b >= 3 && cur_b <= 8) {
                launch_verify_qkv_dual_f32_31b<A4>(qkv, count, xb, K, cur_b, off, opts.status, stream);
                return;
            }
        }
        if constexpr (!TP) {
            if (xhb != nullptr) {
                if (K >= 1024) {
                    launch_verify_qkv_fast_dx_arch<1, 8, 32, true>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
                } else {
                    launch_verify_qkv_fast_dx_arch<1, 4, 16, true>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
                }
                return;
            }
            if (K >= 1024 && cur_b <= 8) {
                launch_verify_qkv_fast_dx_arch<1, 8, 32, false>(is_rdna4, qkv, count, xb, nullptr, K, cur_b, off, opts.status, stream);
                return;
            }
        }
        if (cur_b <= 8) {
            if (total_m <= 8192) {
                launch_verify_qkv_arch<TP, 2, 2, 8, 8, A4>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
            } else {
                launch_verify_qkv_arch<TP, 4, 1, 8, 8, A4>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
            }
        } else {
            if (total_m <= 8192) {
                launch_verify_qkv_arch<TP, 2, 2, 8, 16, A4>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
            } else {
                launch_verify_qkv_arch<TP, 4, 1, 8, 16, A4>(is_rdna4, qkv, count, xb, xhb, K, cur_b, off, opts.status, stream);
            }
        }
    };

    for (int off = 0; off < B; off += 16) {
        const int cur = std::min(16, B - off);
        const float* xb = x ? (x + size_t(off) * K) : nullptr;
        const _Float16* xhb = x_fp16 ? (x_fp16 + size_t(off) * K) : nullptr;
        if (two_pass) {
            if (aligned4) dispatch_cfg(std::true_type{}, std::true_type{}, xb, nullptr, cur, size_t(off));
            else dispatch_cfg(std::true_type{}, std::false_type{}, xb, nullptr, cur, size_t(off));
        } else {
            if (aligned4) dispatch_cfg(std::false_type{}, std::true_type{}, xb, xhb, cur, size_t(off));
            else dispatch_cfg(std::false_type{}, std::false_type{}, xb, xhb, cur, size_t(off));
        }
    }
    check_hip(hipGetLastError());
}

void q4_verify_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                                const float* x, float* y,
                                int M, int K, int B,
                                const Verify31BOptions& opts,
                                hipStream_t stream,
                                const _Float16* x_fp16,
                                _Float16* out_fp16) {
    const bool two_pass = (opts.precision == WmmaPrecision31B::two_pass);
    const bool have_x = two_pass ? (x != nullptr) : (x != nullptr || x_fp16 != nullptr);
    require(w_gate && w_up && have_x && (y || out_fp16), "q4_verify_gate_up_gelu_31b: null pointer");
    require(M > 0 && K > 0 && (K % 32) == 0 && B >= 1, "q4_verify_gate_up_gelu_31b: invalid shape");
    const bool aligned4 = is_aligned4(w_gate) && is_aligned4(w_up) && (((K >> 5) & 1) == 0);
    const auto* wg = static_cast<const unsigned char*>(w_gate);
    const auto* wu = static_cast<const unsigned char*>(w_up);

    if (B == 1 && opts.status == nullptr) {
        if (!two_pass && x_fp16 != nullptr) {
            if (aligned4) launch_gu_bn_kernel<1, true, true>(wg, wu, nullptr, x_fp16, y, out_fp16, M, K, stream);
            else launch_gu_bn_kernel<1, false, true>(wg, wu, nullptr, x_fp16, y, out_fp16, M, K, stream);
            check_hip(hipGetLastError());
        } else {
            constexpr int kRowsPerCTA = 8;
            const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
            if (aligned4) {
                hipLaunchKernelGGL((q4_gate_up_gelu_b1_u4_kernel<16, true>), grid, dim3(128), 0, stream,
                                   wg, wu, x, y, out_fp16, M, K);
            } else {
                hipLaunchKernelGGL((q4_gate_up_gelu_b1_u4_kernel<16, false>), grid, dim3(128), 0, stream,
                                   wg, wu, x, y, out_fp16, M, K);
            }
            check_hip(hipGetLastError());
        }
        return;
    }

    if (B <= 4 && opts.status == nullptr &&
        ((!two_pass && (M <= 4096 || (B == 2 && x_fp16 == nullptr))) ||
         (two_pass && (B == 2 || M <= 1024)))) {
        const bool use_fp16x = (!two_pass && x_fp16 != nullptr);
        auto disp = [&](auto a4_t, auto fp16_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool FP16X = decltype(fp16_t)::value;
            switch (B) {
                case 1: launch_gu_bn_kernel<1, A4, FP16X>(wg, wu, x, x_fp16, y, out_fp16, M, K, stream); break;
                case 2: launch_gu_bn_kernel<2, A4, FP16X>(wg, wu, x, x_fp16, y, out_fp16, M, K, stream); break;
                case 3: launch_gu_bn_kernel<3, A4, FP16X>(wg, wu, x, x_fp16, y, out_fp16, M, K, stream); break;
                default: launch_gu_bn_kernel<4, A4, FP16X>(wg, wu, x, x_fp16, y, out_fp16, M, K, stream); break;
            }
        };
        if (aligned4) {
            if (use_fp16x) disp(std::true_type{}, std::true_type{});
            else disp(std::true_type{}, std::false_type{});
        } else {
            if (use_fp16x) disp(std::false_type{}, std::true_type{});
            else disp(std::false_type{}, std::false_type{});
        }
        check_hip(hipGetLastError());
        return;
    }

    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);

    auto dispatch_cfg = [&](auto tp_tag, auto a4_tag, const float* xb, const _Float16* xhb,
                            float* yb, _Float16* yhb, int cur_b) {
        constexpr bool TP = decltype(tp_tag)::value;
        constexpr bool A4 = decltype(a4_tag)::value;
        if constexpr (TP) {
            // Strict promotion boundary (5-trial RX 7900 XTX verified):
            // Dual-FP32 wins Gate+Up+GeGLU for B=3..6; two_pass WMMA wins at B>=7.
            if (cur_b >= 3 && cur_b <= 6) {
                launch_verify_gu_dual_f32_31b<A4>(wg, wu, xb, yb, yhb, M, K, cur_b, opts.status, stream);
                return;
            }
        }
        if constexpr (!TP) {
            if (xhb != nullptr) {
                if (K >= 512) {
                    launch_verify_gu_fast_dx_arch<1, 8, 16, true>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
                } else {
                    launch_verify_gu_fast_dx_arch<1, 4, 8, true>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
                }
                return;
            }
            if (K >= 512) {
                launch_verify_gu_fast_dx_arch<1, 8, 16, false>(is_rdna4, wg, wu, xb, nullptr, yb, yhb, M, K, cur_b, opts.status, stream);
            } else {
                launch_verify_gu_fast_dx_arch<1, 4, 8, false>(is_rdna4, wg, wu, xb, nullptr, yb, yhb, M, K, cur_b, opts.status, stream);
            }
            return;
        }
        if (cur_b <= 8) {
            if (M <= 8192) {
                launch_verify_gu_arch<TP, 2, 2, 8, 8, A4>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
            } else {
                launch_verify_gu_arch<TP, 4, 1, 8, 8, A4>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
            }
        } else {
            if (M <= 8192) {
                launch_verify_gu_arch<TP, 2, 2, 8, 16, A4>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
            } else {
                launch_verify_gu_arch<TP, 4, 1, 8, 16, A4>(is_rdna4, wg, wu, xb, xhb, yb, yhb, M, K, cur_b, opts.status, stream);
            }
        }
    };

    for (int off = 0; off < B; off += 16) {
        const int cur = std::min(16, B - off);
        const float* xb = x ? (x + size_t(off) * K) : nullptr;
        const _Float16* xhb = x_fp16 ? (x_fp16 + size_t(off) * K) : nullptr;
        float* yb = y ? (y + size_t(off) * M) : nullptr;
        _Float16* yhb = out_fp16 ? (out_fp16 + size_t(off) * M) : nullptr;
        if (two_pass) {
            if (aligned4) dispatch_cfg(std::true_type{}, std::true_type{}, xb, nullptr, yb, yhb, cur);
            else dispatch_cfg(std::true_type{}, std::false_type{}, xb, nullptr, yb, yhb, cur);
        } else {
            if (aligned4) dispatch_cfg(std::false_type{}, std::true_type{}, xb, xhb, yb, yhb, cur);
            else dispatch_cfg(std::false_type{}, std::false_type{}, xb, xhb, yb, yhb, cur);
        }
    }
    check_hip(hipGetLastError());
}

// ============================================================================
// 3. High-BW Vectorized B = 1 GEMV, Fused QKV, Fused Gate+Up+GeGLU & LM Head
// ============================================================================

void q4_gemv_b1_31b(const void* w, const float* x, float* y,
                    int M, int K, hipStream_t stream) {
    require(w && x && y, "q4_gemv_b1_31b: null pointer");
    require(M > 0 && K > 0 && (K % 32) == 0, "q4_gemv_b1_31b: invalid shape");
    const bool aligned4 = is_aligned4(w) && (((K >> 5) & 1) == 0);
    const auto* wb = static_cast<const unsigned char*>(w);
    if (K >= 8192 && M <= 8192) {
        constexpr int kRowsPerCTA = 16;
        const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
        if (aligned4) {
            hipLaunchKernelGGL((q4_gemv_b1_u4_quadrow_kernel<true>), grid, dim3(128), 0, stream, wb, x, y, M, K);
        } else {
            hipLaunchKernelGGL((q4_gemv_b1_u4_quadrow_kernel<false>), grid, dim3(128), 0, stream, wb, x, y, M, K);
        }
    } else {
        constexpr int kRowsPerCTA = 8;
        const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
        if (aligned4) {
            hipLaunchKernelGGL((q4_gemv_b1_u4_kernel<16, true>), grid, dim3(128), 0, stream, wb, x, y, M, K);
        } else {
            hipLaunchKernelGGL((q4_gemv_b1_u4_kernel<16, false>), grid, dim3(128), 0, stream, wb, x, y, M, K);
        }
    }
    check_hip(hipGetLastError());
}

void q4_qkv_b1_31b(const QkvProj31B& qkv, const float* x,
                   int K, hipStream_t stream) {
    require(x && qkv.w_q && qkv.y_q && qkv.rows_q > 0, "q4_qkv_b1_31b: invalid Q projection");
    require(qkv.w_k && qkv.y_k && qkv.rows_k > 0, "q4_qkv_b1_31b: invalid K projection");
    const bool has_v = (qkv.rows_v > 0);
    if (has_v) {
        require(qkv.w_v && qkv.y_v, "q4_qkv_b1_31b: invalid V projection");
    } else {
        require(qkv.w_v == nullptr && qkv.y_v == nullptr, "q4_qkv_b1_31b: non-null V with rows_v == 0");
    }
    require(K > 0 && (K % 32) == 0, "q4_qkv_b1_31b: invalid K");

    const int count = has_v ? 3 : 2;
    const bool aligned4 = is_aligned4(qkv.w_q) && is_aligned4(qkv.w_k) &&
                          (!has_v || is_aligned4(qkv.w_v)) && (((K >> 5) & 1) == 0);
    const void* ws[3] = {qkv.w_q, qkv.w_k, qkv.w_v};
    float* ys[3] = {qkv.y_q, qkv.y_k, qkv.y_v};
    const int rs[3] = {qkv.rows_q, qkv.rows_k, qkv.rows_v};

    constexpr int kSubWidth = 16;
    constexpr int kRowsPerCTA = 8;
    QkvDescB1 d{};
    d.count = count;
    uint32_t acc_tiles = 0;
    for (int i = 0; i < count; ++i) {
        d.weights[i] = static_cast<const unsigned char*>(ws[i]);
        d.output[i] = ys[i];
        d.rows[i] = rs[i];
        acc_tiles += static_cast<uint32_t>((rs[i] + kRowsPerCTA - 1) / kRowsPerCTA);
        d.tile_ends[i] = acc_tiles;
    }
    if (aligned4) {
        hipLaunchKernelGGL((q4_qkv_b1_u4_kernel<kSubWidth, true>), dim3(acc_tiles), dim3(128), 0, stream, d, x, K);
    } else {
        hipLaunchKernelGGL((q4_qkv_b1_u4_kernel<kSubWidth, false>), dim3(acc_tiles), dim3(128), 0, stream, d, x, K);
    }
    check_hip(hipGetLastError());
}

void q4_gate_up_gelu_b1_31b(const void* w_gate, const void* w_up,
                            const float* x, float* y,
                            int M, int K, hipStream_t stream) {
    require(w_gate && w_up && x && y, "q4_gate_up_gelu_b1_31b: null pointer");
    require(M > 0 && K > 0 && (K % 32) == 0, "q4_gate_up_gelu_b1_31b: invalid shape");
    const bool aligned4 = is_aligned4(w_gate) && is_aligned4(w_up) && (((K >> 5) & 1) == 0);
    const auto* wg = static_cast<const unsigned char*>(w_gate);
    const auto* wu = static_cast<const unsigned char*>(w_up);

    constexpr int kSubWidth = 16;
    constexpr int kRowsPerCTA = 8;
    const dim3 grid(static_cast<uint32_t>((M + kRowsPerCTA - 1) / kRowsPerCTA));
    if (aligned4) {
        hipLaunchKernelGGL((q4_gate_up_gelu_b1_u4_kernel<kSubWidth, true>), grid, dim3(128), 0, stream,
                           wg, wu, x, y, nullptr, M, K);
    } else {
        hipLaunchKernelGGL((q4_gate_up_gelu_b1_u4_kernel<kSubWidth, false>), grid, dim3(128), 0, stream,
                           wg, wu, x, y, nullptr, M, K);
    }
    check_hip(hipGetLastError());
}

size_t q4_lm_head_argmax_31b_workspace_bytes(int vocab) {
    require(vocab >= 1, "q4_lm_head_argmax_31b_workspace_bytes: vocab must be >= 1");
    const int blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));
    return size_t(blocks) * sizeof(LmPartial31B);
}

void q4_lm_head_argmax_31b(const void* w_embd, const float* x,
                           int vocab, int K,
                           int32_t* out_id,
                           float* out_max_logit,
                           float* out_max_prob,
                           void* workspace, size_t workspace_bytes,
                           float softcap,
                           bool nontemporal,
                           float* out_logits,
                           hipStream_t stream) {
    require(w_embd && x && out_id && workspace, "q4_lm_head_argmax_31b: null pointer");
    require(vocab >= 1 && K > 0 && (K % 32) == 0, "q4_lm_head_argmax_31b: invalid shape");
    require(std::isfinite(softcap) && softcap >= 0.0f, "q4_lm_head_argmax_31b: invalid softcap");
    const size_t need = q4_lm_head_argmax_31b_workspace_bytes(vocab);
    require(workspace_bytes >= need, "q4_lm_head_argmax_31b: workspace too small");

    const int num_blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));
    const bool aligned4 = is_aligned4(w_embd) && (((K >> 5) & 1) == 0);
    const bool compute_prob = (out_max_prob != nullptr);
    const auto* wb = static_cast<const unsigned char*>(w_embd);
    auto* partials = static_cast<LmPartial31B*>(workspace);

    auto launch_s1 = [&](auto a4_t, auto nt_t, auto cp_t) {
        constexpr bool A4 = decltype(a4_t)::value;
        constexpr bool NT = decltype(nt_t)::value;
        constexpr bool CP = decltype(cp_t)::value;
        hipLaunchKernelGGL((q4_lm_head_argmax_stage1_kernel<16, A4, NT, CP>),
                           dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                           wb, x, vocab, K, softcap, out_logits, partials);
    };

    auto dispatch_cp = [&](auto a4_t, auto nt_t) {
        if (compute_prob) launch_s1(a4_t, nt_t, std::true_type{});
        else launch_s1(a4_t, nt_t, std::false_type{});
    };

    if (aligned4) {
        if (nontemporal) dispatch_cp(std::true_type{}, std::true_type{});
        else dispatch_cp(std::true_type{}, std::false_type{});
    } else {
        if (nontemporal) dispatch_cp(std::false_type{}, std::true_type{});
        else dispatch_cp(std::false_type{}, std::false_type{});
    }

    if (compute_prob) {
        hipLaunchKernelGGL((q4_lm_head_argmax_stage2_kernel<true>),
                           dim3(1), dim3(256), 0, stream,
                           partials, num_blocks, out_id, out_max_logit, out_max_prob);
    } else {
        hipLaunchKernelGGL((q4_lm_head_argmax_stage2_kernel<false>),
                           dim3(1), dim3(256), 0, stream,
                           partials, num_blocks, out_id, out_max_logit, out_max_prob);
    }
    check_hip(hipGetLastError());
}

// ============================================================================
// 4. Batched Fused Verify LM Head Argmax (B=1..16+) & Top-2 Softmax (B=1..4+)
// ============================================================================

size_t q4_verify_lm_head_ws_bytes_31b(int vocab, int B) {
    require(vocab >= 1 && B >= 1, "q4_verify_lm_head_ws_bytes_31b: invalid shape");
    const int blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));
    const int chunk_b = std::min(B, 16);
    return size_t(chunk_b) * size_t(blocks) * sizeof(LmArgmaxPartialLocal31B);
}

void q4_verify_lm_head_argmax_31b(const void* w_embd, const float* x,
                                  int vocab, int K, int B,
                                  int32_t* out_ids,
                                  void* ws, size_t ws_bytes,
                                  float softcap,
                                  bool nontemporal,
                                  hipStream_t stream,
                                  WmmaPrecision31B precision,
                                  const _Float16* x_fp16) {
    const bool fast_dx = (precision == WmmaPrecision31B::fast_fp16) && (B >= 5);
    require(w_embd && (x || (fast_dx && x_fp16)) && out_ids && ws,
            "q4_verify_lm_head_argmax_31b: null pointer");
    require(vocab >= 1 && K > 0 && (K % 32) == 0 && B >= 1, "q4_verify_lm_head_argmax_31b: invalid shape");
    require(std::isfinite(softcap) && softcap >= 0.0f, "q4_verify_lm_head_argmax_31b: invalid softcap");
    const size_t need = q4_verify_lm_head_ws_bytes_31b(vocab, B);
    require(ws_bytes >= need, "q4_verify_lm_head_argmax_31b: workspace too small");

    if (B == 1) {
        q4_lm_head_argmax_31b(w_embd, x, vocab, K, out_ids, nullptr, nullptr,
                              ws, ws_bytes, softcap, nontemporal, nullptr, stream);
        return;
    }

    const bool aligned4 = is_aligned4(w_embd) && (((K >> 5) & 1) == 0);
    const auto* wb = static_cast<const unsigned char*>(w_embd);
    auto* partials = static_cast<LmArgmaxPartialLocal31B*>(ws);
    const int num_blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));

    if (B <= 4) {
        auto launch_bn = [&](auto a4_t, auto nt_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool NT = decltype(nt_t)::value;
            switch (B) {
                case 2:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_bn_stage1_kernel<2, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, x, vocab, K, softcap, partials);
                    break;
                case 3:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_bn_stage1_kernel<3, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, x, vocab, K, softcap, partials);
                    break;
                default:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_bn_stage1_kernel<4, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, x, vocab, K, softcap, partials);
                    break;
            }
        };
        if (aligned4) {
            if (nontemporal) launch_bn(std::true_type{}, std::true_type{});
            else launch_bn(std::true_type{}, std::false_type{});
        } else {
            if (nontemporal) launch_bn(std::false_type{}, std::true_type{});
            else launch_bn(std::false_type{}, std::false_type{});
        }
        hipLaunchKernelGGL(q4_verify_lm_head_argmax_stage2_kernel,
                           dim3(static_cast<uint32_t>(B)), dim3(256), 0, stream,
                           partials, num_blocks, out_ids);
        check_hip(hipGetLastError());
        return;
    }

    const bool is_rdna4 = (require_wmma_arch() == g4::gpu_arch::WmmaArch::rdna4);
    if (fast_dx) {
        const bool use_fp16_x = (x_fp16 != nullptr);
        const bool use_nt = nontemporal && aligned4;
        for (int off = 0; off < B; off += 16) {
            const int cur = std::min(16, B - off);
            const float* xb = x ? (x + size_t(off) * K) : nullptr;
            const _Float16* xhb = x_fp16 ? (x_fp16 + size_t(off) * K) : nullptr;
            int32_t* outb = out_ids + off;

            auto launch_dx = [&](auto fp16_t, auto nt_t) {
                constexpr bool F16 = decltype(fp16_t)::value;
                constexpr bool NT = decltype(nt_t)::value;
                if (is_rdna4) {
                    hipLaunchKernelGGL((arch_gfx12::verify_lm_head_argmax_fast_dx_gfx12<1, 8, 32, F16, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(256), 0, stream,
                                       wb, xb, xhb, vocab, K, cur, softcap,
                                       reinterpret_cast<arch_gfx12::LmArgmaxPartial31B*>(partials));
                } else {
                    hipLaunchKernelGGL((arch_gfx11::verify_lm_head_argmax_fast_dx_gfx11<1, 8, 32, F16, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(256), 0, stream,
                                       wb, xb, xhb, vocab, K, cur, softcap,
                                       reinterpret_cast<arch_gfx11::LmArgmaxPartial31B*>(partials));
                }
            };
            if (use_fp16_x) {
                if (use_nt) launch_dx(std::true_type{}, std::true_type{});
                else launch_dx(std::true_type{}, std::false_type{});
            } else {
                if (use_nt) launch_dx(std::false_type{}, std::true_type{});
                else launch_dx(std::false_type{}, std::false_type{});
            }
            hipLaunchKernelGGL(q4_verify_lm_head_argmax_stage2_kernel,
                               dim3(static_cast<uint32_t>(cur)), dim3(256), 0, stream,
                               partials, num_blocks, outb);
        }
        check_hip(hipGetLastError());
        return;
    }

    // Under two_pass, use 24-bit FP32-exact 0-LDS multi-vector NT GEMV (1x HBM weight read,
    // exact FP32 accumulation) to match target-only B=1 on 1-ULP near-ties!
    for (int off = 0; off < B; off += 16) {
        const int cur = std::min(16, B - off);
        const float* xb = x + size_t(off) * K;
        int32_t* outb = out_ids + off;

        auto launch_f32 = [&](auto a4_t, auto nt_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool NT = decltype(nt_t)::value;
            switch (cur) {
                case 5:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<5, true, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, cur, softcap, partials);
                    break;
                case 6:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<6, true, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, cur, softcap, partials);
                    break;
                case 7:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<7, true, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, cur, softcap, partials);
                    break;
                case 8:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<8, true, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, cur, softcap, partials);
                    break;
                case 16:
                    hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<16, true, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, cur, softcap, partials);
                    break;
                default:
                    if (cur <= 8) {
                        hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<8, false, A4, NT>),
                                           dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                           wb, xb, vocab, K, cur, softcap, partials);
                    } else {
                        hipLaunchKernelGGL((q4_verify_lm_head_argmax_f32_nt_stage1_kernel<16, false, A4, NT>),
                                           dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                           wb, xb, vocab, K, cur, softcap, partials);
                    }
                    break;
            }
        };
        if (aligned4) {
            if (nontemporal) launch_f32(std::true_type{}, std::true_type{});
            else launch_f32(std::true_type{}, std::false_type{});
        } else {
            if (nontemporal) launch_f32(std::false_type{}, std::true_type{});
            else launch_f32(std::false_type{}, std::false_type{});
        }
        hipLaunchKernelGGL(q4_verify_lm_head_argmax_stage2_kernel,
                           dim3(static_cast<uint32_t>(cur)), dim3(256), 0, stream,
                           partials, num_blocks, outb);
    }
    check_hip(hipGetLastError());
}

size_t q4_lm_head_top2_batch_ws_bytes_31b(int vocab, int B) {
    require(vocab >= 1 && B >= 1, "q4_lm_head_top2_batch_ws_bytes_31b: invalid shape");
    const int blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));
    const int chunk_b = std::min(B, 4);
    return size_t(chunk_b) * size_t(blocks) * sizeof(LmTop2Partial31B);
}

void q4_lm_head_top2_batch_31b(const void* w_embd, const float* x,
                               int vocab, int K, int B,
                               void* out_top2_prob31b,
                               void* ws, size_t ws_bytes,
                               bool nontemporal,
                               hipStream_t stream) {
    require(w_embd && x && out_top2_prob31b && ws, "q4_lm_head_top2_batch_31b: null pointer");
    require(vocab >= 1 && K > 0 && (K % 32) == 0 && B >= 1, "q4_lm_head_top2_batch_31b: invalid shape");
    const size_t need = q4_lm_head_top2_batch_ws_bytes_31b(vocab, B);
    require(ws_bytes >= need, "q4_lm_head_top2_batch_31b: workspace too small");

    const bool aligned4 = is_aligned4(w_embd) && (((K >> 5) & 1) == 0);
    const auto* wb = static_cast<const unsigned char*>(w_embd);
    auto* partials = static_cast<LmTop2Partial31B*>(ws);
    auto* out = static_cast<Top2ProbOut31B*>(out_top2_prob31b);
    const int num_blocks = std::min(kLmHeadMaxBlocks, std::max(1, (vocab + 31) / 32));

    for (int off = 0; off < B; off += 4) {
        const int cur = std::min(4, B - off);
        const float* xb = x + size_t(off) * K;
        Top2ProbOut31B* outb = out + off;

        auto launch_s1 = [&](auto a4_t, auto nt_t) {
            constexpr bool A4 = decltype(a4_t)::value;
            constexpr bool NT = decltype(nt_t)::value;
            switch (cur) {
                case 1:
                    hipLaunchKernelGGL((q4_lm_head_top2_stage1_kernel<1, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, partials);
                    break;
                case 2:
                    hipLaunchKernelGGL((q4_lm_head_top2_stage1_kernel<2, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, partials);
                    break;
                case 3:
                    hipLaunchKernelGGL((q4_lm_head_top2_stage1_kernel<3, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, partials);
                    break;
                default:
                    hipLaunchKernelGGL((q4_lm_head_top2_stage1_kernel<4, 16, A4, NT>),
                                       dim3(static_cast<uint32_t>(num_blocks)), dim3(128), 0, stream,
                                       wb, xb, vocab, K, partials);
                    break;
            }
        };

        if (aligned4) {
            if (nontemporal) launch_s1(std::true_type{}, std::true_type{});
            else launch_s1(std::true_type{}, std::false_type{});
        } else {
            if (nontemporal) launch_s1(std::false_type{}, std::true_type{});
            else launch_s1(std::false_type{}, std::false_type{});
        }

        hipLaunchKernelGGL(q4_lm_head_top2_stage2_kernel,
                           dim3(static_cast<uint32_t>(cur)), dim3(256), 0, stream,
                           partials, num_blocks, outb);
    }
    check_hip(hipGetLastError());
}

} // namespace g4::gpu::m31b
