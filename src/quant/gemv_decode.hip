// Tier 2 high-bandwidth fused decode GEMV and MoE Top-K GEMV across all 21 GGML types.
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32) with:
//   - Cooperative CTA-prologue LDS LUT preloading (1-8 KiB per IQ format)
//   - Cooperative CTA-prologue on-the-fly LdsQ8_1 activation quantization (zero extra launch)
//   - Native v_dot4_i32_iu8 (sudot4/dp4a), 4-SGPR v_perm_b32 (IQ4_NL/IQ4_XS/MXFP4),
//     full-rate v_mul_u32_u24 IQ2/IQ3 sign negation, and __popc parity ksigns
//   - Exact FP32-activation reference path (GemvActMode::fp32_ref) for all 21 types
//   - Zero VGPR spills on both gfx1100 and gfx1201.
//
// Quantization math verified against vendor/llama.cpp (ggml-quants.c, vecdotq.cuh)
// at commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License).

#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx11/dot_ops.hpp"
#include "arch/gfx11/quant_wmma_gfx11.hpp"
#include "arch/gfx12/dot_ops.hpp"
#include "arch/gfx12/quant_wmma_gfx12.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace g4::quant {
namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(e));
    }
}

// ============================================================================
// Low-level Device Primitives (RDNA3 gfx11 + RDNA4 gfx12 Wave32)
// ============================================================================

__device__ __forceinline__ int32_t arch_dp4a(int32_t a, int32_t b, int32_t acc) {
#if G4_DEVICE_WMMA_GFX11
    return arch_gfx11::dp4a_s8(a, b, acc);
#elif G4_DEVICE_WMMA_GFX12
    return arch_gfx12::dp4a_s8(a, b, acc);
#else
    const auto* pa = reinterpret_cast<const int8_t*>(&a);
    const auto* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint32_t arch_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
#if G4_DEVICE_WMMA_GFX11
    return arch_gfx11::byte_perm(hi, lo, sel);
#elif G4_DEVICE_WMMA_GFX12
    return arch_gfx12::byte_perm(hi, lo, sel);
#else
    const uint64_t src = (static_cast<uint64_t>(hi) << 32) | lo;
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 7u;
        out |= static_cast<uint32_t>((src >> (8 * s)) & 0xFFu) << (8 * i);
    }
    return out;
#endif
}

__device__ __forceinline__ uint32_t arch_mul24(uint32_t a, uint32_t b) {
#if G4_DEVICE_WMMA_GFX11
    return arch_gfx11::mul_u24(a, b);
#elif G4_DEVICE_WMMA_GFX12
    return arch_gfx12::mul_u24(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ uint32_t load_u32(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint16_t load_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint2 load_u2(const void* p) {
    uint2 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 load_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

using nt_u32x4    = uint32_t __attribute__((ext_vector_type(4)));
using nt_u32x2    = uint32_t __attribute__((ext_vector_type(2)));
using nt_u32x4_u1 = nt_u32x4 __attribute__((aligned(1)));
using nt_u32x2_u1 = nt_u32x2 __attribute__((aligned(1)));
using nt_u32_u1   = uint32_t __attribute__((aligned(1)));
using nt_u16_u1   = uint16_t __attribute__((aligned(1)));
using nt_u32x4_a4 = nt_u32x4 __attribute__((aligned(4)));
using nt_u32x2_a4 = nt_u32x2 __attribute__((aligned(4)));
using nt_u32_a4   = uint32_t __attribute__((aligned(4)));
using nt_u16_a2   = uint16_t __attribute__((aligned(2)));

template <bool NonTemporal>
__device__ __forceinline__ uint4 load_aligned_u4(const uint4* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint2 load_aligned_u2(const uint2* p) {
    if constexpr (NonTemporal) {
        const nt_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x2*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint32_t load_aligned_u32(const uint32_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t load_aligned_u16(const uint16_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ int8_t load_aligned_i8(const int8_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint4 load_a4_u4(const void* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(static_cast<const nt_u32x4_a4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        const nt_u32x4 v = *static_cast<const nt_u32x4_a4*>(p);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint2 load_a4_u2(const void* p) {
    if constexpr (NonTemporal) {
        const nt_u32x2 v = __builtin_nontemporal_load(static_cast<const nt_u32x2_a4*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        const nt_u32x2 v = *static_cast<const nt_u32x2_a4*>(p);
        return make_uint2(v[0], v[1]);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint32_t load_a4_u32(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u32_a4*>(p));
    } else {
        return *static_cast<const nt_u32_a4*>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t load_a2_u16(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u16_a2*>(p));
    } else {
        return *static_cast<const nt_u16_a2*>(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint4 load_u4_nt(const void* p) {
    if constexpr (NonTemporal) {
        const nt_u32x4 v = __builtin_nontemporal_load(static_cast<const nt_u32x4_u1*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return load_u4(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint2 load_u2_nt(const void* p) {
    if constexpr (NonTemporal) {
        const nt_u32x2 v = __builtin_nontemporal_load(static_cast<const nt_u32x2_u1*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return load_u2(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint32_t load_u32_nt(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u32_u1*>(p));
    } else {
        return load_u32(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint16_t load_u16_nt(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const nt_u16_u1*>(p));
    } else {
        return load_u16(p);
    }
}

template <bool NonTemporal>
__device__ __forceinline__ uint8_t load_u8_nt(const uint8_t* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// 4-SGPR zero-LDS 16-entry int8 LUT lookup using v_perm_b32.
__device__ __forceinline__ int2 lut16_perm_pair(uint32_t q4,
                                                uint32_t p0, uint32_t p1,
                                                uint32_t p2, uint32_t p3) {
    const uint32_t qe = q4;
    const uint32_t qo = q4 >> 4;
    const uint32_t el = arch_perm(p1, p0, qe & 0x07070707u);
    const uint32_t ol = arch_perm(p1, p0, qo & 0x07070707u);
    const uint32_t eh = arch_perm(p3, p2, qe & 0x07070707u);
    const uint32_t oh = arch_perm(p3, p2, qo & 0x07070707u);
    const uint32_t me = 0x03020100u | ((qe & 0x08080808u) >> 1);
    const uint32_t mo = 0x03020100u | ((qo & 0x08080808u) >> 1);
    return make_int2(static_cast<int>(arch_perm(eh, el, me)),
                     static_cast<int>(arch_perm(oh, ol, mo)));
}

// Unpacks 7-bit ksigns_iq2xs code into 8-bit sign mask using __popc parity (0 LDS).
__device__ __forceinline__ uint32_t unpack_ksigns_7bit(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

// Fast carry-free sign negation of 4 strictly-positive bytes (in [1..62]) in grid32
// using 4 sign bits s4 (bit k == 1 negates byte k). Uses 6 full-rate 1-cycle VALU ops.
__device__ __forceinline__ int32_t apply_signs_4bytes(uint32_t grid32, uint32_t s4) {
    const uint32_t b = arch_mul24(s4 & 0x0Fu, 0x00204081u) & 0x01010101u;
    const uint32_t mask = (b << 8) - b;
    return static_cast<int32_t>((grid32 ^ mask) + b);
}

// Converts packed 6-bit unsigned values [0..63] to signed two's-complement int8 [-32..31].
// Bit-identical across all 64^4 inputs: +0x60 maps [0..63] to [0x60..0x9F] (zero inter-byte carry),
// and ^0x80 maps [0x60..0x7F]->[0xE0..0xFF] (-32..-1) and [0x80..0x9F]->[0x00..0x1F] (0..31).
__device__ __forceinline__ int32_t q6_to_signed4(uint32_t q6_u4) {
    return static_cast<int32_t>((q6_u4 + 0x60606060u) ^ 0x80808080u);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q,
                                                     uint8_t& d_out, uint8_t& m_out) {
    if (j < 4) {
        d_out = q[j] & 63u;
        m_out = q[j + 4] & 63u;
    } else {
        d_out = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m_out = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

// Single-load 16-byte header unpack for Q4_K / Q5_K ({d, dmin, scales[12]}):
// Replaces 10 divergent byte global loads with 1 global_load_b128 + branchless bit ops.
__device__ __forceinline__ void unpack_q4k_hdr_scales(const uint4 hdr, int g,
                                                      float& d, float& dmin,
                                                      uint32_t& sc0, uint32_t& m0,
                                                      uint32_t& sc1, uint32_t& m1) {
    d    = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    dmin = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0 = hdr.y;
    const uint32_t s1 = hdr.z;
    const uint32_t s2 = hdr.w;
    const int sh = (g & 1) << 4;
    const uint32_t s0_p = s0 >> sh;
    const uint32_t s1_p = s1 >> sh;
    const uint32_t s2_p = s2 >> sh;
    const uint32_t sc_lo = s0_p & 0x3F3Fu;
    const uint32_t m_lo  = s1_p & 0x3F3Fu;
    const uint32_t sc_hi = (s2_p & 0x0F0Fu) | ((s0_p >> 2) & 0x3030u);
    const uint32_t m_hi  = ((s2_p >> 4) & 0x0F0Fu) | ((s1_p >> 2) & 0x3030u);
    const uint32_t sc_pair = (g < 2) ? sc_lo : sc_hi;
    const uint32_t m_pair  = (g < 2) ? m_lo  : m_hi;
    sc0 = sc_pair & 0xFFu;
    sc1 = (sc_pair >> 8) & 0xFFu;
    m0  = m_pair & 0xFFu;
    m1  = (m_pair >> 8) & 0xFFu;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
    if constexpr (Width >= 32) v += __shfl_xor(v, 16, 32);
    if constexpr (Width >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (Width >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (Width >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (Width >= 2)  v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// Cooperative On-the-Fly LdsQ8_1 Activation Quantizer (8 lanes per 32-elem block)
// ============================================================================

__device__ __forceinline__ void quantize_slice_to_lds_q8_1(const float* __restrict__ x_base,
                                                           LdsQ8_1* __restrict__ dst_lds,
                                                           int num_blk32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int ngrps = nthreads >> 3;

    for (int b = grp; b < num_blk32; b += ngrps) {
        float4 v;
        __builtin_memcpy(&v, x_base + static_cast<size_t>(b) * 32 + sub * 4, sizeof(float4));
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        const int q0 = __float2int_rn(v.x * id);
        const int q1 = __float2int_rn(v.y * id);
        const int q2 = __float2int_rn(v.z * id);
        const int q3 = __float2int_rn(v.w * id);

        const uint32_t packed =
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
        reinterpret_cast<uint32_t*>(dst_lds[b].qs)[sub] = packed;

        int sum_q = q0 + q1 + q2 + q3;
        sum_q += __shfl_xor(sum_q, 4, 32);
        sum_q += __shfl_xor(sum_q, 2, 32);
        sum_q += __shfl_xor(sum_q, 1, 32);
        if (sub == 0) {
            dst_lds[b].d = d;
            dst_lds[b].s = d * static_cast<float>(sum_q);
        }
    }
}

__device__ __forceinline__ void copy_global_q8_1_to_lds(const BlockQ8_1* __restrict__ src,
                                                        LdsQ8_1* __restrict__ dst_lds,
                                                        int num_blk32) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int ngrps = nthreads >> 3;
    for (int b = grp; b < num_blk32; b += ngrps) {
        reinterpret_cast<uint32_t*>(dst_lds[b].qs)[sub] = load_u32(src[b].qs + sub * 4);
        if (sub == 0) {
            dst_lds[b].d = fp16_bits_to_f32(src[b].d);
            dst_lds[b].s = fp16_bits_to_f32(src[b].s);
        }
    }
}

// Standalone global quant_q8_1_vec kernel (8 lanes per 32-element block -> 32 blocks/CTA).
__global__ __launch_bounds__(256)
void k_quant_q8_1_vec(const float* __restrict__ x,
                      BlockQ8_1* __restrict__ dst,
                      int rows, int num_blk32) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= rows) return;
    const int b = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int sub = static_cast<int>(threadIdx.x) & 7;
    if (b >= num_blk32) return;

    const float* xb = x + (static_cast<size_t>(row) * num_blk32 + b) * 32;
    float4 v;
    __builtin_memcpy(&v, xb + sub * 4, sizeof(float4));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = __float2int_rn(v.x * id);
    const int q1 = __float2int_rn(v.y * id);
    const int q2 = __float2int_rn(v.z * id);
    const int q3 = __float2int_rn(v.w * id);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);

    BlockQ8_1& out_b = dst[static_cast<size_t>(row) * num_blk32 + b];
    __builtin_memcpy(out_b.qs + sub * 4, &packed, sizeof(uint32_t));

    int sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub == 0) {
        const __half dh = __float2half(d);
        const __half sh = __float2half(d * static_cast<float>(sum_q));
        __builtin_memcpy(&out_b.d, &dh, sizeof(uint16_t));
        __builtin_memcpy(&out_b.s, &sh, sizeof(uint16_t));
    }
}

// Zero-LDS in-register quantizer for a 32-element block split across 2 adjacent lanes
// (sub2 = lane & 1 in {0, 1}). Uses 1 __shfl_xor(..., 1) and zero shared memory / barriers.
__device__ __forceinline__ void quantize_half_blk32_reg(const float* __restrict__ x_blk,
                                                        int sub2,
                                                        int32_t& u0, int32_t& u1,
                                                        int32_t& u2, int32_t& u3,
                                                        float& d_out) {
    float4 v0, v1, v2, v3;
    const float* p = x_blk + sub2 * 16;
    __builtin_memcpy(&v0, p +  0, sizeof(float4));
    __builtin_memcpy(&v1, p +  4, sizeof(float4));
    __builtin_memcpy(&v2, p +  8, sizeof(float4));
    __builtin_memcpy(&v3, p + 12, sizeof(float4));

    float amax0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    float amax1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float amax2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
    float amax3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
    float amax = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    d_out = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    auto pack4 = [id](float4 v) -> int32_t {
        const int q0 = __float2int_rn(v.x * id);
        const int q1 = __float2int_rn(v.y * id);
        const int q2 = __float2int_rn(v.z * id);
        const int q3 = __float2int_rn(v.w * id);
        return static_cast<int32_t>(
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24));
    };
    u0 = pack4(v0);
    u1 = pack4(v1);
    u2 = pack4(v2);
    u3 = pack4(v3);
}

__device__ __forceinline__ void quantize_half_blk32_reg_with_s(const float* __restrict__ x_blk,
                                                               int sub2,
                                                               uint4& u_out,
                                                               float& d_out,
                                                               float& s_out) {
    float4 v0, v1, v2, v3;
    const float* p = x_blk + sub2 * 16;
    __builtin_memcpy(&v0, p +  0, sizeof(float4));
    __builtin_memcpy(&v1, p +  4, sizeof(float4));
    __builtin_memcpy(&v2, p +  8, sizeof(float4));
    __builtin_memcpy(&v3, p + 12, sizeof(float4));

    float amax0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    float amax1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float amax2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
    float amax3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
    float amax = fmaxf(fmaxf(amax0, amax1), fmaxf(amax2, amax3));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    d_out = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int sum_q = 0;
    auto pack4 = [id, &sum_q](float4 v) -> uint32_t {
        const int q0 = __float2int_rn(v.x * id);
        const int q1 = __float2int_rn(v.y * id);
        const int q2 = __float2int_rn(v.z * id);
        const int q3 = __float2int_rn(v.w * id);
        sum_q += (q0 + q1) + (q2 + q3);
        return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    };
    u_out.x = pack4(v0);
    u_out.y = pack4(v1);
    u_out.z = pack4(v2);
    u_out.w = pack4(v3);
    sum_q += __shfl_xor(sum_q, 1, 32);
    s_out = (sub2 == 0) ? (d_out * static_cast<float>(sum_q)) : 0.0f;
}

__device__ __forceinline__ void load_half_blk32_q8_1(const BlockQ8_1* __restrict__ xb,
                                                     int sub2,
                                                     int32_t& u0, int32_t& u1,
                                                     int32_t& u2, int32_t& u3,
                                                     float& d_out) {
    d_out = fp16_bits_to_f32(xb->d);
    const uint4 q = load_u4(xb->qs + sub2 * 16);
    u0 = static_cast<int32_t>(q.x);
    u1 = static_cast<int32_t>(q.y);
    u2 = static_cast<int32_t>(q.z);
    u3 = static_cast<int32_t>(q.w);
}

template <bool NonTemporal = false>
__device__ __forceinline__ float dot_q8_0_2lanes_reg(const uint8_t* __restrict__ bp,
                                                     int sub2,
                                                     int32_t u0, int32_t u1,
                                                     int32_t u2, int32_t u3,
                                                     float dx) {
    const float dw = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
    const uint4 w4 = load_u4_nt<NonTemporal>(bp + 2 + sub2 * 16);
    int32_t sumi = arch_dp4a(static_cast<int32_t>(w4.x), u0, 0);
    sumi = arch_dp4a(static_cast<int32_t>(w4.y), u1, sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.z), u2, sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.w), u3, sumi);
    return (dw * dx) * static_cast<float>(sumi);
}

// --- Q6_K: direct from global BlockQ8_1 (zero LDS, L0-cache resident for K <= 4096) ---
template <bool NonTemporal = false>
__device__ __forceinline__ float dot_q6_K_16lanes_q8_1(const uint8_t* __restrict__ bp,
                                                       const BlockQ8_1* __restrict__ x8,
                                                       int sub16) {
    const int is_hi32 = sub16 >> 3;
    const int l4      = sub16 & 7;
    const int is_sc   = l4 >> 2;
    const int base16  = static_cast<int>(threadIdx.x & 16);

    const uint32_t ql0     = load_u32_nt<NonTemporal>(bp +       sub16 * 4);
    const uint32_t ql1     = load_u32_nt<NonTemporal>(bp + 64  + sub16 * 4);
    const uint32_t qh_mine = load_u32_nt<NonTemporal>(bp + 128 + sub16 * 4);
    const uint32_t qh_peer = __shfl_xor(qh_mine, 8, 32);

    const int sc_mine = static_cast<int>(static_cast<int8_t>(load_u8_nt<NonTemporal>(bp + 192 + sub16)));
    const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp + 208));

    const uint32_t qh_h0 = (is_hi32 == 0) ? qh_mine : (qh_peer >> 2);
    const uint32_t qh_h1 = (is_hi32 == 0) ? qh_peer : (qh_mine >> 2);

    const int32_t q0_lo = q6_to_signed4((ql0 & 0x0F0F0F0Fu)        | ((qh_h0 << 4) & 0x30303030u));
    const int32_t q0_hi = q6_to_signed4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh_h0        & 0x30303030u));
    const int32_t q1_lo = q6_to_signed4((ql1 & 0x0F0F0F0Fu)        | ((qh_h1 << 4) & 0x30303030u));
    const int32_t q1_hi = q6_to_signed4(((ql1 >> 4) & 0x0F0F0F0Fu) | (qh_h1        & 0x30303030u));

    const int sc_idx0 = base16 + (is_hi32 << 1) + is_sc;
    const int s0 = __shfl(sc_mine, sc_idx0 +  0, 32);
    const int s1 = __shfl(sc_mine, sc_idx0 +  4, 32);
    const int s2 = __shfl(sc_mine, sc_idx0 +  8, 32);
    const int s3 = __shfl(sc_mine, sc_idx0 + 12, 32);

    const BlockQ8_1& xb0 = x8[0 + is_hi32];
    const BlockQ8_1& xb1 = x8[2 + is_hi32];
    const BlockQ8_1& xb2 = x8[4 + is_hi32];
    const BlockQ8_1& xb3 = x8[6 + is_hi32];

    const int32_t u0 = static_cast<int32_t>(load_u32(xb0.qs + l4 * 4));
    const int32_t u1 = static_cast<int32_t>(load_u32(xb1.qs + l4 * 4));
    const int32_t u2 = static_cast<int32_t>(load_u32(xb2.qs + l4 * 4));
    const int32_t u3 = static_cast<int32_t>(load_u32(xb3.qs + l4 * 4));

    float sum = 0.0f;
    sum = __builtin_fmaf(fp16_bits_to_f32(xb0.d) * static_cast<float>(s0), static_cast<float>(arch_dp4a(q0_lo, u0, 0)), sum);
    sum = __builtin_fmaf(fp16_bits_to_f32(xb1.d) * static_cast<float>(s1), static_cast<float>(arch_dp4a(q0_hi, u1, 0)), sum);
    sum = __builtin_fmaf(fp16_bits_to_f32(xb2.d) * static_cast<float>(s2), static_cast<float>(arch_dp4a(q1_lo, u2, 0)), sum);
    sum = __builtin_fmaf(fp16_bits_to_f32(xb3.d) * static_cast<float>(s3), static_cast<float>(arch_dp4a(q1_hi, u3, 0)), sum);
    return d * sum;
}

// ============================================================================
// Block Dot-Product Device Helpers (q8_1 dp4a path)
// ============================================================================

// --- Q6_K: 16 lanes per 256-elem super-block (sub16 in 0..15) ---
// 100% contiguous 64-byte coalesced loads of ql[0..63], ql[64..127], qh[0..63],
// and 16-byte coalesced load of scales[0..15] with 1-cycle wave32 shuffles!
__device__ __forceinline__ float dot_q6_K_16lanes(const uint8_t* __restrict__ bp,
                                                  const LdsQ8_1* __restrict__ x8,
                                                  int sub16) {
    const int is_hi32 = sub16 >> 3; // 0 (lanes 0..7) or 1 (lanes 8..15)
    const int l4      = sub16 & 7;  // 0..7
    const int is_sc   = l4 >> 2;    // 0..1
    const int base16  = static_cast<int>(threadIdx.x & 16);

    const uint32_t ql0     = load_u32(bp +       sub16 * 4); // ql[0..63] coalesced 64B
    const uint32_t ql1     = load_u32(bp + 64  + sub16 * 4); // ql[64..127] coalesced 64B
    const uint32_t qh_mine = load_u32(bp + 128 + sub16 * 4); // qh[0..63] coalesced 64B
    const uint32_t qh_peer = __shfl_xor(qh_mine, 8, 32);

    const int sc_mine = static_cast<int>(static_cast<int8_t>(bp[192 + sub16])); // scales[0..15] coalesced 16B
    const float d = fp16_bits_to_f32(load_u16(bp + 208));

    const uint32_t qh_h0 = (is_hi32 == 0) ? qh_mine : (qh_peer >> 2);
    const uint32_t qh_h1 = (is_hi32 == 0) ? qh_peer : (qh_mine >> 2);

    const int32_t q0_lo = q6_to_signed4((ql0 & 0x0F0F0F0Fu)        | ((qh_h0 << 4) & 0x30303030u));
    const int32_t q0_hi = q6_to_signed4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh_h0        & 0x30303030u));
    const int32_t q1_lo = q6_to_signed4((ql1 & 0x0F0F0F0Fu)        | ((qh_h1 << 4) & 0x30303030u));
    const int32_t q1_hi = q6_to_signed4(((ql1 >> 4) & 0x0F0F0F0Fu) | (qh_h1        & 0x30303030u));

    const int sc_idx0 = base16 + (is_hi32 << 1) + is_sc;
    const int s0 = __shfl(sc_mine, sc_idx0 +  0, 32);
    const int s1 = __shfl(sc_mine, sc_idx0 +  4, 32);
    const int s2 = __shfl(sc_mine, sc_idx0 +  8, 32);
    const int s3 = __shfl(sc_mine, sc_idx0 + 12, 32);

    const LdsQ8_1& xb0 = x8[0 + is_hi32];
    const LdsQ8_1& xb1 = x8[2 + is_hi32];
    const LdsQ8_1& xb2 = x8[4 + is_hi32];
    const LdsQ8_1& xb3 = x8[6 + is_hi32];

    const int32_t u0 = reinterpret_cast<const int32_t*>(xb0.qs)[l4];
    const int32_t u1 = reinterpret_cast<const int32_t*>(xb1.qs)[l4];
    const int32_t u2 = reinterpret_cast<const int32_t*>(xb2.qs)[l4];
    const int32_t u3 = reinterpret_cast<const int32_t*>(xb3.qs)[l4];

    float sum = 0.0f;
    sum = __builtin_fmaf(xb0.d * static_cast<float>(s0), static_cast<float>(arch_dp4a(q0_lo, u0, 0)), sum);
    sum = __builtin_fmaf(xb1.d * static_cast<float>(s1), static_cast<float>(arch_dp4a(q0_hi, u1, 0)), sum);
    sum = __builtin_fmaf(xb2.d * static_cast<float>(s2), static_cast<float>(arch_dp4a(q1_lo, u2, 0)), sum);
    sum = __builtin_fmaf(xb3.d * static_cast<float>(s3), static_cast<float>(arch_dp4a(q1_hi, u3, 0)), sum);
    return d * sum;
}

__device__ __forceinline__ float xblk_d(const LdsQ8_1& x)   { return x.d; }
__device__ __forceinline__ float xblk_s(const LdsQ8_1& x)   { return x.s; }
__device__ __forceinline__ float xblk_d(const BlockQ8_1& x) { return fp16_bits_to_f32(x.d); }
__device__ __forceinline__ float xblk_s(const BlockQ8_1& x) { return fp16_bits_to_f32(x.s); }
__device__ __forceinline__ int32_t xblk_u32(const LdsQ8_1& x, int i)   { return reinterpret_cast<const int32_t*>(x.qs)[i]; }
__device__ __forceinline__ int32_t xblk_u32(const BlockQ8_1& x, int i) { return static_cast<int32_t>(load_u32(x.qs + i * 4)); }

template <typename T, int N>
__device__ __forceinline__ void load_lut_to_lds_nosync(T* __restrict__ lds,
                                                       const T* __restrict__ src) {
    constexpr int kBytes = N * static_cast<int>(sizeof(T));
    if constexpr ((kBytes % 16) == 0 && alignof(T) >= 4) {
        constexpr int kVecCount = kBytes / 16;
        uint4* dst4 = reinterpret_cast<uint4*>(lds);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int i = static_cast<int>(threadIdx.x); i < kVecCount; i += static_cast<int>(blockDim.x)) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < N; i += static_cast<int>(blockDim.x)) {
            lds[i] = src[i];
        }
    }
}

// Zero-LDS in-register 8-lane quantizer for a 32-element block (l4 = lane & 7 in 0..7).
// Uses 3 __shfl_xor(..., 4/2/1) inside each 8-lane aligned subgroup, zero LDS, zero barriers.
__device__ __forceinline__ void quantize_blk32_8lanes_reg(const float* __restrict__ x_blk32,
                                                          int l4,
                                                          int32_t& u_out,
                                                          float& d_out) {
    float4 v;
    __builtin_memcpy(&v, x_blk32 + l4 * 4, sizeof(float4));
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    d_out = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = __float2int_rn(v.x * id);
    const int q1 = __float2int_rn(v.y * id);
    const int q2 = __float2int_rn(v.z * id);
    const int q3 = __float2int_rn(v.w * id);
    u_out = static_cast<int32_t>(
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24));
}

template <bool NonTemporal = false>
__device__ __forceinline__ float dot_q6_K_16lanes_reg(const uint8_t* __restrict__ bp,
                                                      int sub16,
                                                      int32_t u0, int32_t u1, int32_t u2, int32_t u3,
                                                      float d0, float d1, float d2, float d3) {
    const int is_hi32 = sub16 >> 3;
    const int l4      = sub16 & 7;
    const int is_sc   = l4 >> 2;
    const int base16  = static_cast<int>(threadIdx.x & 16);

    const uint32_t ql0     = load_u32_nt<NonTemporal>(bp +       sub16 * 4);
    const uint32_t ql1     = load_u32_nt<NonTemporal>(bp + 64  + sub16 * 4);
    const uint32_t qh_mine = load_u32_nt<NonTemporal>(bp + 128 + sub16 * 4);
    const uint32_t qh_peer = __shfl_xor(qh_mine, 8, 32);

    const int sc_mine = static_cast<int>(static_cast<int8_t>(load_u8_nt<NonTemporal>(bp + 192 + sub16)));
    const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp + 208));

    const uint32_t qh_h0 = (is_hi32 == 0) ? qh_mine : (qh_peer >> 2);
    const uint32_t qh_h1 = (is_hi32 == 0) ? qh_peer : (qh_mine >> 2);

    const int32_t q0_lo = q6_to_signed4((ql0 & 0x0F0F0F0Fu)        | ((qh_h0 << 4) & 0x30303030u));
    const int32_t q0_hi = q6_to_signed4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh_h0        & 0x30303030u));
    const int32_t q1_lo = q6_to_signed4((ql1 & 0x0F0F0F0Fu)        | ((qh_h1 << 4) & 0x30303030u));
    const int32_t q1_hi = q6_to_signed4(((ql1 >> 4) & 0x0F0F0F0Fu) | (qh_h1        & 0x30303030u));

    const int sc_idx0 = base16 + (is_hi32 << 1) + is_sc;
    const int s0 = __shfl(sc_mine, sc_idx0 +  0, 32);
    const int s1 = __shfl(sc_mine, sc_idx0 +  4, 32);
    const int s2 = __shfl(sc_mine, sc_idx0 +  8, 32);
    const int s3 = __shfl(sc_mine, sc_idx0 + 12, 32);

    float sum = 0.0f;
    sum = __builtin_fmaf(d0 * static_cast<float>(s0), static_cast<float>(arch_dp4a(q0_lo, u0, 0)), sum);
    sum = __builtin_fmaf(d1 * static_cast<float>(s1), static_cast<float>(arch_dp4a(q0_hi, u1, 0)), sum);
    sum = __builtin_fmaf(d2 * static_cast<float>(s2), static_cast<float>(arch_dp4a(q1_lo, u2, 0)), sum);
    sum = __builtin_fmaf(d3 * static_cast<float>(s3), static_cast<float>(arch_dp4a(q1_hi, u3, 0)), sum);
    return d * sum;
}

// --- Q8_0: 2 lanes per 32-elem block using 128-bit uint4 loads (sub2 in 0..1) ---
template <typename XBlock>
__device__ __forceinline__ float dot_q8_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8,
                                                 int sub2) {
    const float dw = fp16_bits_to_f32(load_u16(bp));
    const uint4 w4 = load_u4(bp + 2 + sub2 * 16);
    int32_t sumi = arch_dp4a(static_cast<int32_t>(w4.x), xblk_u32(x8, sub2 * 4 + 0), 0);
    sumi = arch_dp4a(static_cast<int32_t>(w4.y), xblk_u32(x8, sub2 * 4 + 1), sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.z), xblk_u32(x8, sub2 * 4 + 2), sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.w), xblk_u32(x8, sub2 * 4 + 3), sumi);
    return (dw * xblk_d(x8)) * static_cast<float>(sumi);
}

// --- Q8_0: 4 lanes per 32-elem block (sub4 in 0..3) ---
template <typename XBlock>
__device__ __forceinline__ float dot_q8_0_4lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8,
                                                 int sub4) {
    const float dw = fp16_bits_to_f32(load_u16(bp));
    const int32_t w0 = static_cast<int32_t>(load_u32(bp + 2 + sub4 * 8 + 0));
    const int32_t w1 = static_cast<int32_t>(load_u32(bp + 2 + sub4 * 8 + 4));
    int32_t sumi = arch_dp4a(w0, xblk_u32(x8, sub4 * 2 + 0), 0);
    sumi = arch_dp4a(w1, xblk_u32(x8, sub4 * 2 + 1), sumi);
    return (dw * xblk_d(x8)) * static_cast<float>(sumi);
}

// --- Block-32 family: 2 lanes per 32-elem block (sub2 in 0..1) ---
template <typename XBlock>
__device__ __forceinline__ float dot_q4_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q = load_u32(bp + 2 + idx * 4);
        sumi = arch_dp4a(static_cast<int32_t>(q & 0x0F0F0F0Fu), xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(static_cast<int32_t>((q >> 4) & 0x0F0F0F0Fu), xblk_u32(x8, idx + 4), sumi);
    }
    const float corr = (sub2 == 0) ? (-8.0f * xblk_s(x8)) : 0.0f;
    return d * __builtin_fmaf(xblk_d(x8), static_cast<float>(sumi), corr);
}

template <typename XBlock>
__device__ __forceinline__ float dot_q4_1_2lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float m = fp16_bits_to_f32(load_u16(bp + 2));
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q = load_u32(bp + 4 + idx * 4);
        sumi = arch_dp4a(static_cast<int32_t>(q & 0x0F0F0F0Fu), xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(static_cast<int32_t>((q >> 4) & 0x0F0F0F0Fu), xblk_u32(x8, idx + 4), sumi);
    }
    const float corr = (sub2 == 0) ? (m * xblk_s(x8)) : 0.0f;
    return __builtin_fmaf(d * xblk_d(x8), static_cast<float>(sumi), corr);
}

template <typename XBlock>
__device__ __forceinline__ float dot_q5_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t qh_all = load_u32(bp + 2);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t vl = load_u32(bp + 6 + idx * 4);
        const uint32_t vh = qh_all >> (4 * idx);
        uint32_t vi0 = (vl & 0x0F0F0F0Fu)
                     | ((vh <<  4) & 0x00000010u)
                     | ((vh << 11) & 0x00001000u)
                     | ((vh << 18) & 0x00100000u)
                     | ((vh << 25) & 0x10000000u);
        uint32_t vi1 = ((vl >> 4) & 0x0F0F0F0Fu)
                     | ((vh >> 12) & 0x00000010u)
                     | ((vh >>  5) & 0x00001000u)
                     | ((vh <<  2) & 0x00100000u)
                     | ((vh <<  9) & 0x10000000u);
        sumi = arch_dp4a(static_cast<int32_t>(vi0), xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(static_cast<int32_t>(vi1), xblk_u32(x8, idx + 4), sumi);
    }
    const float corr = (sub2 == 0) ? (-16.0f * xblk_s(x8)) : 0.0f;
    return d * __builtin_fmaf(xblk_d(x8), static_cast<float>(sumi), corr);
}

template <typename XBlock>
__device__ __forceinline__ float dot_q5_1_2lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float m = fp16_bits_to_f32(load_u16(bp + 2));
    const uint32_t qh_all = load_u32(bp + 4);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t vl = load_u32(bp + 8 + idx * 4);
        const uint32_t vh = qh_all >> (4 * idx);
        uint32_t vi0 = (vl & 0x0F0F0F0Fu)
                     | ((vh <<  4) & 0x00000010u)
                     | ((vh << 11) & 0x00001000u)
                     | ((vh << 18) & 0x00100000u)
                     | ((vh << 25) & 0x10000000u);
        uint32_t vi1 = ((vl >> 4) & 0x0F0F0F0Fu)
                     | ((vh >> 12) & 0x00000010u)
                     | ((vh >>  5) & 0x00001000u)
                     | ((vh <<  2) & 0x00100000u)
                     | ((vh <<  9) & 0x10000000u);
        sumi = arch_dp4a(static_cast<int32_t>(vi0), xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(static_cast<int32_t>(vi1), xblk_u32(x8, idx + 4), sumi);
    }
    const float corr = (sub2 == 0) ? (m * xblk_s(x8)) : 0.0f;
    return __builtin_fmaf(d * xblk_d(x8), static_cast<float>(sumi), corr);
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq4_nl_2lanes(const uint8_t* __restrict__ bp,
                                                   const XBlock& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q4 = load_u32(bp + 2 + idx * 4);
        const int2 v = lut16_perm_pair(q4, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        sumi = arch_dp4a(v.x, xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(v.y, xblk_u32(x8, idx + 4), sumi);
    }
    return (d * xblk_d(x8)) * static_cast<float>(sumi);
}

template <typename XBlock>
__device__ __forceinline__ float dot_mxfp4_2lanes(const uint8_t* __restrict__ bp,
                                                  const XBlock& x8, int sub2) {
    const float d = e8m0_to_fp32_half(bp[0]);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q4 = load_u32(bp + 1 + idx * 4);
        const int2 v = lut16_perm_pair(q4, kMxfp4Perm0, kMxfp4Perm1, kMxfp4Perm2, kMxfp4Perm3);
        sumi = arch_dp4a(v.x, xblk_u32(x8, idx), sumi);
        sumi = arch_dp4a(v.y, xblk_u32(x8, idx + 4), sumi);
    }
    return (d * xblk_d(x8)) * static_cast<float>(sumi);
}

// --- Super-block (256-elem) K/IQ family: 8 lanes per super-block (sub8 in 0..7) ---

template <typename XBlock>
__device__ __forceinline__ float dot_q2_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock* __restrict__ x8, int sub8) {
    const int n_half = sub8 >> 2;
    const int chunk  = sub8 & 3;
    const int sub_hi = chunk >> 1;
    const int w_off  = (chunk & 1) << 1;

    const uint32_t q0 = load_u32(bp + 16 + 32 * n_half + 8 * chunk + 0);
    const uint32_t q1 = load_u32(bp + 16 + 32 * n_half + 8 * chunk + 4);
    const float d = fp16_bits_to_f32(load_u16(bp + 80));
    const float dmin = fp16_bits_to_f32(load_u16(bp + 82));

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t sc = bp[8 * n_half + 2 * j + sub_hi];
        const XBlock& xb = x8[4 * n_half + j];
        const int32_t u0 = xblk_u32(xb, 4 * sub_hi + w_off + 0);
        const int32_t u1 = xblk_u32(xb, 4 * sub_hi + w_off + 1);
        const int32_t v0 = static_cast<int32_t>((q0 >> (2 * j)) & 0x03030303u);
        const int32_t v1 = static_cast<int32_t>((q1 >> (2 * j)) & 0x03030303u);
        const int32_t sd = arch_dp4a(v1, u1, arch_dp4a(v0, u0, 0));
        const int32_t sm = arch_dp4a(0x01010101, u1, arch_dp4a(0x01010101, u0, 0));
        const float xd = xblk_d(xb);
        sumf_d = __builtin_fmaf(xd, static_cast<float>(sd * static_cast<int>(sc & 0x0Fu)), sumf_d);
        sumf_m = __builtin_fmaf(xd, static_cast<float>(sm * static_cast<int>(sc >> 4)), sumf_m);
    }
    return d * sumf_d - dmin * sumf_m;
}

template <typename XBlock>
__device__ __forceinline__ float dot_q3_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock* __restrict__ x8, int sub8) {
    const int n_half = sub8 >> 2;
    const int chunk  = sub8 & 3;
    const int sub_hi = chunk >> 1;
    const int w_off  = (chunk & 1) << 1;

    const uint32_t hm0 = load_u32(bp + 8 * chunk + 0);
    const uint32_t hm1 = load_u32(bp + 8 * chunk + 4);
    const uint32_t q0  = load_u32(bp + 32 + 32 * n_half + 8 * chunk + 0);
    const uint32_t q1  = load_u32(bp + 32 + 32 * n_half + 8 * chunk + 4);
    const float d_all  = fp16_bits_to_f32(load_u16(bp + 108));

    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t s0_raw = load_u32(bp + 96);
    const uint32_t s1_raw = load_u32(bp + 100);
    const uint32_t tmp    = load_u32(bp + 104);
    const uint32_t a0 = (s0_raw & kmask2) | (((tmp >> 0) & kmask1) << 4);
    const uint32_t a1 = (s1_raw & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const uint32_t a2 = ((s0_raw >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    const uint32_t a3 = ((s1_raw >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    const uint32_t sc_w0 = (n_half == 0) ? a0 : a2;
    const uint32_t sc_w1 = (n_half == 0) ? a1 : a3;
    const int sub_shift  = sub_hi << 3;

    float sumf = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sw = (j < 2) ? sc_w0 : sc_w1;
        const int sc_byte = static_cast<int>(static_cast<int8_t>((sw >> (sub_shift + ((j & 1) << 4))) & 0xFFu));
        const int sc = sc_byte - 32;
        const XBlock& xb = x8[4 * n_half + j];
        const int32_t u0 = xblk_u32(xb, 4 * sub_hi + w_off + 0);
        const int32_t u1 = xblk_u32(xb, 4 * sub_hi + w_off + 1);
        const int hm_sh = 4 * n_half + j;
        const int32_t v0 = static_cast<int32_t>(((q0 >> (2 * j)) & 0x03030303u) |
                                                (((hm0 >> hm_sh) << 2) & 0x04040404u));
        const int32_t v1 = static_cast<int32_t>(((q1 >> (2 * j)) & 0x03030303u) |
                                                (((hm1 >> hm_sh) << 2) & 0x04040404u));
        int32_t sumi = arch_dp4a(v0, u0, 0);
        sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u0, sumi);
        sumi = arch_dp4a(v1, u1, sumi);
        sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u1, sumi);
        sumf = __builtin_fmaf(xblk_d(xb), static_cast<float>(sumi * sc), sumf);
    }
    return d_all * sumf;
}

template <typename XBlock>
__device__ __forceinline__ float dot_q4_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock* __restrict__ x8, int sub8) {
    const int g = sub8 >> 1;      // 0..3 (64-elem group)
    const int half = sub8 & 1;    // 0..1 (16-byte slice of qs)
    float d, dmin;
    uint32_t sc0, m0, sc1, m1;
    unpack_q4k_hdr_scales(load_u4(bp), g, d, dmin, sc0, m0, sc1, m1);

    const XBlock& xb0 = x8[2 * g + 0];
    const XBlock& xb1 = x8[2 * g + 1];
    const uint4 qv = load_u4(bp + 16 + 32 * g + 16 * half);

    int32_t sumi0 = arch_dp4a(static_cast<int32_t>(qv.x & 0x0F0F0F0Fu), xblk_u32(xb0, half * 4 + 0), 0);
    sumi0 = arch_dp4a(static_cast<int32_t>(qv.y & 0x0F0F0F0Fu), xblk_u32(xb0, half * 4 + 1), sumi0);
    sumi0 = arch_dp4a(static_cast<int32_t>(qv.z & 0x0F0F0F0Fu), xblk_u32(xb0, half * 4 + 2), sumi0);
    sumi0 = arch_dp4a(static_cast<int32_t>(qv.w & 0x0F0F0F0Fu), xblk_u32(xb0, half * 4 + 3), sumi0);

    int32_t sumi1 = arch_dp4a(static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu), xblk_u32(xb1, half * 4 + 0), 0);
    sumi1 = arch_dp4a(static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu), xblk_u32(xb1, half * 4 + 1), sumi1);
    sumi1 = arch_dp4a(static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu), xblk_u32(xb1, half * 4 + 2), sumi1);
    sumi1 = arch_dp4a(static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu), xblk_u32(xb1, half * 4 + 3), sumi1);

    const float fd = xblk_d(xb0) * static_cast<float>(sumi0 * static_cast<int>(sc0))
                   + xblk_d(xb1) * static_cast<float>(sumi1 * static_cast<int>(sc1));
    const float fm = (half == 0)
                   ? (xblk_s(xb0) * static_cast<float>(m0) + xblk_s(xb1) * static_cast<float>(m1))
                   : 0.0f;
    return d * fd - dmin * fm;
}

template <typename XBlock>
__device__ __forceinline__ float dot_q5_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const XBlock* __restrict__ x8, int sub8) {
    const int g = sub8 >> 1;
    const int half = sub8 & 1;
    float d, dmin;
    uint32_t sc0, m0, sc1, m1;
    unpack_q4k_hdr_scales(load_u4(bp), g, d, dmin, sc0, m0, sc1, m1);

    const XBlock& xb0 = x8[2 * g + 0];
    const XBlock& xb1 = x8[2 * g + 1];
    const uint4 qhv = load_u4(bp + 16 + 16 * half);
    const uint4 qlv = load_u4(bp + 48 + 32 * g + 16 * half);
    const int sh0 = 2 * g;
    const int sh1 = 2 * g + 1;

    int32_t sumi0 = arch_dp4a(static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u)), xblk_u32(xb0, half * 4 + 0), 0);
    sumi0 = arch_dp4a(static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u)), xblk_u32(xb0, half * 4 + 1), sumi0);
    sumi0 = arch_dp4a(static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u)), xblk_u32(xb0, half * 4 + 2), sumi0);
    sumi0 = arch_dp4a(static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u)), xblk_u32(xb0, half * 4 + 3), sumi0);

    int32_t sumi1 = arch_dp4a(static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u)), xblk_u32(xb1, half * 4 + 0), 0);
    sumi1 = arch_dp4a(static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u)), xblk_u32(xb1, half * 4 + 1), sumi1);
    sumi1 = arch_dp4a(static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u)), xblk_u32(xb1, half * 4 + 2), sumi1);
    sumi1 = arch_dp4a(static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u)), xblk_u32(xb1, half * 4 + 3), sumi1);

    const float fd = xblk_d(xb0) * static_cast<float>(sumi0 * static_cast<int>(sc0))
                   + xblk_d(xb1) * static_cast<float>(sumi1 * static_cast<int>(sc1));
    const float fm = (half == 0)
                   ? (xblk_s(xb0) * static_cast<float>(m0) + xblk_s(xb1) * static_cast<float>(m1))
                   : 0.0f;
    return d * fd - dmin * fm;
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq4_xs_8lanes(const uint8_t* __restrict__ bp,
                                                   const XBlock* __restrict__ x8, int sub8) {
    const uint2 hdr = load_u2(bp);
    const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const uint32_t scales_h = hdr.x >> 16;
    const uint32_t scales_l = hdr.y;
    const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                    (((scales_h >> (2 * sub8)) & 3u) << 4));
    const XBlock& xb = x8[sub8];
    const uint4 qv = load_u4(bp + 8 + 16 * sub8);

    const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
    const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
    const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
    const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
    int32_t sumi = arch_dp4a(v0.x, xblk_u32(xb, 0), 0);
    sumi = arch_dp4a(v0.y, xblk_u32(xb, 4), sumi);
    sumi = arch_dp4a(v1.x, xblk_u32(xb, 1), sumi);
    sumi = arch_dp4a(v1.y, xblk_u32(xb, 5), sumi);
    sumi = arch_dp4a(v2.x, xblk_u32(xb, 2), sumi);
    sumi = arch_dp4a(v2.y, xblk_u32(xb, 6), sumi);
    sumi = arch_dp4a(v3.x, xblk_u32(xb, 3), sumi);
    sumi = arch_dp4a(v3.y, xblk_u32(xb, 7), sumi);
    return (d * xblk_d(xb)) * static_cast<float>((ls - 32) * sumi);
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq2_xxs_8lanes(const uint8_t* __restrict__ bp,
                                                    const XBlock* __restrict__ x8,
                                                    const uint64_t* __restrict__ grid_lds,
                                                    int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t aux0 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t aux1 = load_u32(bp + 2 + 8 * sub8 + 4);
    const XBlock& xb = x8[sub8];

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g64 = grid_lds[(aux0 >> (8 * l)) & 0xFFu];
        const uint32_t s8 = unpack_ksigns_7bit(aux1 >> (7 * l));
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        sumi = arch_dp4a(g0, xblk_u32(xb, 2 * l + 0), sumi);
        sumi = arch_dp4a(g1, xblk_u32(xb, 2 * l + 1), sumi);
    }
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    return (db * xblk_d(xb)) * static_cast<float>(sumi);
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq2_xs_8lanes(const uint8_t* __restrict__ bp,
                                                   const XBlock* __restrict__ x8,
                                                   const uint64_t* __restrict__ grid_lds,
                                                   int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t q01 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t q23 = load_u32(bp + 2 + 8 * sub8 + 4);
    const uint8_t sc = bp[66 + sub8];
    const XBlock& xb = x8[sub8];

    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q16 = (l < 2) ? ((q01 >> (16 * l)) & 0xFFFFu) : ((q23 >> (16 * (l - 2))) & 0xFFFFu);
        const uint64_t g64 = grid_lds[q16 & 511u];
        const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        if (l < 2) {
            sumi0 = arch_dp4a(g0, xblk_u32(xb, 2 * l + 0), sumi0);
            sumi0 = arch_dp4a(g1, xblk_u32(xb, 2 * l + 1), sumi0);
        } else {
            sumi1 = arch_dp4a(g0, xblk_u32(xb, 2 * l + 0), sumi1);
            sumi1 = arch_dp4a(g1, xblk_u32(xb, 2 * l + 1), sumi1);
        }
    }
    const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
    const float s1 = 0.5f + static_cast<float>(sc >> 4);
    return (d * xblk_d(xb) * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq2_s_8lanes(const uint8_t* __restrict__ bp,
                                                  const XBlock* __restrict__ x8,
                                                  const uint64_t* __restrict__ grid_lds,
                                                  int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t qlo4 = load_u32(bp + 2 + 4 * sub8);
    const uint32_t s4   = load_u32(bp + 34 + 4 * sub8);
    const uint32_t qh   = bp[66 + sub8];
    const uint8_t  sc   = bp[74 + sub8];
    const XBlock& xb    = x8[sub8];

    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qlo4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = grid_lds[idx];
        const uint32_t s8  = (s4 >> (8 * l)) & 0xFFu;
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        if (l < 2) {
            sumi0 = arch_dp4a(g0, xblk_u32(xb, 2 * l + 0), sumi0);
            sumi0 = arch_dp4a(g1, xblk_u32(xb, 2 * l + 1), sumi0);
        } else {
            sumi1 = arch_dp4a(g0, xblk_u32(xb, 2 * l + 0), sumi1);
            sumi1 = arch_dp4a(g1, xblk_u32(xb, 2 * l + 1), sumi1);
        }
    }
    const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
    const float s1 = 0.5f + static_cast<float>(sc >> 4);
    return (d * xblk_d(xb) * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq3_xxs_8lanes(const uint8_t* __restrict__ bp,
                                                    const XBlock* __restrict__ x8,
                                                    const uint32_t* __restrict__ grid_lds,
                                                    int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint2 q0123 = load_u2(bp + 2 + 8 * sub8);
    const uint32_t q01 = q0123.x;
    const uint32_t q23 = q0123.y;
    const uint32_t aux32 = load_u32(bp + 66 + 4 * sub8);
    const XBlock& xb = x8[sub8];

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)));
        const uint32_t g1 = grid_lds[qw & 0xFFu];
        const uint32_t g2 = grid_lds[(qw >> 8) & 0xFFu];
        const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
        const int32_t v1 = apply_signs_4bytes(g1, s8);
        const int32_t v2 = apply_signs_4bytes(g2, s8 >> 4);
        sumi = arch_dp4a(v1, xblk_u32(xb, 2 * l + 0), sumi);
        sumi = arch_dp4a(v2, xblk_u32(xb, 2 * l + 1), sumi);
    }
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    return (db * xblk_d(xb)) * static_cast<float>(sumi);
}

template <typename XBlock>
__device__ __forceinline__ float dot_iq3_s_8lanes(const uint8_t* __restrict__ bp,
                                                  const XBlock* __restrict__ x8,
                                                  const uint32_t* __restrict__ grid_lds,
                                                  int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint2 q0123 = load_u2(bp + 2 + 8 * sub8);
    const uint32_t q01 = q0123.x;
    const uint32_t q23 = q0123.y;
    const uint32_t qh  = bp[66 + sub8];
    const uint32_t s4  = load_u32(bp + 74 + 4 * sub8);
    const uint8_t  sc  = bp[106 + (sub8 >> 1)];
    const uint32_t ls  = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
    const XBlock& xb   = x8[sub8];

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)));
        const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
        const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
        const uint32_t s8   = (s4 >> (8 * l)) & 0xFFu;
        const int32_t v1 = apply_signs_4bytes(grid_lds[idx1], s8);
        const int32_t v2 = apply_signs_4bytes(grid_lds[idx2], s8 >> 4);
        sumi = arch_dp4a(v1, xblk_u32(xb, 2 * l + 0), sumi);
        sumi = arch_dp4a(v2, xblk_u32(xb, 2 * l + 1), sumi);
    }
    return (d * xblk_d(xb)) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
}

// Register-cached BlockQ8_1 helpers for zero-reload MoE decode inner loops.
struct RegQ8_1 {
    uint4 q0;
    uint4 q1;
    float d;
    float s;
};

__device__ __forceinline__ RegQ8_1 load_reg_q8_1(const BlockQ8_1& src) {
    RegQ8_1 r;
    r.q0 = load_u4(src.qs);
    r.q1 = load_u4(src.qs + 16);
    r.d = fp16_bits_to_f32(src.d);
    r.s = fp16_bits_to_f32(src.s);
    return r;
}

// Zero-LDS single-lane FP32 -> RegQ8_1 quantizer for 32 contiguous floats (exact FP32 d, zero FP16 rounding).
__device__ __forceinline__ RegQ8_1 quantize_blk32_1lane_reg(const float* __restrict__ x_blk32) {
    float4 v[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        __builtin_memcpy(&v[i], x_blk32 + i * 4, sizeof(float4));
        const float a = fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w)));
        amax = fmaxf(amax, a);
    }
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto pack4 = [id](float4 vf) -> uint32_t {
        const int q0 = __float2int_rn(vf.x * id);
        const int q1 = __float2int_rn(vf.y * id);
        const int q2 = __float2int_rn(vf.z * id);
        const int q3 = __float2int_rn(vf.w * id);
        return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    };
    RegQ8_1 r;
    r.q0 = make_uint4(pack4(v[0]), pack4(v[1]), pack4(v[2]), pack4(v[3]));
    r.q1 = make_uint4(pack4(v[4]), pack4(v[5]), pack4(v[6]), pack4(v[7]));
    r.d = d;
    r.s = 0.0f;
    return r;
}

__device__ __forceinline__ int32_t dp4a_u4_reg(int32_t w0, int32_t w1, int32_t w2, int32_t w3,
                                               uint4 u, int32_t acc) {
    acc = arch_dp4a(w0, static_cast<int32_t>(u.x), acc);
    acc = arch_dp4a(w1, static_cast<int32_t>(u.y), acc);
    acc = arch_dp4a(w2, static_cast<int32_t>(u.z), acc);
    acc = arch_dp4a(w3, static_cast<int32_t>(u.w), acc);
    return acc;
}

template <GgmlType Type, bool NonTemporal = false>
__device__ __forceinline__ float dot_sb256_iq_reg(const uint8_t* __restrict__ bp,
                                                  const RegQ8_1& xb,
                                                  const void* __restrict__ lut_lds,
                                                  int sub8) {
    if constexpr (Type == GgmlType::IQ4_XS) {
        const uint2 hdr = load_a4_u2<NonTemporal>(bp);
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scales_l = hdr.y;
        const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const uint4 qv = load_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        int32_t sumi = dp4a_u4_reg(v0.x, v1.x, v2.x, v3.x, xb.q0, 0);
        sumi = dp4a_u4_reg(v0.y, v1.y, v2.y, v3.y, xb.q1, sumi);
        return (d * xb.d) * static_cast<float>((ls - 32) * sumi);
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
        const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
        const uint32_t aux32 = load_u32_nt<NonTemporal>(bp + 66 + 4 * sub8);
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[qw & 0xFFu], s8), static_cast<int32_t>(xs[2 * l + 0]), sumi);
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[(qw >> 8) & 0xFFu], s8 >> 4), static_cast<int32_t>(xs[2 * l + 1]), sumi);
        }
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        return (db * xb.d) * static_cast<float>(sumi);
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
        const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
        const uint32_t qh = load_u8_nt<NonTemporal>(bp + 66 + sub8);
        const uint32_t s4 = load_u32_nt<NonTemporal>(bp + 74 + 4 * sub8);
        const uint8_t sc = load_u8_nt<NonTemporal>(bp + 106 + (sub8 >> 1));
        const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[idx1], s8), static_cast<int32_t>(xs[2 * l + 0]), sumi);
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[idx2], s8 >> 4), static_cast<int32_t>(xs[2 * l + 1]), sumi);
        }
        return (d * xb.d) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
    } else if constexpr (Type == GgmlType::IQ2_XXS) {
        const auto* grid_lds = static_cast<const uint64_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_u16(bp));
        const uint2 aux = load_u2(bp + 2 + 8 * sub8);
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g64 = grid_lds[(aux.x >> (8 * l)) & 0xFFu];
            const uint32_t s8 = unpack_ksigns_7bit(aux.y >> (7 * l));
            sumi = arch_dp4a(apply_signs_4bytes(static_cast<uint32_t>(g64), s8), static_cast<int32_t>(xs[2 * l + 0]), sumi);
            sumi = arch_dp4a(apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4), static_cast<int32_t>(xs[2 * l + 1]), sumi);
        }
        const float db = d * (0.5f + static_cast<float>(aux.y >> 28)) * 0.25f;
        return (db * xb.d) * static_cast<float>(sumi);
    } else if constexpr (Type == GgmlType::IQ2_XS) {
        const auto* grid_lds = static_cast<const uint64_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_u16(bp));
        const uint2 q0123 = load_u2(bp + 2 + 8 * sub8);
        const uint8_t sc = bp[66 + sub8];
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q16 = (l < 2) ? ((q0123.x >> (16 * l)) & 0xFFFFu) : ((q0123.y >> (16 * (l - 2))) & 0xFFFFu);
            const uint64_t g64 = grid_lds[q16 & 511u];
            const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
            const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
            const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
            if (l < 2) {
                sumi0 = arch_dp4a(g0, static_cast<int32_t>(xs[2 * l + 0]), sumi0);
                sumi0 = arch_dp4a(g1, static_cast<int32_t>(xs[2 * l + 1]), sumi0);
            } else {
                sumi1 = arch_dp4a(g0, static_cast<int32_t>(xs[2 * l + 0]), sumi1);
                sumi1 = arch_dp4a(g1, static_cast<int32_t>(xs[2 * l + 1]), sumi1);
            }
        }
        const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
        const float s1 = 0.5f + static_cast<float>(sc >> 4);
        return (d * xb.d * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
    } else if constexpr (Type == GgmlType::IQ2_S) {
        const auto* grid_lds = static_cast<const uint64_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_u16(bp));
        const uint32_t qlo4 = load_u32(bp + 2 + 4 * sub8);
        const uint32_t s4 = load_u32(bp + 34 + 4 * sub8);
        const uint32_t qh = bp[66 + sub8];
        const uint8_t sc = bp[74 + sub8];
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qlo4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = grid_lds[idx];
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
            const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
            if (l < 2) {
                sumi0 = arch_dp4a(g0, static_cast<int32_t>(xs[2 * l + 0]), sumi0);
                sumi0 = arch_dp4a(g1, static_cast<int32_t>(xs[2 * l + 1]), sumi0);
            } else {
                sumi1 = arch_dp4a(g0, static_cast<int32_t>(xs[2 * l + 0]), sumi1);
                sumi1 = arch_dp4a(g1, static_cast<int32_t>(xs[2 * l + 1]), sumi1);
            }
        }
        const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
        const float s1 = 0.5f + static_cast<float>(sc >> 4);
        return (d * xb.d * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
    }
    return 0.0f;
}

template <GgmlType Type, bool NonTemporal = false, bool RowLocal = true>
__device__ __forceinline__ float dot_sb256_iq_soa_reg(const uint8_t* __restrict__ w_exp,
                                                      int row, int num_sb, int sb, int rows_total,
                                                      const RegQ8_1& xb,
                                                      const void* __restrict__ lut_lds,
                                                      int sub8) {
    if constexpr (Type == GgmlType::IQ4_XS) {
        uint4 qv;
        uint2 hdr;
        if constexpr (RowLocal) {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ4_XS);
            const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
            qv = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(rp + static_cast<size_t>(sb) * 128u + static_cast<size_t>(sub8) * 16u));
            hdr = load_aligned_u2<NonTemporal>(
                reinterpret_cast<const uint2*>(rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 8u));
        } else {
            const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
            const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            qv = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(w_exp + sb_abs * 128u + static_cast<size_t>(sub8) * 16u));
            hdr = load_aligned_u2<NonTemporal>(
                reinterpret_cast<const uint2*>(w_exp + total_sb * 128u + sb_abs * 8u));
        }
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scales_l = hdr.y;
        const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        int32_t sumi = dp4a_u4_reg(v0.x, v1.x, v2.x, v3.x, xb.q0, 0);
        sumi = dp4a_u4_reg(v0.y, v1.y, v2.y, v3.y, xb.q1, sumi);
        return (d * xb.d) * static_cast<float>((ls - 32) * sumi);
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        uint2 q0123;
        uint32_t aux32;
        float d;
        if constexpr (RowLocal) {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_XXS);
            const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
            q0123 = load_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
            aux32 = load_a4_u32<NonTemporal>(rp + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
            d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 2u));
        } else {
            const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
            const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            q0123 = load_a4_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
            aux32 = load_a4_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
            d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 2u));
        }
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[qw & 0xFFu], s8), static_cast<int32_t>(xs[2 * l + 0]), sumi);
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[(qw >> 8) & 0xFFu], s8 >> 4), static_cast<int32_t>(xs[2 * l + 1]), sumi);
        }
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        return (db * xb.d) * static_cast<float>(sumi);
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        uint2 q0123;
        uint32_t s4, qh;
        uint8_t sc;
        float d;
        if constexpr (RowLocal) {
            const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_S);
            const uint8_t* rp = w_exp + static_cast<size_t>(row) * row_stride;
            q0123 = load_a4_u2<NonTemporal>(rp + static_cast<size_t>(sb) * 64u + static_cast<size_t>(sub8) * 8u);
            s4 = load_a4_u32<NonTemporal>(rp + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(sub8) * 4u);
            qh = load_u8_nt<NonTemporal>(rp + static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
            sc = load_u8_nt<NonTemporal>(rp + static_cast<size_t>(num_sb) * 104u + static_cast<size_t>(sb) * 4u + static_cast<size_t>(sub8 >> 1));
            d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(rp + static_cast<size_t>(num_sb) * 108u + static_cast<size_t>(sb) * 2u));
        } else {
            const size_t total_sb = static_cast<size_t>(rows_total) * static_cast<size_t>(num_sb);
            const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            q0123 = load_a4_u2<NonTemporal>(w_exp + sb_abs * 64u + static_cast<size_t>(sub8) * 8u);
            s4 = load_a4_u32<NonTemporal>(w_exp + total_sb * 64u + sb_abs * 32u + static_cast<size_t>(sub8) * 4u);
            qh = load_u8_nt<NonTemporal>(w_exp + total_sb * 96u + sb_abs * 8u + static_cast<size_t>(sub8));
            sc = load_u8_nt<NonTemporal>(w_exp + total_sb * 104u + sb_abs * 4u + static_cast<size_t>(sub8 >> 1));
            d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(w_exp + total_sb * 108u + sb_abs * 2u));
        }
        const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
        const uint32_t xs[8] = {xb.q0.x, xb.q0.y, xb.q0.z, xb.q0.w, xb.q1.x, xb.q1.y, xb.q1.z, xb.q1.w};
        int32_t sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[idx1], s8), static_cast<int32_t>(xs[2 * l + 0]), sumi);
            sumi = arch_dp4a(apply_signs_4bytes(grid_lds[idx2], s8 >> 4), static_cast<int32_t>(xs[2 * l + 1]), sumi);
        }
        return (d * xb.d) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
    }
    return 0.0f;
}

template <GgmlType Type, bool NonTemporal = false>
__device__ __forceinline__ float dot_q45k_reg(const uint8_t* __restrict__ bp,
                                              uint4 u0, uint4 u1,
                                              float d0, float s0, float d1, float s1,
                                              int sub8) {
    const int g = sub8 >> 1;
    const int half = sub8 & 1;
    const uint4 hdr = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(bp));
    float d, dmin;
    uint32_t sc0, m0, sc1, m1;
    unpack_q4k_hdr_scales(hdr, g, d, dmin, sc0, m0, sc1, m1);

    int32_t sumi0, sumi1;
    if constexpr (Type == GgmlType::Q4_K) {
        const uint4 qv = load_aligned_u4<NonTemporal>(
            reinterpret_cast<const uint4*>(bp + 16 + 32 * g + 16 * half));
        sumi0 = dp4a_u4_reg(static_cast<int32_t>(qv.x & 0x0F0F0F0Fu),
                            static_cast<int32_t>(qv.y & 0x0F0F0F0Fu),
                            static_cast<int32_t>(qv.z & 0x0F0F0F0Fu),
                            static_cast<int32_t>(qv.w & 0x0F0F0F0Fu), u0, 0);
        sumi1 = dp4a_u4_reg(static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu),
                            static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu),
                            static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu),
                            static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu), u1, 0);
    } else {
        const uint4 qhv = load_aligned_u4<NonTemporal>(
            reinterpret_cast<const uint4*>(bp + 16 + 16 * half));
        const uint4 qlv = load_aligned_u4<NonTemporal>(
            reinterpret_cast<const uint4*>(bp + 48 + 32 * g + 16 * half));
        const int sh0 = 2 * g;
        const int sh1 = 2 * g + 1;
        sumi0 = dp4a_u4_reg(static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u)),
                            static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u)),
                            static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u)),
                            static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u)), u0, 0);
        sumi1 = dp4a_u4_reg(static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u)),
                            static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u)),
                            static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u)),
                            static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u)), u1, 0);
    }
    const float fd = __builtin_fmaf(d1, static_cast<float>(sumi1 * static_cast<int>(sc1)),
                                    d0 * static_cast<float>(sumi0 * static_cast<int>(sc0)));
    const float fm = (half == 0)
        ? __builtin_fmaf(s1, static_cast<float>(m1), s0 * static_cast<float>(m0))
        : 0.0f;
    return __builtin_fmaf(d, fd, -(dmin * fm));
}

template <GgmlType Type>
constexpr bool kIsIqSb256Type =
    (Type == GgmlType::IQ4_XS  || Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S ||
     Type == GgmlType::IQ2_XXS || Type == GgmlType::IQ2_XS  || Type == GgmlType::IQ2_S);

// ============================================================================
// Specialized High-Bandwidth Q6_K Decode GEMV (Target: >= 780-830 GB/s)
// ============================================================================

template <int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant, int Threads = 128, bool NonTemporal = false>
__global__ __launch_bounds__(Threads)
void k_gemv_q6_K(const uint8_t* __restrict__ w,
                 const float* __restrict__ x_f32,
                 const BlockQ8_1* __restrict__ x_q8_global,
                 float* __restrict__ y,
                 int rows, int cols,
                 int add_residual) {
    static_assert(SubwarpSize == 16 || SubwarpSize == 32 || SubwarpSize == 128);
    constexpr int kSubwarpsPerCta = Threads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarpsPerCta * RowsPerSub;

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int num_blk32 = cols >> 5;
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    const int sub16 = sub_lane & 15;
    const int blk_lane_off = sub_lane >> 4;
    const int blk_lane_stride = SubwarpSize >> 4; // 1 for 16, 2 for 32, 8 for 128

    if constexpr (FromPreQuant) {
        // Zero-LDS direct L0-cached BlockQ8_1 path (zero barrier overhead!).
        const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;
        for (int sb = blk_lane_off; sb < num_sb; sb += blk_lane_stride) {
            const BlockQ8_1* x8 = x_q8_b + sb * 8;
            const size_t blk_off = static_cast<size_t>(sb) * sizeof(BlockQ6_K);
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows) {
                    const uint8_t* bp = w + static_cast<size_t>(row) * row_stride + blk_off;
                    acc[r] += dot_q6_K_16lanes_q8_1<NonTemporal>(bp, x8, sub16);
                }
            }
        }
    } else {
        __shared__ LdsQ8_1 x_lds[ChunkBlk32];
        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += ChunkBlk32) {
            const int cur_b32 = min(ChunkBlk32, num_blk32 - b32_0);
            quantize_slice_to_lds_q8_1(x_f32 + static_cast<size_t>(b) * cols + static_cast<size_t>(b32_0) * 32,
                                       x_lds, cur_b32);
            __syncthreads();

            const int sb_start = b32_0 >> 3;
            const int sb_count = cur_b32 >> 3;
            for (int sb = blk_lane_off; sb < sb_count; sb += blk_lane_stride) {
                const LdsQ8_1* x8 = x_lds + sb * 8;
                const size_t blk_off = static_cast<size_t>(sb_start + sb) * sizeof(BlockQ6_K);
#pragma unroll
                for (int r = 0; r < RowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < rows) {
                        const uint8_t* bp = w + static_cast<size_t>(row) * row_stride + blk_off;
                        acc[r] += dot_q6_K_16lanes(bp, x8, sub16);
                    }
                }
            }
            if (b32_0 + ChunkBlk32 < num_blk32) __syncthreads();
        }
    }

    if constexpr (SubwarpSize <= 32) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            acc[r] = subwarp_reduce_sum<SubwarpSize>(acc[r]);
            const int row = base_row + r;
            if (sub_lane == 0 && row < rows) {
                float* out = y + static_cast<size_t>(b) * rows + row;
                *out = add_residual ? (*out + acc[r]) : acc[r];
            }
        }
    } else {
        __shared__ float wave_part[4];
        const int wave = tid >> 5;
        const int lane = tid & 31;
        float v = subwarp_reduce_sum<32>(acc[0]);
        if (lane == 0) wave_part[wave] = v;
        __syncthreads();
        if (tid == 0 && base_row < rows) {
            const float sum = wave_part[0] + wave_part[1] + wave_part[2] + wave_part[3];
            float* out = y + static_cast<size_t>(b) * rows + base_row;
            *out = add_residual ? (*out + sum) : sum;
        }
    }
}

// Zero-LDS, zero-barrier Q6_K decode GEMV.
// Each 8-lane subgroup (l4 = sub16 & 7) quantizes/loads its own 4 BlockQ8_1 blocks in registers
// via 3 __shfl_xor(..., 4/2/1) and reuses them across RowsPerWave rows!
template <int RowsPerWave, int WavesPerCta, bool FromPreQuant, bool NonTemporal = false>
__global__ __launch_bounds__(WavesPerCta * 32)
void k_gemv_q6_K_reg(const uint8_t* __restrict__ w,
                     const float* __restrict__ x_f32,
                     const BlockQ8_1* __restrict__ x_q8_global,
                     float* __restrict__ y,
                     int rows, int cols,
                     int add_residual) {
    constexpr int kRowsPerCta = WavesPerCta * RowsPerWave;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + wave * RowsPerWave;

    const int num_blk32 = cols >> 5;
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const int sub16 = lane & 15;
    const int is_hi32 = sub16 >> 3;
    const int l4 = sub16 & 7;
    const int sb_off = lane >> 4; // 0 or 1

    const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
    const BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8_global + static_cast<size_t>(b) * num_blk32) : nullptr;

    float acc[RowsPerWave];
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) acc[r] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 2) {
        int32_t u0, u1, u2, u3;
        float d0, d1, d2, d3;
        if constexpr (FromPreQuant) {
            const BlockQ8_1* x8 = x_q8_b + sb * 8;
            const BlockQ8_1& xb0 = x8[0 + is_hi32];
            const BlockQ8_1& xb1 = x8[2 + is_hi32];
            const BlockQ8_1& xb2 = x8[4 + is_hi32];
            const BlockQ8_1& xb3 = x8[6 + is_hi32];
            u0 = xblk_u32(xb0, l4); d0 = xblk_d(xb0);
            u1 = xblk_u32(xb1, l4); d1 = xblk_d(xb1);
            u2 = xblk_u32(xb2, l4); d2 = xblk_d(xb2);
            u3 = xblk_u32(xb3, l4); d3 = xblk_d(xb3);
        } else {
            const float* x_sb = x_f32_b + static_cast<size_t>(sb) * 256;
            quantize_blk32_8lanes_reg(x_sb + (0 + is_hi32) * 32, l4, u0, d0);
            quantize_blk32_8lanes_reg(x_sb + (2 + is_hi32) * 32, l4, u1, d1);
            quantize_blk32_8lanes_reg(x_sb + (4 + is_hi32) * 32, l4, u2, d2);
            quantize_blk32_8lanes_reg(x_sb + (6 + is_hi32) * 32, l4, u3, d3);
        }
        const size_t blk_off = static_cast<size_t>(sb) * sizeof(BlockQ6_K);
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                acc[r] += dot_q6_K_16lanes_reg<NonTemporal>(w + static_cast<size_t>(row) * row_stride + blk_off,
                                                            sub16, u0, u1, u2, u3, d0, d1, d2, d3);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        acc[r] = subwarp_reduce_sum<32>(acc[r]);
        const int row = base_row + r;
        if (lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + acc[r]) : acc[r];
        }
    }
}

// ============================================================================
// Specialized High-Bandwidth Q8_0 Decode GEMV (Zero-LDS In-Register + Split-K)
// ============================================================================

// Zero-LDS, zero-barrier Q8_0 decode GEMV.
// Each Subwarp (16 or 32 lanes) quantizes/loads its own Q8_1 slice in registers
// using 1 __shfl_xor(..., 1), with optional Split-K across blockIdx.y.
template <int SubwarpSize, int RowsPerSub, int Threads, bool FromPreQuant, bool UseSplitK, bool NonTemporal = false>
__global__ __launch_bounds__(Threads)
void k_gemv_q8_0_reg(const uint8_t* __restrict__ w,
                     const float* __restrict__ x_f32,
                     const BlockQ8_1* __restrict__ x_q8_global,
                     float* __restrict__ y,
                     int rows, int cols,
                     int add_residual,
                     int blk32_per_split) {
    static_assert(SubwarpSize == 16 || SubwarpSize == 32);
    constexpr int kSubwarpsPerCta = Threads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarpsPerCta * RowsPerSub;
    constexpr int kBlkStride = SubwarpSize >> 1; // 8 for 16, 16 for 32

    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;
    const int split_id = UseSplitK ? static_cast<int>(blockIdx.y) : 0;
    const int b = UseSplitK ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.y);

    const int num_blk32 = cols >> 5;
    const int b32_begin = UseSplitK ? (split_id * blk32_per_split) : 0;
    const int b32_end = UseSplitK ? min(num_blk32, b32_begin + blk32_per_split) : num_blk32;
    if (b32_begin >= b32_end) return;

    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const int sub2 = sub_lane & 1;
    const int blk_off_lane = sub_lane >> 1;

    const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
    const BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8_global + static_cast<size_t>(b) * num_blk32) : nullptr;

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    for (int bi = b32_begin + blk_off_lane; bi < b32_end; bi += kBlkStride) {
        int32_t u0, u1, u2, u3;
        float dx;
        if constexpr (FromPreQuant) {
            load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
        } else {
            quantize_half_blk32_reg(x_f32_b + static_cast<size_t>(bi) * 32, sub2, u0, u1, u2, u3, dx);
        }
        const size_t blk_off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                acc[r] += dot_q8_0_2lanes_reg<NonTemporal>(w + static_cast<size_t>(row) * row_stride + blk_off,
                                                           sub2, u0, u1, u2, u3, dx);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        acc[r] = subwarp_reduce_sum<SubwarpSize>(acc[r]);
        const int row = base_row + r;
        if (sub_lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            if constexpr (UseSplitK) {
                atomicAdd(out, acc[r]);
            } else {
                *out = add_residual ? (*out + acc[r]) : acc[r];
            }
        }
    }
}

// 4-wave fused Hyper-Connection (hc=4) in-place residual combine + lock-free partial sum-of-squares
// + pre-inv_rms Q8 quantization epilogue for 64-CTA (32 rows/CTA) decode GEMV & MoE-down kernels.
// Invoked by waves c = 0..3 (all 32 lanes active = 32 consecutive d columns = 1 full Q8 block):
//   - 100% coalesced 128-byte RMW on res_hc[b, c, d..d+31]
//   - If hc_partial_sq != nullptr:
//       * writes 1 float to hc_partial_sq[(b * 64 + cta) * 4 + c] (1 KiB total, zero atomics!)
//       * loads hc_w_norm[c, d..d+31] (100% coalesced, stays L2-hot for Phase 2 of hc_mix!)
//       * quantizes y = res_hc * w_norm per 32-elem block in 5 shuffles (zero LDS!) and writes
//         hc_yq8_qs[(b*256 + c*64 + cta)*32 + lane] + hc_yq8_d[b*256 + c*64 + cta] (9 KiB total, L2-hot!).
__device__ __forceinline__ void hc_combine_yq8_epilogue_wave(float val,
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
                                                             int8_t* __restrict__ hc_yq8_qs,
                                                             float* __restrict__ hc_yq8_d) {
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
        const float sq = subwarp_reduce_sum<32>(r * r);
        if (lane == 0) {
            hc_partial_sq[(static_cast<size_t>(b) * static_cast<size_t>(kHcPartialRmsSqSlots) +
                           static_cast<size_t>(cta)) * 4u + static_cast<size_t>(c)] = sq;
        }
        const float y = r * hc_w_norm[static_cast<size_t>(c) * stride + idx_d];
        float amax = fabsf(y);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float dy = amax * (1.0f / 127.0f);
        const float inv_dy = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(y * inv_dy);
        q = max(-127, min(127, q));
        const size_t blk_idx = static_cast<size_t>(b) * 256u +
                               static_cast<size_t>(c) * 64u + static_cast<size_t>(cta);
        hc_yq8_qs[blk_idx * 32u + static_cast<size_t>(lane)] = static_cast<int8_t>(q);
        if (lane == 0) {
            hc_yq8_d[blk_idx] = dy;
        }
    }
}

// Generic lock-free fallback kernel for HcCombineEpilogue on non-specialized shapes/dtypes (rows == 2048 -> 64 CTAs x 128T).
__global__ __launch_bounds__(128)
void k_hc_combine_rms_sq_fallback(const float* __restrict__ block_out,
                                  float* __restrict__ hc_res,
                                  const float* __restrict__ hc_inject,
                                  const float* __restrict__ hc_bo2,
                                  const float* __restrict__ hc_w_norm,
                                  float* __restrict__ hc_partial_sq,
                                  int8_t* __restrict__ hc_yq8_qs,
                                  float* __restrict__ hc_yq8_d,
                                  int rows) {
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 5;
    const int lane = tid & 31;
    const int cta = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int row = cta * 32 + lane;
    if (row < rows) {
        const float val = block_out[static_cast<size_t>(b) * static_cast<size_t>(rows) + static_cast<size_t>(row)];
        hc_combine_yq8_epilogue_wave(val, row, rows, b, cta, c, lane,
                                     hc_res, hc_inject, hc_bo2, hc_w_norm,
                                     hc_partial_sq, hc_yq8_qs, hc_yq8_d);
    }
}

// Phase 5D 64-CTA x 512T Q8_0 [4096 -> 2048] decode GEMV + fused HC combine + partial_rms_sq + y_q8 epilogue.
// Each of the 16 waves owns 2 rows across all K (zero cross-wave K-reduction, 8x less x_q8 L2 traffic!),
// writes 32 consecutive outputs to s_val[32], and waves 0..3 emit coalesced res_hc + partial_rms_sq[64,4] + y_q8!
template <bool NonTemporal = false, bool RowLocalSoa = false>
__global__ __launch_bounds__(512)
void k_gemv_q8_0_row32_hc_epi(const uint8_t* __restrict__ w,
                              const BlockQ8_1* __restrict__ x_q8_global,
                              int rows, int cols,
                              float* __restrict__ hc_res,
                              const float* __restrict__ hc_inject,
                              const float* __restrict__ hc_bo2,
                              const float* __restrict__ hc_w_norm,
                              float* __restrict__ hc_partial_sq,
                              int8_t* __restrict__ hc_yq8_qs,
                              float* __restrict__ hc_yq8_d) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int cta = static_cast<int>(blockIdx.x); // 0..63
    const int b = static_cast<int>(blockIdx.y);
    const int base_row_cta = cta * 32;
    const int r0 = base_row_cta + wave * 2;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const int sub2 = lane & 1;
    const int blk_off_lane = lane >> 1; // 0..15

    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * static_cast<size_t>(num_blk32);
    const uint8_t* w_r0 = w + static_cast<size_t>(r0) * row_stride;
    const uint8_t* w_r1 = w_r0 + row_stride;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
        int32_t u0, u1, u2, u3;
        float dx;
        load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
        if constexpr (RowLocalSoa) {
            const uint4 w40 = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(w_r0) + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
            const float dw0 = fp16_bits_to_f32(load_aligned_u16<NonTemporal>(
                reinterpret_cast<const uint16_t*>(w_r0 + cols) + bi));
            const uint4 w41 = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(w_r1) + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
            const float dw1 = fp16_bits_to_f32(load_aligned_u16<NonTemporal>(
                reinterpret_cast<const uint16_t*>(w_r1 + cols) + bi));
            int32_t s0 = arch_dp4a(static_cast<int32_t>(w40.x), u0, 0);
            s0 = arch_dp4a(static_cast<int32_t>(w40.y), u1, s0);
            s0 = arch_dp4a(static_cast<int32_t>(w40.z), u2, s0);
            s0 = arch_dp4a(static_cast<int32_t>(w40.w), u3, s0);
            acc0 += (dw0 * dx) * static_cast<float>(s0);
            int32_t s1 = arch_dp4a(static_cast<int32_t>(w41.x), u0, 0);
            s1 = arch_dp4a(static_cast<int32_t>(w41.y), u1, s1);
            s1 = arch_dp4a(static_cast<int32_t>(w41.z), u2, s1);
            s1 = arch_dp4a(static_cast<int32_t>(w41.w), u3, s1);
            acc1 += (dw1 * dx) * static_cast<float>(s1);
        } else {
            const size_t blk_off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            acc0 += dot_q8_0_2lanes_reg<NonTemporal>(w_r0 + blk_off, sub2, u0, u1, u2, u3, dx);
            acc1 += dot_q8_0_2lanes_reg<NonTemporal>(w_r1 + blk_off, sub2, u0, u1, u2, u3, dx);
        }
    }

    acc0 = subwarp_reduce_sum<32>(acc0);
    acc1 = subwarp_reduce_sum<32>(acc1);

    __shared__ float s_val[32];
    if (lane == 0) {
        s_val[wave * 2 + 0] = acc0;
        s_val[wave * 2 + 1] = acc1;
    }
    __syncthreads();

    if (wave < 4) {
        hc_combine_yq8_epilogue_wave(s_val[lane], base_row_cta + lane, rows, b, cta, wave, lane,
                                     hc_res, hc_inject, hc_bo2, hc_w_norm,
                                     hc_partial_sq, hc_yq8_qs, hc_yq8_d);
    }
}

// Single-launch multi-wave-per-row zero-x_lds Q8_0 decode GEMV.
// WavesPerRow waves cooperate on RowsPerCta rows across K, quantizing/loading x in registers
// with zero x_lds and only WavesPerRow*RowsPerCta floats of LDS for the final reduction.
// Eliminates hipMemsetAsync and atomicAdd while saturating all 96 CUs on medium/small-M shapes!
template <int WavesPerRow, int RowsPerCta, bool FromPreQuant, bool NonTemporal = false>
__global__ __launch_bounds__(WavesPerRow * 32)
void k_gemv_q8_0_multiwave_reg(const uint8_t* __restrict__ w,
                               const float* __restrict__ x_f32,
                               const BlockQ8_1* __restrict__ x_q8_global,
                               float* __restrict__ y,
                               int rows, int cols,
                               int add_residual) {
    static_assert(WavesPerRow == 2 || WavesPerRow == 4 || WavesPerRow == 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * RowsPerCta;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const int sub2 = lane & 1;
    const int blk_off_lane = wave * 16 + (lane >> 1);
    constexpr int kBlkStride = WavesPerRow * 16;

    const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
    const BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8_global + static_cast<size_t>(b) * num_blk32) : nullptr;

    float acc[RowsPerCta];
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) acc[r] = 0.0f;

    for (int bi = blk_off_lane; bi < num_blk32; bi += kBlkStride) {
        int32_t u0, u1, u2, u3;
        float dx;
        if constexpr (FromPreQuant) {
            load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
        } else {
            quantize_half_blk32_reg(x_f32_b + static_cast<size_t>(bi) * 32, sub2, u0, u1, u2, u3, dx);
        }
        const size_t blk_off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
#pragma unroll
        for (int r = 0; r < RowsPerCta; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                acc[r] += dot_q8_0_2lanes_reg<NonTemporal>(w + static_cast<size_t>(row) * row_stride + blk_off,
                                                           sub2, u0, u1, u2, u3, dx);
            }
        }
    }

    __shared__ float wave_part[RowsPerCta][WavesPerRow];
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        const float v = subwarp_reduce_sum<32>(acc[r]);
        if (lane == 0) wave_part[r][wave] = v;
    }
    __syncthreads();

    if (wave == 0 && lane < RowsPerCta) {
        const int r = lane;
        const int row = base_row + r;
        if (row < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < WavesPerRow; ++wi) sum += wave_part[r][wi];
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + sum) : sum;
        }
    }
}

// Fused 3-matrix Q8_0 QKV decode GEMV (zero-LDS, zero-barrier, 1 kernel launch).
template <int RowsPerWave, int WavesPerCta, bool FromPreQuant, bool NonTemporal = false>
__global__ __launch_bounds__(WavesPerCta * 32)
void k_gemv_q8_0_qkv(const uint8_t* __restrict__ w_q,
                     const uint8_t* __restrict__ w_k,
                     const uint8_t* __restrict__ w_v,
                     const float* __restrict__ x_f32,
                     const BlockQ8_1* __restrict__ x_q8_global,
                     float* __restrict__ y_q,
                     float* __restrict__ y_k,
                     float* __restrict__ y_v,
                     int rows_q, int rows_k, int rows_v,
                     int cta_q, int cta_qk,
                     int cols) {
    constexpr int kRowsPerCta = WavesPerCta * RowsPerWave;
    const int bx = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_cur;
    float* y_cur;
    int rows_cur;
    int local_bx;
    if (bx < cta_q) {
        w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = bx;
    } else if (bx < cta_qk) {
        w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = bx - cta_q;
    } else {
        w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = bx - cta_qk;
    }

    const int base_row = local_bx * kRowsPerCta + wave * RowsPerWave;
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const int sub2 = lane & 1;
    const int blk_off_lane = lane >> 1;

    const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
    const BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8_global + static_cast<size_t>(b) * num_blk32) : nullptr;

    float acc[RowsPerWave];
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) acc[r] = 0.0f;

    for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
        int32_t u0, u1, u2, u3;
        float dx;
        if constexpr (FromPreQuant) {
            load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
        } else {
            quantize_half_blk32_reg(x_f32_b + static_cast<size_t>(bi) * 32, sub2, u0, u1, u2, u3, dx);
        }
        const size_t blk_off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const int row = base_row + r;
            if (row < rows_cur) {
                acc[r] += dot_q8_0_2lanes_reg<NonTemporal>(w_cur + static_cast<size_t>(row) * row_stride + blk_off,
                                                           sub2, u0, u1, u2, u3, dx);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        acc[r] = subwarp_reduce_sum<32>(acc[r]);
        const int row = base_row + r;
        if (lane == 0 && row < rows_cur) {
            y_cur[static_cast<size_t>(b) * rows_cur + row] = acc[r];
        }
    }
}

// Fused Q6_K + Q8_0 dual-projection decode GEMV in 1 kernel launch (zero x_lds!)
// (e.g. Qwen4 GDN attn_qkv_gate [12288, 2048] Q6_K + ssm_beta_alpha [64, 2048] Q8_0).
template <bool FromPreQuant, bool NonTemporal = false>
__global__ __launch_bounds__(128)
void k_gemv_q6_K_q8_0_pair(const uint8_t* __restrict__ w_q6k,
                           const uint8_t* __restrict__ w_q8_0,
                           const float* __restrict__ x_f32,
                           const BlockQ8_1* __restrict__ x_q8_global,
                           float* __restrict__ y_q6k,
                           float* __restrict__ y_q8_0,
                           int rows_q6k, int rows_q8_0,
                           int cta_q6k, int cols) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_blk32 = cols >> 5;
    const float* x_f32_b = FromPreQuant ? nullptr : (x_f32 + static_cast<size_t>(b) * cols);
    const BlockQ8_1* x_q8_b = FromPreQuant ? (x_q8_global + static_cast<size_t>(b) * num_blk32) : nullptr;

    if (bx < cta_q6k) {
        // Q6_K branch: zero-LDS in-register, 32 lanes/subwarp, 2 rows/subwarp = 8 rows/CTA.
        constexpr int kRowsPerSub = 2;
        constexpr int kRowsPerCta = 8;
        const int base_row = bx * kRowsPerCta + wave * kRowsPerSub;
        const int num_sb = cols >> 8;
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
        const int sub16 = lane & 15;
        const int is_hi32 = sub16 >> 3;
        const int l4 = sub16 & 7;
        const int sb_off = lane >> 4;

        float acc[kRowsPerSub] = {0.0f, 0.0f};
        for (int sb = sb_off; sb < num_sb; sb += 2) {
            int32_t u0, u1, u2, u3;
            float d0, d1, d2, d3;
            if constexpr (FromPreQuant) {
                const BlockQ8_1* x8 = x_q8_b + sb * 8;
                const BlockQ8_1& xb0 = x8[0 + is_hi32];
                const BlockQ8_1& xb1 = x8[2 + is_hi32];
                const BlockQ8_1& xb2 = x8[4 + is_hi32];
                const BlockQ8_1& xb3 = x8[6 + is_hi32];
                u0 = xblk_u32(xb0, l4); d0 = xblk_d(xb0);
                u1 = xblk_u32(xb1, l4); d1 = xblk_d(xb1);
                u2 = xblk_u32(xb2, l4); d2 = xblk_d(xb2);
                u3 = xblk_u32(xb3, l4); d3 = xblk_d(xb3);
            } else {
                const float* x_sb = x_f32_b + static_cast<size_t>(sb) * 256;
                quantize_blk32_8lanes_reg(x_sb + (0 + is_hi32) * 32, l4, u0, d0);
                quantize_blk32_8lanes_reg(x_sb + (2 + is_hi32) * 32, l4, u1, d1);
                quantize_blk32_8lanes_reg(x_sb + (4 + is_hi32) * 32, l4, u2, d2);
                quantize_blk32_8lanes_reg(x_sb + (6 + is_hi32) * 32, l4, u3, d3);
            }
            const size_t blk_off = static_cast<size_t>(sb) * sizeof(BlockQ6_K);
#pragma unroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows_q6k) {
                    acc[r] += dot_q6_K_16lanes_reg<NonTemporal>(w_q6k + static_cast<size_t>(row) * row_stride + blk_off,
                                                                sub16, u0, u1, u2, u3, d0, d1, d2, d3);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kRowsPerSub; ++r) {
            acc[r] = subwarp_reduce_sum<32>(acc[r]);
            const int row = base_row + r;
            if (lane == 0 && row < rows_q6k) {
                y_q6k[static_cast<size_t>(b) * rows_q6k + row] = acc[r];
            }
        }
    } else {
        // Q8_0 branch: 4 waves/row = 1 row/CTA (zero x_lds!).
        const int row = bx - cta_q6k;
        if (row >= rows_q8_0) return;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
        const int sub2 = lane & 1;
        const int blk_off_lane = wave * 16 + (lane >> 1);

        float acc = 0.0f;
        for (int bi = blk_off_lane; bi < num_blk32; bi += 64) {
            int32_t u0, u1, u2, u3;
            float dx;
            if constexpr (FromPreQuant) {
                load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
            } else {
                quantize_half_blk32_reg(x_f32_b + static_cast<size_t>(bi) * 32, sub2, u0, u1, u2, u3, dx);
            }
            acc += dot_q8_0_2lanes_reg<NonTemporal>(w_q8_0 + static_cast<size_t>(row) * row_stride +
                                                    static_cast<size_t>(bi) * sizeof(BlockQ8_0),
                                                    sub2, u0, u1, u2, u3, dx);
        }
        __shared__ float wave_part[4];
        const float v = subwarp_reduce_sum<32>(acc);
        if (lane == 0) wave_part[wave] = v;
        __syncthreads();
        if (tid == 0) {
            y_q8_0[static_cast<size_t>(b) * rows_q8_0 + row] =
                wave_part[0] + wave_part[1] + wave_part[2] + wave_part[3];
        }
    }
}

// ============================================================================
// Generic High-Bandwidth Super-Block (256-elem) & Block-32 Decode GEMV
// Covers: Q2_K, Q3_K, Q4_K, Q5_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
//         and Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4
// ============================================================================

template <GgmlType Type>
struct LutSpec {
    using Elem = uint32_t;
    static constexpr int Count = 0;
};
template <> struct LutSpec<GgmlType::IQ2_XXS> { using Elem = uint64_t; static constexpr int Count = kIq2xxsGridSize; };
template <> struct LutSpec<GgmlType::IQ2_XS>  { using Elem = uint64_t; static constexpr int Count = kIq2xsGridSize; };
template <> struct LutSpec<GgmlType::IQ2_S>   { using Elem = uint64_t; static constexpr int Count = kIq2sGridSize; };
template <> struct LutSpec<GgmlType::IQ3_XXS> { using Elem = uint32_t; static constexpr int Count = kIq3xxsGridSize; };
template <> struct LutSpec<GgmlType::IQ3_S>   { using Elem = uint32_t; static constexpr int Count = kIq3sGridSize; };

template <GgmlType Type, typename XBlock>
__device__ __forceinline__ float dot_sb256_dispatch(const uint8_t* __restrict__ bp,
                                                    const XBlock* __restrict__ x8,
                                                    const void* __restrict__ lut_lds,
                                                    int sub8) {
    if constexpr (Type == GgmlType::Q2_K)    return dot_q2_K_8lanes(bp, x8, sub8);
    if constexpr (Type == GgmlType::Q3_K)    return dot_q3_K_8lanes(bp, x8, sub8);
    if constexpr (Type == GgmlType::Q4_K)    return dot_q4_K_8lanes(bp, x8, sub8);
    if constexpr (Type == GgmlType::Q5_K)    return dot_q5_K_8lanes(bp, x8, sub8);
    if constexpr (Type == GgmlType::IQ4_XS)  return dot_iq4_xs_8lanes(bp, x8, sub8);
    if constexpr (Type == GgmlType::IQ2_XXS) return dot_iq2_xxs_8lanes(bp, x8, static_cast<const uint64_t*>(lut_lds), sub8);
    if constexpr (Type == GgmlType::IQ2_XS)  return dot_iq2_xs_8lanes(bp, x8, static_cast<const uint64_t*>(lut_lds), sub8);
    if constexpr (Type == GgmlType::IQ2_S)   return dot_iq2_s_8lanes(bp, x8, static_cast<const uint64_t*>(lut_lds), sub8);
    if constexpr (Type == GgmlType::IQ3_XXS) return dot_iq3_xxs_8lanes(bp, x8, static_cast<const uint32_t*>(lut_lds), sub8);
    if constexpr (Type == GgmlType::IQ3_S)   return dot_iq3_s_8lanes(bp, x8, static_cast<const uint32_t*>(lut_lds), sub8);
    return 0.0f;
}

template <GgmlType Type, typename XBlock>
__device__ __forceinline__ float dot_blk32_dispatch(const uint8_t* __restrict__ bp,
                                                    const XBlock& x8, int sub2) {
    if constexpr (Type == GgmlType::Q4_0)   return dot_q4_0_2lanes(bp, x8, sub2);
    if constexpr (Type == GgmlType::Q4_1)   return dot_q4_1_2lanes(bp, x8, sub2);
    if constexpr (Type == GgmlType::Q5_0)   return dot_q5_0_2lanes(bp, x8, sub2);
    if constexpr (Type == GgmlType::Q5_1)   return dot_q5_1_2lanes(bp, x8, sub2);
    if constexpr (Type == GgmlType::IQ4_NL) return dot_iq4_nl_2lanes(bp, x8, sub2);
    if constexpr (Type == GgmlType::MXFP4)  return dot_mxfp4_2lanes(bp, x8, sub2);
    return 0.0f;
}

template <GgmlType Type, int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant>
__global__ __launch_bounds__(128)
void k_gemv_sb256(const uint8_t* __restrict__ w,
                  const float* __restrict__ x_f32,
                  const BlockQ8_1* __restrict__ x_q8_global,
                  const void* __restrict__ lut_global,
                  float* __restrict__ y,
                  int rows, int cols,
                  int add_residual) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarps * RowsPerSub;
    constexpr int kBlockBytes = ggml_block_bytes(Type);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    __shared__ LdsQ8_1 x_lds[ChunkBlk32];
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(cols >> 8) * kBlockBytes;

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    const int sub8 = sub_lane & 7;
    const int sb_lane_off = sub_lane >> 3;
    const int sb_lane_stride = SubwarpSize >> 3; // 2 for 16, 4 for 32

    for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += ChunkBlk32) {
        const int cur_b32 = min(ChunkBlk32, num_blk32 - b32_0);
        if constexpr (FromPreQuant) {
            copy_global_q8_1_to_lds(x_q8_global + static_cast<size_t>(b) * num_blk32 + b32_0,
                                    x_lds, cur_b32);
        } else {
            quantize_slice_to_lds_q8_1(x_f32 + static_cast<size_t>(b) * cols + static_cast<size_t>(b32_0) * 32,
                                       x_lds, cur_b32);
        }
        __syncthreads();

        const int sb_start = b32_0 >> 3;
        const int sb_count = cur_b32 >> 3;
        for (int sb = sb_lane_off; sb < sb_count; sb += sb_lane_stride) {
            const LdsQ8_1* x8 = x_lds + sb * 8;
            const size_t blk_off = static_cast<size_t>(sb_start + sb) * kBlockBytes;
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows) {
                    acc[r] += dot_sb256_dispatch<Type>(w + static_cast<size_t>(row) * row_stride + blk_off,
                                                       x8, lut_lds, sub8);
                }
            }
        }
        if (b32_0 + ChunkBlk32 < num_blk32) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        acc[r] = subwarp_reduce_sum<SubwarpSize>(acc[r]);
        const int row = base_row + r;
        if (sub_lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + acc[r]) : acc[r];
        }
    }
}

template <GgmlType Type, int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant>
__global__ __launch_bounds__(128)
void k_gemv_blk32(const uint8_t* __restrict__ w,
                  const float* __restrict__ x_f32,
                  const BlockQ8_1* __restrict__ x_q8_global,
                  float* __restrict__ y,
                  int rows, int cols,
                  int add_residual) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarps * RowsPerSub;
    constexpr int kBlockBytes = ggml_block_bytes(Type);

    __shared__ LdsQ8_1 x_lds[ChunkBlk32];

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * kBlockBytes;

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    const int sub2 = sub_lane & 1;
    const int bi_off = sub_lane >> 1;
    const int bi_stride = SubwarpSize >> 1; // 8 for 16, 16 for 32

    for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += ChunkBlk32) {
        const int cur_b32 = min(ChunkBlk32, num_blk32 - b32_0);
        if constexpr (FromPreQuant) {
            copy_global_q8_1_to_lds(x_q8_global + static_cast<size_t>(b) * num_blk32 + b32_0,
                                    x_lds, cur_b32);
        } else {
            quantize_slice_to_lds_q8_1(x_f32 + static_cast<size_t>(b) * cols + static_cast<size_t>(b32_0) * 32,
                                       x_lds, cur_b32);
        }
        __syncthreads();

        for (int bi = bi_off; bi < cur_b32; bi += bi_stride) {
            const LdsQ8_1& xb = x_lds[bi];
            const size_t blk_off = static_cast<size_t>(b32_0 + bi) * kBlockBytes;
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows) {
                    acc[r] += dot_blk32_dispatch<Type>(w + static_cast<size_t>(row) * row_stride + blk_off,
                                                       xb, sub2);
                }
            }
        }
        if (b32_0 + ChunkBlk32 < num_blk32) __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        acc[r] = subwarp_reduce_sum<SubwarpSize>(acc[r]);
        const int row = base_row + r;
        if (sub_lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + acc[r]) : acc[r];
        }
    }
}

// ============================================================================
// Direct Vectorized Dense GEMV: F32, F16, BF16 (uint4 128-bit loads)
// ============================================================================

template <int Mode, int SubwarpSize>
__device__ __forceinline__ float dot_dense_row_subwarp(const uint8_t* __restrict__ w_row,
                                                       const float* __restrict__ x_row,
                                                       int cols,
                                                       int sub_lane) {
    float acc = 0.0f;
    if constexpr (Mode == 0) { // F32: uint4 = 4 floats
        const int n4 = cols >> 2;
        for (int i = sub_lane; i < n4; i += SubwarpSize) {
            float4 wv, xv;
            __builtin_memcpy(&wv, w_row + static_cast<size_t>(i) * 16, sizeof(float4));
            __builtin_memcpy(&xv, x_row + static_cast<size_t>(i) * 4, sizeof(float4));
            acc = __builtin_fmaf(wv.x, xv.x, acc);
            acc = __builtin_fmaf(wv.y, xv.y, acc);
            acc = __builtin_fmaf(wv.z, xv.z, acc);
            acc = __builtin_fmaf(wv.w, xv.w, acc);
        }
        for (int i = (n4 << 2) + sub_lane; i < cols; i += SubwarpSize) {
            float wv;
            __builtin_memcpy(&wv, w_row + static_cast<size_t>(i) * 4, sizeof(float));
            acc = __builtin_fmaf(wv, x_row[i], acc);
        }
    } else if constexpr (Mode == 1) { // F16: uint4 = 8 halfs
        const int n8 = cols >> 3;
        for (int i = sub_lane; i < n8; i += SubwarpSize) {
            const uint4 wv = load_u4(w_row + static_cast<size_t>(i) * 16);
            float4 x0, x1;
            __builtin_memcpy(&x0, x_row + static_cast<size_t>(i) * 8 + 0, sizeof(float4));
            __builtin_memcpy(&x1, x_row + static_cast<size_t>(i) * 8 + 4, sizeof(float4));
            const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = __builtin_fmaf(fp16_bits_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu)), xs[2 * k + 0], acc);
                acc = __builtin_fmaf(fp16_bits_to_f32(static_cast<uint16_t>(words[k] >> 16)),      xs[2 * k + 1], acc);
            }
        }
        for (int i = (n8 << 3) + sub_lane; i < cols; i += SubwarpSize) {
            acc = __builtin_fmaf(fp16_bits_to_f32(load_u16(w_row + static_cast<size_t>(i) * 2)), x_row[i], acc);
        }
    } else { // BF16: uint4 = 8 bf16s
        const int n8 = cols >> 3;
        for (int i = sub_lane; i < n8; i += SubwarpSize) {
            const uint4 wv = load_u4(w_row + static_cast<size_t>(i) * 16);
            float4 x0, x1;
            __builtin_memcpy(&x0, x_row + static_cast<size_t>(i) * 8 + 0, sizeof(float4));
            __builtin_memcpy(&x1, x_row + static_cast<size_t>(i) * 8 + 4, sizeof(float4));
            const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
            const float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = __builtin_fmaf(bf16_bits_to_f32(static_cast<uint16_t>(words[k] & 0xFFFFu)), xs[2 * k + 0], acc);
                acc = __builtin_fmaf(bf16_bits_to_f32(static_cast<uint16_t>(words[k] >> 16)),      xs[2 * k + 1], acc);
            }
        }
        for (int i = (n8 << 3) + sub_lane; i < cols; i += SubwarpSize) {
            acc = __builtin_fmaf(bf16_bits_to_f32(load_u16(w_row + static_cast<size_t>(i) * 2)), x_row[i], acc);
        }
    }
    return acc;
}

template <int Mode>
__global__ __launch_bounds__(128)
void k_gemv_dense(const uint8_t* __restrict__ w,
                  const float* __restrict__ x,
                  float* __restrict__ y,
                  int rows, int cols,
                  int add_residual) {
    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const size_t elem_bytes = (Mode == 0) ? 4 : 2;
    const uint8_t* w_row = w + static_cast<size_t>(row) * cols * elem_bytes;
    const float* x_row = x + static_cast<size_t>(b) * cols;
    float sum = subwarp_reduce_sum<32>(dot_dense_row_subwarp<Mode, 32>(w_row, x_row, cols, lane));
    if (lane == 0) {
        float* out = y + static_cast<size_t>(b) * rows + row;
        *out = add_residual ? (*out + sum) : sum;
    }
}

// ============================================================================
// Exact FP32-Activation Reference Dot Products (ALL 21 GGML Types)
// ============================================================================

template <GgmlType Type>
__device__ __forceinline__ float dot_row_fp32_wave32(const uint8_t* __restrict__ w_row,
                                                     const float* __restrict__ x_row,
                                                     const void* __restrict__ lut_lds,
                                                     int cols, int lane) {
    if constexpr (Type == GgmlType::F32)  return dot_dense_row_subwarp<0, 32>(w_row, x_row, cols, lane);
    if constexpr (Type == GgmlType::F16)  return dot_dense_row_subwarp<1, 32>(w_row, x_row, cols, lane);
    if constexpr (Type == GgmlType::BF16) return dot_dense_row_subwarp<2, 32>(w_row, x_row, cols, lane);

    constexpr int kBlkElems = ggml_block_elements(Type);
    constexpr int kBlkBytes = ggml_block_bytes(Type);
    const int nb = cols / kBlkElems;
    float acc = 0.0f;

    if constexpr (kBlkElems == 32) {
        // 16 lanes per block -> 2 blocks per wave32 iteration
        const int blk_off = lane >> 4;
        const int j = lane & 15;
        for (int bi = blk_off; bi < nb; bi += 2) {
            const uint8_t* bp = w_row + static_cast<size_t>(bi) * kBlkBytes;
            const float* xb = x_row + static_cast<size_t>(bi) * 32;
            if constexpr (Type == GgmlType::Q4_0) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint8_t q = bp[2 + j];
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int>(q & 0x0Fu) - 8), xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int>(q >> 4) - 8),    xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::Q4_1) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const float m = fp16_bits_to_f32(load_u16(bp + 2));
                const uint8_t q = bp[4 + j];
                acc = __builtin_fmaf(d * static_cast<float>(q & 0x0Fu) + m, xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(q >> 4)    + m, xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::Q5_0) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint32_t qh = load_u32(bp + 2);
                const uint8_t q = bp[6 + j];
                const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int>((q & 0x0Fu) | xh0) - 16), xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int>((q >> 4)    | xh1) - 16), xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::Q5_1) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const float m = fp16_bits_to_f32(load_u16(bp + 2));
                const uint32_t qh = load_u32(bp + 4);
                const uint8_t q = bp[8 + j];
                const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
                const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
                acc = __builtin_fmaf(d * static_cast<float>((q & 0x0Fu) | xh0) + m, xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>((q >> 4)    | xh1) + m, xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::Q8_0) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(bp[2 + j])),      xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(bp[2 + j + 16])), xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::IQ4_NL) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const int2 v = lut16_perm_pair(bp[2 + j], kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(v.x & 0xFF)), xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(v.y & 0xFF)), xb[j + 16], acc);
            } else if constexpr (Type == GgmlType::MXFP4) {
                const float d = e8m0_to_fp32_half(bp[0]);
                const int2 v = lut16_perm_pair(bp[1 + j], kMxfp4Perm0, kMxfp4Perm1, kMxfp4Perm2, kMxfp4Perm3);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(v.x & 0xFF)), xb[j], acc);
                acc = __builtin_fmaf(d * static_cast<float>(static_cast<int8_t>(v.y & 0xFF)), xb[j + 16], acc);
            }
        }
    } else {
        // 32 lanes per 256-elem super-block (8 elements per lane)
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* bp = w_row + static_cast<size_t>(bi) * kBlkBytes;
            const float* xb = x_row + static_cast<size_t>(bi) * 256;

            if constexpr (Type == GgmlType::Q2_K) {
                const float d = fp16_bits_to_f32(load_u16(bp + 80));
                const float dmin = fp16_bits_to_f32(load_u16(bp + 82));
                const int sub_hi = lane >> 4;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t q = bp[16 + 32 * n_half + lane];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t sc = bp[8 * n_half + 2 * j + sub_hi];
                        const float wv = d * (sc & 0x0Fu) * static_cast<float>((q >> (2 * j)) & 3u) - dmin * (sc >> 4);
                        acc = __builtin_fmaf(wv, xb[128 * n_half + 32 * j + lane], acc);
                    }
                }
            } else if constexpr (Type == GgmlType::Q3_K) {
                const float d_all = fp16_bits_to_f32(load_u16(bp + 108));
                const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
                uint32_t aux[4];
                aux[0] = load_u32(bp + 96); aux[1] = load_u32(bp + 100);
                const uint32_t tmp = load_u32(bp + 104);
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
                const uint8_t hm = bp[lane];
                const int sub_hi = lane >> 4;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t q = bp[32 + 32 * n_half + lane];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float dl = d_all * static_cast<float>(scales[8 * n_half + 2 * j + sub_hi] - 32);
                        const uint8_t m = static_cast<uint8_t>(1u << (4 * n_half + j));
                        const int qv = static_cast<int>((q >> (2 * j)) & 3u) - ((hm & m) ? 0 : 4);
                        acc = __builtin_fmaf(dl * static_cast<float>(qv), xb[128 * n_half + 32 * j + lane], acc);
                    }
                }
            } else if constexpr (Type == GgmlType::Q4_K) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const float dmin = fp16_bits_to_f32(load_u16(bp + 2));
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
                    get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);
                    const uint8_t q = bp[16 + 32 * g + lane];
                    acc = __builtin_fmaf(d * sc0 * static_cast<float>(q & 0x0Fu) - dmin * m0, xb[64 * g + lane], acc);
                    acc = __builtin_fmaf(d * sc1 * static_cast<float>(q >> 4)    - dmin * m1, xb[64 * g + 32 + lane], acc);
                }
            } else if constexpr (Type == GgmlType::Q5_K) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const float dmin = fp16_bits_to_f32(load_u16(bp + 2));
                const uint8_t qh = bp[16 + lane];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
                    get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);
                    const uint8_t ql = bp[48 + 32 * g + lane];
                    const int v0 = static_cast<int>(ql & 0x0Fu) + ((qh & (1u << (2 * g))) ? 16 : 0);
                    const int v1 = static_cast<int>(ql >> 4)    + ((qh & (2u << (2 * g))) ? 16 : 0);
                    acc = __builtin_fmaf(d * sc0 * static_cast<float>(v0) - dmin * m0, xb[64 * g + lane], acc);
                    acc = __builtin_fmaf(d * sc1 * static_cast<float>(v1) - dmin * m1, xb[64 * g + 32 + lane], acc);
                }
            } else if constexpr (Type == GgmlType::Q6_K) {
                const float d = fp16_bits_to_f32(load_u16(bp + 208));
                const int is = lane >> 4;
                for (int n_half = 0; n_half < 2; ++n_half) {
                    const uint8_t* ql = bp + 64 * n_half;
                    const uint8_t* qh = bp + 128 + 32 * n_half;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n_half);
                    const uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
                    const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                    const float* xh = xb + 128 * n_half;
                    acc = __builtin_fmaf(d * sc[is + 0] * static_cast<float>(q1), xh[lane +  0], acc);
                    acc = __builtin_fmaf(d * sc[is + 2] * static_cast<float>(q2), xh[lane + 32], acc);
                    acc = __builtin_fmaf(d * sc[is + 4] * static_cast<float>(q3), xh[lane + 64], acc);
                    acc = __builtin_fmaf(d * sc[is + 6] * static_cast<float>(q4), xh[lane + 96], acc);
                }
            } else if constexpr (Type == GgmlType::IQ4_XS) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint16_t scales_h = load_u16(bp + 2);
                const int j = lane & 15;
                const int ib_off = lane >> 4;
                for (int ib = ib_off; ib < 8; ib += 2) {
                    const int ls = static_cast<int>(((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                                                    (((scales_h >> (2 * ib)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const int2 v = lut16_perm_pair(bp[8 + 16 * ib + j], kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                    acc = __builtin_fmaf(dl * static_cast<float>(static_cast<int8_t>(v.x & 0xFF)), xb[32 * ib + j], acc);
                    acc = __builtin_fmaf(dl * static_cast<float>(static_cast<int8_t>(v.y & 0xFF)), xb[32 * ib + 16 + j], acc);
                }
            } else if constexpr (Type == GgmlType::IQ2_XXS) {
                const auto* grid = static_cast<const uint64_t*>(lut_lds);
                const int ib32 = lane >> 2, l = lane & 3;
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint32_t aux0 = load_u32(bp + 2 + 8 * ib32);
                const uint32_t aux1 = load_u32(bp + 2 + 8 * ib32 + 4);
                const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
                const uint64_t g64 = grid[(aux0 >> (8 * l)) & 0xFFu];
                const uint32_t s8 = unpack_ksigns_7bit(aux1 >> (7 * l));
                const float* x8 = xb + 32 * ib32 + 8 * l;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float m = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    acc = __builtin_fmaf(((s8 >> j) & 1u) ? (-db * m) : (db * m), x8[j], acc);
                }
            } else if constexpr (Type == GgmlType::IQ2_XS) {
                const auto* grid = static_cast<const uint64_t*>(lut_lds);
                const int ib32 = lane >> 2, l = lane & 3;
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint16_t q16 = load_u16(bp + 2 + 2 * (4 * ib32 + l));
                const uint8_t sc = bp[66 + ib32];
                const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                const uint64_t g64 = grid[q16 & 511u];
                const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
                const float* x8 = xb + 32 * ib32 + 8 * l;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float m = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    acc = __builtin_fmaf(((s8 >> j) & 1u) ? (-db * m) : (db * m), x8[j], acc);
                }
            } else if constexpr (Type == GgmlType::IQ2_S) {
                const auto* grid = static_cast<const uint64_t*>(lut_lds);
                const int ib32 = lane >> 2, l = lane & 3;
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint8_t qlo = bp[2 + 4 * ib32 + l];
                const uint8_t s8 = bp[34 + 4 * ib32 + l];
                const uint8_t qh = bp[66 + ib32];
                const uint8_t sc = bp[74 + ib32];
                const float db = d * (0.5f + static_cast<float>((l < 2) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
                const uint64_t g64 = grid[static_cast<uint32_t>(qlo) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u)];
                const float* x8 = xb + 32 * ib32 + 8 * l;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float m = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
                    acc = __builtin_fmaf(((s8 >> j) & 1u) ? (-db * m) : (db * m), x8[j], acc);
                }
            } else if constexpr (Type == GgmlType::IQ3_XXS) {
                const auto* grid = static_cast<const uint32_t*>(lut_lds);
                const int ib32 = lane >> 2, l = lane & 3;
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint32_t g1 = grid[bp[2 + 8 * ib32 + 2 * l + 0]];
                const uint32_t g2 = grid[bp[2 + 8 * ib32 + 2 * l + 1]];
                const uint32_t aux32 = load_u32(bp + 66 + 4 * ib32);
                const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
                const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
                const float* x8 = xb + 32 * ib32 + 8 * l;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    acc = __builtin_fmaf(((s8 >> (j + 0)) & 1u) ? (-db * m1) : (db * m1), x8[j + 0], acc);
                    acc = __builtin_fmaf(((s8 >> (j + 4)) & 1u) ? (-db * m2) : (db * m2), x8[j + 4], acc);
                }
            } else if constexpr (Type == GgmlType::IQ3_S) {
                const auto* grid = static_cast<const uint32_t*>(lut_lds);
                const int ib32 = lane >> 2, l = lane & 3;
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint8_t q1 = bp[2 + 8 * ib32 + 2 * l + 0];
                const uint8_t q2 = bp[2 + 8 * ib32 + 2 * l + 1];
                const uint8_t qh = bp[66 + ib32];
                const uint8_t s8 = bp[74 + 4 * ib32 + l];
                const uint8_t sc = bp[106 + (ib32 >> 1)];
                const float db = d * static_cast<float>(1u + 2u * ((ib32 & 1) ? (sc >> 4) : (sc & 0x0Fu)));
                const uint32_t g1 = grid[static_cast<uint32_t>(q1) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = grid[static_cast<uint32_t>(q2) | ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u)];
                const float* x8 = xb + 32 * ib32 + 8 * l;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    acc = __builtin_fmaf(((s8 >> (j + 0)) & 1u) ? (-db * m1) : (db * m1), x8[j + 0], acc);
                    acc = __builtin_fmaf(((s8 >> (j + 4)) & 1u) ? (-db * m2) : (db * m2), x8[j + 4], acc);
                }
            }
        }
    }
    return acc;
}

template <GgmlType Type>
__global__ __launch_bounds__(128)
void k_gemv_fp32_ref(const uint8_t* __restrict__ w,
                     const float* __restrict__ x,
                     const void* __restrict__ lut_global,
                     float* __restrict__ y,
                     int rows, int cols,
                     int add_residual) {
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const size_t row_stride = ggml_row_bytes(Type, cols);
    const float partial = dot_row_fp32_wave32<Type>(
        w + static_cast<size_t>(row) * row_stride,
        x + static_cast<size_t>(b) * cols,
        lut_lds, cols, lane);
    const float sum = subwarp_reduce_sum<32>(partial);
    if (lane == 0) {
        float* out = y + static_cast<size_t>(b) * rows + row;
        *out = add_residual ? (*out + sum) : sum;
    }
}

// ============================================================================
// Tier 2 Fused MoE Gate + Up + SiLU Kernel (ALL 21 Types + Pre-Quantized Q8_1)
// Grid: (ceil(d_ff / RowsPerCta), top_k, batch)
// When FromPreQuant==true: zero x_lds, reads L0-cached BlockQ8_1 directly!
// When FromPreQuant==false: fuses LUT preload + x quantization under 1 barrier!
// ============================================================================

template <GgmlType Type, int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant, bool NonTemporal = false, bool SoaWeights = false, bool RowLocal = true>
__global__ __launch_bounds__(128)
void k_moe_gate_up_silu_q8(const uint8_t* __restrict__ w_gate,
                           const uint8_t* __restrict__ w_up,
                           const float* __restrict__ x_f32,
                           const BlockQ8_1* __restrict__ x_q8_global,
                           const int32_t* __restrict__ expert_ids,
                           const void* __restrict__ lut_global,
                           float* __restrict__ out,
                           int experts, int d_ff, int d_model, int top_k) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarps * RowsPerSub;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int k_slot = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int e = expert_ids[b * top_k + k_slot];
    if (e < 0 || e >= experts) {
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const int row = base_row + r;
            if (sub_lane == 0 && row < d_ff) {
                out[(static_cast<size_t>(b) * top_k + k_slot) * d_ff + row] = 0.0f;
            }
        }
        return;
    }

    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;

    float acc_g[RowsPerSub];
    float acc_u[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    if constexpr (FromPreQuant) {
        if constexpr (kLutCount > 0) {
            load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;
        if constexpr (Type == GgmlType::Q6_K) {
            const int sub16 = sub_lane & 15;
            const int sb_off = sub_lane >> 4;
            const int sb_step = SubwarpSize >> 4;
            const int num_sb = num_blk32 >> 3;
            for (int sb = sb_off; sb < num_sb; sb += sb_step) {
                const size_t off = static_cast<size_t>(sb) * sizeof(BlockQ6_K);
                const BlockQ8_1* x8 = x_q8_b + sb * 8;
#pragma unroll
                for (int r = 0; r < RowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        acc_g[r] += dot_q6_K_16lanes_q8_1(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                        acc_u[r] += dot_q6_K_16lanes_q8_1(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                    }
                }
            }
        } else if constexpr (Type == GgmlType::Q8_0) {
            const int sub2 = sub_lane & 1;
            const int bi_off = sub_lane >> 1;
            const int bi_step = SubwarpSize >> 1;
            for (int bi = bi_off; bi < num_blk32; bi += bi_step) {
                const size_t off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
                int32_t u0, u1, u2, u3;
                float dx;
                load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
#pragma unroll
                for (int r = 0; r < RowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        acc_g[r] += dot_q8_0_2lanes_reg(wg_exp + static_cast<size_t>(row) * row_stride + off, sub2, u0, u1, u2, u3, dx);
                        acc_u[r] += dot_q8_0_2lanes_reg(wu_exp + static_cast<size_t>(row) * row_stride + off, sub2, u0, u1, u2, u3, dx);
                    }
                }
            }
        } else if constexpr (ggml_block_elements(Type) == 32) {
            constexpr int kBlkBytes = ggml_block_bytes(Type);
            const int sub2 = sub_lane & 1;
            const int bi_off = sub_lane >> 1;
            const int bi_step = SubwarpSize >> 1;
            for (int bi = bi_off; bi < num_blk32; bi += bi_step) {
                const size_t off = static_cast<size_t>(bi) * kBlkBytes;
#pragma unroll
                for (int r = 0; r < RowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        acc_g[r] += dot_blk32_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x_q8_b[bi], sub2);
                        acc_u[r] += dot_blk32_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x_q8_b[bi], sub2);
                    }
                }
            }
        } else {
            constexpr int kBlkBytes = ggml_block_bytes(Type);
            const int sub8 = sub_lane & 7;
            const int sb_off = sub_lane >> 3;
            const int sb_step = SubwarpSize >> 3;
            const int num_sb = num_blk32 >> 3;
            for (int sb = sb_off; sb < num_sb; sb += sb_step) {
                const size_t off = static_cast<size_t>(sb) * kBlkBytes;
                const BlockQ8_1* x8 = x_q8_b + sb * 8;
                if constexpr (kIsIqSb256Type<Type>) {
                    const RegQ8_1 xr = load_reg_q8_1(x8[sub8]);
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            if constexpr (SoaWeights && (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS)) {
                                acc_g[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(wg_exp, row, num_sb, sb, d_ff, xr, lut_lds, sub8);
                                acc_u[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(wu_exp, row, num_sb, sb, d_ff, xr, lut_lds, sub8);
                            } else {
                                acc_g[r] += dot_sb256_iq_reg<Type, NonTemporal>(wg_exp + static_cast<size_t>(row) * row_stride + off, xr, lut_lds, sub8);
                                acc_u[r] += dot_sb256_iq_reg<Type, NonTemporal>(wu_exp + static_cast<size_t>(row) * row_stride + off, xr, lut_lds, sub8);
                            }
                        }
                    }
                } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                    const int g = sub8 >> 1;
                    const int half = sub8 & 1;
                    const BlockQ8_1& xb0 = x8[2 * g + 0];
                    const BlockQ8_1& xb1 = x8[2 * g + 1];
                    const uint4 u0 = load_u4(xb0.qs + half * 16);
                    const uint4 u1 = load_u4(xb1.qs + half * 16);
                    const float d0 = fp16_bits_to_f32(xb0.d);
                    const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
                    const float d1 = fp16_bits_to_f32(xb1.d);
                    const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_q45k_reg<Type, NonTemporal>(wg_exp + static_cast<size_t>(row) * row_stride + off, u0, u1, d0, s0, d1, s1, sub8);
                            acc_u[r] += dot_q45k_reg<Type, NonTemporal>(wu_exp + static_cast<size_t>(row) * row_stride + off, u0, u1, d0, s0, d1, s1, sub8);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_sb256_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                            acc_u[r] += dot_sb256_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                        }
                    }
                }
            }
        }
    } else {
        __shared__ LdsQ8_1 x_lds[ChunkBlk32];
        if constexpr (kLutCount > 0) {
            load_lut_to_lds_nosync<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }

        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += ChunkBlk32) {
            const int cur_b32 = min(ChunkBlk32, num_blk32 - b32_0);
            quantize_slice_to_lds_q8_1(x_f32 + static_cast<size_t>(b) * d_model + static_cast<size_t>(b32_0) * 32,
                                       x_lds, cur_b32);
            __syncthreads();

            if constexpr (Type == GgmlType::Q6_K) {
                const int sub16 = sub_lane & 15;
                const int sb_off = sub_lane >> 4;
                const int sb_step = SubwarpSize >> 4;
                const int sb_start = b32_0 >> 3;
                const int sb_count = cur_b32 >> 3;
                for (int sb = sb_off; sb < sb_count; sb += sb_step) {
                    const size_t off = static_cast<size_t>(sb_start + sb) * sizeof(BlockQ6_K);
                    const LdsQ8_1* x8 = x_lds + sb * 8;
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_q6_K_16lanes(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                            acc_u[r] += dot_q6_K_16lanes(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                        }
                    }
                }
            } else if constexpr (Type == GgmlType::Q8_0) {
                const int sub2 = sub_lane & 1;
                const int bi_off = sub_lane >> 1;
                const int bi_step = SubwarpSize >> 1;
                for (int bi = bi_off; bi < cur_b32; bi += bi_step) {
                    const size_t off = static_cast<size_t>(b32_0 + bi) * sizeof(BlockQ8_0);
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_q8_0_2lanes(wg_exp + static_cast<size_t>(row) * row_stride + off, x_lds[bi], sub2);
                            acc_u[r] += dot_q8_0_2lanes(wu_exp + static_cast<size_t>(row) * row_stride + off, x_lds[bi], sub2);
                        }
                    }
                }
            } else if constexpr (ggml_block_elements(Type) == 32) {
                constexpr int kBlkBytes = ggml_block_bytes(Type);
                const int sub2 = sub_lane & 1;
                const int bi_off = sub_lane >> 1;
                const int bi_step = SubwarpSize >> 1;
                for (int bi = bi_off; bi < cur_b32; bi += bi_step) {
                    const size_t off = static_cast<size_t>(b32_0 + bi) * kBlkBytes;
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_blk32_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x_lds[bi], sub2);
                            acc_u[r] += dot_blk32_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x_lds[bi], sub2);
                        }
                    }
                }
            } else {
                constexpr int kBlkBytes = ggml_block_bytes(Type);
                const int sub8 = sub_lane & 7;
                const int sb_off = sub_lane >> 3;
                const int sb_step = SubwarpSize >> 3;
                const int sb_start = b32_0 >> 3;
                const int sb_count = cur_b32 >> 3;
                for (int sb = sb_off; sb < sb_count; sb += sb_step) {
                    const size_t off = static_cast<size_t>(sb_start + sb) * kBlkBytes;
                    const LdsQ8_1* x8 = x_lds + sb * 8;
#pragma unroll
                    for (int r = 0; r < RowsPerSub; ++r) {
                        const int row = base_row + r;
                        if (row < d_ff) {
                            acc_g[r] += dot_sb256_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                            acc_u[r] += dot_sb256_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                        }
                    }
                }
            }
            if (b32_0 + ChunkBlk32 < num_blk32) __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        acc_g[r] = subwarp_reduce_sum<SubwarpSize>(acc_g[r]);
        acc_u[r] = subwarp_reduce_sum<SubwarpSize>(acc_u[r]);
        const int row = base_row + r;
        if (sub_lane == 0 && row < d_ff) {
            out[(static_cast<size_t>(b) * top_k + k_slot) * d_ff + row] = silu_f32(acc_g[r]) * acc_u[r];
        }
    }
}

// Fused Decode MoE Gate + Up + SiLU with in-epilogue BlockQ8_1 quantization (32 rows/CTA).
// Grid: (d_ff / 32, top_k, batch), Block: 256 (8 waves x 32 lanes x 4 rows/wave = 32 rows/CTA).
// Full 32-lane waves stream 4 superblocks in parallel (only 2 K-iters for K=2048!) and reuse
// register-cached x_q8 across 8 dots (4 rows x gate+up), emitting bit-exact BlockQ8_1 in epilogue!
template <GgmlType Type, bool NonTemporal = false, bool SoaWeights = false, bool RowLocal = true>
__global__ __launch_bounds__(256)
void k_moe_gate_up_silu_q8_blk32(const uint8_t* __restrict__ w_gate,
                                 const uint8_t* __restrict__ w_up,
                                 const BlockQ8_1* __restrict__ x_q8_global,
                                 const int32_t* __restrict__ expert_ids,
                                 const void* __restrict__ lut_global,
                                 float* __restrict__ out,
                                 BlockQ8_1* __restrict__ out_q8,
                                 int experts, int d_ff, int d_model, int top_k) {
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    alignas(16) __shared__ float s_out[32];

    const int tid = static_cast<int>(threadIdx.x);
    constexpr bool kUseSub16 = (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K);
    constexpr int kSubwarp = kUseSub16 ? 16 : 32;
    constexpr int kRowsPerSub = kUseSub16 ? 2 : 4;
    const int sub_id = tid / kSubwarp;
    const int sub_lane = tid % kSubwarp;
    const int k_slot = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int blk_x = static_cast<int>(blockIdx.x);
    const int base_row_local = sub_id * kRowsPerSub;
    const int base_row = blk_x * 32 + base_row_local;
    const size_t slot_idx = static_cast<size_t>(b) * top_k + k_slot;

    const int e = expert_ids[slot_idx];
    if (e < 0 || e >= experts) {
        if (out != nullptr && sub_lane < kRowsPerSub) {
            const int row = base_row + sub_lane;
            if (row < d_ff) out[slot_idx * d_ff + row] = 0.0f;
        }
        if (out_q8 != nullptr && tid < 8) {
            BlockQ8_1& ob = out_q8[slot_idx * (d_ff >> 5) + blk_x];
            const uint32_t z = 0u;
            __builtin_memcpy(ob.qs + tid * 4, &z, sizeof(uint32_t));
            if (tid == 0) { ob.d = 0u; ob.s = 0u; }
        }
        return;
    }

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;
    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    float acc_g[kRowsPerSub];
    float acc_u[kRowsPerSub];
#pragma unroll
    for (int r = 0; r < kRowsPerSub; ++r) { acc_g[r] = 0.0f; acc_u[r] = 0.0f; }

    if constexpr (Type == GgmlType::Q6_K) {
        const int sub16 = sub_lane & 15;
        const int sb_off = sub_lane >> 4;
        const int num_sb = num_blk32 >> 3;
        for (int sb = sb_off; sb < num_sb; sb += 2) {
            const size_t off = static_cast<size_t>(sb) * sizeof(BlockQ6_K);
            const BlockQ8_1* x8 = x_q8_b + sb * 8;
#pragma unroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < d_ff) {
                    acc_g[r] += dot_q6_K_16lanes_q8_1(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                    acc_u[r] += dot_q6_K_16lanes_q8_1(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, sub16);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q8_0) {
        const int sub2 = sub_lane & 1;
        const int bi_off = sub_lane >> 1;
        for (int bi = bi_off; bi < num_blk32; bi += 16) {
            const size_t off = static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            int32_t u0, u1, u2, u3;
            float dx;
            load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
#pragma unroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < d_ff) {
                    acc_g[r] += dot_q8_0_2lanes_reg(wg_exp + static_cast<size_t>(row) * row_stride + off, sub2, u0, u1, u2, u3, dx);
                    acc_u[r] += dot_q8_0_2lanes_reg(wu_exp + static_cast<size_t>(row) * row_stride + off, sub2, u0, u1, u2, u3, dx);
                }
            }
        }
    } else if constexpr (ggml_block_elements(Type) == 32) {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const int sub2 = sub_lane & 1;
        const int bi_off = sub_lane >> 1;
        for (int bi = bi_off; bi < num_blk32; bi += 16) {
            const size_t off = static_cast<size_t>(bi) * kBlkBytes;
#pragma unroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < d_ff) {
                    acc_g[r] += dot_blk32_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x_q8_b[bi], sub2);
                    acc_u[r] += dot_blk32_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x_q8_b[bi], sub2);
                }
            }
        }
    } else {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        constexpr int kSbStep = kSubwarp >> 3;
        const int sub8 = sub_lane & 7;
        const int sb_off = sub_lane >> 3;
        const int num_sb = num_blk32 >> 3;
        for (int sb = sb_off; sb < num_sb; sb += kSbStep) {
            const size_t off = static_cast<size_t>(sb) * kBlkBytes;
            const BlockQ8_1* x8 = x_q8_b + sb * 8;
            if constexpr (kIsIqSb256Type<Type>) {
                const RegQ8_1 xr = load_reg_q8_1(x8[sub8]);
#pragma unroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        if constexpr (SoaWeights && (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS)) {
                            acc_g[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(wg_exp, row, num_sb, sb, d_ff, xr, lut_lds, sub8);
                            acc_u[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(wu_exp, row, num_sb, sb, d_ff, xr, lut_lds, sub8);
                        } else {
                            acc_g[r] += dot_sb256_iq_reg<Type, NonTemporal>(wg_exp + static_cast<size_t>(row) * row_stride + off, xr, lut_lds, sub8);
                            acc_u[r] += dot_sb256_iq_reg<Type, NonTemporal>(wu_exp + static_cast<size_t>(row) * row_stride + off, xr, lut_lds, sub8);
                        }
                    }
                }
            } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                const int g = sub8 >> 1;
                const int half = sub8 & 1;
                const BlockQ8_1& xb0 = x8[2 * g + 0];
                const BlockQ8_1& xb1 = x8[2 * g + 1];
                const uint4 u0 = load_u4(xb0.qs + half * 16);
                const uint4 u1 = load_u4(xb1.qs + half * 16);
                const float d0 = fp16_bits_to_f32(xb0.d);
                const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
                const float d1 = fp16_bits_to_f32(xb1.d);
                const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
#pragma unroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        acc_g[r] += dot_q45k_reg<Type, NonTemporal>(wg_exp + static_cast<size_t>(row) * row_stride + off, u0, u1, d0, s0, d1, s1, sub8);
                        acc_u[r] += dot_q45k_reg<Type, NonTemporal>(wu_exp + static_cast<size_t>(row) * row_stride + off, u0, u1, d0, s0, d1, s1, sub8);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r;
                    if (row < d_ff) {
                        acc_g[r] += dot_sb256_dispatch<Type>(wg_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                        acc_u[r] += dot_sb256_dispatch<Type>(wu_exp + static_cast<size_t>(row) * row_stride + off, x8, lut_lds, sub8);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kRowsPerSub; ++r) {
        acc_g[r] = subwarp_reduce_sum<kSubwarp>(acc_g[r]);
        acc_u[r] = subwarp_reduce_sum<kSubwarp>(acc_u[r]);
        const int row = base_row + r;
        if (sub_lane == 0) {
            const float val = (row < d_ff) ? (silu_f32(acc_g[r]) * acc_u[r]) : 0.0f;
            if (out != nullptr && row < d_ff) {
                out[slot_idx * d_ff + row] = val;
            }
            if (out_q8 != nullptr) {
                s_out[base_row_local + r] = val;
            }
        }
    }

    if (out_q8 != nullptr) {
        __syncthreads();
        if (tid < 8) {
            float4 v;
            __builtin_memcpy(&v, s_out + tid * 4, sizeof(float4));
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float d = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q0 = __float2int_rn(v.x * id);
            const int q1 = __float2int_rn(v.y * id);
            const int q2 = __float2int_rn(v.z * id);
            const int q3 = __float2int_rn(v.w * id);
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
            BlockQ8_1& ob = out_q8[slot_idx * (d_ff >> 5) + blk_x];
            __builtin_memcpy(ob.qs + tid * 4, &packed, sizeof(uint32_t));
            int sum_q = q0 + q1 + q2 + q3;
            sum_q += __shfl_xor(sum_q, 4, 32);
            sum_q += __shfl_xor(sum_q, 2, 32);
            sum_q += __shfl_xor(sum_q, 1, 32);
            if (tid == 0) {
                const __half dh = __float2half(d);
                const __half sh = __float2half(d * static_cast<float>(sum_q));
                __builtin_memcpy(&ob.d, &dh, sizeof(uint16_t));
                __builtin_memcpy(&ob.s, &sh, sizeof(uint16_t));
            }
        }
    }
}

template <GgmlType Type>
__global__ __launch_bounds__(128)
void k_moe_gate_up_silu_fp32(const uint8_t* __restrict__ w_gate,
                             const uint8_t* __restrict__ w_up,
                             const float* __restrict__ x,
                             const int32_t* __restrict__ expert_ids,
                             const void* __restrict__ lut_global,
                             float* __restrict__ out,
                             int experts, int d_ff, int d_model, int top_k) {
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int k_slot = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= d_ff) return;

    const int e = expert_ids[b * top_k + k_slot];
    if (e < 0 || e >= experts) {
        if (lane == 0) out[(static_cast<size_t>(b) * top_k + k_slot) * d_ff + row] = 0.0f;
        return;
    }

    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_row = w_gate + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
    const uint8_t* wu_row = w_up   + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
    const float* x_row = x + static_cast<size_t>(b) * d_model;

    const float g = subwarp_reduce_sum<32>(dot_row_fp32_wave32<Type>(wg_row, x_row, lut_lds, d_model, lane));
    const float u = subwarp_reduce_sum<32>(dot_row_fp32_wave32<Type>(wu_row, x_row, lut_lds, d_model, lane));
    if (lane == 0) {
        out[(static_cast<size_t>(b) * top_k + k_slot) * d_ff + row] = silu_f32(g) * u;
    }
}

// High-BW Parallel-8-Expert MoE Down-Projection + Weighted Sum (top_k == 8).
// 128 threads = 8 subwarps of 16 lanes; subwarp k_slot (0..7) owns expert k_slot across
// RowsPerCta rows in parallel! For d_model=2048, RowsPerCta=2 -> 1024 CTAs = 4096 waves (zero atomics!).
// When FromPreQuant==true: zero h_lds, reads L0-cached hidden_q8 directly!
template <GgmlType Type, int RowsPerCta, bool FromPreQuant, bool NonTemporal = false,
          bool SoaWeights = false, bool RowLocal = true, bool RegQuant512 = false>
__global__ __launch_bounds__(128)
void k_moe_down_wsum_par8(const uint8_t* __restrict__ w_down,
                          const float* __restrict__ hidden_f32,
                          const BlockQ8_1* __restrict__ hidden_q8,
                          const int32_t* __restrict__ expert_ids,
                          const float* __restrict__ expert_weights,
                          const void* __restrict__ lut_global,
                          float* __restrict__ out,
                          int experts, int d_model, int d_ff,
                          int add_residual,
                          const float* __restrict__ cold_outputs) {
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ float s_part[RowsPerCta][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int k_slot = tid >> 4; // 0..7
    const int sub16 = tid & 15;  // 0..15
    const int b = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * RowsPerCta;

    const int blk32_per_exp = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    const int e = expert_ids[b * 8 + k_slot];
    const float wt = (e >= 0 && e < experts) ? expert_weights[b * 8 + k_slot] : 0.0f;

    const float* cold = (e == -1 && cold_outputs != nullptr)
        ? cold_outputs + (static_cast<size_t>(b) * 8 + k_slot) * d_model
        : nullptr;
    float acc[RowsPerCta];
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) acc[r] = 0.0f;

    if constexpr (FromPreQuant) {
        if constexpr (kLutCount > 0) {
            load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        if (e >= 0 && e < experts) {
            const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
            const BlockQ8_1* x8_base = hidden_q8 + (static_cast<size_t>(b) * 8 + k_slot) * blk32_per_exp;
            if constexpr (kIsIqSb256Type<Type>) {
                constexpr int kBlkBytes = ggml_block_bytes(Type);
                const int sub8 = sub16 & 7;
                const int sb_off = sub16 >> 3;
                const int nsb = blk32_per_exp >> 3;
                if (nsb == 2) {
                    // Qwen4 d_ff=512 fast path: preload the single BlockQ8_1 into registers ONCE for all RowsPerCta!
                    const RegQ8_1 xr = load_reg_q8_1(x8_base[sb_off * 8 + sub8]);
                    const size_t sb_byte_off = static_cast<size_t>(sb_off) * kBlkBytes;
#pragma unroll
                    for (int r = 0; r < RowsPerCta; ++r) {
                        const int row = base_row + r;
                        if (row < d_model) {
                            if constexpr (SoaWeights && (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS)) {
                                acc[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(w_exp, row, 2, sb_off, d_model, xr, lut_lds, sub8);
                            } else {
                                acc[r] += dot_sb256_iq_reg<Type, NonTemporal>(w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, xr, lut_lds, sub8);
                            }
                        }
                    }
                } else {
                    for (int sb = sb_off; sb < nsb; sb += 2) {
                        const RegQ8_1 xr = load_reg_q8_1(x8_base[sb * 8 + sub8]);
                        const size_t sb_byte_off = static_cast<size_t>(sb) * kBlkBytes;
#pragma unroll
                        for (int r = 0; r < RowsPerCta; ++r) {
                            const int row = base_row + r;
                            if (row < d_model) {
                                if constexpr (SoaWeights && (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS)) {
                                    acc[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(w_exp, row, nsb, sb, d_model, xr, lut_lds, sub8);
                                } else {
                                    acc[r] += dot_sb256_iq_reg<Type, NonTemporal>(w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, xr, lut_lds, sub8);
                                }
                            }
                        }
                    }
                }
            } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                constexpr int kBlkBytes = ggml_block_bytes(Type);
                const int sub8 = sub16 & 7;
                const int sb_off = sub16 >> 3;
                const int nsb = blk32_per_exp >> 3;
                const int g = sub8 >> 1;
                const int half = sub8 & 1;
                for (int sb = sb_off; sb < nsb; sb += 2) {
                    const BlockQ8_1* x8 = x8_base + sb * 8;
                    const BlockQ8_1& xb0 = x8[2 * g + 0];
                    const BlockQ8_1& xb1 = x8[2 * g + 1];
                    const uint4 u0 = load_u4(xb0.qs + half * 16);
                    const uint4 u1 = load_u4(xb1.qs + half * 16);
                    const float d0 = fp16_bits_to_f32(xb0.d);
                    const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
                    const float d1 = fp16_bits_to_f32(xb1.d);
                    const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
                    const size_t sb_byte_off = static_cast<size_t>(sb) * kBlkBytes;
#pragma unroll
                    for (int r = 0; r < RowsPerCta; ++r) {
                        const int row = base_row + r;
                        if (row < d_model) {
                            acc[r] += dot_q45k_reg<Type, NonTemporal>(w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, u0, u1, d0, s0, d1, s1, sub8);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < RowsPerCta; ++r) {
                    const int row = base_row + r;
                    if (row < d_model) {
                        const uint8_t* w_row = w_exp + static_cast<size_t>(row) * row_stride;
                        if constexpr (Type == GgmlType::Q6_K) {
                            const int nsb = blk32_per_exp >> 3;
                            for (int sb = 0; sb < nsb; ++sb) {
                                acc[r] += dot_q6_K_16lanes_q8_1<NonTemporal>(w_row + static_cast<size_t>(sb) * sizeof(BlockQ6_K),
                                                                             x8_base + sb * 8, sub16);
                            }
                        } else if constexpr (Type == GgmlType::Q8_0) {
                            const int sub2 = sub16 & 1;
                            const int bi_off = sub16 >> 1;
                            for (int bi = bi_off; bi < blk32_per_exp; bi += 8) {
                                acc[r] += dot_q8_0_2lanes(w_row + static_cast<size_t>(bi) * sizeof(BlockQ8_0),
                                                          x8_base[bi], sub2);
                            }
                        } else if constexpr (ggml_block_elements(Type) == 32) {
                            constexpr int kBlkBytes = ggml_block_bytes(Type);
                            const int sub2 = sub16 & 1;
                            const int bi_off = sub16 >> 1;
                            for (int bi = bi_off; bi < blk32_per_exp; bi += 8) {
                                acc[r] += dot_blk32_dispatch<Type>(w_row + static_cast<size_t>(bi) * kBlkBytes,
                                                                   x8_base[bi], sub2);
                            }
                        } else {
                            constexpr int kBlkBytes = ggml_block_bytes(Type);
                            const int sub8 = sub16 & 7;
                            const int sb_off = sub16 >> 3;
                            const int nsb = blk32_per_exp >> 3;
                            for (int sb = sb_off; sb < nsb; sb += 2) {
                                acc[r] += dot_sb256_dispatch<Type>(w_row + static_cast<size_t>(sb) * kBlkBytes,
                                                                   x8_base + sb * 8, lut_lds, sub8);
                            }
                        }
                    }
                }
            }
        }
    } else if constexpr (RegQuant512 && (kIsIqSb256Type<Type> || Type == GgmlType::Q4_K || Type == GgmlType::Q5_K)) {
        // Zero-LDS FP32-scale in-register quantization fast path for PREQ=0 (top_k=8, d_ff=512)!
        // 128 threads map 1-to-1 onto all 128 32-elem blocks of hidden_f32[b, 8, 512]:
        // preserves exact FP32 block scale (no FP16 rounding), ZERO h_lds, ZERO quant barrier!
        if constexpr (kLutCount > 0) {
            load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        const int sub8 = sub16 & 7;
        const int sb_off = sub16 >> 3;
        const float* h_sb = hidden_f32 + (static_cast<size_t>(b) * 8u + static_cast<size_t>(k_slot)) * 512u
                          + static_cast<size_t>(sb_off) * 256u;
        if constexpr (kIsIqSb256Type<Type>) {
            constexpr int kBlkBytes = ggml_block_bytes(Type);
            const RegQ8_1 xr = quantize_blk32_1lane_reg(h_sb + static_cast<size_t>(sub8) * 32u);
            if (e >= 0 && e < experts) {
                const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
                const size_t sb_byte_off = static_cast<size_t>(sb_off) * kBlkBytes;
#pragma unroll
                for (int r = 0; r < RowsPerCta; ++r) {
                    const int row = base_row + r;
                    if (row < d_model) {
                        if constexpr (SoaWeights && (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS)) {
                            acc[r] += dot_sb256_iq_soa_reg<Type, NonTemporal, RowLocal>(w_exp, row, 2, sb_off, d_model, xr, lut_lds, sub8);
                        } else {
                            acc[r] += dot_sb256_iq_reg<Type, NonTemporal>(w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, xr, lut_lds, sub8);
                        }
                    }
                }
            }
        } else {
            // Q4_K / Q5_K: adjacent lanes (half=0,1) quantize blocks 2*g and 2*g+1 with exact FP32 d & s!
            constexpr int kBlkBytes = ggml_block_bytes(Type);
            const int g = sub8 >> 1;
            const int half = sub8 & 1;
            uint4 u0, u1;
            float d0, s0, d1, s1;
            quantize_half_blk32_reg_with_s(h_sb + static_cast<size_t>(2 * g + 0) * 32u, half, u0, d0, s0);
            quantize_half_blk32_reg_with_s(h_sb + static_cast<size_t>(2 * g + 1) * 32u, half, u1, d1, s1);
            if (e >= 0 && e < experts) {
                const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
                const size_t sb_byte_off = static_cast<size_t>(sb_off) * kBlkBytes;
#pragma unroll
                for (int r = 0; r < RowsPerCta; ++r) {
                    const int row = base_row + r;
                    if (row < d_model) {
                        acc[r] += dot_q45k_reg<Type, NonTemporal>(w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, u0, u1, d0, s0, d1, s1, sub8);
                    }
                }
            }
        }
    } else {
        __shared__ LdsQ8_1 h_lds[128];
        if constexpr (kLutCount > 0) {
            load_lut_to_lds_nosync<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        quantize_slice_to_lds_q8_1(hidden_f32 + static_cast<size_t>(b) * 8 * d_ff, h_lds, 8 * blk32_per_exp);
        __syncthreads();

        if (e >= 0 && e < experts) {
            const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;
            const LdsQ8_1* x8_base = h_lds + k_slot * blk32_per_exp;
#pragma unroll
            for (int r = 0; r < RowsPerCta; ++r) {
                const int row = base_row + r;
                if (row < d_model) {
                    const uint8_t* w_row = w_exp + static_cast<size_t>(row) * row_stride;
                    if constexpr (Type == GgmlType::Q6_K) {
                        const int nsb = blk32_per_exp >> 3;
                        for (int sb = 0; sb < nsb; ++sb) {
                            acc[r] += dot_q6_K_16lanes(w_row + static_cast<size_t>(sb) * sizeof(BlockQ6_K),
                                                       x8_base + sb * 8, sub16);
                        }
                    } else if constexpr (Type == GgmlType::Q8_0) {
                        const int sub2 = sub16 & 1;
                        const int bi_off = sub16 >> 1;
                        for (int bi = bi_off; bi < blk32_per_exp; bi += 8) {
                            acc[r] += dot_q8_0_2lanes(w_row + static_cast<size_t>(bi) * sizeof(BlockQ8_0),
                                                      x8_base[bi], sub2);
                        }
                    } else if constexpr (ggml_block_elements(Type) == 32) {
                        constexpr int kBlkBytes = ggml_block_bytes(Type);
                        const int sub2 = sub16 & 1;
                        const int bi_off = sub16 >> 1;
                        for (int bi = bi_off; bi < blk32_per_exp; bi += 8) {
                            acc[r] += dot_blk32_dispatch<Type>(w_row + static_cast<size_t>(bi) * kBlkBytes,
                                                               x8_base[bi], sub2);
                        }
                    } else {
                        constexpr int kBlkBytes = ggml_block_bytes(Type);
                        const int sub8 = sub16 & 7;
                        const int sb_off = sub16 >> 3;
                        const int nsb = blk32_per_exp >> 3;
                        for (int sb = sb_off; sb < nsb; sb += 2) {
                            acc[r] += dot_sb256_dispatch<Type>(w_row + static_cast<size_t>(sb) * kBlkBytes,
                                                               x8_base + sb * 8, lut_lds, sub8);
                        }
                    }
                }
            }
        }
    }

    const int wave = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        float v = subwarp_reduce_sum<16>(acc[r]) * wt;
        if (cold && sub16 == 0 && base_row + r < d_model) {
            v = cold[base_row + r] * expert_weights[b * 8 + k_slot];
        }
        // Pair-reduce experts (0+1), (2+3), (4+5), (6+7) inside each wave32 before LDS!
        v += __shfl_xor(v, 16, 32);
        if (lane == 0) s_part[r][wave] = v;
    }
    __syncthreads();

    if (tid < RowsPerCta) {
        const int row = base_row + tid;
        if (row < d_model) {
            const float sum = (s_part[tid][0] + s_part[tid][1]) + (s_part[tid][2] + s_part[tid][3]);
            float* dst = out + static_cast<size_t>(b) * d_model + row;
            *dst = add_residual ? (*dst + sum) : sum;
        }
    }
}

// Phase 5D 64-CTA x 512T MoE-8 down [512 -> 2048] (PREQ=0 RegQuant512) + fused HC combine + partial_rms_sq + y_q8 epilogue.
// 4 groups x 128 threads/group = 512 threads/CTA (1,024 waves total across 64 CTAs).
// Each group quantizes hidden_f32[b, 8, 512] ONCE into registers (2x fewer quant passes, 8x fewer LUT loads!)
// and computes 8 consecutive rows (2x4-row chunks -> zero extra VGPRs), writing to s_part[32][4].
// After ONE __syncthreads(), waves 0..3 sum s_part[lane][0..3] and run the 100% coalesced 4-wave HC+y_q8 epilogue!
template <GgmlType Type, bool NonTemporal = false>
__global__ __launch_bounds__(512)
void k_moe_down_wsum_par8_row32_hc_epi(const uint8_t* __restrict__ w_down,
                                       const float* __restrict__ hidden_f32,
                                       const int32_t* __restrict__ expert_ids,
                                       const float* __restrict__ expert_weights,
                                       const void* __restrict__ lut_global,
                                       int experts, int d_model, int d_ff,
                                       float* __restrict__ hc_res,
                                       const float* __restrict__ hc_inject,
                                       const float* __restrict__ hc_bo2,
                                       const float* __restrict__ hc_w_norm,
                                       float* __restrict__ hc_partial_sq,
                                       int8_t* __restrict__ hc_yq8_qs,
                                       float* __restrict__ hc_yq8_d) {
    static_assert(kIsIqSb256Type<Type> || Type == GgmlType::Q4_K || Type == GgmlType::Q5_K);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;
    constexpr int kBlkBytes = ggml_block_bytes(Type);

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ float s_part[32][4];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    const int grp = tid >> 7;   // 0..3 (each group owns 8 rows)
    const int gtid = tid & 127; // 0..127
    const int k_slot = gtid >> 4; // 0..7
    const int sub16 = gtid & 15;  // 0..15
    const int gwave = gtid >> 5;  // 0..3
    const int sub8 = sub16 & 7;
    const int sb_off = sub16 >> 3;

    const int cta = static_cast<int>(blockIdx.x); // 0..63
    const int b = static_cast<int>(blockIdx.y);
    const int base_row_cta = cta * 32;
    const int base_row_grp = base_row_cta + grp * 8;

    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    const int e = expert_ids[b * 8 + k_slot];
    const float wt = (e >= 0 && e < experts) ? expert_weights[b * 8 + k_slot] : 0.0f;
    const float* h_sb = hidden_f32 + (static_cast<size_t>(b) * 8u + static_cast<size_t>(k_slot)) * 512u
                      + static_cast<size_t>(sb_off) * 256u;

    if constexpr (kIsIqSb256Type<Type>) {
        const RegQ8_1 xr = quantize_blk32_1lane_reg(h_sb + static_cast<size_t>(sub8) * 32u);
        const uint8_t* w_exp = (e >= 0 && e < experts) ? (w_down + static_cast<size_t>(e) * exp_stride) : nullptr;
        const size_t sb_byte_off = static_cast<size_t>(sb_off) * kBlkBytes;
#pragma unroll
        for (int chk = 0; chk < 2; ++chk) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (w_exp != nullptr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = base_row_grp + chk * 4 + r;
                    acc[r] = dot_sb256_iq_reg<Type, NonTemporal>(
                        w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, xr, lut_lds, sub8);
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = subwarp_reduce_sum<16>(acc[r]) * wt;
                v += __shfl_xor(v, 16, 32);
                if (lane == 0) s_part[grp * 8 + chk * 4 + r][gwave] = v;
            }
        }
    } else {
        const int g = sub8 >> 1;
        const int half = sub8 & 1;
        uint4 u0, u1;
        float d0, s0, d1, s1;
        quantize_half_blk32_reg_with_s(h_sb + static_cast<size_t>(2 * g + 0) * 32u, half, u0, d0, s0);
        quantize_half_blk32_reg_with_s(h_sb + static_cast<size_t>(2 * g + 1) * 32u, half, u1, d1, s1);
        const uint8_t* w_exp = (e >= 0 && e < experts) ? (w_down + static_cast<size_t>(e) * exp_stride) : nullptr;
        const size_t sb_byte_off = static_cast<size_t>(sb_off) * kBlkBytes;
#pragma unroll
        for (int chk = 0; chk < 2; ++chk) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (w_exp != nullptr) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = base_row_grp + chk * 4 + r;
                    acc[r] = dot_q45k_reg<Type, NonTemporal>(
                        w_exp + static_cast<size_t>(row) * row_stride + sb_byte_off, u0, u1, d0, s0, d1, s1, sub8);
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = subwarp_reduce_sum<16>(acc[r]) * wt;
                v += __shfl_xor(v, 16, 32);
                if (lane == 0) s_part[grp * 8 + chk * 4 + r][gwave] = v;
            }
        }
    }

    __syncthreads();

    if (wave < 4) {
        const float val = (s_part[lane][0] + s_part[lane][1]) + (s_part[lane][2] + s_part[lane][3]);
        hc_combine_yq8_epilogue_wave(val, base_row_cta + lane, d_model, b, cta, wave, lane,
                                     hc_res, hc_inject, hc_bo2, hc_w_norm,
                                     hc_partial_sq, hc_yq8_qs, hc_yq8_d);
    }
}

// ============================================================================
// Tier 2 Fused MoE Down-Projection + Weighted Sum Kernel (General top_k / d_ff)
// ============================================================================

template <GgmlType Type, int SubwarpSize, int MaxHiddenBlk32, bool FromPreQuant>
__global__ __launch_bounds__(128)
void k_moe_down_wsum_q8(const uint8_t* __restrict__ w_down,
                        const float* __restrict__ hidden,
                        const BlockQ8_1* __restrict__ hidden_q8,
                        const int32_t* __restrict__ expert_ids,
                        const float* __restrict__ expert_weights,
                        const void* __restrict__ lut_global,
                        float* __restrict__ out,
                        int experts, int d_model, int d_ff, int top_k,
                        int add_residual,
                        const float* __restrict__ cold_outputs) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int row = static_cast<int>(blockIdx.x) * kSubwarps + sub_id;

    const int blk32_per_exp = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    float total_acc = 0.0f;

    if constexpr (FromPreQuant) {
        if constexpr (kLutCount > 0) {
            load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        if (row < d_model) {
            for (int k = 0; k < top_k; ++k) {
                const int e = expert_ids[b * top_k + k];
                if (e < 0 || e >= experts) {
                    if (e == -1 && cold_outputs && sub_lane == 0) {
                        const size_t slot = static_cast<size_t>(b) * top_k + k;
                        total_acc = __builtin_fmaf(expert_weights[slot], cold_outputs[slot * d_model + row], total_acc);
                    }
                    continue;
                }
                const float wt = expert_weights[b * top_k + k];
                const uint8_t* w_row = w_down + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
                const BlockQ8_1* x8_base = hidden_q8 + (static_cast<size_t>(b) * top_k + k) * blk32_per_exp;
                float exp_acc = 0.0f;

                if constexpr (Type == GgmlType::Q6_K) {
                    const int sub16 = sub_lane & 15;
                    const int sb_off = sub_lane >> 4;
                    const int sb_step = SubwarpSize >> 4;
                    const int nsb = blk32_per_exp >> 3;
                    for (int sb = sb_off; sb < nsb; sb += sb_step) {
                        exp_acc += dot_q6_K_16lanes_q8_1(w_row + static_cast<size_t>(sb) * sizeof(BlockQ6_K),
                                                         x8_base + sb * 8, sub16);
                    }
                } else if constexpr (Type == GgmlType::Q8_0) {
                    const int sub4 = sub_lane & 3;
                    const int bi_off = sub_lane >> 2;
                    const int bi_step = SubwarpSize >> 2;
                    for (int bi = bi_off; bi < blk32_per_exp; bi += bi_step) {
                        exp_acc += dot_q8_0_4lanes(w_row + static_cast<size_t>(bi) * sizeof(BlockQ8_0),
                                                   x8_base[bi], sub4);
                    }
                } else if constexpr (ggml_block_elements(Type) == 32) {
                    constexpr int kBlkBytes = ggml_block_bytes(Type);
                    const int sub2 = sub_lane & 1;
                    const int bi_off = sub_lane >> 1;
                    const int bi_step = SubwarpSize >> 1;
                    for (int bi = bi_off; bi < blk32_per_exp; bi += bi_step) {
                        exp_acc += dot_blk32_dispatch<Type>(w_row + static_cast<size_t>(bi) * kBlkBytes,
                                                            x8_base[bi], sub2);
                    }
                } else {
                    constexpr int kBlkBytes = ggml_block_bytes(Type);
                    const int sub8 = sub_lane & 7;
                    const int sb_off = sub_lane >> 3;
                    const int sb_step = SubwarpSize >> 3;
                    const int nsb = blk32_per_exp >> 3;
                    for (int sb = sb_off; sb < nsb; sb += sb_step) {
                        exp_acc += dot_sb256_dispatch<Type>(w_row + static_cast<size_t>(sb) * kBlkBytes,
                                                            x8_base + sb * 8, lut_lds, sub8);
                    }
                }
                total_acc = __builtin_fmaf(wt, exp_acc, total_acc);
            }
        }
    } else {
        __shared__ LdsQ8_1 h_lds[MaxHiddenBlk32];
        if constexpr (kLutCount > 0) {
            load_lut_to_lds_nosync<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
        }
        const int total_h_blk32 = top_k * blk32_per_exp;
        const bool all_in_lds = (total_h_blk32 <= MaxHiddenBlk32);

        if (all_in_lds) {
            quantize_slice_to_lds_q8_1(
                hidden + static_cast<size_t>(b) * top_k * d_ff, h_lds, total_h_blk32);
            __syncthreads();

            if (row < d_model) {
                for (int k = 0; k < top_k; ++k) {
                    const int e = expert_ids[b * top_k + k];
                    if (e < 0 || e >= experts) {
                        if (e == -1 && cold_outputs && sub_lane == 0) {
                            const size_t slot = static_cast<size_t>(b) * top_k + k;
                            total_acc = __builtin_fmaf(expert_weights[slot], cold_outputs[slot * d_model + row], total_acc);
                        }
                        continue;
                    }
                    const float wt = expert_weights[b * top_k + k];
                    const uint8_t* w_row = w_down + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
                    const LdsQ8_1* x8_base = h_lds + k * blk32_per_exp;
                    float exp_acc = 0.0f;

                    if constexpr (Type == GgmlType::Q6_K) {
                        const int sub16 = sub_lane & 15;
                        const int sb_off = sub_lane >> 4;
                        const int sb_step = SubwarpSize >> 4;
                        const int nsb = blk32_per_exp >> 3;
                        for (int sb = sb_off; sb < nsb; sb += sb_step) {
                            exp_acc += dot_q6_K_16lanes(w_row + static_cast<size_t>(sb) * sizeof(BlockQ6_K),
                                                        x8_base + sb * 8, sub16);
                        }
                    } else if constexpr (Type == GgmlType::Q8_0) {
                        const int sub4 = sub_lane & 3;
                        const int bi_off = sub_lane >> 2;
                        const int bi_step = SubwarpSize >> 2;
                        for (int bi = bi_off; bi < blk32_per_exp; bi += bi_step) {
                            exp_acc += dot_q8_0_4lanes(w_row + static_cast<size_t>(bi) * sizeof(BlockQ8_0),
                                                       x8_base[bi], sub4);
                        }
                    } else if constexpr (ggml_block_elements(Type) == 32) {
                        constexpr int kBlkBytes = ggml_block_bytes(Type);
                        const int sub2 = sub_lane & 1;
                        const int bi_off = sub_lane >> 1;
                        const int bi_step = SubwarpSize >> 1;
                        for (int bi = bi_off; bi < blk32_per_exp; bi += bi_step) {
                            exp_acc += dot_blk32_dispatch<Type>(w_row + static_cast<size_t>(bi) * kBlkBytes,
                                                                x8_base[bi], sub2);
                        }
                    } else {
                        constexpr int kBlkBytes = ggml_block_bytes(Type);
                        const int sub8 = sub_lane & 7;
                        const int sb_off = sub_lane >> 3;
                        const int sb_step = SubwarpSize >> 3;
                        const int nsb = blk32_per_exp >> 3;
                        for (int sb = sb_off; sb < nsb; sb += sb_step) {
                            exp_acc += dot_sb256_dispatch<Type>(w_row + static_cast<size_t>(sb) * kBlkBytes,
                                                                x8_base + sb * 8, lut_lds, sub8);
                        }
                    }
                    total_acc = __builtin_fmaf(wt, exp_acc, total_acc);
                }
            }
        } else {
            if constexpr (kLutCount > 0) __syncthreads();
            for (int k = 0; k < top_k; ++k) {
                const int e = expert_ids[b * top_k + k];
                const float wt = expert_weights[b * top_k + k];
                const uint8_t* w_row = (e >= 0 && e < experts && row < d_model)
                    ? (w_down + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride)
                    : nullptr;
                const float* hk = hidden + (static_cast<size_t>(b) * top_k + k) * d_ff;
                float exp_acc = 0.0f;
                for (int b32_0 = 0; b32_0 < blk32_per_exp; b32_0 += MaxHiddenBlk32) {
                    const int cur_b32 = min(MaxHiddenBlk32, blk32_per_exp - b32_0);
                    quantize_slice_to_lds_q8_1(hk + static_cast<size_t>(b32_0) * 32, h_lds, cur_b32);
                    __syncthreads();
                    if (w_row) {
                        if constexpr (Type == GgmlType::Q6_K) {
                            const int sub16 = sub_lane & 15;
                            const int sb_off = sub_lane >> 4;
                            const int sb_step = SubwarpSize >> 4;
                            const int sb_start = b32_0 >> 3;
                            const int sb_count = cur_b32 >> 3;
                            for (int sb = sb_off; sb < sb_count; sb += sb_step) {
                                exp_acc += dot_q6_K_16lanes(w_row + static_cast<size_t>(sb_start + sb) * sizeof(BlockQ6_K),
                                                            h_lds + sb * 8, sub16);
                            }
                        } else if constexpr (Type == GgmlType::Q8_0) {
                            const int sub4 = sub_lane & 3;
                            const int bi_off = sub_lane >> 2;
                            const int bi_step = SubwarpSize >> 2;
                            for (int bi = bi_off; bi < cur_b32; bi += bi_step) {
                                exp_acc += dot_q8_0_4lanes(w_row + static_cast<size_t>(b32_0 + bi) * sizeof(BlockQ8_0),
                                                           h_lds[bi], sub4);
                            }
                        } else if constexpr (ggml_block_elements(Type) == 32) {
                            constexpr int kBlkBytes = ggml_block_bytes(Type);
                            const int sub2 = sub_lane & 1;
                            const int bi_off = sub_lane >> 1;
                            const int bi_step = SubwarpSize >> 1;
                            for (int bi = bi_off; bi < cur_b32; bi += bi_step) {
                                exp_acc += dot_blk32_dispatch<Type>(w_row + static_cast<size_t>(b32_0 + bi) * kBlkBytes,
                                                                    h_lds[bi], sub2);
                            }
                        } else {
                            constexpr int kBlkBytes = ggml_block_bytes(Type);
                            const int sub8 = sub_lane & 7;
                            const int sb_off = sub_lane >> 3;
                            const int sb_step = SubwarpSize >> 3;
                            const int sb_start = b32_0 >> 3;
                            const int sb_count = cur_b32 >> 3;
                            for (int sb = sb_off; sb < sb_count; sb += sb_step) {
                                exp_acc += dot_sb256_dispatch<Type>(w_row + static_cast<size_t>(sb_start + sb) * kBlkBytes,
                                                                    h_lds + sb * 8, lut_lds, sub8);
                            }
                        }
                    }
                    __syncthreads();
                }
                if (w_row) {
                    total_acc = __builtin_fmaf(wt, exp_acc, total_acc);
                } else if (e == -1 && cold_outputs && sub_lane == 0 && row < d_model) {
                    const size_t slot = static_cast<size_t>(b) * top_k + k;
                    total_acc = __builtin_fmaf(wt, cold_outputs[slot * d_model + row], total_acc);
                }
            }
        }
    }

    total_acc = subwarp_reduce_sum<SubwarpSize>(total_acc);
    if (sub_lane == 0 && row < d_model) {
        float* dst = out + static_cast<size_t>(b) * d_model + row;
        *dst = add_residual ? (*dst + total_acc) : total_acc;
    }
}

template <GgmlType Type>
__global__ __launch_bounds__(128)
void k_moe_down_wsum_fp32(const uint8_t* __restrict__ w_down,
                          const float* __restrict__ hidden,
                          const int32_t* __restrict__ expert_ids,
                          const float* __restrict__ expert_weights,
                          const void* __restrict__ lut_global,
                          float* __restrict__ out,
                          int experts, int d_model, int d_ff, int top_k,
                          int add_residual,
                          const float* __restrict__ cold_outputs) {
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= d_model) return;

    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    float total_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = expert_ids[b * top_k + k];
        if (e < 0 || e >= experts) {
            if (e == -1 && cold_outputs && lane == 0) {
                const size_t slot = static_cast<size_t>(b) * top_k + k;
                total_acc = __builtin_fmaf(expert_weights[slot], cold_outputs[slot * d_model + row], total_acc);
            }
            continue;
        }
        const float wt = expert_weights[b * top_k + k];
        const uint8_t* w_row = w_down + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
        const float* hk = hidden + (static_cast<size_t>(b) * top_k + k) * d_ff;
        const float partial = dot_row_fp32_wave32<Type>(w_row, hk, lut_lds, d_ff, lane);
        total_acc = __builtin_fmaf(wt, partial, total_acc);
    }
    total_acc = subwarp_reduce_sum<32>(total_acc);
    if (lane == 0) {
        float* dst = out + static_cast<size_t>(b) * d_model + row;
        *dst = add_residual ? (*dst + total_acc) : total_acc;
    }
}

// ============================================================================
// LUT Pointer Resolver & Host Dispatch Helpers
// ============================================================================

const void* lut_ptr_for_type(GgmlType t) {
    switch (t) {
        case GgmlType::IQ2_XXS: return get_device_luts().iq2xxs_grid;
        case GgmlType::IQ2_XS:  return get_device_luts().iq2xs_grid;
        case GgmlType::IQ2_S:   return get_device_luts().iq2s_grid;
        case GgmlType::IQ3_XXS: return get_device_luts().iq3xxs_grid;
        case GgmlType::IQ3_S:   return get_device_luts().iq3s_grid;
        default:                return nullptr;
    }
}

template <bool FromPreQuant, bool NonTemporal = false>
void launch_gemv_q6_K(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream);

template <bool FromPreQuant, bool NonTemporal = false>
void launch_gemv_q8_0(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream);

// Single-weight-read multi-token BF16 GEMV (reads each BF16 weight row ONCE per tile of <=8 tokens!).
// Supports StaticB=2,4,8 (zero branches) and tiled grid.y = ceil(batch/8) for B=9..32!
template <int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_bf16_b8(const uint16_t* __restrict__ w,
                    const float* __restrict__ x,
                    float* __restrict__ y,
                    int rows, int cols,
                    int add_residual,
                    int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int n8 = cols >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = w_row[i];
        const float w0 = __uint_as_float(wv.x << 16);
        const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(wv.y << 16);
        const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(wv.z << 16);
        const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(wv.w << 16);
        const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base + b) * cols);
                const float4 x0 = xr[i * 2 + 0];
                const float4 x1 = xr[i * 2 + 1];
                float s = acc[b];
                s = __builtin_fmaf(w0, x0.x, s); s = __builtin_fmaf(w1, x0.y, s);
                s = __builtin_fmaf(w2, x0.z, s); s = __builtin_fmaf(w3, x0.w, s);
                s = __builtin_fmaf(w4, x1.x, s); s = __builtin_fmaf(w5, x1.y, s);
                s = __builtin_fmaf(w6, x1.z, s); s = __builtin_fmaf(w7, x1.w, s);
                acc[b] = s;
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// Multi-wave weight-shared BF16 GEMV for small-M or large-K shapes (DFlash 2 BF16 fc/ffn_down/attn_k/v & indexer).
template <int WavesPerRow, int StaticB>
__global__ __launch_bounds__(WavesPerRow * 32)
void k_gemv_bf16_b8_mw(const uint16_t* __restrict__ w,
                       const float* __restrict__ x,
                       float* __restrict__ y,
                       int rows, int cols,
                       int add_residual,
                       int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int row    = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n8   = cols >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int i = tid; i < n8; i += WavesPerRow * 32) {
        const uint4 wv = w_row[i];
        const float w0 = __uint_as_float(wv.x << 16);
        const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
        const float w2 = __uint_as_float(wv.y << 16);
        const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
        const float w4 = __uint_as_float(wv.z << 16);
        const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
        const float w6 = __uint_as_float(wv.w << 16);
        const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(t_base + b) * cols);
                const float4 x0 = xr[i * 2 + 0];
                const float4 x1 = xr[i * 2 + 1];
                float s = acc[b];
                s = __builtin_fmaf(w0, x0.x, s); s = __builtin_fmaf(w1, x0.y, s);
                s = __builtin_fmaf(w2, x0.z, s); s = __builtin_fmaf(w3, x0.w, s);
                s = __builtin_fmaf(w4, x1.x, s); s = __builtin_fmaf(w5, x1.y, s);
                s = __builtin_fmaf(w6, x1.z, s); s = __builtin_fmaf(w7, x1.w, s);
                acc[b] = s;
            }
        }
    }

    __shared__ float s_w[kB][WavesPerRow];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float ws = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) s_w[b][wave] = ws;
        }
    }
    __syncthreads();

    if (tid < kB && (StaticB > 0 || tid < rem_b)) {
        float s = 0.0f;
#pragma unroll
        for (int wi = 0; wi < WavesPerRow; ++wi) s += s_w[tid][wi];
        float* out = y + static_cast<size_t>(t_base + tid) * rows + row;
        *out = add_residual ? (*out + s) : s;
    }
}

// High-BW multi-wave single-weight-read Q8_0 GEMV (WavesPerRow=8 for cols>=4096 ssm_out/attn_out/dflash2 fc/down,
// WavesPerRow=4 for small-M rows<=512 dflash2 attn_k/v/conv_proj & ssm_beta_alpha). Supports tiled B<=32!
template <bool IsSoA, bool RowLocal, bool NonTemporal, int WavesPerRow, int StaticB>
__global__ __launch_bounds__(WavesPerRow * 32)
void k_gemv_q8_0_b8_mw(const uint8_t* __restrict__ w,
                       const BlockQ8_1* __restrict__ x_q8,
                       float* __restrict__ y,
                       int rows, int cols,
                       int add_residual,
                       int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int row  = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub2 = lane & 1;
    const int bi_start = wave * 16 + (lane >> 1);
    constexpr int kBlkStep = WavesPerRow * 16;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * row_stride;
    const uint4* qs_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32 * 2))
        : nullptr;
    const uint16_t* d_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(rows) * static_cast<size_t>(cols)) +
           static_cast<size_t>(row) * static_cast<size_t>(num_blk32))
        : nullptr;

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = bi_start; bi < num_blk32; bi += kBlkStep) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                wv = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(row_ptr) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr + cols)[bi]);
            } else {
                wv = load_aligned_u4<NonTemporal>(qs_planar + bi * 2 + sub2);
                wd = fp16_bits_to_f32(d_planar[bi]);
            }
        } else {
            const uint8_t* bp = row_ptr + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

    __shared__ float s_w[kB][WavesPerRow];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float ws = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) s_w[b][wave] = ws;
        }
    }
    __syncthreads();

    if (tid < kB && (StaticB > 0 || tid < rem_b)) {
        float s = 0.0f;
#pragma unroll
        for (int wi = 0; wi < WavesPerRow; ++wi) s += s_w[tid][wi];
        float* out = y + static_cast<size_t>(t_base + tid) * rows + row;
        *out = add_residual ? (*out + s) : s;
    }
}

// Single-weight-read multi-token Q8_0 GEMV (supports Packed, Planar SoA, Row-Local SoA, tiled B<=32).
template <bool IsSoA, bool RowLocal, bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q8_0_b8(const uint8_t* __restrict__ w,
                    const BlockQ8_1* __restrict__ x_q8,
                    float* __restrict__ y,
                    int rows, int cols,
                    int add_residual,
                    int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * row_stride;
    const uint4* qs_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32 * 2))
        : nullptr;
    const uint16_t* d_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(rows) * static_cast<size_t>(cols)) +
           static_cast<size_t>(row) * static_cast<size_t>(num_blk32))
        : nullptr;

    const int sub2 = lane & 1;
    const int blk_off = lane >> 1;

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                wv = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(row_ptr) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr + cols)[bi]);
            } else {
                wv = load_aligned_u4<NonTemporal>(qs_planar + bi * 2 + sub2);
                wd = fp16_bits_to_f32(d_planar[bi]);
            }
        } else {
            const uint8_t* bp = row_ptr + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// Weight-shared 3-matrix Q8_0 QKV GEMV (Packed, Planar SoA, Row-Local SoA; StaticB=2,4,8 + tiled B<=32).
template <bool IsSoA, bool RowLocal, bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q8_0_qkv_b(const uint8_t* __restrict__ w_q,
                       const uint8_t* __restrict__ w_k,
                       const uint8_t* __restrict__ w_v,
                       const BlockQ8_1* __restrict__ x_q8,
                       float* __restrict__ y_q,
                       float* __restrict__ y_k,
                       float* __restrict__ y_v,
                       int rows_q, int rows_k, int rows_v,
                       int cta_q, int cta_qk,
                       int cols,
                       int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int bx     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_cur;
    float* y_cur;
    int rows_cur;
    int local_bx;
    if (bx < cta_q) {
        w_cur = w_q; y_cur = y_q; rows_cur = rows_q; local_bx = bx;
    } else if (bx < cta_qk) {
        w_cur = w_k; y_cur = y_k; rows_cur = rows_k; local_bx = bx - cta_q;
    } else {
        w_cur = w_v; y_cur = y_v; rows_cur = rows_v; local_bx = bx - cta_qk;
    }

    const int row = local_bx * 4 + wave;
    if (row >= rows_cur) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* row_ptr = w_cur + static_cast<size_t>(row) * row_stride;
    const uint4* qs_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint4*>(w_cur) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32 * 2))
        : nullptr;
    const uint16_t* d_planar = IsSoA && !RowLocal
        ? (reinterpret_cast<const uint16_t*>(w_cur + static_cast<size_t>(rows_cur) * static_cast<size_t>(cols)) +
           static_cast<size_t>(row) * static_cast<size_t>(num_blk32))
        : nullptr;

    const int sub2    = lane & 1;
    const int blk_off = lane >> 1;

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA) {
            if constexpr (RowLocal) {
                wv = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(row_ptr) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr + cols)[bi]);
            } else {
                wv = load_aligned_u4<NonTemporal>(qs_planar + bi * 2 + sub2);
                wd = fp16_bits_to_f32(d_planar[bi]);
            }
        } else {
            const uint8_t* bp = row_ptr + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                y_cur[static_cast<size_t>(t_base + b) * rows_cur + row] = sum;
            }
        }
    }
}

// ============================================================================
// Fused Q6_K SoA LM-Head + Top-16 (DFlash 2 Draft B<=7) & Greedy Argmax (Verify B<=8)
// Preloads x_q8[B][64] ONCE in LDS per CTA (~16-18 KiB) and eliminates [B, 248320] DRAM logits!
// Exact B=1 Q6_K accumulation order: acc += d * fmaf(d_lo*s_lo, lo, (d_hi*s_hi)*hi).
// ============================================================================

__device__ __forceinline__ bool q6k_is_better_cand(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

// Helper: load one Q6_K superblock slice (8 lanes/sb) for Packed, Planar SoA, or Row-Local SoA.
template <bool IsSoA, bool RowLocal, bool NonTemporal>
__device__ __forceinline__ void load_q6_K_sb_8lanes(const uint8_t* __restrict__ w_base,
                                                    const uint8_t* __restrict__ rp,
                                                    size_t total_sb,
                                                    int row, int num_sb, int sb,
                                                    int sub8, int qh_idx, int sc_lo_idx,
                                                    uint4& ql_v, uint4& qh_v,
                                                    float& s_lo, float& s_hi, float& d) {
    if constexpr (IsSoA) {
        if constexpr (RowLocal) {
            const uint4* ql_r   = reinterpret_cast<const uint4*>(rp);
            const uint4* qh_r   = reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u);
            const int8_t* sc_r  = reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u);
            const uint16_t* d_r = reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u);
            ql_v = load_aligned_u4<NonTemporal>(ql_r + static_cast<size_t>(sb) * 8u + static_cast<size_t>(sub8));
            qh_v = load_aligned_u4<NonTemporal>(qh_r + static_cast<size_t>(sb) * 4u + static_cast<size_t>(qh_idx));
            const int8_t* sc_p = sc_r + static_cast<size_t>(sb) * 16u;
            s_lo = static_cast<float>(sc_p[sc_lo_idx]);
            s_hi = static_cast<float>(sc_p[sc_lo_idx + 4]);
            d = fp16_bits_to_f32(d_r[sb]);
        } else {
            const uint4* ql_planar   = reinterpret_cast<const uint4*>(w_base);
            const uint4* qh_planar   = reinterpret_cast<const uint4*>(w_base + total_sb * 128u);
            const int8_t* sc_planar  = reinterpret_cast<const int8_t*>(w_base + total_sb * 192u);
            const uint16_t* d_planar = reinterpret_cast<const uint16_t*>(w_base + total_sb * 208u);
            const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
            ql_v = load_aligned_u4<NonTemporal>(ql_planar + sb_abs * 8u + static_cast<size_t>(sub8));
            qh_v = load_aligned_u4<NonTemporal>(qh_planar + sb_abs * 4u + static_cast<size_t>(qh_idx));
            const int8_t* sc_p = sc_planar + sb_abs * 16u;
            s_lo = static_cast<float>(sc_p[sc_lo_idx]);
            s_hi = static_cast<float>(sc_p[sc_lo_idx + 4]);
            d = fp16_bits_to_f32(d_planar[sb_abs]);
        }
    } else {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockQ6_K);
        ql_v = load_u4(bp + sub8 * 16);
        qh_v = load_u4(bp + 128 + qh_idx * 16);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192);
        s_lo = static_cast<float>(sc_p[sc_lo_idx]);
        s_hi = static_cast<float>(sc_p[sc_lo_idx + 4]);
        d = fp16_bits_to_f32(load_u16(bp + 208));
    }
}

// Shared wave32 multi-token dot helper for fused LM-head topk16 & argmax (Q6_K, Q8_0, Q5_K, Q4_K).
// Matches exact lane mapping and reduction order of k_gemv_{q6_K,q8_0,q45k}_b (0 ULP diff vs GEMV).
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, int MaxB, bool ExactB>
__device__ __forceinline__ void lm_head_dot_row_b(const uint8_t* __restrict__ w,
                                                  const uint8_t* __restrict__ rp,
                                                  const BlockQ8_1* __restrict__ x_q8_global,
                                                  int row, int rows, int cols,
                                                  int num_blk32, int num_sb, size_t total_sb,
                                                  int lane, int t_base, int rem_b,
                                                  float (&acc)[MaxB]) {
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    if constexpr (Type == GgmlType::Q6_K) {
        const int sub8      = lane & 7;
        const int sb_off    = lane >> 3; // 0..3
        const int n_half    = sub8 >> 2;
        const int is_hi32   = (sub8 >> 1) & 1;
        const int half16    = sub8 & 1;
        const int qh_idx    = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int x_blk_lo  = (n_half << 2) + is_hi32;

        for (int sb = sb_off; sb < num_sb; sb += 4) {
            uint4 ql_v, qh_v;
            float s_lo, s_hi, d;
            load_q6_K_sb_8lanes<IsSoA, RowLocal, NonTemporal>(
                w, rp, total_sb, row, num_sb, sb, sub8, qh_idx, sc_lo_idx,
                ql_v, qh_v, s_lo, s_hi, d);

            const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
            const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
            int32_t qlo[4], qhi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
                qlo[i] = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
                qhi[i] = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
            }

#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const BlockQ8_1* x_b = x_q8_global + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8 + x_blk_lo;
                    const BlockQ8_1& xb_lo = x_b[0];
                    const BlockQ8_1& xb_hi = x_b[2];
                    const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                    const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                    const float d_lo = fp16_bits_to_f32(xb_lo.d);
                    const float d_hi = fp16_bits_to_f32(xb_hi.d);

                    int32_t sumi_lo = arch_dp4a(qlo[0], static_cast<int32_t>(u_lo.x), 0);
                    sumi_lo = arch_dp4a(qlo[1], static_cast<int32_t>(u_lo.y), sumi_lo);
                    sumi_lo = arch_dp4a(qlo[2], static_cast<int32_t>(u_lo.z), sumi_lo);
                    sumi_lo = arch_dp4a(qlo[3], static_cast<int32_t>(u_lo.w), sumi_lo);

                    int32_t sumi_hi = arch_dp4a(qhi[0], static_cast<int32_t>(u_hi.x), 0);
                    sumi_hi = arch_dp4a(qhi[1], static_cast<int32_t>(u_hi.y), sumi_hi);
                    sumi_hi = arch_dp4a(qhi[2], static_cast<int32_t>(u_hi.z), sumi_hi);
                    sumi_hi = arch_dp4a(qhi[3], static_cast<int32_t>(u_hi.w), sumi_hi);

                    acc[b] += d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                                                 (d_hi * s_hi) * static_cast<float>(sumi_hi));
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q8_0) {
        const int sub2    = lane & 1;
        const int blk_off = lane >> 1;
        const uint4* qs_planar = IsSoA && !RowLocal
            ? (reinterpret_cast<const uint4*>(w) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32 * 2))
            : nullptr;
        const uint16_t* d_planar = IsSoA && !RowLocal
            ? (reinterpret_cast<const uint16_t*>(w + static_cast<size_t>(rows) * static_cast<size_t>(cols)) +
               static_cast<size_t>(row) * static_cast<size_t>(num_blk32))
            : nullptr;

        for (int bi = blk_off; bi < num_blk32; bi += 16) {
            uint4 wv;
            float wd;
            if constexpr (IsSoA) {
                if constexpr (RowLocal) {
                    wv = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                    wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
                } else {
                    wv = load_aligned_u4<NonTemporal>(qs_planar + bi * 2 + sub2);
                    wd = fp16_bits_to_f32(d_planar[bi]);
                }
            } else {
                const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
                wd = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp));
                wv = load_u4_nt<NonTemporal>(bp + 2 + sub2 * 16);
            }
            const int32_t w0 = static_cast<int32_t>(wv.x);
            const int32_t w1 = static_cast<int32_t>(wv.y);
            const int32_t w2 = static_cast<int32_t>(wv.z);
            const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const BlockQ8_1& xb = x_q8_global[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                    const float dx = fp16_bits_to_f32(xb.d);
                    const uint4 uv = load_u4(xb.qs + sub2 * 16);
                    int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                    idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                    idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                    idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                    acc[b] += (wd * dx) * static_cast<float>(idot);
                }
            }
        }
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const int sub8   = lane & 7;
        const int sb_off = lane >> 3;
        const int g      = sub8 >> 1;
        const int half   = sub8 & 1;

        for (int sb = sb_off; sb < num_sb; sb += 4) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
            float d, dmin;
            uint32_t sc0, m0, sc1, m1;
            unpack_q4k_hdr_scales(load_a4_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);

            int32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
            if constexpr (Type == GgmlType::Q4_K) {
                const uint4 qv = load_a4_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
                lo0 = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
                lo1 = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
                lo2 = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
                lo3 = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
                hi0 = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
                hi1 = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
                hi2 = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
                hi3 = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint4 qhv = load_a4_u4<NonTemporal>(bp + 16 + 16 * half);
                const uint4 qlv = load_a4_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
                const int sh0 = 2 * g;
                const int sh1 = 2 * g + 1;
                lo0 = static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u));
                lo1 = static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u));
                lo2 = static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u));
                lo3 = static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u));
                hi0 = static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u));
                hi1 = static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u));
                hi2 = static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u));
                hi3 = static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u));
            }

#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                if (ExactB || b < rem_b) {
                    const BlockQ8_1* x8 = x_q8_global + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                    const BlockQ8_1& xb0 = x8[2 * g + 0];
                    const BlockQ8_1& xb1 = x8[2 * g + 1];
                    const uint4 u0 = load_u4(xb0.qs + half * 16);
                    const uint4 u1 = load_u4(xb1.qs + half * 16);
                    const int32_t sumi0 = dp4a_u4_reg(lo0, lo1, lo2, lo3, u0, 0);
                    const int32_t sumi1 = dp4a_u4_reg(hi0, hi1, hi2, hi3, u1, 0);
                    const float fd = __builtin_fmaf(fp16_bits_to_f32(xb1.d), static_cast<float>(sumi1 * static_cast<int>(sc1)),
                                                    fp16_bits_to_f32(xb0.d) * static_cast<float>(sumi0 * static_cast<int>(sc0)));
                    const float fm = (half == 0)
                        ? __builtin_fmaf(fp16_bits_to_f32(xb1.s), static_cast<float>(m1),
                                         fp16_bits_to_f32(xb0.s) * static_cast<float>(m0))
                        : 0.0f;
                    acc[b] += __builtin_fmaf(d, fd, -(dmin * fm));
                }
            }
        }
    }
}

struct LoraOutputRank32 : LoraOutputEpilogue {};

template <int FixedRankPad>
__device__ __forceinline__ detail::LoraBVector lm_head_load_lora_b(
        const LoraOutputEpilogue& lora, int row, int lane) {
    const int rank_pad = FixedRankPad ? FixedRankPad : lora.rank_pad;
    const int rank_start = 8 * lane;
    if (rank_start >= rank_pad) return {};
    return detail::lora_load_b8(lora.lora_b, static_cast<size_t>(row) * rank_pad + rank_start,
                                lora.b_dtype);
}

template <int FixedRankPad>
__device__ __forceinline__ float lm_head_lora_delta(
        const LoraOutputEpilogue& lora, const detail::LoraBVector& b, int token, int lane) {
    const int rank_pad = FixedRankPad ? FixedRankPad : lora.rank_pad;
    const int rank_start = 8 * lane;
    float sum = 0.0f;
    if (rank_start < rank_pad)
        sum = detail::lora_dot_b8(b, lora.z + static_cast<size_t>(token) * rank_pad + rank_start);
    // Rank 32 uses four lanes. Their three higher shuffle stages only add zeros.
    return subwarp_reduce_sum<FixedRankPad == 32 ? 4 : 32>(sum);
}

// The parameter pack is empty for the original no-adapter kernels, including their kernel ABI.
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, int StaticB,
          bool HasLora = false, typename... Epilogue>
__global__ __launch_bounds__(256)
void k_gemv_lm_head_topk16_stage1(const uint8_t* __restrict__ w_soa,
                                  const BlockQ8_1* __restrict__ x_q8_global,
                                  float* __restrict__ partial_vals,
                                  int32_t* __restrict__ partial_ids,
                                  int rows, int cols,
                                  float logit_scale,
                                  int runtime_batch, Epilogue... epilogue) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    constexpr bool kExactB = (StaticB > 0);
    constexpr int kChunks = 192;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5; // 0..7
    const int lane  = tid & 31;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;

    __shared__ float   s_top_v[8][kB][16];
    __shared__ int32_t s_top_i[8][kB][16];
    __shared__ float   s_min_v[8][kB];
    __shared__ int32_t s_min_i[8][kB];
    __shared__ int32_t s_min_p[8][kB];

    if (lane < 16) {
#pragma unroll
        for (int b = 0; b < kB; ++b) {
            s_top_v[wave][b][lane] = -INFINITY;
            s_top_i[wave][b][lane] = INT32_MAX;
        }
    }
    if (lane < kB) {
        s_min_v[wave][lane] = -INFINITY;
        s_min_i[wave][lane] = INT32_MAX;
        s_min_p[wave][lane] = 0;
    }

    const int chunk_size = (rows + kChunks - 1) / kChunks;
    const int chunk_beg  = chunk * chunk_size;
    const int chunk_end  = min(chunk_beg + chunk_size, rows);

    const size_t row_stride = ggml_row_bytes(Type, cols);
    const size_t total_sb   = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    for (int row = chunk_beg + wave; row < chunk_end; row += 8) {
        const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
        float acc[kB];
        lm_head_dot_row_b<Type, IsSoA, RowLocal, NonTemporal, kB, kExactB>(
            w_soa, rp, x_q8_global, row, rows, cols, num_blk32, num_sb, total_sb,
            lane, t_base, rem_b, acc);
        constexpr int rank_pad = (std::is_same_v<Epilogue, LoraOutputRank32> || ...) ? 32 : 0;
        const LoraOutputEpilogue lora{epilogue...};
        detail::LoraBVector lora_b;
        if constexpr (HasLora) lora_b = lm_head_load_lora_b<rank_pad>(lora, row, lane);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (kExactB || b < rem_b) {
                float sum = subwarp_reduce_sum<32>(acc[b]);
                if constexpr (HasLora) sum += lm_head_lora_delta<rank_pad>(lora, lora_b, t_base + b, lane);
                const float val = sum * logit_scale;
                int hit = 0;
                if (lane == 0) {
                    hit = q6k_is_better_cand(val, row, s_min_v[wave][b], s_min_i[wave][b]) ? 1 : 0;
                }
                if (__shfl(hit, 0, 32) != 0) {
                    if (lane == 0) {
                        const int mp = s_min_p[wave][b];
                        s_top_v[wave][b][mp] = val;
                        s_top_i[wave][b][mp] = row;
                    }
                    float mv = (lane < 16) ? s_top_v[wave][b][lane] : INFINITY;
                    int32_t mi = (lane < 16) ? s_top_i[wave][b][lane] : -1;
                    int32_t mp = lane;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        const float ov = __shfl_xor(mv, off, 32);
                        const int32_t oi = __shfl_xor(mi, off, 32);
                        const int32_t op = __shfl_xor(mp, off, 32);
                        if (q6k_is_better_cand(mv, mi, ov, oi)) {
                            mv = ov;
                            mi = oi;
                            mp = op;
                        }
                    }
                    if (lane == 0) {
                        s_min_v[wave][b] = mv;
                        s_min_i[wave][b] = mi;
                        s_min_p[wave][b] = mp;
                    }
                }
            }
        }
    }

    __syncthreads();

    if (wave < kB && (kExactB || wave < rem_b)) {
        const int b = wave;
        float cv[4];
        int32_t ci[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 32 + lane;
            cv[i] = s_top_v[idx >> 4][b][idx & 15];
            ci[i] = s_top_i[idx >> 4][b][idx & 15];
        }
        const size_t out_base = (static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)) * 16u;
        for (int rank = 0; rank < 16; ++rank) {
            float bv = cv[0];
            int32_t bi = ci[0];
            int32_t b_slot = 0;
#pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (q6k_is_better_cand(cv[i], ci[i], bv, bi)) {
                    bv = cv[i];
                    bi = ci[i];
                    b_slot = i;
                }
            }
            int32_t b_tag = (lane << 2) | b_slot;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int32_t oi = __shfl_xor(bi, off, 32);
                const int32_t ot = __shfl_xor(b_tag, off, 32);
                if (q6k_is_better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    b_tag = ot;
                }
            }
            const int32_t win_tag = __shfl(b_tag, 0, 32);
            if (lane == 0) {
                partial_vals[out_base + static_cast<size_t>(rank)] = bv;
                partial_ids[out_base + static_cast<size_t>(rank)]  = bi;
            }
            if ((win_tag >> 2) == lane) {
                const int ws = win_tag & 3;
                if (ws == 0) { cv[0] = -INFINITY; ci[0] = INT32_MAX; }
                else if (ws == 1) { cv[1] = -INFINITY; ci[1] = INT32_MAX; }
                else if (ws == 2) { cv[2] = -INFINITY; ci[2] = INT32_MAX; }
                else { cv[3] = -INFINITY; ci[3] = INT32_MAX; }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_q6_K_topk16_stage2(const float* __restrict__ partial_vals,
                          const int32_t* __restrict__ partial_ids,
                          int32_t* __restrict__ out_cand_ids,
                          float* __restrict__ out_unary_vals) {
    constexpr int kTotal = 192 * 16; // 3072
    const int row  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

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
        float best_v = -INFINITY;
        int32_t best_id = INT32_MAX;
        int32_t best_pos = -1;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int idx = i * 256 + tid;
            const float cv = s_val[idx];
            const int32_t ci = s_id[idx];
            if (q6k_is_better_cand(cv, ci, best_v, best_id)) {
                best_v = cv;
                best_id = ci;
                best_pos = idx;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_id, off, 32);
            const int32_t op = __shfl_xor(best_pos, off, 32);
            if (q6k_is_better_cand(ov, oi, best_v, best_id)) {
                best_v = ov;
                best_id = oi;
                best_pos = op;
            }
        }
        if (lane == 0) {
            s_wval[wave] = best_v;
            s_wid[wave]  = best_id;
            s_wpos[wave] = best_pos;
        }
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
                if (q6k_is_better_cand(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                    wp = op;
                }
            }
            if (lane == 0) {
                out_cand_ids[out_off + k]   = wi;
                out_unary_vals[out_off + k] = wv;
                s_win_pos = wp;
            }
        }
        __syncthreads();
        if (tid == 0 && s_win_pos >= 0) s_val[s_win_pos] = -INFINITY;
        __syncthreads();
    }
}

// Register-resident LM-head + exact finite-checked argmax stage 1 (Q6_K/Q8_0/Q5_K/Q4_K, B=1..32).
// Keeps best_v/best_i in registers (0 LDS in the row loop -> full 8-wave/SIMD speed!).
template <GgmlType Type, bool IsSoA, bool RowLocal, bool NonTemporal, int MaxB, bool ExactB,
          bool HasLora = false, typename... Epilogue>
__global__ __launch_bounds__(256)
void k_gemv_lm_head_argmax_stage1(const uint8_t* __restrict__ w_soa,
                                  const BlockQ8_1* __restrict__ x_q8_global,
                                  float* __restrict__ partial_vals,
                                  int32_t* __restrict__ partial_ids,
                                  int rows, int cols,
                                  int runtime_batch, Epilogue... epilogue) {
    constexpr int kChunks = 192;
    const int chunk  = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * MaxB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5; // 0..7
    const int lane  = tid & 31;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;

    float   best_v[MaxB];
    int32_t best_i[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) {
        best_v[b] = -INFINITY;
        best_i[b] = INT32_MAX;
    }

    const int chunk_size = (rows + kChunks - 1) / kChunks;
    const int chunk_beg  = chunk * chunk_size;
    const int chunk_end  = min(chunk_beg + chunk_size, rows);

    const size_t row_stride = ggml_row_bytes(Type, cols);
    const size_t total_sb   = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    for (int row = chunk_beg + wave; row < chunk_end; row += 8) {
        const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
        float acc[MaxB];
        lm_head_dot_row_b<Type, IsSoA, RowLocal, NonTemporal, MaxB, ExactB>(
            w_soa, rp, x_q8_global, row, rows, cols, num_blk32, num_sb, total_sb,
            lane, t_base, rem_b, acc);
        constexpr int rank_pad = (std::is_same_v<Epilogue, LoraOutputRank32> || ...) ? 32 : 0;
        const LoraOutputEpilogue lora{epilogue...};
        detail::LoraBVector lora_b;
        if constexpr (HasLora) lora_b = lm_head_load_lora_b<rank_pad>(lora, row, lane);

#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                float sum = subwarp_reduce_sum<32>(acc[b]);
                if constexpr (HasLora) sum += lm_head_lora_delta<rank_pad>(lora, lora_b, t_base + b, lane);
                if (lane == 0) {
                    if (!isfinite(sum)) {
                        best_v[b] = NAN;
                        best_i[b] = -1;
                    } else if (best_i[b] != -1 && q6k_is_better_cand(sum, row, best_v[b], best_i[b])) {
                        best_v[b] = sum;
                        best_i[b] = row;
                    }
                }
            }
        }
    }

    __shared__ float   s_wv[MaxB][8];
    __shared__ int32_t s_wi[MaxB][8];
    if (lane == 0) {
#pragma unroll
        for (int b = 0; b < MaxB; ++b) {
            if (ExactB || b < rem_b) {
                s_wv[b][wave] = best_v[b];
                s_wi[b][wave] = best_i[b];
            }
        }
    }
    __syncthreads();

    if (wave < MaxB && (ExactB || wave < rem_b)) {
        const int b = wave;
        float wv = (lane < 8) ? s_wv[b][lane] : -INFINITY;
        int32_t wi = (lane < 8) ? s_wi[b][lane] : INT32_MAX;
        bool bad = (wi == -1);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(wv, off, 32);
            const int32_t oi = __shfl_xor(wi, off, 32);
            const bool ob = (__shfl_xor(bad ? 1 : 0, off, 32) != 0);
            if (ob) {
                bad = true;
                wi = -1;
                wv = NAN;
            } else if (!bad && q6k_is_better_cand(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            // Empty chunks have no candidate. A finite floor keeps the stage-2 check
            // reserved for nonfinite logits, while valid IDs win ties at -FLT_MAX.
            if constexpr (HasLora) {
                if (wi == INT32_MAX) wv = -FLT_MAX;
            }
            partial_vals[static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)] = wv;
            partial_ids[static_cast<size_t>(t_base + b) * kChunks + static_cast<size_t>(chunk)]  = bad ? -1 : wi;
        }
    }
}

__global__ __launch_bounds__(256)
void k_q6_K_argmax_stage2(const float* __restrict__ partial_vals,
                          const int32_t* __restrict__ partial_ids,
                          int32_t* __restrict__ out_ids) {
    constexpr int kChunks = 192;
    const int b    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float v = (tid < kChunks) ? partial_vals[static_cast<size_t>(b) * kChunks + static_cast<size_t>(tid)] : -INFINITY;
    int32_t id = (tid < kChunks) ? partial_ids[static_cast<size_t>(b) * kChunks + static_cast<size_t>(tid)] : INT32_MAX;
    bool bad = (tid < kChunks) && (id == -1 || !isfinite(v));

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(v, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        const bool ob = (__shfl_xor(bad ? 1 : 0, off, 32) != 0);
        if (ob) {
            bad = true; id = -1; v = NAN;
        } else if (!bad && q6k_is_better_cand(ov, oi, v, id)) {
            v = ov; id = oi;
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[wave] = v;
        s_i[wave] = bad ? -1 : id;
    }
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
            if (ob) {
                wbad = true; wi = -1; wv = NAN;
            } else if (!wbad && q6k_is_better_cand(ov, oi, wv, wi)) {
                wv = ov; wi = oi;
            }
        }
        if (lane == 0) out_ids[b] = wbad ? -1 : wi;
    }
}

// Single-weight-read multi-token Q6_K GEMV (unpacks SWAR Q6_K super-block ONCE per tile of <=MaxB tokens!).
// Supports Packed, Planar SoA, and Row-Local SoA across B=2..32 (reads 398 MiB LM head ONCE for B<=16!).
template <bool IsSoA, bool RowLocal, bool NonTemporal, int MaxB, bool ExactB>
__global__ __launch_bounds__(128)
void k_gemv_q6_K_b8(const uint8_t* __restrict__ w,
                    const BlockQ8_1* __restrict__ x_q8,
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
    const int num_sb    = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const size_t total_sb   = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const int sub8      = lane & 7;
    const int sb_off    = lane >> 3; // 0..3
    const int n_half    = sub8 >> 2;
    const int is_hi32   = (sub8 >> 1) & 1;
    const int half16    = sub8 & 1;
    const int qh_idx    = (n_half << 1) | half16;
    const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
    const int x_blk_lo  = (n_half << 2) + is_hi32;

    float acc[MaxB];
#pragma unroll
    for (int b = 0; b < MaxB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        uint4 ql_v, qh_v;
        float s_lo, s_hi, d;
        load_q6_K_sb_8lanes<IsSoA, RowLocal, NonTemporal>(
            w, rp, total_sb, row, num_sb, sb, sub8, qh_idx, sc_lo_idx,
            ql_v, qh_v, s_lo, s_hi, d);

        const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
        const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
        int32_t qlo[4], qhi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
            qlo[i] = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
            qhi[i] = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
        }
        if constexpr (ExactB) {
#pragma unroll
            for (int b = 0; b < MaxB; ++b) {
                const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                const BlockQ8_1& xb_lo = x8[x_blk_lo];
                const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
                const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                const float d_lo = fp16_bits_to_f32(xb_lo.d);
                const float d_hi = fp16_bits_to_f32(xb_hi.d);

                int32_t sumi_lo = arch_dp4a(qlo[0], static_cast<int32_t>(u_lo.x), 0);
                sumi_lo = arch_dp4a(qlo[1], static_cast<int32_t>(u_lo.y), sumi_lo);
                sumi_lo = arch_dp4a(qlo[2], static_cast<int32_t>(u_lo.z), sumi_lo);
                sumi_lo = arch_dp4a(qlo[3], static_cast<int32_t>(u_lo.w), sumi_lo);

                int32_t sumi_hi = arch_dp4a(qhi[0], static_cast<int32_t>(u_hi.x), 0);
                sumi_hi = arch_dp4a(qhi[1], static_cast<int32_t>(u_hi.y), sumi_hi);
                sumi_hi = arch_dp4a(qhi[2], static_cast<int32_t>(u_hi.z), sumi_hi);
                sumi_hi = arch_dp4a(qhi[3], static_cast<int32_t>(u_hi.w), sumi_hi);

                acc[b] += d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                                             (d_hi * s_hi) * static_cast<float>(sumi_hi));
            }
        } else {
            for (int b = 0; b < MaxB; ++b) {
                if (b >= rem_b) break;
                const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                const BlockQ8_1& xb_lo = x8[x_blk_lo];
                const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
                const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                const float d_lo = fp16_bits_to_f32(xb_lo.d);
                const float d_hi = fp16_bits_to_f32(xb_hi.d);

                int32_t sumi_lo = arch_dp4a(qlo[0], static_cast<int32_t>(u_lo.x), 0);
                sumi_lo = arch_dp4a(qlo[1], static_cast<int32_t>(u_lo.y), sumi_lo);
                sumi_lo = arch_dp4a(qlo[2], static_cast<int32_t>(u_lo.z), sumi_lo);
                sumi_lo = arch_dp4a(qlo[3], static_cast<int32_t>(u_lo.w), sumi_lo);

                int32_t sumi_hi = arch_dp4a(qhi[0], static_cast<int32_t>(u_hi.x), 0);
                sumi_hi = arch_dp4a(qhi[1], static_cast<int32_t>(u_hi.y), sumi_hi);
                sumi_hi = arch_dp4a(qhi[2], static_cast<int32_t>(u_hi.z), sumi_hi);
                sumi_hi = arch_dp4a(qhi[3], static_cast<int32_t>(u_hi.w), sumi_hi);

                acc[b] += d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                                             (d_hi * s_hi) * static_cast<float>(sumi_hi));
            }
        }
    }

    for (int b = 0; b < MaxB; ++b) {
        if constexpr (!ExactB) { if (b >= rem_b) break; }
        const float sum = subwarp_reduce_sum<32>(acc[b]);
        if (lane == 0) {
            float* out = y + static_cast<size_t>(t_base + b) * rows + row;
            *out = add_residual ? (*out + sum) : sum;
        }
    }
}

// Single-weight-read multi-token fused Q6_K + Q8_0 dual projection (GDN attn_qkv_gate + ssm_beta_alpha).
// Supports StaticB=2,4,8 and tiled grid.y = ceil(batch/8) for B=9..32!
template <bool IsSoA6, bool RowLocal6, bool IsSoA8, bool RowLocal8, bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q6_K_q8_0_pair_b8(const uint8_t* __restrict__ w_q6k,
                              const uint8_t* __restrict__ w_q8_0,
                              const BlockQ8_1* __restrict__ x_q8,
                              float* __restrict__ y_q6k,
                              float* __restrict__ y_q8_0,
                              int rows_q6k, int rows_q8_0,
                              int cta_q6k, int cols,
                              int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int bx     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_blk32 = cols >> 5;

    if (bx < cta_q6k) {
        const int row = bx * 4 + wave;
        if (row >= rows_q6k) return;
        const int num_sb = cols >> 8;
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
        const size_t total_sb   = static_cast<size_t>(rows_q6k) * static_cast<size_t>(num_sb);
        const uint8_t* rp = w_q6k + static_cast<size_t>(row) * row_stride;

        float acc[kB];
#pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        if constexpr (!IsSoA6) {
            // Packed Q6_K: 16 lanes/super-block matching B=1 dot_q6_K_16lanes_reg bit-for-bit!
            const int sub16   = lane & 15;
            const int is_hi32 = sub16 >> 3;
            const int l4      = sub16 & 7;
            const int is_sc   = l4 >> 2;
            const int base16  = lane & 16;
            const int sb_off  = lane >> 4;
            const int sc_idx0 = base16 + (is_hi32 << 1) + is_sc;

            for (int sb = sb_off; sb < num_sb; sb += 2) {
                const uint8_t* bp = rp + static_cast<size_t>(sb) * sizeof(BlockQ6_K);
                const uint32_t ql0     = load_u32_nt<NonTemporal>(bp +       sub16 * 4);
                const uint32_t ql1     = load_u32_nt<NonTemporal>(bp + 64  + sub16 * 4);
                const uint32_t qh_mine = load_u32_nt<NonTemporal>(bp + 128 + sub16 * 4);
                const uint32_t qh_peer = __shfl_xor(qh_mine, 8, 32);

                const int sc_mine = static_cast<int>(static_cast<int8_t>(load_u8_nt<NonTemporal>(bp + 192 + sub16)));
                const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp + 208));

                const uint32_t qh_h0 = (is_hi32 == 0) ? qh_mine : (qh_peer >> 2);
                const uint32_t qh_h1 = (is_hi32 == 0) ? qh_peer : (qh_mine >> 2);

                const int32_t q0_lo = q6_to_signed4((ql0 & 0x0F0F0F0Fu)        | ((qh_h0 << 4) & 0x30303030u));
                const int32_t q0_hi = q6_to_signed4(((ql0 >> 4) & 0x0F0F0F0Fu) | (qh_h0        & 0x30303030u));
                const int32_t q1_lo = q6_to_signed4((ql1 & 0x0F0F0F0Fu)        | ((qh_h1 << 4) & 0x30303030u));
                const int32_t q1_hi = q6_to_signed4(((ql1 >> 4) & 0x0F0F0F0Fu) | (qh_h1        & 0x30303030u));

                const float s0 = static_cast<float>(__shfl(sc_mine, sc_idx0 +  0, 32));
                const float s1 = static_cast<float>(__shfl(sc_mine, sc_idx0 +  4, 32));
                const float s2 = static_cast<float>(__shfl(sc_mine, sc_idx0 +  8, 32));
                const float s3 = static_cast<float>(__shfl(sc_mine, sc_idx0 + 12, 32));

#pragma unroll
                for (int b = 0; b < kB; ++b) {
                    if (StaticB > 0 || b < rem_b) {
                        const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                        const BlockQ8_1& xb0 = x8[0 + is_hi32];
                        const BlockQ8_1& xb1 = x8[2 + is_hi32];
                        const BlockQ8_1& xb2 = x8[4 + is_hi32];
                        const BlockQ8_1& xb3 = x8[6 + is_hi32];
                        const int32_t u0 = xblk_u32(xb0, l4); const float d0 = xblk_d(xb0);
                        const int32_t u1 = xblk_u32(xb1, l4); const float d1 = xblk_d(xb1);
                        const int32_t u2 = xblk_u32(xb2, l4); const float d2 = xblk_d(xb2);
                        const int32_t u3 = xblk_u32(xb3, l4); const float d3 = xblk_d(xb3);

                        float sum = 0.0f;
                        sum = __builtin_fmaf(d0 * s0, static_cast<float>(arch_dp4a(q0_lo, u0, 0)), sum);
                        sum = __builtin_fmaf(d1 * s1, static_cast<float>(arch_dp4a(q0_hi, u1, 0)), sum);
                        sum = __builtin_fmaf(d2 * s2, static_cast<float>(arch_dp4a(q1_lo, u2, 0)), sum);
                        sum = __builtin_fmaf(d3 * s3, static_cast<float>(arch_dp4a(q1_hi, u3, 0)), sum);
                        acc[b] += d * sum;
                    }
                }
            }
        } else {
            const int sub8      = lane & 7;
            const int sb_off    = lane >> 3;
            const int n_half    = sub8 >> 2;
            const int is_hi32   = (sub8 >> 1) & 1;
            const int half16    = sub8 & 1;
            const int qh_idx    = (n_half << 1) | half16;
            const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
            const int x_blk_lo  = (n_half << 2) + is_hi32;

            for (int sb = sb_off; sb < num_sb; sb += 4) {
                uint4 ql_v, qh_v;
                float s_lo, s_hi, d;
                load_q6_K_sb_8lanes<true, RowLocal6, NonTemporal>(
                    w_q6k, rp, total_sb, row, num_sb, sb, sub8, qh_idx, sc_lo_idx,
                    ql_v, qh_v, s_lo, s_hi, d);

                const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
                const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
                int32_t qlo[4], qhi[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
                    qlo[i] = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
                    qhi[i] = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
                }
#pragma unroll
                for (int b = 0; b < kB; ++b) {
                    if (StaticB > 0 || b < rem_b) {
                        const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                        const BlockQ8_1& xb_lo = x8[x_blk_lo];
                        const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
                        const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                        const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                        const float d_lo = fp16_bits_to_f32(xb_lo.d);
                        const float d_hi = fp16_bits_to_f32(xb_hi.d);

                        int32_t sumi_lo = arch_dp4a(qlo[0], static_cast<int32_t>(u_lo.x), 0);
                        sumi_lo = arch_dp4a(qlo[1], static_cast<int32_t>(u_lo.y), sumi_lo);
                        sumi_lo = arch_dp4a(qlo[2], static_cast<int32_t>(u_lo.z), sumi_lo);
                        sumi_lo = arch_dp4a(qlo[3], static_cast<int32_t>(u_lo.w), sumi_lo);

                        int32_t sumi_hi = arch_dp4a(qhi[0], static_cast<int32_t>(u_hi.x), 0);
                        sumi_hi = arch_dp4a(qhi[1], static_cast<int32_t>(u_hi.y), sumi_hi);
                        sumi_hi = arch_dp4a(qhi[2], static_cast<int32_t>(u_hi.z), sumi_hi);
                        sumi_hi = arch_dp4a(qhi[3], static_cast<int32_t>(u_hi.w), sumi_hi);

                        acc[b] += d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                                                     (d_hi * s_hi) * static_cast<float>(sumi_hi));
                    }
                }
            }
        }

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const float sum = subwarp_reduce_sum<32>(acc[b]);
                if (lane == 0) y_q6k[static_cast<size_t>(t_base + b) * rows_q6k + row] = sum;
            }
        }
        return;
    }

    // Q8_0 branch: 4 waves cooperatively per row (1 row/CTA, bit-exact with B=1 k_gemv_q6_K_q8_0_pair!).
    const int row = bx - cta_q6k;
    if (row >= rows_q8_0) return;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* rp = w_q8_0 + static_cast<size_t>(row) * row_stride;
    const int sub2 = lane & 1;
    const int blk_off = wave * 16 + (lane >> 1);

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 64) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA8) {
            if constexpr (RowLocal8) {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
            } else {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(w_q8_0) +
                     (static_cast<size_t>(row) * num_blk32 + bi) * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_q8_0 + static_cast<size_t>(rows_q8_0) * cols)[static_cast<size_t>(row) * num_blk32 + bi]);
            }
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

    __shared__ float wave_part[kB][4];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float v = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) wave_part[b][wave] = v;
        }
    }
    __syncthreads();
    if (tid < kB && (StaticB > 0 || tid < rem_b)) {
        y_q8_0[static_cast<size_t>(t_base + tid) * rows_q8_0 + row] =
            wave_part[tid][0] + wave_part[tid][1] + wave_part[tid][2] + wave_part[tid][3];
    }
}

// ============================================================================
// High-BW Zero-LDS Aligned 16B Weight-Shared Q5_K / Q4_K Decode GEMV (B=1..32)
// Accelerates UD-IQ4_XS attn_qkv_gate [12288, 2048] Q5_K (495 MiB across 30L)
// with 16-byte aligned uint4 loads, 0 LDS, 0 barriers, and 1x weight read!
// ============================================================================

template <GgmlType Type, bool NonTemporal>
__global__ __launch_bounds__(128)
void k_gemv_q45k_reg1(const uint8_t* __restrict__ w,
                      const BlockQ8_1* __restrict__ x_q8,
                      float* __restrict__ y,
                      int rows, int cols,
                      int add_residual) {
    constexpr int kBlkBytes = ggml_block_bytes(Type);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int base_row = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int b        = static_cast<int>(blockIdx.y);
    if (base_row >= rows) return;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
    const uint8_t* rp0 = w + static_cast<size_t>(base_row) * row_stride;
    const uint8_t* rp1 = (base_row + 1 < rows) ? (rp0 + row_stride) : nullptr;
    const BlockQ8_1* xb_base = x_q8 + static_cast<size_t>(b) * num_blk32;

    const int sub8   = lane & 7;
    const int sb_off = lane >> 3; // 0..3
    const int g      = sub8 >> 1;
    const int half   = sub8 & 1;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const BlockQ8_1& xb0 = xb_base[sb * 8 + 2 * g + 0];
        const BlockQ8_1& xb1 = xb_base[sb * 8 + 2 * g + 1];
        const uint4 u0 = load_u4(xb0.qs + half * 16);
        const uint4 u1 = load_u4(xb1.qs + half * 16);
        const float d0 = fp16_bits_to_f32(xb0.d);
        const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
        const float d1 = fp16_bits_to_f32(xb1.d);
        const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
        const size_t off = static_cast<size_t>(sb) * kBlkBytes;
        acc0 += dot_q45k_reg<Type, NonTemporal>(rp0 + off, u0, u1, d0, s0, d1, s1, sub8);
        if (rp1 != nullptr) {
            acc1 += dot_q45k_reg<Type, NonTemporal>(rp1 + off, u0, u1, d0, s0, d1, s1, sub8);
        }
    }
    acc0 = subwarp_reduce_sum<32>(acc0);
    if (rp1 != nullptr) acc1 = subwarp_reduce_sum<32>(acc1);
    if (lane == 0) {
        float* out0 = y + static_cast<size_t>(b) * rows + base_row;
        *out0 = add_residual ? (*out0 + acc0) : acc0;
        if (rp1 != nullptr) {
            float* out1 = out0 + 1;
            *out1 = add_residual ? (*out1 + acc1) : acc1;
        }
    }
}

template <GgmlType Type, bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q45k_b(const uint8_t* __restrict__ w,
                   const BlockQ8_1* __restrict__ x_q8,
                   float* __restrict__ y,
                   int rows, int cols,
                   int add_residual,
                   int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    constexpr int kBlkBytes = ggml_block_bytes(Type);
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const int sub8   = lane & 7;
    const int sb_off = lane >> 3; // 0..3
    const int g      = sub8 >> 1;
    const int half   = sub8 & 1;

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
        const uint4 hdr = load_aligned_u4<NonTemporal>(reinterpret_cast<const uint4*>(bp));
        float d, dmin;
        uint32_t sc0, m0, sc1, m1;
        unpack_q4k_hdr_scales(hdr, g, d, dmin, sc0, m0, sc1, m1);

        int32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        if constexpr (Type == GgmlType::Q4_K) {
            const uint4 qv = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(bp + 16 + 32 * g + 16 * half));
            lo0 = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
            lo1 = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
            lo2 = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
            lo3 = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
            hi0 = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
            hi1 = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
            hi2 = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
            hi3 = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
        } else {
            const uint4 qhv = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(bp + 16 + 16 * half));
            const uint4 qlv = load_aligned_u4<NonTemporal>(
                reinterpret_cast<const uint4*>(bp + 48 + 32 * g + 16 * half));
            const int sh0 = 2 * g;
            const int sh1 = 2 * g + 1;
            lo0 = static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u));
            lo1 = static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u));
            lo2 = static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u));
            lo3 = static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u));
            hi0 = static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u));
            hi1 = static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u));
            hi2 = static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u));
            hi3 = static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u));
        }

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                const BlockQ8_1& xb0 = x8[2 * g + 0];
                const BlockQ8_1& xb1 = x8[2 * g + 1];
                const uint4 u0 = load_u4(xb0.qs + half * 16);
                const uint4 u1 = load_u4(xb1.qs + half * 16);
                const float d0 = fp16_bits_to_f32(xb0.d);
                const float d1 = fp16_bits_to_f32(xb1.d);
                const int32_t sumi0 = dp4a_u4_reg(lo0, lo1, lo2, lo3, u0, 0);
                const int32_t sumi1 = dp4a_u4_reg(hi0, hi1, hi2, hi3, u1, 0);
                const float fd = __builtin_fmaf(d1, static_cast<float>(sumi1 * static_cast<int>(sc1)),
                                                d0 * static_cast<float>(sumi0 * static_cast<int>(sc0)));
                const float fm = (half == 0)
                    ? __builtin_fmaf(fp16_bits_to_f32(xb1.s), static_cast<float>(m1),
                                     fp16_bits_to_f32(xb0.s) * static_cast<float>(m0))
                    : 0.0f;
                acc[b] += __builtin_fmaf(d, fd, -(dmin * fm));
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// Weight-shared IQ4_XS dense GEMV (B=1 register-cached + B=2..32 weight-shared, bit-exact across B).
template <bool NonTemporal>
__global__ __launch_bounds__(128)
void k_gemv_iq4_xs_reg1(const uint8_t* __restrict__ w,
                        const BlockQ8_1* __restrict__ x_q8,
                        float* __restrict__ y,
                        int rows, int cols,
                        int add_residual) {
    constexpr int kBlkBytes = ggml_block_bytes(GgmlType::IQ4_XS);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int base_row = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int b        = static_cast<int>(blockIdx.y);
    if (base_row >= rows) return;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
    const uint8_t* rp0 = w + static_cast<size_t>(base_row) * row_stride;
    const uint8_t* rp1 = (base_row + 1 < rows) ? (rp0 + row_stride) : nullptr;
    const BlockQ8_1* xb_base = x_q8 + static_cast<size_t>(b) * num_blk32;

    const int sub8   = lane & 7;
    const int sb_off = lane >> 3;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const RegQ8_1 xr = load_reg_q8_1(xb_base[sb * 8 + sub8]);
        const size_t off = static_cast<size_t>(sb) * kBlkBytes;
        acc0 += dot_sb256_iq_reg<GgmlType::IQ4_XS, NonTemporal>(rp0 + off, xr, nullptr, sub8);
        if (rp1 != nullptr) {
            acc1 += dot_sb256_iq_reg<GgmlType::IQ4_XS, NonTemporal>(rp1 + off, xr, nullptr, sub8);
        }
    }
    acc0 = subwarp_reduce_sum<32>(acc0);
    if (rp1 != nullptr) acc1 = subwarp_reduce_sum<32>(acc1);
    if (lane == 0) {
        float* out0 = y + static_cast<size_t>(b) * rows + base_row;
        *out0 = add_residual ? (*out0 + acc0) : acc0;
        if (rp1 != nullptr) {
            float* out1 = out0 + 1;
            *out1 = add_residual ? (*out1 + acc1) : acc1;
        }
    }
}

template <bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_iq4_xs_b(const uint8_t* __restrict__ w,
                     const BlockQ8_1* __restrict__ x_q8,
                     float* __restrict__ y,
                     int rows, int cols,
                     int add_residual,
                     int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    constexpr int kBlkBytes = ggml_block_bytes(GgmlType::IQ4_XS);
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_blk32 = cols >> 5;
    const int num_sb    = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    const int sub8   = lane & 7;
    const int sb_off = lane >> 3;
    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
        const uint32_t hdr0 = load_a4_u32<NonTemporal>(bp);
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr0 & 0xFFFFu));
        const uint32_t scales_h = hdr0 >> 16;
        const uint8_t sl = load_u8_nt<NonTemporal>(bp + 4 + (sub8 >> 1));
        const int ls = static_cast<int>(((sl >> (4 * (sub8 & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const uint4 qv = load_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + blk_off];
                const uint4 q0 = load_u4(xb.qs);
                const uint4 q1 = load_u4(xb.qs + 16);
                int32_t sumi = dp4a_u4_reg(v0.x, v1.x, v2.x, v3.x, q0, 0);
                sumi = dp4a_u4_reg(v0.y, v1.y, v2.y, v3.y, q1, sumi);
                acc[b] += (d * fp16_bits_to_f32(xb.d)) * static_cast<float>((ls - 32) * sumi);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// Weight-shared IQ4_NL dense GEMV (B=1..32, 32 lanes/row, 1 blk32/lane -> single 16B load per block!).
template <bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_iq4_nl_b(const uint8_t* __restrict__ w,
                     const BlockQ8_1* __restrict__ x_q8,
                     float* __restrict__ y,
                     int rows, int cols,
                     int add_residual,
                     int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    constexpr int kBlkBytes = ggml_block_bytes(GgmlType::IQ4_NL);
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * kBlkBytes;
    const uint8_t* rp = w + static_cast<size_t>(row) * row_stride;

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = lane; bi < num_blk32; bi += 32) {
        const uint8_t* bp = rp + static_cast<size_t>(bi) * kBlkBytes;
        const float d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp));
        const uint4 qv = load_u4_nt<NonTemporal>(bp + 2);
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const uint4 q0 = load_u4(xb.qs);
                const uint4 q1 = load_u4(xb.qs + 16);
                int32_t sumi = dp4a_u4_reg(v0.x, v1.x, v2.x, v3.x, q0, 0);
                sumi = dp4a_u4_reg(v0.y, v1.y, v2.y, v3.y, q1, sumi);
                acc[b] = __builtin_fmaf(d * fp16_bits_to_f32(xb.d), static_cast<float>(sumi), acc[b]);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float sum = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) {
                float* out = y + static_cast<size_t>(t_base + b) * rows + row;
                *out = add_residual ? (*out + sum) : sum;
            }
        }
    }
}

// Single-launch fused Q4_K / Q5_K + Q8_0 dual projection (GDN attn_qkv_gate + ssm_beta_alpha).
// Weight-shared across StaticB=1,2,4,8 and tiled grid.y = ceil(batch/8) for B=9..32!
template <GgmlType TypeA, bool IsSoA8, bool RowLocal8, bool NonTemporal, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q45k_q8_0_pair_b(const uint8_t* __restrict__ w_a,
                             const uint8_t* __restrict__ w_q8_0,
                             const BlockQ8_1* __restrict__ x_q8,
                             float* __restrict__ y_a,
                             float* __restrict__ y_q8_0,
                             int rows_a, int rows_q8_0,
                             int cta_a, int cols,
                             int runtime_batch) {
    static_assert(TypeA == GgmlType::Q4_K || TypeA == GgmlType::Q5_K);
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    constexpr int kBlkBytes = ggml_block_bytes(TypeA);
    const int bx     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_blk32 = cols >> 5;

    if (bx < cta_a) {
        const int num_sb = cols >> 8;
        const size_t row_stride = static_cast<size_t>(num_sb) * kBlkBytes;
        const int sub8   = lane & 7;
        const int sb_off = lane >> 3; // 0..3
        const int g      = sub8 >> 1;
        const int half   = sub8 & 1;

        if constexpr (StaticB == 1) {
            const int base_row = bx * 8 + wave * 2;
            if (base_row >= rows_a) return;
            const uint8_t* rp0 = w_a + static_cast<size_t>(base_row) * row_stride;
            const uint8_t* rp1 = (base_row + 1 < rows_a) ? (rp0 + row_stride) : nullptr;
            const BlockQ8_1* xb_base = x_q8 + static_cast<size_t>(t_base) * num_blk32;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                const BlockQ8_1& xb0 = xb_base[sb * 8 + 2 * g + 0];
                const BlockQ8_1& xb1 = xb_base[sb * 8 + 2 * g + 1];
                const uint4 u0 = load_u4(xb0.qs + half * 16);
                const uint4 u1 = load_u4(xb1.qs + half * 16);
                const float d0 = fp16_bits_to_f32(xb0.d);
                const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
                const float d1 = fp16_bits_to_f32(xb1.d);
                const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
                const size_t off = static_cast<size_t>(sb) * kBlkBytes;
                acc0 += dot_q45k_reg<TypeA, NonTemporal>(rp0 + off, u0, u1, d0, s0, d1, s1, sub8);
                if (rp1 != nullptr) {
                    acc1 += dot_q45k_reg<TypeA, NonTemporal>(rp1 + off, u0, u1, d0, s0, d1, s1, sub8);
                }
            }
            acc0 = subwarp_reduce_sum<32>(acc0);
            if (rp1 != nullptr) acc1 = subwarp_reduce_sum<32>(acc1);
            if (lane == 0) {
                y_a[static_cast<size_t>(t_base) * rows_a + base_row] = acc0;
                if (rp1 != nullptr) y_a[static_cast<size_t>(t_base) * rows_a + base_row + 1] = acc1;
            }
            return;
        }

        const int row = bx * 4 + wave;
        if (row >= rows_a) return;
        const uint8_t* rp = w_a + static_cast<size_t>(row) * row_stride;

        float acc[kB];
#pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        for (int sb = sb_off; sb < num_sb; sb += 4) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * kBlkBytes;
            float d, dmin;
            uint32_t sc0, m0, sc1, m1;
            unpack_q4k_hdr_scales(load_a4_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);

            int32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
            if constexpr (TypeA == GgmlType::Q4_K) {
                const uint4 qv = load_a4_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
                lo0 = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
                lo1 = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
                lo2 = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
                lo3 = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
                hi0 = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
                hi1 = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
                hi2 = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
                hi3 = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
            } else {
                const uint4 qhv = load_a4_u4<NonTemporal>(bp + 16 + 16 * half);
                const uint4 qlv = load_a4_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
                const int sh0 = 2 * g;
                const int sh1 = 2 * g + 1;
                lo0 = static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u));
                lo1 = static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u));
                lo2 = static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u));
                lo3 = static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u));
                hi0 = static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u));
                hi1 = static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u));
                hi2 = static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u));
                hi3 = static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u));
            }

#pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < rem_b) {
                    const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(t_base + b) * num_blk32 + sb * 8;
                    const BlockQ8_1& xb0 = x8[2 * g + 0];
                    const BlockQ8_1& xb1 = x8[2 * g + 1];
                    const uint4 u0 = load_u4(xb0.qs + half * 16);
                    const uint4 u1 = load_u4(xb1.qs + half * 16);
                    const float d0 = fp16_bits_to_f32(xb0.d);
                    const float d1 = fp16_bits_to_f32(xb1.d);
                    const int32_t sumi0 = dp4a_u4_reg(lo0, lo1, lo2, lo3, u0, 0);
                    const int32_t sumi1 = dp4a_u4_reg(hi0, hi1, hi2, hi3, u1, 0);
                    const float fd = __builtin_fmaf(d1, static_cast<float>(sumi1 * static_cast<int>(sc1)),
                                                    d0 * static_cast<float>(sumi0 * static_cast<int>(sc0)));
                    const float fm = (half == 0)
                        ? __builtin_fmaf(fp16_bits_to_f32(xb1.s), static_cast<float>(m1),
                                         fp16_bits_to_f32(xb0.s) * static_cast<float>(m0))
                        : 0.0f;
                    acc[b] += __builtin_fmaf(d, fd, -(dmin * fm));
                }
            }
        }

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const float sum = subwarp_reduce_sum<32>(acc[b]);
                if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row] = sum;
            }
        }
        return;
    }

    // Q8_0 branch (ssm_beta_alpha): 4 waves cooperatively per row (1 row/CTA).
    const int row = bx - cta_a;
    if (row >= rows_q8_0) return;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint8_t* rp = w_q8_0 + static_cast<size_t>(row) * row_stride;
    const int sub2    = lane & 1;
    const int blk_off = wave * 16 + (lane >> 1);

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 64) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA8) {
            if constexpr (RowLocal8) {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
            } else {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(w_q8_0) +
                     (static_cast<size_t>(row) * num_blk32 + bi) * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_q8_0 + static_cast<size_t>(rows_q8_0) * cols)[static_cast<size_t>(row) * num_blk32 + bi]);
            }
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

    __shared__ float wave_part[kB][4];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float v = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) wave_part[b][wave] = v;
        }
    }
    __syncthreads();
    if (tid < kB && (StaticB > 0 || tid < rem_b)) {
        y_q8_0[static_cast<size_t>(t_base + tid) * rows_q8_0 + row] =
            wave_part[tid][0] + wave_part[tid][1] + wave_part[tid][2] + wave_part[tid][3];
    }
}

// Single-launch fused Q8_0 + Q8_0 dual projection (higher-precision GDN attn_qkv_gate + ssm_beta_alpha, B=1..32).
template <bool IsSoA_A, bool IsSoA_B, bool RowLocal, bool NonTemporalA, int StaticB>
__global__ __launch_bounds__(128)
void k_gemv_q8_0_pair_b(const uint8_t* __restrict__ w_a,
                        const uint8_t* __restrict__ w_b,
                        const BlockQ8_1* __restrict__ x_q8,
                        float* __restrict__ y_a,
                        float* __restrict__ y_b,
                        int rows_a, int rows_b,
                        int cta_a, int cols,
                        int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int bx     = static_cast<int>(blockIdx.x);
    const int t_base = static_cast<int>(blockIdx.y) * kB;
    const int rem_b  = runtime_batch - t_base;
    if (rem_b <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const int sub2 = lane & 1;

    if (bx < cta_a) {
        const int row = bx * 4 + wave;
        if (row >= rows_a) return;
        const uint8_t* rp = w_a + static_cast<size_t>(row) * row_stride;
        const int blk_off = lane >> 1;

        float acc[kB];
#pragma unroll
        for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

        for (int bi = blk_off; bi < num_blk32; bi += 16) {
            uint4 wv;
            float wd;
            if constexpr (IsSoA_A) {
                if constexpr (RowLocal) {
                    wv = load_aligned_u4<NonTemporalA>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                    wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
                } else {
                    wv = load_aligned_u4<NonTemporalA>(reinterpret_cast<const uint4*>(w_a) +
                         (static_cast<size_t>(row) * num_blk32 + bi) * 2 + sub2);
                    wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_a + static_cast<size_t>(rows_a) * cols)[static_cast<size_t>(row) * num_blk32 + bi]);
                }
            } else {
                const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
                wd = fp16_bits_to_f32(load_u16_nt<NonTemporalA>(bp));
                wv = load_u4_nt<NonTemporalA>(bp + 2 + sub2 * 16);
            }
            const int32_t w0 = static_cast<int32_t>(wv.x);
            const int32_t w1 = static_cast<int32_t>(wv.y);
            const int32_t w2 = static_cast<int32_t>(wv.z);
            const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < rem_b) {
                    const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                    const float dx = fp16_bits_to_f32(xb.d);
                    const uint4 uv = load_u4(xb.qs + sub2 * 16);
                    int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                    idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                    idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                    idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                    acc[b] += (wd * dx) * static_cast<float>(idot);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const float sum = subwarp_reduce_sum<32>(acc[b]);
                if (lane == 0) y_a[static_cast<size_t>(t_base + b) * rows_a + row] = sum;
            }
        }
        return;
    }

    // Small Q8_0 secondary projection: 4 waves cooperatively per row (1 row/CTA).
    const int row = bx - cta_a;
    if (row >= rows_b) return;
    const uint8_t* rp = w_b + static_cast<size_t>(row) * row_stride;
    const int blk_off = wave * 16 + (lane >> 1);

    float acc[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 64) {
        uint4 wv;
        float wd;
        if constexpr (IsSoA_B) {
            if constexpr (RowLocal) {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(rp) + bi * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
            } else {
                wv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(w_b) +
                     (static_cast<size_t>(row) * num_blk32 + bi) * 2 + sub2);
                wd = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_b + static_cast<size_t>(rows_b) * cols)[static_cast<size_t>(row) * num_blk32 + bi]);
            }
        } else {
            const uint8_t* bp = rp + static_cast<size_t>(bi) * sizeof(BlockQ8_0);
            wd = fp16_bits_to_f32(load_u16(bp));
            wv = load_u4(bp + 2 + sub2 * 16);
        }
        const int32_t w0 = static_cast<int32_t>(wv.x);
        const int32_t w1 = static_cast<int32_t>(wv.y);
        const int32_t w2 = static_cast<int32_t>(wv.z);
        const int32_t w3 = static_cast<int32_t>(wv.w);

#pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < rem_b) {
                const BlockQ8_1& xb = x_q8[static_cast<size_t>(t_base + b) * num_blk32 + bi];
                const float dx = fp16_bits_to_f32(xb.d);
                const uint4 uv = load_u4(xb.qs + sub2 * 16);
                int32_t idot = arch_dp4a(w0, static_cast<int32_t>(uv.x), 0);
                idot = arch_dp4a(w1, static_cast<int32_t>(uv.y), idot);
                idot = arch_dp4a(w2, static_cast<int32_t>(uv.z), idot);
                idot = arch_dp4a(w3, static_cast<int32_t>(uv.w), idot);
                acc[b] += (wd * dx) * static_cast<float>(idot);
            }
        }
    }

    __shared__ float wave_part[kB][4];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < rem_b) {
            const float v = subwarp_reduce_sum<32>(acc[b]);
            if (lane == 0) wave_part[b][wave] = v;
        }
    }
    __syncthreads();
    if (tid < kB && (StaticB > 0 || tid < rem_b)) {
        y_b[static_cast<size_t>(t_base + tid) * rows_b + row] =
            wave_part[tid][0] + wave_part[tid][1] + wave_part[tid][2] + wave_part[tid][3];
    }
}

template <bool IsSoA, bool RowLocal, bool NonTemporal>
void launch_gemv_q6_K_batched_dispatch(const uint8_t* w, const BlockQ8_1* x_q8,
                                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (batch == 2) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 2, true>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 2);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 4, true>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 4);
    } else if (batch == 7) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 7, true>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 7);
    } else if (batch == 8) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 8, true>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 8);
    } else if (batch < 8) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 8, false>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    } else if (batch == 16) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 16, true>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 16);
    } else if (batch == 32) {
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 16, true>), dim3(gx, 2u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 32);
    } else {
        const unsigned gy = static_cast<unsigned>((batch + 15) / 16);
        hipLaunchKernelGGL((k_gemv_q6_K_b8<IsSoA, RowLocal, NonTemporal, 16, false>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    }
}

template <bool IsSoA, bool RowLocal, bool NonTemporal>
void launch_gemv_q8_0_batched_dispatch(const uint8_t* w, const BlockQ8_1* x_q8,
                                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (cols >= 4096 && rows <= 4096) {
        const unsigned gx = static_cast<unsigned>(rows);
        if (batch == 2) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 8, 2>), dim3(gx, 1u), dim3(256), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 2);
        } else if (batch == 4) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 8, 4>), dim3(gx, 1u), dim3(256), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 4);
        } else if (batch == 7) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 8, 7>), dim3(gx, 1u), dim3(256), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 7);
        } else if ((batch & 7) == 0) {
            const unsigned gy = static_cast<unsigned>(batch >> 3);
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 8, 8>), dim3(gx, gy), dim3(256), 0, stream,
                               w, x_q8, y, rows, cols, add_res, batch);
        } else {
            const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 8, 0>), dim3(gx, gy), dim3(256), 0, stream,
                               w, x_q8, y, rows, cols, add_res, batch);
        }
        return;
    }
    if (rows <= 512 && cols >= 1024) {
        const unsigned gx = static_cast<unsigned>(rows);
        if (batch == 2) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 4, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 2);
        } else if (batch == 4) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 4, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 4);
        } else if (batch == 7) {
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 4, 7>), dim3(gx, 1u), dim3(128), 0, stream,
                               w, x_q8, y, rows, cols, add_res, 7);
        } else if ((batch & 7) == 0) {
            const unsigned gy = static_cast<unsigned>(batch >> 3);
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 4, 8>), dim3(gx, gy), dim3(128), 0, stream,
                               w, x_q8, y, rows, cols, add_res, batch);
        } else {
            const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
            hipLaunchKernelGGL((k_gemv_q8_0_b8_mw<IsSoA, RowLocal, NonTemporal, 4, 0>), dim3(gx, gy), dim3(128), 0, stream,
                               w, x_q8, y, rows, cols, add_res, batch);
        }
        return;
    }
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (batch == 2) {
        hipLaunchKernelGGL((k_gemv_q8_0_b8<IsSoA, RowLocal, NonTemporal, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 2);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_gemv_q8_0_b8<IsSoA, RowLocal, NonTemporal, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 4);
    } else if (batch == 7) {
        hipLaunchKernelGGL((k_gemv_q8_0_b8<IsSoA, RowLocal, NonTemporal, 7>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 7);
    } else if ((batch & 7) == 0) {
        const unsigned gy = static_cast<unsigned>(batch >> 3);
        hipLaunchKernelGGL((k_gemv_q8_0_b8<IsSoA, RowLocal, NonTemporal, 8>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    } else {
        const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
        hipLaunchKernelGGL((k_gemv_q8_0_b8<IsSoA, RowLocal, NonTemporal, 0>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    }
}

template <bool FromPreQuant, bool NonTemporal>
void launch_gemv_q6_K(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if constexpr (FromPreQuant) {
        if (batch >= 2 && batch <= 32) {
            launch_gemv_q6_K_batched_dispatch<false, false, NonTemporal>(w, x_q8, y, rows, cols, batch, add_res, stream);
            return;
        }
    }
    if (rows < 1024 && cols >= 2048) {
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q6_K<128, 1, 64, FromPreQuant, 128, NonTemporal>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q6_K<128, 1, 128, FromPreQuant, 128, NonTemporal>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    } else if (rows >= 65536 && cols <= 2048) {
        // Huge Q6_K shapes ([2048->248320] lm_head): 16 rows/CTA with shared x_lds -> 845+ GB/s sustained!
        const dim3 grid((rows + 15) / 16, batch);
        hipLaunchKernelGGL((k_gemv_q6_K<32, 4, 64, FromPreQuant, 128, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (rows >= 4096 && cols <= 2048) {
        // Medium-large Q6_K shapes ([2048->12288] qkv_gate): zero-LDS, zero-barrier in-register!
        // 8 rows/CTA (1536 CTAs = 6144 waves) with register-cached x_q8 reuse across 2 rows/wave.
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q6_K_reg<2, 4, FromPreQuant, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else {
        // General Q6_K shapes: zero-LDS in-register 8 rows/CTA.
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q6_K_reg<2, 4, FromPreQuant, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    }
}

template <bool FromPreQuant, bool NonTemporal>
void launch_gemv_q8_0(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if constexpr (FromPreQuant) {
        if (batch >= 2 && batch <= 32) {
            launch_gemv_q8_0_batched_dispatch<false, false, NonTemporal>(w, x_q8, y, rows, cols, batch, add_res, stream);
            return;
        }
    }
    if (rows <= 512 && cols >= 4096) {
        // Tall-skinny shapes like [8192 -> 260]: 8 waves/row (256 threads/CTA) zero-x_lds in-register!
        hipLaunchKernelGGL((k_gemv_q8_0_multiwave_reg<8, 1, FromPreQuant, NonTemporal>),
                           dim3(rows, batch), dim3(256), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (rows <= 512 && cols >= 1024) {
        // Small-M shapes like [2048 -> 512] and [2048 -> 64]: 1-launch 4 waves/row zero-x_lds!
        // Single launch eliminates hipMemsetAsync overhead (~2.5 us saved on [2048 -> 64]).
        hipLaunchKernelGGL((k_gemv_q8_0_multiwave_reg<4, 1, FromPreQuant, NonTemporal>),
                           dim3(rows, batch), dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (cols >= 4096 && rows <= 4096) {
        // Medium-M large-K shapes like [4096 -> 2048] (ssm_out / attn_o):
        // 8 waves cooperating on 2 rows (1 iter/wave for K=4096!) -> 1024 CTAs = 8192 waves, 0 x_lds, 1 launch!
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_multiwave_reg<8, 2, FromPreQuant, NonTemporal>), grid, dim3(256), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (rows >= 32768 && cols >= 1024 && cols <= 2048) {
        // Roofline huge-M shapes ([2048 -> 184320]): 16 rows/CTA (4 rows/wave), 0 LDS, 0 barriers!
        const dim3 grid((rows + 15) / 16, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_reg<32, 4, 128, FromPreQuant, false, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res, 0);
    } else if (rows >= 4096 && cols >= 1024) {
        // Medium-large M ([2048 -> 8192] attn_q): 8 rows/CTA (1024 CTAs = 4096 waves), 0 LDS, 0 barriers!
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_reg<32, 2, 128, FromPreQuant, false, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res, 0);
    } else if (cols <= 256) {
        // Compact-K shapes like [256 -> 8192] (hc_up): 16 lanes/subwarp, 2 rows/subwarp, 64 threads, 0 LDS!
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_reg<16, 2, 64, FromPreQuant, false, NonTemporal>), grid, dim3(64), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res, 0);
    } else if (cols <= 512) {
        // Compact-K shapes like [512 -> 2048] (shexp_dn): 32 lanes/row (1 iter/wave!), 2 waves/CTA -> 1024 CTAs, 0 LDS!
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_reg<32, 1, 64, FromPreQuant, false, NonTemporal>), grid, dim3(64), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res, 0);
    } else {
        // General medium shapes: 2 waves/row, 2 rows/CTA, 0 x_lds.
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_multiwave_reg<2, 2, FromPreQuant, NonTemporal>), grid, dim3(64), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    }
}

template <GgmlType Type, bool NonTemporal>
void launch_gemv_q45k_q8_1(const uint8_t* w, const BlockQ8_1* x_q8,
                           float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (batch == 1) {
        const dim3 grid((rows + 7) / 8, 1u);
        hipLaunchKernelGGL((k_gemv_q45k_reg1<Type, NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res);
        return;
    }
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (batch == 2) {
        hipLaunchKernelGGL((k_gemv_q45k_b<Type, NonTemporal, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 2);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_gemv_q45k_b<Type, NonTemporal, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 4);
    } else if ((batch & 7) == 0) {
        const unsigned gy = static_cast<unsigned>(batch >> 3);
        hipLaunchKernelGGL((k_gemv_q45k_b<Type, NonTemporal, 8>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    } else {
        const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
        hipLaunchKernelGGL((k_gemv_q45k_b<Type, NonTemporal, 0>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    }
}

template <bool NonTemporal>
void launch_gemv_iq4_xs_q8_1(const uint8_t* w, const BlockQ8_1* x_q8,
                             float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (batch == 1) {
        const dim3 grid((rows + 7) / 8, 1u);
        hipLaunchKernelGGL((k_gemv_iq4_xs_reg1<NonTemporal>), grid, dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res);
        return;
    }
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (batch == 2) {
        hipLaunchKernelGGL((k_gemv_iq4_xs_b<NonTemporal, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 2);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_gemv_iq4_xs_b<NonTemporal, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 4);
    } else if ((batch & 7) == 0) {
        const unsigned gy = static_cast<unsigned>(batch >> 3);
        hipLaunchKernelGGL((k_gemv_iq4_xs_b<NonTemporal, 8>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    } else {
        const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
        hipLaunchKernelGGL((k_gemv_iq4_xs_b<NonTemporal, 0>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    }
}

template <bool NonTemporal>
void launch_gemv_iq4_nl_q8_1(const uint8_t* w, const BlockQ8_1* x_q8,
                             float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    const unsigned gx = static_cast<unsigned>((rows + 3) / 4);
    if (batch == 1) {
        hipLaunchKernelGGL((k_gemv_iq4_nl_b<NonTemporal, 1>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 1);
    } else if (batch == 2) {
        hipLaunchKernelGGL((k_gemv_iq4_nl_b<NonTemporal, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 2);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_gemv_iq4_nl_b<NonTemporal, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, 4);
    } else if ((batch & 7) == 0) {
        const unsigned gy = static_cast<unsigned>(batch >> 3);
        hipLaunchKernelGGL((k_gemv_iq4_nl_b<NonTemporal, 8>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    } else {
        const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
        hipLaunchKernelGGL((k_gemv_iq4_nl_b<NonTemporal, 0>), dim3(gx, gy), dim3(128), 0, stream,
                           w, x_q8, y, rows, cols, add_res, batch);
    }
}

template <GgmlType Type, bool FromPreQuant, bool NonTemporal = false>
void launch_gemv_sb256(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if constexpr (FromPreQuant && (Type == GgmlType::Q5_K || Type == GgmlType::Q4_K)) {
        if (batch <= 32 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u)) {
            launch_gemv_q45k_q8_1<Type, NonTemporal>(w, x_q8, y, rows, cols, batch, add_res, stream);
            return;
        }
    }
    if constexpr (FromPreQuant && Type == GgmlType::IQ4_XS) {
        if (batch <= 32 && ((reinterpret_cast<uintptr_t>(w) & 3u) == 0u)) {
            launch_gemv_iq4_xs_q8_1<NonTemporal>(w, x_q8, y, rows, cols, batch, add_res, stream);
            return;
        }
    }
    const void* lut = lut_ptr_for_type(Type);
    const dim3 grid((rows + 15) / 16, batch);
    if (cols <= 2048) {
        hipLaunchKernelGGL((k_gemv_sb256<Type, 16, 2, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, lut, y, rows, cols, add_res);
    } else {
        hipLaunchKernelGGL((k_gemv_sb256<Type, 16, 2, 128, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, lut, y, rows, cols, add_res);
    }
}

template <GgmlType Type, bool FromPreQuant, bool NonTemporal = false>
void launch_gemv_blk32(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if constexpr (FromPreQuant && Type == GgmlType::IQ4_NL) {
        if (batch <= 32) {
            launch_gemv_iq4_nl_q8_1<NonTemporal>(w, x_q8, y, rows, cols, batch, add_res, stream);
            return;
        }
    }
    const dim3 grid((rows + 15) / 16, batch);
    if (cols <= 2048) {
        hipLaunchKernelGGL((k_gemv_blk32<Type, 16, 2, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else {
        hipLaunchKernelGGL((k_gemv_blk32<Type, 16, 2, 128, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    }
}

template <GgmlType Type>
void launch_gemv_fp32(const uint8_t* w, const float* x, float* y,
                      int rows, int cols, int batch, int add_res, hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    const dim3 grid((rows + 3) / 4, batch);
    hipLaunchKernelGGL((k_gemv_fp32_ref<Type>), grid, dim3(128), 0, stream,
                       w, x, lut, y, rows, cols, add_res);
}

template <GgmlType Type, bool FromPreQuant>
void launch_moe_gate_up_typed(const uint8_t* wg, const uint8_t* wu,
                              const float* x_f32, const BlockQ8_1* x_q8,
                              const int32_t* ids, float* out,
                              int experts, int d_ff, int d_model, int batch, int top_k,
                              GemvActMode mode, hipStream_t stream,
                              BlockQ8_1* out_q8_opt = nullptr) {
    const void* lut = lut_ptr_for_type(Type);
    if constexpr (!FromPreQuant) {
        if (mode == GemvActMode::fp32_ref ||
            Type == GgmlType::F32 || Type == GgmlType::F16 || Type == GgmlType::BF16) {
            const dim3 grid((d_ff + 3) / 4, top_k, batch);
            hipLaunchKernelGGL((k_moe_gate_up_silu_fp32<Type>), grid, dim3(128), 0, stream,
                               wg, wu, x_f32, ids, lut, out, experts, d_ff, d_model, top_k);
            return;
        }
    }
    if constexpr (FromPreQuant) {
        if (out_q8_opt != nullptr) {
            // Fused BlockQ8_1 epilogue (32 rows/CTA, 256 threads = 8 waves x 4 rows/wave):
            // eliminates standalone quant_q8_1_vec launch with bit-exact Q8_1 output!
            const dim3 grid((d_ff + 31) / 32, top_k, batch);
            hipLaunchKernelGGL((k_moe_gate_up_silu_q8_blk32<Type>), grid, dim3(256), 0, stream,
                               wg, wu, x_q8, ids, lut, out, out_q8_opt, experts, d_ff, d_model, top_k);
            return;
        }
        // 2 rows/wave wins for compact IQ3_XXS / IQ2_*; 1 row/wave wins for IQ3_S / IQ4_XS / Q4_K (5-trial A/B).
        constexpr int kRowsPerSub =
            (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ2_XXS ||
             Type == GgmlType::IQ2_XS  || Type == GgmlType::IQ2_S) ? 2 : 1;
        constexpr int kRowsPerCta = 4 * kRowsPerSub;
        const dim3 grid((d_ff + kRowsPerCta - 1) / kRowsPerCta, top_k, batch);
        hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, kRowsPerSub, 64, true>), grid, dim3(128), 0, stream,
                           wg, wu, x_f32, x_q8, ids, lut, out, experts, d_ff, d_model, top_k);
    } else {
        // FP32 x: 8 rows/CTA -> 512 CTAs amortizes x_lds quantization and LUT preload!
        const dim3 grid((d_ff + 7) / 8, top_k, batch);
        if (d_model <= 2048) {
            hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, 2, 64, false>), grid, dim3(128), 0, stream,
                               wg, wu, x_f32, x_q8, ids, lut, out, experts, d_ff, d_model, top_k);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, 2, 128, false>), grid, dim3(128), 0, stream,
                               wg, wu, x_f32, x_q8, ids, lut, out, experts, d_ff, d_model, top_k);
        }
    }
}

template <GgmlType Type, bool FromPreQuant, bool NonTemporal = false>
void launch_moe_down_typed(const uint8_t* wd,
                           const float* hidden_f32, const BlockQ8_1* hidden_q8,
                           const int32_t* ids, const float* weights, float* out,
                           int experts, int d_model, int d_ff, int batch, int top_k,
                           int add_res, GemvActMode mode, hipStream_t stream, const float* cold_outputs) {
    const void* lut = lut_ptr_for_type(Type);
    if constexpr (!FromPreQuant) {
        if (mode == GemvActMode::fp32_ref ||
            Type == GgmlType::F32 || Type == GgmlType::F16 || Type == GgmlType::BF16) {
            const dim3 grid((d_model + 3) / 4, batch);
            hipLaunchKernelGGL((k_moe_down_wsum_fp32<Type>), grid, dim3(128), 0, stream,
                               wd, hidden_f32, ids, weights, lut, out, experts, d_model, d_ff, top_k, add_res, cold_outputs);
            return;
        }
    }
    if constexpr (FromPreQuant) {
        if (top_k == 8) {
            // Pre-quantized hidden_q8: register-cached x8 + wave32 pair-reduce, 4 rows/CTA -> 512 CTAs = 2048 waves!
            const dim3 grid((d_model + 3) / 4, batch);
            hipLaunchKernelGGL((k_moe_down_wsum_par8<Type, 4, true, NonTemporal>), grid, dim3(128), 0, stream,
                               wd, hidden_f32, hidden_q8, ids, weights, lut, out, experts, d_model, d_ff, add_res, cold_outputs);
            return;
        }
    } else if constexpr (kIsIqSb256Type<Type> || Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        if (top_k == 8 && d_ff == 512) {
            // PREQ=0 zero-LDS FP32-scale in-register parallel-8 fast path (512 CTAs = 2048 waves)!
            const dim3 grid((d_model + 3) / 4, batch);
            hipLaunchKernelGGL((k_moe_down_wsum_par8<Type, 4, false, NonTemporal, false, true, true>), grid, dim3(128), 0, stream,
                               wd, hidden_f32, hidden_q8, ids, weights, lut, out, experts, d_model, d_ff, add_res, cold_outputs);
            return;
        }
    }
    // General top_k / d_ff: 8 rows/CTA amortizes h_lds quantization with 1 fused barrier.
    const dim3 grid((d_model + 7) / 8, batch);
    hipLaunchKernelGGL((k_moe_down_wsum_q8<Type, 16, 128, FromPreQuant>), grid, dim3(128), 0, stream,
                       wd, hidden_f32, hidden_q8, ids, weights, lut, out, experts, d_model, d_ff, top_k, add_res, cold_outputs);
}

// Elementwise helper for heterogeneous w_gate.dtype != w_up.dtype fallback.
__global__ __launch_bounds__(256)
void k_silu_mul_inplace(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        gate[i] = silu_f32(gate[i]) * up[i];
    }
}

// ============================================================================
// Tier 2 Single-Launch Fused Batched-MoE Quantized Prefill Kernels (ALL 21 Types)
// Uses SoA 16-byte-aligned LDS (uint4 q0, uint4 q1, float2 ds) for ds_read_b128
// and unpacks each quantized weight chunk ONCE into 8 int32_t registers before
// looping over TTile tokens with 1 scalar sumi (low VGPRs, 0 spills, 12-16 waves/SIMD!).
// ============================================================================

__device__ __forceinline__ int32_t dp4a_u4(int32_t w0, int32_t w1, int32_t w2, int32_t w3,
                                           uint4 u, int32_t acc) {
    acc = arch_dp4a(w0, static_cast<int32_t>(u.x), acc);
    acc = arch_dp4a(w1, static_cast<int32_t>(u.y), acc);
    acc = arch_dp4a(w2, static_cast<int32_t>(u.z), acc);
    acc = arch_dp4a(w3, static_cast<int32_t>(u.w), acc);
    return acc;
}

template <GgmlType Type, int TTile, bool DynT = false, bool NonTemporal = false, int XCap = TTile>
__device__ __forceinline__ void dot_chunk256_tile(const uint8_t* __restrict__ w_row,
                                                  const uint4 (&x_q0)[XCap][8],
                                                  const uint4 (&x_q1)[XCap][8],
                                                  const float2 (&x_ds)[XCap][8],
                                                  const void* __restrict__ lut_lds,
                                                  int b32_0, int num_blk32,
                                                  int sub8,
                                                  float (&acc)[TTile],
                                                  int active_t = TTile) {
    if constexpr (Type == GgmlType::F32 || Type == GgmlType::F16 || Type == GgmlType::BF16) {
        const int bi = b32_0 + sub8;
        if (bi >= num_blk32) return;
        constexpr size_t kElemBytes = (Type == GgmlType::F32) ? 4 : 2;
        const uint8_t* bp = w_row + static_cast<size_t>(bi) * 32 * kElemBytes;
        for (int j = 0; j < 8; ++j) {
            float w0, w1, w2, w3;
            if constexpr (Type == GgmlType::F32) {
                float4 wv;
                __builtin_memcpy(&wv, bp + j * 16, sizeof(float4));
                w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
            } else if constexpr (Type == GgmlType::F16) {
                const uint2 wv = load_u2(bp + j * 8);
                w0 = fp16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
                w1 = fp16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
                w2 = fp16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
                w3 = fp16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));
            } else {
                const uint2 wv = load_u2(bp + j * 8);
                w0 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu));
                w1 = bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16));
                w2 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu));
                w3 = bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16));
            }
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                const uint4 uv = (j < 4) ? x_q0[t][sub8] : x_q1[t][sub8];
                const int lane_j = j & 3;
                const uint32_t u = (lane_j == 0) ? uv.x : (lane_j == 1) ? uv.y : (lane_j == 2) ? uv.z : uv.w;
                const float xd = x_ds[t][sub8].x;
                float s = w0 * static_cast<float>(static_cast<int8_t>(u & 0xFF));
                s = __builtin_fmaf(w1, static_cast<float>(static_cast<int8_t>((u >>  8) & 0xFF)), s);
                s = __builtin_fmaf(w2, static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFF)), s);
                s = __builtin_fmaf(w3, static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFF)), s);
                acc[t] = __builtin_fmaf(xd, s, acc[t]);
            }
        }
        return;
    } else if constexpr (ggml_block_elements(Type) == 32) {
        const int bi = b32_0 + sub8;
        if (bi >= num_blk32) return;
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const uint8_t* bp = w_row + static_cast<size_t>(bi) * kBlkBytes;

        int32_t wv[8];
        float d = 0.0f, m_corr = 0.0f;
        if constexpr (Type == GgmlType::Q8_0) {
            d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp));
            const uint4 a0 = load_u4_nt<NonTemporal>(bp + 2);
            const uint4 a1 = load_u4_nt<NonTemporal>(bp + 18);
            wv[0] = static_cast<int32_t>(a0.x); wv[1] = static_cast<int32_t>(a0.y);
            wv[2] = static_cast<int32_t>(a0.z); wv[3] = static_cast<int32_t>(a0.w);
            wv[4] = static_cast<int32_t>(a1.x); wv[5] = static_cast<int32_t>(a1.y);
            wv[6] = static_cast<int32_t>(a1.z); wv[7] = static_cast<int32_t>(a1.w);
        } else if constexpr (Type == GgmlType::Q4_0 || Type == GgmlType::Q4_1) {
            d = fp16_bits_to_f32(load_u16(bp));
            m_corr = (Type == GgmlType::Q4_0) ? (-8.0f * d) : fp16_bits_to_f32(load_u16(bp + 2));
            const int qoff = (Type == GgmlType::Q4_0) ? 2 : 4;
#pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const uint32_t q = load_u32(bp + qoff + idx * 4);
                wv[idx]     = static_cast<int32_t>(q & 0x0F0F0F0Fu);
                wv[idx + 4] = static_cast<int32_t>((q >> 4) & 0x0F0F0F0Fu);
            }
        } else if constexpr (Type == GgmlType::Q5_0 || Type == GgmlType::Q5_1) {
            d = fp16_bits_to_f32(load_u16(bp));
            m_corr = (Type == GgmlType::Q5_0) ? (-16.0f * d) : fp16_bits_to_f32(load_u16(bp + 2));
            const uint32_t qh_all = load_u32(bp + ((Type == GgmlType::Q5_1) ? 4 : 2));
            const int qoff = (Type == GgmlType::Q5_1) ? 8 : 6;
#pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const uint32_t vl = load_u32(bp + qoff + idx * 4);
                const uint32_t vh = qh_all >> (4 * idx);
                wv[idx] = static_cast<int32_t>(
                    (vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x00000010u) | ((vh << 11) & 0x00001000u) |
                    ((vh << 18) & 0x00100000u) | ((vh << 25) & 0x10000000u));
                wv[idx + 4] = static_cast<int32_t>(
                    ((vl >> 4) & 0x0F0F0F0Fu) | ((vh >> 12) & 0x00000010u) | ((vh >> 5) & 0x00001000u) |
                    ((vh << 2) & 0x00100000u) | ((vh << 9) & 0x10000000u));
            }
        } else if constexpr (Type == GgmlType::IQ4_NL) {
            d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp));
            const uint4 qv = load_u4_nt<NonTemporal>(bp + 2);
            const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            wv[0] = v0.x; wv[1] = v1.x; wv[2] = v2.x; wv[3] = v3.x;
            wv[4] = v0.y; wv[5] = v1.y; wv[6] = v2.y; wv[7] = v3.y;
        } else if constexpr (Type == GgmlType::MXFP4) {
            d = e8m0_to_fp32_half(bp[0]);
#pragma unroll
            for (int idx = 0; idx < 4; ++idx) {
                const int2 v = lut16_perm_pair(load_u32(bp + 1 + idx * 4), kMxfp4Perm0, kMxfp4Perm1, kMxfp4Perm2, kMxfp4Perm3);
                wv[idx] = v.x; wv[idx + 4] = v.y;
            }
        }

#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
            sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], sumi);
            const float2 ds = x_ds[t][sub8];
            if constexpr (Type == GgmlType::Q4_0 || Type == GgmlType::Q4_1 ||
                          Type == GgmlType::Q5_0 || Type == GgmlType::Q5_1) {
                acc[t] += __builtin_fmaf(d * ds.x, static_cast<float>(sumi), m_corr * ds.y);
            } else {
                acc[t] = __builtin_fmaf(d * ds.x, static_cast<float>(sumi), acc[t]);
            }
        }
        return;
    } else {
        // Super-block (256-elem) family: 8 lanes/super-block (sub8 in 0..7).
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const int sb = b32_0 >> 3;
        const uint8_t* bp = w_row + static_cast<size_t>(sb) * kBlkBytes;

        if constexpr (Type == GgmlType::IQ3_XXS) {
            const auto* grid = static_cast<const uint32_t*>(lut_lds);
            const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
            const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
            const uint32_t aux32 = load_u32_nt<NonTemporal>(bp + 66 + 4 * sub8);
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            int32_t wv[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
                wv[2 * l + 0] = apply_signs_4bytes(grid[qw & 0xFFu], s8);
                wv[2 * l + 1] = apply_signs_4bytes(grid[(qw >> 8) & 0xFFu], s8 >> 4);
            }
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
                sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], sumi);
                acc[t] += (db * x_ds[t][sub8].x) * static_cast<float>(sumi);
            }
        } else if constexpr (Type == GgmlType::IQ3_S) {
            const auto* grid = static_cast<const uint32_t*>(lut_lds);
            const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
            const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
            const uint32_t qh = load_u8_nt<NonTemporal>(bp + 66 + sub8);
            const uint32_t s4 = load_u32_nt<NonTemporal>(bp + 74 + 4 * sub8);
            const uint8_t sc = load_u8_nt<NonTemporal>(bp + 106 + (sub8 >> 1));
            const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
            int32_t wv[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
                const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
                const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                wv[2 * l + 0] = apply_signs_4bytes(grid[idx1], s8);
                wv[2 * l + 1] = apply_signs_4bytes(grid[idx2], s8 >> 4);
            }
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
                sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], sumi);
                acc[t] += (d * x_ds[t][sub8].x) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
            }
        } else if constexpr (Type == GgmlType::IQ4_XS) {
            const uint2 hdr = load_a4_u2<NonTemporal>(bp);
            const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
            const uint32_t scales_h = hdr.x >> 16;
            const uint32_t scales_l = hdr.y;
            const int ls = static_cast<int>(((scales_l >> (4 * sub8)) & 0x0Fu) |
                                            (((scales_h >> (2 * sub8)) & 3u) << 4));
            const uint4 qv = load_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
            const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
            const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                int32_t sumi = dp4a_u4(v0.x, v1.x, v2.x, v3.x, x_q0[t][sub8], 0);
                sumi = dp4a_u4(v0.y, v1.y, v2.y, v3.y, x_q1[t][sub8], sumi);
                acc[t] += (d * x_ds[t][sub8].x) * static_cast<float>((ls - 32) * sumi);
            }
        } else if constexpr (Type == GgmlType::Q4_K) {
            const int g = sub8 >> 1;
            const int half = sub8 & 1;
            float d, dmin;
            uint32_t sc0, m0, sc1, m1;
            unpack_q4k_hdr_scales(load_a4_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);
            const uint4 qv = load_a4_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
            const int32_t lo0 = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
            const int32_t lo1 = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
            const int32_t lo2 = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
            const int32_t lo3 = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
            const int32_t hi0 = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
            const int32_t hi1 = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
            const int32_t hi2 = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
            const int32_t hi3 = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
            const int b0 = 2 * g + 0;
            const int b1 = 2 * g + 1;
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                const uint4 u0 = (half == 0) ? x_q0[t][b0] : x_q1[t][b0];
                const uint4 u1 = (half == 0) ? x_q0[t][b1] : x_q1[t][b1];
                const int32_t s0 = dp4a_u4(lo0, lo1, lo2, lo3, u0, 0);
                const int32_t s1 = dp4a_u4(hi0, hi1, hi2, hi3, u1, 0);
                const float2 ds0 = x_ds[t][b0];
                const float2 ds1 = x_ds[t][b1];
                const float fd = __builtin_fmaf(ds1.x, static_cast<float>(s1 * static_cast<int>(sc1)),
                                                ds0.x * static_cast<float>(s0 * static_cast<int>(sc0)));
                const float fm = (half == 0)
                    ? __builtin_fmaf(ds1.y, static_cast<float>(m1), ds0.y * static_cast<float>(m0))
                    : 0.0f;
                acc[t] += __builtin_fmaf(d, fd, -(dmin * fm));
            }
        } else if constexpr (Type == GgmlType::Q5_K) {
            const int g = sub8 >> 1;
            const int half = sub8 & 1;
            float d, dmin;
            uint32_t sc0, m0, sc1, m1;
            unpack_q4k_hdr_scales(load_a4_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);
            const uint4 qhv = load_a4_u4<NonTemporal>(bp + 16 + 16 * half);
            const uint4 qlv = load_a4_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
            const int sh0 = 2 * g;
            const int sh1 = 2 * g + 1;
            const int32_t lo0 = static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u));
            const int32_t lo1 = static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u));
            const int32_t lo2 = static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u));
            const int32_t lo3 = static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u));
            const int32_t hi0 = static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u));
            const int32_t hi1 = static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u));
            const int32_t hi2 = static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u));
            const int32_t hi3 = static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u));
            const int b0 = 2 * g + 0;
            const int b1 = 2 * g + 1;
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                const uint4 u0 = (half == 0) ? x_q0[t][b0] : x_q1[t][b0];
                const uint4 u1 = (half == 0) ? x_q0[t][b1] : x_q1[t][b1];
                const int32_t s0 = dp4a_u4(lo0, lo1, lo2, lo3, u0, 0);
                const int32_t s1 = dp4a_u4(hi0, hi1, hi2, hi3, u1, 0);
                const float2 ds0 = x_ds[t][b0];
                const float2 ds1 = x_ds[t][b1];
                const float fd = __builtin_fmaf(ds1.x, static_cast<float>(s1 * static_cast<int>(sc1)),
                                                ds0.x * static_cast<float>(s0 * static_cast<int>(sc0)));
                const float fm = (half == 0)
                    ? __builtin_fmaf(ds1.y, static_cast<float>(m1), ds0.y * static_cast<float>(m0))
                    : 0.0f;
                acc[t] += __builtin_fmaf(d, fd, -(dmin * fm));
            }
        } else if constexpr (Type == GgmlType::Q6_K) {
            const int n_half = sub8 >> 2;
            const int chunk = sub8 & 3;
            const int is = chunk >> 1;
            const int hi_half = chunk >> 1;
            const int pair_off = chunk & 1;
            const float d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp + 208));
            const uint2 ql0 = load_u2_nt<NonTemporal>(bp + 64 * n_half + 8 * chunk);
            const uint2 ql1 = load_u2_nt<NonTemporal>(bp + 64 * n_half + 32 + 8 * chunk);
            const uint2 qhv = load_u2_nt<NonTemporal>(bp + 128 + 32 * n_half + 8 * chunk);
            const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n_half);

            auto accum_q6_pair = [&](int32_t v0, int32_t v1, float scale, int blk_idx) {
#pragma unroll
                for (int t = 0; t < TTile; ++t) {
                    if constexpr (DynT) { if (t >= active_t) break; }
                    const uint4 uv = (hi_half == 0) ? x_q0[t][blk_idx] : x_q1[t][blk_idx];
                    const int32_t u0 = static_cast<int32_t>(pair_off ? uv.z : uv.x);
                    const int32_t u1 = static_cast<int32_t>(pair_off ? uv.w : uv.y);
                    const int32_t sumi = arch_dp4a(v1, u1, arch_dp4a(v0, u0, 0));
                    acc[t] = __builtin_fmaf(scale * x_ds[t][blk_idx].x, static_cast<float>(sumi), acc[t]);
                }
            };
            accum_q6_pair(q6_to_signed4((ql0.x & 0x0F0F0F0Fu) | ((qhv.x << 4) & 0x30303030u)),
                          q6_to_signed4((ql0.y & 0x0F0F0F0Fu) | ((qhv.y << 4) & 0x30303030u)),
                          d * static_cast<float>(sc[is + 0]), 4 * n_half + 0);
            accum_q6_pair(q6_to_signed4((ql1.x & 0x0F0F0F0Fu) | ((qhv.x << 2) & 0x30303030u)),
                          q6_to_signed4((ql1.y & 0x0F0F0F0Fu) | ((qhv.y << 2) & 0x30303030u)),
                          d * static_cast<float>(sc[is + 2]), 4 * n_half + 1);
            accum_q6_pair(q6_to_signed4(((ql0.x >> 4) & 0x0F0F0F0Fu) | (qhv.x & 0x30303030u)),
                          q6_to_signed4(((ql0.y >> 4) & 0x0F0F0F0Fu) | (qhv.y & 0x30303030u)),
                          d * static_cast<float>(sc[is + 4]), 4 * n_half + 2);
            accum_q6_pair(q6_to_signed4(((ql1.x >> 4) & 0x0F0F0F0Fu) | ((qhv.x >> 2) & 0x30303030u)),
                          q6_to_signed4(((ql1.y >> 4) & 0x0F0F0F0Fu) | ((qhv.y >> 2) & 0x30303030u)),
                          d * static_cast<float>(sc[is + 6]), 4 * n_half + 3);
        } else if constexpr (Type == GgmlType::Q2_K) {
            const int n_half = sub8 >> 2;
            const int chunk = sub8 & 3;
            const int sub_hi = chunk >> 1;
            const int pair_off = chunk & 1;
            const uint2 q01 = load_u2(bp + 16 + 32 * n_half + 8 * chunk);
            const float d = fp16_bits_to_f32(load_u16(bp + 80));
            const float dmin = fp16_bits_to_f32(load_u16(bp + 82));
            for (int j = 0; j < 4; ++j) {
                const uint8_t sc = bp[8 * n_half + 2 * j + sub_hi];
                const float dl = d * static_cast<float>(sc & 0x0Fu);
                const float ml = dmin * static_cast<float>(sc >> 4);
                const int32_t v0 = static_cast<int32_t>((q01.x >> (2 * j)) & 0x03030303u);
                const int32_t v1 = static_cast<int32_t>((q01.y >> (2 * j)) & 0x03030303u);
                const int blk_idx = 4 * n_half + j;
#pragma unroll
                for (int t = 0; t < TTile; ++t) {
                    if constexpr (DynT) { if (t >= active_t) break; }
                    const uint4 uv = (sub_hi == 0) ? x_q0[t][blk_idx] : x_q1[t][blk_idx];
                    const int32_t u0 = static_cast<int32_t>(pair_off ? uv.z : uv.x);
                    const int32_t u1 = static_cast<int32_t>(pair_off ? uv.w : uv.y);
                    const int32_t sd = arch_dp4a(v1, u1, arch_dp4a(v0, u0, 0));
                    const int32_t sm = arch_dp4a(0x01010101, u1, arch_dp4a(0x01010101, u0, 0));
                    acc[t] += x_ds[t][blk_idx].x * (dl * static_cast<float>(sd) - ml * static_cast<float>(sm));
                }
            }
        } else if constexpr (Type == GgmlType::Q3_K) {
            const int n_half = sub8 >> 2;
            const int chunk = sub8 & 3;
            const int sub_hi = chunk >> 1;
            const int pair_off = chunk & 1;
            const uint2 hm01 = load_u2(bp + 8 * chunk);
            const uint2 q01  = load_u2(bp + 32 + 32 * n_half + 8 * chunk);
            const float d_all = fp16_bits_to_f32(load_u16(bp + 108));
            const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            const uint32_t s0_raw = load_u32(bp + 96), s1_raw = load_u32(bp + 100), tmp = load_u32(bp + 104);
            const uint32_t a0 = (s0_raw & kmask2) | (((tmp >> 0) & kmask1) << 4);
            const uint32_t a1 = (s1_raw & kmask2) | (((tmp >> 2) & kmask1) << 4);
            const uint32_t a2 = ((s0_raw >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            const uint32_t a3 = ((s1_raw >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            const uint32_t sc_w0 = (n_half == 0) ? a0 : a2;
            const uint32_t sc_w1 = (n_half == 0) ? a1 : a3;
            const int sub_shift = sub_hi << 3;
            for (int j = 0; j < 4; ++j) {
                const uint32_t sw = (j < 2) ? sc_w0 : sc_w1;
                const int sc = static_cast<int>(static_cast<int8_t>((sw >> (sub_shift + ((j & 1) << 4))) & 0xFFu)) - 32;
                const float dl = d_all * static_cast<float>(sc);
                const int hm_sh = 4 * n_half + j;
                const int32_t v0 = static_cast<int32_t>(((q01.x >> (2 * j)) & 0x03030303u) | (((hm01.x >> hm_sh) << 2) & 0x04040404u));
                const int32_t v1 = static_cast<int32_t>(((q01.y >> (2 * j)) & 0x03030303u) | (((hm01.y >> hm_sh) << 2) & 0x04040404u));
                const int blk_idx = 4 * n_half + j;
#pragma unroll
                for (int t = 0; t < TTile; ++t) {
                    if constexpr (DynT) { if (t >= active_t) break; }
                    const uint4 uv = (sub_hi == 0) ? x_q0[t][blk_idx] : x_q1[t][blk_idx];
                    const int32_t u0 = static_cast<int32_t>(pair_off ? uv.z : uv.x);
                    const int32_t u1 = static_cast<int32_t>(pair_off ? uv.w : uv.y);
                    int32_t sumi = arch_dp4a(v0, u0, 0);
                    sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u0, sumi);
                    sumi = arch_dp4a(v1, u1, sumi);
                    sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u1, sumi);
                    acc[t] = __builtin_fmaf(dl * x_ds[t][blk_idx].x, static_cast<float>(sumi), acc[t]);
                }
            }
        } else if constexpr (Type == GgmlType::IQ2_XXS) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            const float d = fp16_bits_to_f32(load_u16(bp));
            const uint2 aux = load_u2(bp + 2 + 8 * sub8);
            const float db = d * (0.5f + static_cast<float>(aux.y >> 28)) * 0.25f;
            int32_t wv[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint64_t g64 = grid[(aux.x >> (8 * l)) & 0xFFu];
                const uint32_t s8 = unpack_ksigns_7bit(aux.y >> (7 * l));
                wv[2 * l + 0] = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
                wv[2 * l + 1] = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
            }
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
                sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], sumi);
                acc[t] = __builtin_fmaf(db * x_ds[t][sub8].x, static_cast<float>(sumi), acc[t]);
            }
        } else if constexpr (Type == GgmlType::IQ2_XS) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            const float d = fp16_bits_to_f32(load_u16(bp));
            const uint2 q0123 = load_u2(bp + 2 + 8 * sub8);
            const uint8_t sc = bp[66 + sub8];
            const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            int32_t wv[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q16 = (l < 2) ? ((q0123.x >> (16 * l)) & 0xFFFFu) : ((q0123.y >> (16 * (l - 2))) & 0xFFFFu);
                const uint64_t g64 = grid[q16 & 511u];
                const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
                wv[2 * l + 0] = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
                wv[2 * l + 1] = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
            }
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                const int32_t s0 = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
                const int32_t s1 = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], 0);
                const float xd = x_ds[t][sub8].x;
                acc[t] += xd * __builtin_fmaf(db0, static_cast<float>(s0), db1 * static_cast<float>(s1));
            }
        } else if constexpr (Type == GgmlType::IQ2_S) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            const float d = fp16_bits_to_f32(load_u16(bp));
            const uint32_t qlo4 = load_u32(bp + 2 + 4 * sub8);
            const uint32_t s4 = load_u32(bp + 34 + 4 * sub8);
            const uint32_t qh = bp[66 + sub8];
            const uint8_t sc = bp[74 + sub8];
            const float db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            int32_t wv[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = ((qlo4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                const uint64_t g64 = grid[idx];
                const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                wv[2 * l + 0] = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
                wv[2 * l + 1] = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
            }
#pragma unroll
            for (int t = 0; t < TTile; ++t) {
                if constexpr (DynT) { if (t >= active_t) break; }
                const int32_t s0 = dp4a_u4(wv[0], wv[1], wv[2], wv[3], x_q0[t][sub8], 0);
                const int32_t s1 = dp4a_u4(wv[4], wv[5], wv[6], wv[7], x_q1[t][sub8], 0);
                const float xd = x_ds[t][sub8].x;
                acc[t] += xd * __builtin_fmaf(db0, static_cast<float>(s0), db1 * static_cast<float>(s1));
            }
        }
    }
}

template <int TTile>
struct alignas(16) SharedXTileSoA {
    uint4 q0[TTile][8];
    uint4 bank_pad[1]; // +16B (+4 LDS banks) eliminates Q4_K/Q5_K even/odd bank conflicts!
    uint4 q1[TTile][8];
    float2 ds[TTile][8];
};

// Single-launch batched-MoE Prefill Gate + Up + SiLU (+ optional fused BlockQ8_1 output quant).
// Grid: (ceil(d_ff / 32), n_experts), Block: 256 (32 rows/CTA x 8 lanes/row).
template <GgmlType Type, int TTile = 8>
__global__ __launch_bounds__(256)
void k_moe_prefill_gate_up_silu(const uint8_t* __restrict__ w_gate,
                                const uint8_t* __restrict__ w_up,
                                const BlockQ8_1* __restrict__ x_q8,
                                const int32_t* __restrict__ expert_offsets,
                                const int32_t* __restrict__ bucket_token_ids,
                                const void* __restrict__ lut_global,
                                float* __restrict__ bucket_inter,
                                BlockQ8_1* __restrict__ bucket_inter_q8,
                                int d_ff, int d_model) {
    static_assert(TTile == 8);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ SharedXTileSoA<TTile> x_lds;
    __shared__ float inter_lds[TTile][32];
    __shared__ int32_t tok_ids_lds[TTile];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid >> 3; // 0..31
    const int sub8 = tid & 7;       // 0..7
    const int row = static_cast<int>(blockIdx.x) * 32 + row_local;

    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_row = (row < d_ff) ? (w_gate + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride) : nullptr;
    const uint8_t* wu_row = (row < d_ff) ? (w_up   + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride) : nullptr;

    // 256 threads: first 128 load q0/q1 (64 blocks x 2 threads/block = 1 uint4/thread!),
    // next 64 unpack d/s (1 float2/thread!). Zero loop, 100% coalesced!
    const int ld_blk = (tid < 128) ? (tid >> 1) : (tid - 128);
    const int ld_t = ld_blk >> 3;
    const int ld_b = ld_blk & 7;
    const int ld_half = tid & 1;

    for (int s_base = s_begin; s_base < s_end; s_base += TTile) {
        const int t_cur = min(TTile, s_end - s_base);
        if (tid < TTile) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
        }
        __syncthreads();

        float acc_g[TTile];
        float acc_u[TTile];
#pragma unroll
        for (int t = 0; t < TTile; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += 8) {
            if (tid < 128) {
                const int bi = b32_0 + ld_b;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (ld_t < t_cur && bi < num_blk32) {
                    const BlockQ8_1& src = x_q8[static_cast<size_t>(tok_ids_lds[ld_t]) * num_blk32 + bi];
                    qv = load_u4(src.qs + ld_half * 16);
                }
                if (ld_half == 0) x_lds.q0[ld_t][ld_b] = qv;
                else              x_lds.q1[ld_t][ld_b] = qv;
            } else if (tid < 192) {
                const int bi = b32_0 + ld_b;
                float2 ds = make_float2(0.0f, 0.0f);
                if (ld_t < t_cur && bi < num_blk32) {
                    const BlockQ8_1& src = x_q8[static_cast<size_t>(tok_ids_lds[ld_t]) * num_blk32 + bi];
                    ds = make_float2(fp16_bits_to_f32(src.d), fp16_bits_to_f32(src.s));
                }
                x_lds.ds[ld_t][ld_b] = ds;
            }
            __syncthreads();

            if (wg_row != nullptr) {
                dot_chunk256_tile<Type, TTile>(wg_row, x_lds.q0, x_lds.q1, x_lds.ds, lut_lds, b32_0, num_blk32, sub8, acc_g);
                dot_chunk256_tile<Type, TTile>(wu_row, x_lds.q0, x_lds.q1, x_lds.ds, lut_lds, b32_0, num_blk32, sub8, acc_u);
            }
            if (b32_0 + 8 < num_blk32) __syncthreads();
        }

        const bool want_q8 = (bucket_inter_q8 != nullptr);
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            const float g = subwarp_reduce_sum<8>(acc_g[t]);
            const float u = subwarp_reduce_sum<8>(acc_u[t]);
            if (sub8 == 0 && t < t_cur) {
                const float val = (row < d_ff) ? (silu_f32(g) * u) : 0.0f;
                if (bucket_inter != nullptr && row < d_ff) {
                    bucket_inter[static_cast<size_t>(s_base + t) * d_ff + row] = val;
                }
                if (want_q8) {
                    inter_lds[t][row_local] = val;
                }
            }
        }

        if (want_q8) {
            __syncthreads();
            const int qt = tid >> 3;
            const int ql = tid & 7;
            if (qt < t_cur) {
                float4 v;
                __builtin_memcpy(&v, &inter_lds[qt][ql * 4], sizeof(float4));
                float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float d = amax * (1.0f / 127.0f);
                const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int q0 = __float2int_rn(v.x * id);
                const int q1 = __float2int_rn(v.y * id);
                const int q2 = __float2int_rn(v.z * id);
                const int q3 = __float2int_rn(v.w * id);
                const uint32_t packed =
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                    (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
                BlockQ8_1& out_b = bucket_inter_q8[static_cast<size_t>(s_base + qt) * (d_ff >> 5) +
                                                   static_cast<int>(blockIdx.x)];
                __builtin_memcpy(out_b.qs + ql * 4, &packed, sizeof(uint32_t));
                int sum_q = q0 + q1 + q2 + q3;
                sum_q += __shfl_xor(sum_q, 4, 32);
                sum_q += __shfl_xor(sum_q, 2, 32);
                sum_q += __shfl_xor(sum_q, 1, 32);
                if (ql == 0) {
                    const __half dh = __float2half(d);
                    const __half sh = __float2half(d * static_cast<float>(sum_q));
                    __builtin_memcpy(&out_b.d, &dh, sizeof(uint16_t));
                    __builtin_memcpy(&out_b.s, &sh, sizeof(uint16_t));
                }
            }
        }
        if (s_base + TTile < s_end) __syncthreads();
    }
}

// Single-launch batched-MoE Prefill Down Projection (TTile=16 -> 16x weight reuse & unpack amortization!).
// Grid: (ceil(d_model / 32), n_experts), Block: 256 (32 rows/CTA x 8 lanes/row).
template <GgmlType Type, int TTile = 16>
__global__ __launch_bounds__(256)
void k_moe_prefill_down(const uint8_t* __restrict__ w_down,
                        const BlockQ8_1* __restrict__ bucket_inter_q8,
                        const int32_t* __restrict__ expert_offsets,
                        const int32_t* __restrict__ bucket_token_ids,
                        const float* __restrict__ bucket_weights,
                        const void* __restrict__ lut_global,
                        float* __restrict__ bucket_out,
                        int d_model, int d_ff) {
    static_assert(TTile == 8 || TTile == 16);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ SharedXTileSoA<TTile> x_lds;
    __shared__ int32_t tok_ids_lds[TTile];
    __shared__ float wt_lds[TTile];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int row_local = tid >> 3; // 0..31
    const int sub8 = tid & 7;       // 0..7
    const int row = static_cast<int>(blockIdx.x) * 32 + row_local;

    const int num_blk32 = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;
    const uint8_t* wd_row = (row < d_model) ? (w_down + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride) : nullptr;
    const bool scatter_mode = (bucket_token_ids != nullptr && bucket_weights != nullptr);

    for (int s_base = s_begin; s_base < s_end; s_base += TTile) {
        const int t_cur = min(TTile, s_end - s_base);
        if (scatter_mode && tid < TTile) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
            wt_lds[tid] = (tid < t_cur) ? bucket_weights[s_base + tid] : 0.0f;
        }

        float acc[TTile];
#pragma unroll
        for (int t = 0; t < TTile; ++t) acc[t] = 0.0f;

        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += 8) {
            if constexpr (TTile == 16) {
                // 256 threads = 128 blocks (16 tokens x 8 blocks) x 2 threads/block (1 uint4 per thread!).
                const int ld_blk = tid >> 1;
                const int ld_t = ld_blk >> 3; // 0..15
                const int ld_b = ld_blk & 7;  // 0..7
                const int ld_half = tid & 1;  // 0..1
                const int bi = b32_0 + ld_b;
                uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                if (ld_t < t_cur && bi < num_blk32) {
                    const BlockQ8_1& src = bucket_inter_q8[static_cast<size_t>(s_base + ld_t) * num_blk32 + bi];
                    qv = load_u4(src.qs + ld_half * 16);
                    if (ld_half == 0) {
                        x_lds.ds[ld_t][ld_b] = make_float2(fp16_bits_to_f32(src.d), fp16_bits_to_f32(src.s));
                    }
                } else if (ld_half == 0) {
                    x_lds.ds[ld_t][ld_b] = make_float2(0.0f, 0.0f);
                }
                if (ld_half == 0) x_lds.q0[ld_t][ld_b] = qv;
                else              x_lds.q1[ld_t][ld_b] = qv;
            } else {
                const int ld_blk = (tid < 128) ? (tid >> 1) : (tid - 128);
                const int ld_t = ld_blk >> 3;
                const int ld_b = ld_blk & 7;
                const int ld_half = tid & 1;
                if (tid < 128) {
                    const int bi = b32_0 + ld_b;
                    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
                    if (ld_t < t_cur && bi < num_blk32) {
                        const BlockQ8_1& src = bucket_inter_q8[static_cast<size_t>(s_base + ld_t) * num_blk32 + bi];
                        qv = load_u4(src.qs + ld_half * 16);
                    }
                    if (ld_half == 0) x_lds.q0[ld_t][ld_b] = qv;
                    else              x_lds.q1[ld_t][ld_b] = qv;
                } else if (tid < 192) {
                    const int bi = b32_0 + ld_b;
                    float2 ds = make_float2(0.0f, 0.0f);
                    if (ld_t < t_cur && bi < num_blk32) {
                        const BlockQ8_1& src = bucket_inter_q8[static_cast<size_t>(s_base + ld_t) * num_blk32 + bi];
                        ds = make_float2(fp16_bits_to_f32(src.d), fp16_bits_to_f32(src.s));
                    }
                    x_lds.ds[ld_t][ld_b] = ds;
                }
            }
            __syncthreads();

            if (wd_row != nullptr) {
                dot_chunk256_tile<Type, TTile>(wd_row, x_lds.q0, x_lds.q1, x_lds.ds, lut_lds, b32_0, num_blk32, sub8, acc);
            }
            if (b32_0 + 8 < num_blk32) __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            const float v = subwarp_reduce_sum<8>(acc[t]);
            if (sub8 == 0 && t < t_cur && row < d_model) {
                if (scatter_mode) {
                    atomicAdd(bucket_out + static_cast<size_t>(tok_ids_lds[t]) * d_model + row, wt_lds[t] * v);
                } else {
                    bucket_out[static_cast<size_t>(s_base + t) * d_model + row] = v;
                }
            }
        }
        if (s_base + TTile < s_end) __syncthreads();
    }
}

// Zero-LDS direct L0-cache superblock dot for batched verify MoE (IQ4_XS, Q4_K, Q5_K, IQ3_XXS, IQ3_S).
// Unpacks weight block ONCE into registers and accumulates across TTile tokens reading x_q8 from L0 cache!
// Bit-exact with B=1 dot_sb256_iq_reg / dot_q45k_reg!
template <GgmlType Type, int TTile, bool DynT, bool NonTemporal>
__device__ __forceinline__ void dot_sb256_direct_tokens(const uint8_t* __restrict__ bp,
                                                        const BlockQ8_1* __restrict__ x_q8,
                                                        const int32_t* __restrict__ tok_ids,
                                                        const void* __restrict__ lut_lds,
                                                        int num_blk32, int sb, int sub8,
                                                        float (&acc)[TTile],
                                                        int active_t) {
    if constexpr (Type == GgmlType::IQ4_XS) {
        const uint32_t hdr0 = load_a4_u32<NonTemporal>(bp);
        const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr0 & 0xFFFFu));
        const uint32_t scales_h = hdr0 >> 16;
        const uint8_t sl = load_u8_nt<NonTemporal>(bp + 4 + (sub8 >> 1));
        const int ls = static_cast<int>(((sl >> (4 * (sub8 & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * sub8)) & 3u) << 4));
        const uint4 qv = load_a4_u4<NonTemporal>(bp + 8 + 16 * sub8);
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1& xb = x_q8[static_cast<size_t>(tok_ids[t]) * num_blk32 + blk_off];
            const uint4 q0 = load_u4(xb.qs);
            const uint4 q1 = load_u4(xb.qs + 16);
            int32_t sumi = dp4a_u4(v0.x, v1.x, v2.x, v3.x, q0, 0);
            sumi = dp4a_u4(v0.y, v1.y, v2.y, v3.y, q1, sumi);
            acc[t] += (d * fp16_bits_to_f32(xb.d)) * static_cast<float>((ls - 32) * sumi);
        }
    } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
        const int g = sub8 >> 1;
        const int half = sub8 & 1;
        float d, dmin;
        uint32_t sc0, m0, sc1, m1;
        unpack_q4k_hdr_scales(load_a4_u4<NonTemporal>(bp), g, d, dmin, sc0, m0, sc1, m1);
        int32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        if constexpr (Type == GgmlType::Q4_K) {
            const uint4 qv = load_a4_u4<NonTemporal>(bp + 16 + 32 * g + 16 * half);
            lo0 = static_cast<int32_t>(qv.x & 0x0F0F0F0Fu);
            lo1 = static_cast<int32_t>(qv.y & 0x0F0F0F0Fu);
            lo2 = static_cast<int32_t>(qv.z & 0x0F0F0F0Fu);
            lo3 = static_cast<int32_t>(qv.w & 0x0F0F0F0Fu);
            hi0 = static_cast<int32_t>((qv.x >> 4) & 0x0F0F0F0Fu);
            hi1 = static_cast<int32_t>((qv.y >> 4) & 0x0F0F0F0Fu);
            hi2 = static_cast<int32_t>((qv.z >> 4) & 0x0F0F0F0Fu);
            hi3 = static_cast<int32_t>((qv.w >> 4) & 0x0F0F0F0Fu);
        } else {
            const uint4 qhv = load_a4_u4<NonTemporal>(bp + 16 + 16 * half);
            const uint4 qlv = load_a4_u4<NonTemporal>(bp + 48 + 32 * g + 16 * half);
            const int sh0 = 2 * g;
            const int sh1 = 2 * g + 1;
            lo0 = static_cast<int32_t>((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u));
            lo1 = static_cast<int32_t>((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u));
            lo2 = static_cast<int32_t>((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u));
            lo3 = static_cast<int32_t>((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u));
            hi0 = static_cast<int32_t>(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u));
            hi1 = static_cast<int32_t>(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u));
            hi2 = static_cast<int32_t>(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u));
            hi3 = static_cast<int32_t>(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u));
        }
        const int b0 = sb * 8 + 2 * g;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1* x8 = x_q8 + static_cast<size_t>(tok_ids[t]) * num_blk32 + b0;
            const BlockQ8_1& xb0 = x8[0];
            const BlockQ8_1& xb1 = x8[1];
            const uint4 u0 = load_u4(xb0.qs + half * 16);
            const uint4 u1 = load_u4(xb1.qs + half * 16);
            const int32_t s0 = dp4a_u4(lo0, lo1, lo2, lo3, u0, 0);
            const int32_t s1 = dp4a_u4(hi0, hi1, hi2, hi3, u1, 0);
            const float fd = __builtin_fmaf(fp16_bits_to_f32(xb1.d), static_cast<float>(s1 * static_cast<int>(sc1)),
                                            fp16_bits_to_f32(xb0.d) * static_cast<float>(s0 * static_cast<int>(sc0)));
            const float fm = (half == 0)
                ? __builtin_fmaf(fp16_bits_to_f32(xb1.s), static_cast<float>(m1),
                                 fp16_bits_to_f32(xb0.s) * static_cast<float>(m0))
                : 0.0f;
            acc[t] += __builtin_fmaf(d, fd, -(dmin * fm));
        }
    } else if constexpr (Type == GgmlType::IQ3_XXS) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
        const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
        const uint32_t aux32 = load_u32_nt<NonTemporal>(bp + 66 + 4 * sub8);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        int32_t wv[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
            wv[2 * l + 0] = apply_signs_4bytes(grid_lds[qw & 0xFFu], s8);
            wv[2 * l + 1] = apply_signs_4bytes(grid_lds[(qw >> 8) & 0xFFu], s8 >> 4);
        }
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1& xb = x_q8[static_cast<size_t>(tok_ids[t]) * num_blk32 + blk_off];
            int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], load_u4(xb.qs), 0);
            sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], load_u4(xb.qs + 16), sumi);
            acc[t] += (db * fp16_bits_to_f32(xb.d)) * static_cast<float>(sumi);
        }
    } else if constexpr (Type == GgmlType::IQ3_S) {
        const auto* grid_lds = static_cast<const uint32_t*>(lut_lds);
        const float d = fp16_bits_to_f32(load_a2_u16<NonTemporal>(bp));
        const uint2 q0123 = load_u2_nt<NonTemporal>(bp + 2 + 8 * sub8);
        const uint32_t qh = load_u8_nt<NonTemporal>(bp + 66 + sub8);
        const uint32_t s4 = load_u32_nt<NonTemporal>(bp + 74 + 4 * sub8);
        const uint8_t sc = load_u8_nt<NonTemporal>(bp + 106 + (sub8 >> 1));
        const uint32_t ls = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
        int32_t wv[8];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
            const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
            const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
            const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
            wv[2 * l + 0] = apply_signs_4bytes(grid_lds[idx1], s8);
            wv[2 * l + 1] = apply_signs_4bytes(grid_lds[idx2], s8 >> 4);
        }
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1& xb = x_q8[static_cast<size_t>(tok_ids[t]) * num_blk32 + blk_off];
            int32_t sumi = dp4a_u4(wv[0], wv[1], wv[2], wv[3], load_u4(xb.qs), 0);
            sumi = dp4a_u4(wv[4], wv[5], wv[6], wv[7], load_u4(xb.qs + 16), sumi);
            acc[t] += (d * fp16_bits_to_f32(xb.d)) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
        }
    } else if constexpr (Type == GgmlType::Q6_K) {
        const int n_half    = sub8 >> 2;
        const int is_hi32   = (sub8 >> 1) & 1;
        const int half16    = sub8 & 1;
        const int qh_idx    = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int x_blk_lo  = (n_half << 2) + is_hi32;

        const uint4 ql_v = load_u4_nt<NonTemporal>(bp + 16 * sub8);
        const uint4 qh_v = load_u4_nt<NonTemporal>(bp + 128 + 16 * qh_idx);
        const auto* sc_b = reinterpret_cast<const int8_t*>(bp + 192);
        const float s_lo = static_cast<float>(sc_b[sc_lo_idx]);
        const float s_hi = static_cast<float>(sc_b[sc_lo_idx + 4]);
        const float d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp + 208));

        const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
        const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
        int32_t qlo[4], qhi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
            qlo[i] = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
            qhi[i] = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
        }

#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1* x_b = x_q8 + static_cast<size_t>(tok_ids[t]) * num_blk32 + sb * 8 + x_blk_lo;
            const BlockQ8_1& xb_lo = x_b[0];
            const BlockQ8_1& xb_hi = x_b[2];
            const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
            const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
            const int32_t sumi_lo = dp4a_u4(qlo[0], qlo[1], qlo[2], qlo[3], u_lo, 0);
            const int32_t sumi_hi = dp4a_u4(qhi[0], qhi[1], qhi[2], qhi[3], u_hi, 0);
            acc[t] += d * __builtin_fmaf(fp16_bits_to_f32(xb_lo.d) * s_lo, static_cast<float>(sumi_lo),
                                         (fp16_bits_to_f32(xb_hi.d) * s_hi) * static_cast<float>(sumi_hi));
        }
    } else if constexpr (Type == GgmlType::Q8_0) {
        const uint8_t* bp_blk = bp + static_cast<size_t>(sub8) * sizeof(BlockQ8_0);
        const float d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp_blk));
        const uint4 a0 = load_u4_nt<NonTemporal>(bp_blk + 2);
        const uint4 a1 = load_u4_nt<NonTemporal>(bp_blk + 18);
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1& xb = x_q8[static_cast<size_t>(tok_ids[t]) * num_blk32 + blk_off];
            int32_t sumi = dp4a_u4(static_cast<int32_t>(a0.x), static_cast<int32_t>(a0.y),
                                   static_cast<int32_t>(a0.z), static_cast<int32_t>(a0.w), load_u4(xb.qs), 0);
            sumi = dp4a_u4(static_cast<int32_t>(a1.x), static_cast<int32_t>(a1.y),
                           static_cast<int32_t>(a1.z), static_cast<int32_t>(a1.w), load_u4(xb.qs + 16), sumi);
            acc[t] = __builtin_fmaf(d * fp16_bits_to_f32(xb.d), static_cast<float>(sumi), acc[t]);
        }
    } else if constexpr (Type == GgmlType::IQ4_NL) {
        const uint8_t* bp_blk = bp + static_cast<size_t>(sub8) * ggml_block_bytes(GgmlType::IQ4_NL);
        const float d = fp16_bits_to_f32(load_u16_nt<NonTemporal>(bp_blk));
        const uint4 qv = load_u4_nt<NonTemporal>(bp_blk + 2);
        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int blk_off = sb * 8 + sub8;
#pragma unroll
        for (int t = 0; t < TTile; ++t) {
            if constexpr (DynT) { if (t >= active_t) break; }
            const BlockQ8_1& xb = x_q8[static_cast<size_t>(tok_ids[t]) * num_blk32 + blk_off];
            int32_t sumi = dp4a_u4(v0.x, v1.x, v2.x, v3.x, load_u4(xb.qs), 0);
            sumi = dp4a_u4(v0.y, v1.y, v2.y, v3.y, load_u4(xb.qs + 16), sumi);
            acc[t] = __builtin_fmaf(d * fp16_bits_to_f32(xb.d), static_cast<float>(sumi), acc[t]);
        }
    }
}

// Zero-LDS, zero-barrier batched verify Gate+Up+SiLU for IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL/IQ3_XXS/IQ3_S.
// Eliminates 5 KiB x_lds + 4 barriers per tile, uses MaxTile=4 (low-VGPR, high wave occupancy) for B<=16
// and MaxTile=8 for B>16 to avoid hot-expert weight reloads, and runs the exact B=1 register-cached fast
// path when t_cur == 1 (75-100% of B=2..8 experts!).
template <GgmlType Type, int MaxTile = 4>
__global__ __launch_bounds__(128)
void k_moe_verify_gate_up_silu_direct(const uint8_t* __restrict__ w_gate,
                                      const uint8_t* __restrict__ w_up,
                                      const BlockQ8_1* __restrict__ x_q8,
                                      const int32_t* __restrict__ expert_offsets,
                                      const int32_t* __restrict__ bucket_token_ids,
                                      const int32_t* __restrict__ active_experts,
                                      const int32_t* __restrict__ d_num_active,
                                      const void* __restrict__ lut_global,
                                      float* __restrict__ bucket_inter_f32,
                                      int d_ff, int d_model) {
    constexpr int kChunk256Bytes = (ggml_block_elements(Type) == 32)
        ? (8 * ggml_block_bytes(Type)) : ggml_block_bytes(Type);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;  // 0..3 (4 rows/CTA -> 128 CTAs/expert = 512 waves/expert!)
    const int lane   = tid & 31;
    const int sb_off = lane >> 3; // 0..3
    const int sub8   = lane & 7;  // 0..7
    const int row    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= d_ff) return;

    const int num_blk32 = d_model >> 5;
    const int num_sb    = d_model >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * kChunk256Bytes;
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_row = w_gate + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;
    const uint8_t* wu_row = w_up   + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride;

    for (int s_base = s_begin; s_base < s_end; s_base += MaxTile) {
        const int t_cur = min(MaxTile, s_end - s_base);
        if (t_cur == 1) {
            // Exact B=1 register-cached fast path: loads x_q8 ONCE across BOTH wg_row and wu_row!
            const int tok0 = bucket_token_ids[s_base];
            const BlockQ8_1* x_b = x_q8 + static_cast<size_t>(tok0) * num_blk32;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                const size_t off = static_cast<size_t>(sb) * kChunk256Bytes;
                if constexpr (kIsIqSb256Type<Type>) {
                    const RegQ8_1 xr = load_reg_q8_1(x_b[sb * 8 + sub8]);
                    acc_g += dot_sb256_iq_reg<Type, true>(wg_row + off, xr, lut_lds, sub8);
                    acc_u += dot_sb256_iq_reg<Type, true>(wu_row + off, xr, lut_lds, sub8);
                } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                    const int g = sub8 >> 1;
                    const int half = sub8 & 1;
                    const BlockQ8_1& xb0 = x_b[sb * 8 + 2 * g + 0];
                    const BlockQ8_1& xb1 = x_b[sb * 8 + 2 * g + 1];
                    const uint4 u0 = load_u4(xb0.qs + half * 16);
                    const uint4 u1 = load_u4(xb1.qs + half * 16);
                    const float d0 = fp16_bits_to_f32(xb0.d);
                    const float s0 = (half == 0) ? fp16_bits_to_f32(xb0.s) : 0.0f;
                    const float d1 = fp16_bits_to_f32(xb1.d);
                    const float s1 = (half == 0) ? fp16_bits_to_f32(xb1.s) : 0.0f;
                    acc_g += dot_q45k_reg<Type, true>(wg_row + off, u0, u1, d0, s0, d1, s1, sub8);
                    acc_u += dot_q45k_reg<Type, true>(wu_row + off, u0, u1, d0, s0, d1, s1, sub8);
                } else if constexpr (Type == GgmlType::Q6_K) {
                    const int n_half    = sub8 >> 2;
                    const int is_hi32   = (sub8 >> 1) & 1;
                    const int half16    = sub8 & 1;
                    const int qh_idx    = (n_half << 1) | half16;
                    const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
                    const int x_blk_lo  = (n_half << 2) + is_hi32;
                    const BlockQ8_1& xb_lo = x_b[sb * 8 + x_blk_lo + 0];
                    const BlockQ8_1& xb_hi = x_b[sb * 8 + x_blk_lo + 2];
                    const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                    const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                    const float d_lo = fp16_bits_to_f32(xb_lo.d);
                    const float d_hi = fp16_bits_to_f32(xb_hi.d);
                    auto eval_q6k = [&](const uint8_t* bp) -> float {
                        const uint4 ql_v = load_u4_nt<true>(bp + 16 * sub8);
                        const uint4 qh_v = load_u4_nt<true>(bp + 128 + 16 * qh_idx);
                        const auto* sc_b = reinterpret_cast<const int8_t*>(bp + 192);
                        const float s_lo = static_cast<float>(sc_b[sc_lo_idx]);
                        const float s_hi = static_cast<float>(sc_b[sc_lo_idx + 4]);
                        const float d = fp16_bits_to_f32(load_u16_nt<true>(bp + 208));
                        const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
                        const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
                        int32_t qlo[4], qhi[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
                            qlo[i] = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
                            qhi[i] = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
                        }
                        const int32_t sumi_lo = dp4a_u4(qlo[0], qlo[1], qlo[2], qlo[3], u_lo, 0);
                        const int32_t sumi_hi = dp4a_u4(qhi[0], qhi[1], qhi[2], qhi[3], u_hi, 0);
                        return d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                                                  (d_hi * s_hi) * static_cast<float>(sumi_hi));
                    };
                    acc_g += eval_q6k(wg_row + off);
                    acc_u += eval_q6k(wu_row + off);
                } else if constexpr (Type == GgmlType::Q8_0) {
                    const BlockQ8_1& xb = x_b[sb * 8 + sub8];
                    const uint4 q0 = load_u4(xb.qs);
                    const uint4 q1 = load_u4(xb.qs + 16);
                    const float xd = fp16_bits_to_f32(xb.d);
                    auto eval_q8 = [&](const uint8_t* bp_blk) -> float {
                        const float d = fp16_bits_to_f32(load_u16_nt<true>(bp_blk));
                        const uint4 a0 = load_u4_nt<true>(bp_blk + 2);
                        const uint4 a1 = load_u4_nt<true>(bp_blk + 18);
                        int32_t sumi = dp4a_u4(static_cast<int32_t>(a0.x), static_cast<int32_t>(a0.y),
                                               static_cast<int32_t>(a0.z), static_cast<int32_t>(a0.w), q0, 0);
                        sumi = dp4a_u4(static_cast<int32_t>(a1.x), static_cast<int32_t>(a1.y),
                                       static_cast<int32_t>(a1.z), static_cast<int32_t>(a1.w), q1, sumi);
                        return (d * xd) * static_cast<float>(sumi);
                    };
                    acc_g += eval_q8(wg_row + off + static_cast<size_t>(sub8) * sizeof(BlockQ8_0));
                    acc_u += eval_q8(wu_row + off + static_cast<size_t>(sub8) * sizeof(BlockQ8_0));
                } else if constexpr (Type == GgmlType::IQ4_NL) {
                    const BlockQ8_1& xb = x_b[sb * 8 + sub8];
                    const uint4 q0 = load_u4(xb.qs);
                    const uint4 q1 = load_u4(xb.qs + 16);
                    const float xd = fp16_bits_to_f32(xb.d);
                    auto eval_iq4nl = [&](const uint8_t* bp_blk) -> float {
                        const float d = fp16_bits_to_f32(load_u16_nt<true>(bp_blk));
                        const uint4 qv = load_u4_nt<true>(bp_blk + 2);
                        const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                        const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                        const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                        const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                        int32_t sumi = dp4a_u4(v0.x, v1.x, v2.x, v3.x, q0, 0);
                        sumi = dp4a_u4(v0.y, v1.y, v2.y, v3.y, q1, sumi);
                        return (d * xd) * static_cast<float>(sumi);
                    };
                    acc_g += eval_iq4nl(wg_row + off + static_cast<size_t>(sub8) * ggml_block_bytes(GgmlType::IQ4_NL));
                    acc_u += eval_iq4nl(wu_row + off + static_cast<size_t>(sub8) * ggml_block_bytes(GgmlType::IQ4_NL));
                }
            }
            const float g = subwarp_reduce_sum<32>(acc_g);
            const float u = subwarp_reduce_sum<32>(acc_u);
            if (lane == 0) {
                bucket_inter_f32[static_cast<size_t>(s_base) * d_ff + row] = silu_f32(g) * u;
            }
        } else if (t_cur == 2) {
            const int32_t tids[2] = {bucket_token_ids[s_base], bucket_token_ids[s_base + 1]};
            float acc_g[2] = {0.0f, 0.0f}, acc_u[2] = {0.0f, 0.0f};
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                const size_t off = static_cast<size_t>(sb) * kChunk256Bytes;
                dot_sb256_direct_tokens<Type, 2, false, true>(wg_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_g, 2);
                dot_sb256_direct_tokens<Type, 2, false, true>(wu_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_u, 2);
            }
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const float g = subwarp_reduce_sum<32>(acc_g[t]);
                const float u = subwarp_reduce_sum<32>(acc_u[t]);
                if (lane == 0) {
                    bucket_inter_f32[static_cast<size_t>(s_base + t) * d_ff + row] = silu_f32(g) * u;
                }
            }
        } else if (MaxTile == 4 || t_cur <= 4) {
            int32_t tids[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) tids[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
            float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = sb_off; sb < num_sb; sb += 4) {
                const size_t off = static_cast<size_t>(sb) * kChunk256Bytes;
                dot_sb256_direct_tokens<Type, 4, true, true>(wg_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_g, t_cur);
                dot_sb256_direct_tokens<Type, 4, true, true>(wu_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_u, t_cur);
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t >= t_cur) break;
                const float g = subwarp_reduce_sum<32>(acc_g[t]);
                const float u = subwarp_reduce_sum<32>(acc_u[t]);
                if (lane == 0) {
                    bucket_inter_f32[static_cast<size_t>(s_base + t) * d_ff + row] = silu_f32(g) * u;
                }
            }
        } else {
            if constexpr (MaxTile > 4) {
                int32_t tids[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) tids[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
                float acc_g[8], acc_u[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }
                for (int sb = sb_off; sb < num_sb; sb += 4) {
                    const size_t off = static_cast<size_t>(sb) * kChunk256Bytes;
                    dot_sb256_direct_tokens<Type, 8, true, true>(wg_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_g, t_cur);
                    dot_sb256_direct_tokens<Type, 8, true, true>(wu_row + off, x_q8, tids, lut_lds, num_blk32, sb, sub8, acc_u, t_cur);
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t >= t_cur) break;
                    const float g = subwarp_reduce_sum<32>(acc_g[t]);
                    const float u = subwarp_reduce_sum<32>(acc_u[t]);
                    if (lane == 0) {
                        bucket_inter_f32[static_cast<size_t>(s_base + t) * d_ff + row] = silu_f32(g) * u;
                    }
                }
            }
        }
    }
}

// Compact active-expert low-batch (B<=32) verify Gate + Up + SiLU fallback for other dtypes.
template <GgmlType Type>
__global__ __launch_bounds__(256)
void k_moe_verify_gate_up_silu(const uint8_t* __restrict__ w_gate,
                               const uint8_t* __restrict__ w_up,
                               const BlockQ8_1* __restrict__ x_q8,
                               const int32_t* __restrict__ expert_offsets,
                               const int32_t* __restrict__ bucket_token_ids,
                               const int32_t* __restrict__ active_experts,
                               const int32_t* __restrict__ d_num_active,
                               const void* __restrict__ lut_global,
                               float* __restrict__ bucket_inter_f32,
                               int d_ff, int d_model) {
    constexpr int kTTile = 4;
    constexpr bool kUseNt = (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S || Type == GgmlType::IQ4_XS);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ SharedXTileSoA<kTTile> x_lds[4]; // 4 super-blocks = 5,120 B LDS
    __shared__ int32_t tok_ids_lds[kTTile];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5;  // 0..7 (8 rows/CTA, max wave occupancy!)
    const int lane   = tid & 31;  // 0..31 (4 super-blocks x 8 lanes/sb!)
    const int sb_off = lane >> 3; // 0..3
    const int sub8   = lane & 7;  // 0..7
    const int row    = static_cast<int>(blockIdx.x) * 8 + wave;

    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_row = (row < d_ff) ? (w_gate + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride) : nullptr;
    const uint8_t* wu_row = (row < d_ff) ? (w_up   + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(row) * row_stride) : nullptr;

    // All 256 threads load 4 super-blocks x 4 tokens x 8 blocks = 128 blocks (2 threads/block = 1 uint4/thread!)
    const int ld_idx  = tid >> 1;          // 0..127
    const int ld_half = tid & 1;           // 0 or 1
    const int ld_s    = ld_idx >> 5;       // 0..3
    const int ld_t    = (ld_idx >> 3) & 3; // 0..3
    const int ld_b    = ld_idx & 7;        // 0..7

    for (int s_base = s_begin; s_base < s_end; s_base += kTTile) {
        const int t_cur = min(kTTile, s_end - s_base);
        if (tid < kTTile) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
        }
        __syncthreads();

        float acc_g[kTTile], acc_u[kTTile];
#pragma unroll
        for (int t = 0; t < kTTile; ++t) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }

        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += 32) {
            const int bi = b32_0 + ld_s * 8 + ld_b;
            if (ld_t < t_cur && bi < num_blk32) {
                const BlockQ8_1& src = x_q8[static_cast<size_t>(tok_ids_lds[ld_t]) * num_blk32 + bi];
                const uint4 qv = load_u4(src.qs + ld_half * 16);
                if (ld_half == 0) {
                    x_lds[ld_s].q0[ld_t][ld_b] = qv;
                    x_lds[ld_s].ds[ld_t][ld_b] = make_float2(fp16_bits_to_f32(src.d), fp16_bits_to_f32(src.s));
                } else {
                    x_lds[ld_s].q1[ld_t][ld_b] = qv;
                }
            }
            __syncthreads();

            const int sb_b32 = b32_0 + sb_off * 8;
            if (wg_row != nullptr && sb_b32 < num_blk32) {
                dot_chunk256_tile<Type, kTTile, true, kUseNt>(
                    wg_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                    lut_lds, sb_b32, num_blk32, sub8, acc_g, t_cur);
                dot_chunk256_tile<Type, kTTile, true, kUseNt>(
                    wu_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                    lut_lds, sb_b32, num_blk32, sub8, acc_u, t_cur);
            }
            if (b32_0 + 32 < num_blk32) __syncthreads();
        }

#pragma unroll
        for (int t = 0; t < kTTile; ++t) {
            if (t >= t_cur) break;
            const float g = subwarp_reduce_sum<32>(acc_g[t]);
            const float u = subwarp_reduce_sum<32>(acc_u[t]);
            if (lane == 0 && row < d_ff) {
                bucket_inter_f32[static_cast<size_t>(s_base + t) * d_ff + row] = silu_f32(g) * u;
            }
        }
        if (s_base + kTTile < s_end) __syncthreads();
    }
}

// Hardware FP32 global atomic add helper (single GL2C global_atomic_add_f32 on gfx1100 & gfx1201).
__device__ __forceinline__ void fast_atomic_add_f32(float* addr, float val) {
#if defined(__HIP_PLATFORM_AMD__)
    unsafeAtomicAdd(addr, val);
#else
    atomicAdd(addr, val);
#endif
}

// HIP-Graph-safe vectorized float4 zero kernel for standalone quant_moe_verify_down_gather_f32(..., zero_out=true).
__global__ __launch_bounds__(256)
void k_zero_f32_vec4(float* __restrict__ ptr, size_t n_floats) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if ((n_floats & 3u) == 0u && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const size_t n4 = n_floats >> 2;
        if (tid < n4) {
            reinterpret_cast<float4*>(ptr)[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else if (tid < n_floats) {
        ptr[tid] = 0.0f;
    }
}

// Quantize one 32-float block across 8 consecutive lanes (q_sub8 in 0..7) into SharedXTileSoA with FP32 (d, s).
// Bit-exact with B=1 PREQ=0 k_moe_down_wsum_par8!
template <int XCap>
__device__ __forceinline__ void quant_f32_blk32_to_lds(const float* __restrict__ blk_ptr,
                                                       int q_sub8,
                                                       SharedXTileSoA<XCap>& dst,
                                                       int qt, int q_b) {
    float4 fv;
    __builtin_memcpy(&fv, blk_ptr + q_sub8 * 4, sizeof(float4));
    float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = __float2int_rn(fv.x * id);
    const int q1 = __float2int_rn(fv.y * id);
    const int q2 = __float2int_rn(fv.z * id);
    const int q3 = __float2int_rn(fv.w * id);
    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    if (q_sub8 < 4) reinterpret_cast<uint32_t*>(&dst.q0[qt][q_b])[q_sub8] = packed;
    else            reinterpret_cast<uint32_t*>(&dst.q1[qt][q_b])[q_sub8 - 4] = packed;
    int sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (q_sub8 == 0) dst.ds[qt][q_b] = make_float2(d, d * static_cast<float>(sum_q));
}

// Specialized low-VGPR d_ff==512 compact active-expert verify Down Projection (optional fused weighted scatter-add).
// - Uses kRowsPerSub=4 (64 rows/CTA -> 32 CTAs/expert), halving redundant bucket_inter_f32 quantization.
// - Separates MaxTile=4 (2.5 KiB LDS, <=96 VGPR target, B<=16) from MaxTile=8 (5 KiB LDS, B>16).
// - Register-caches t_cur==1 input across all 4 rows for IQ4_XS/IQ3_XXS/IQ3_S/Q4_K/Q5_K (zero LDS reads in inner loop!).
// - Strict MALL Non-Temporal (NonTemporal=true) weight loads protect the 96 MiB Infinity Cache.
// - When FusedGather==true, accumulates wt*v directly into out[tok * d_model + row] via L2 FP32 atomics,
//   eliminating the [B*top_k, d_model] bucket_out DRAM round-trip and separate moe_gather_weighted_sum launch.
template <GgmlType Type, int MaxTile, bool FusedGather>
__global__ __launch_bounds__(256)
void k_moe_verify_down_f32_512(const uint8_t* __restrict__ w_down,
                               const float* __restrict__ bucket_inter_f32,
                               const int32_t* __restrict__ expert_offsets,
                               const int32_t* __restrict__ bucket_token_ids,
                               const float* __restrict__ bucket_weights,
                               const int32_t* __restrict__ active_experts,
                               const int32_t* __restrict__ d_num_active,
                               const void* __restrict__ lut_global,
                               float* __restrict__ out,
                               int d_model) {
    constexpr int kRowsPerSub = 4; // 64 rows/CTA -> 32 CTAs/expert (halves redundant quant vs 64 CTAs/expert!)
    constexpr size_t kChunk256Bytes = (ggml_block_elements(Type) == 32)
        ? (8 * ggml_block_bytes(Type)) : ggml_block_bytes(Type);
    constexpr size_t kRowStride = 2u * kChunk256Bytes; // d_ff == 512 == 2 * 256
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    if constexpr (!FusedGather) {
        (void)bucket_token_ids;
        (void)bucket_weights;
    }

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ SharedXTileSoA<MaxTile> x_lds[2];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid       = static_cast<int>(threadIdx.x);
    const int row_local = tid >> 4;   // 0..15 (16 subwarps/CTA, 16 lanes/row matching B=1!)
    const int sub16     = tid & 15;   // 0..15
    const int sb_off    = sub16 >> 3; // 0 or 1
    const int sub8      = sub16 & 7;  // 0..7
    const int base_row  = static_cast<int>(blockIdx.x) * (16 * kRowsPerSub) + row_local;

    const size_t exp_stride = static_cast<size_t>(d_model) * kRowStride;
    const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;

    const int q_blk  = tid >> 3;   // 0..31
    const int q_t4   = q_blk >> 3; // 0..3
    const int q_b    = q_blk & 7;  // 0..7
    const int q_sub8 = tid & 7;    // 0..7

    for (int s_base = s_begin; s_base < s_end; s_base += MaxTile) {
        const int t_cur = min(MaxTile, s_end - s_base);

        if (t_cur == 1) {
            // 1-step parallel quant of BOTH sb=0 and sb=1 (threads 0..127 -> 1 float4/thread!).
            if (tid < 128) {
                const int sb = q_blk >> 3; // 0 or 1
                quant_f32_blk32_to_lds(
                    bucket_inter_f32 + static_cast<size_t>(s_base) * 512u + q_blk * 32,
                    q_sub8, x_lds[sb], 0, q_b);
            }
            __syncthreads();

            int32_t tok0 = 0;
            float wt0 = 1.0f;
            if constexpr (FusedGather) {
                tok0 = bucket_token_ids[s_base];
                wt0 = bucket_weights[s_base];
            }

            if constexpr (kIsIqSb256Type<Type>) {
                const float2 ds = x_lds[sb_off].ds[0][sub8];
                const RegQ8_1 xr{x_lds[sb_off].q0[0][sub8], x_lds[sb_off].q1[0][sub8], ds.x, ds.y};
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    const uint8_t* bp = w_exp + static_cast<size_t>(row) * kRowStride +
                                        static_cast<size_t>(sb_off) * kChunk256Bytes;
                    const float a = dot_sb256_iq_reg<Type, true>(bp, xr, lut_lds, sub8);
                    const float v = subwarp_reduce_sum<16>(a);
                    if (sub16 == 0) {
                        if constexpr (FusedGather) {
                            fast_atomic_add_f32(out + static_cast<size_t>(tok0) * d_model + row, wt0 * v);
                        } else {
                            out[static_cast<size_t>(s_base) * d_model + row] = v;
                        }
                    }
                }
            } else if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
                const int g = sub8 >> 1;
                const int half = sub8 & 1;
                const uint4 u0 = (half == 0) ? x_lds[sb_off].q0[0][2 * g + 0] : x_lds[sb_off].q1[0][2 * g + 0];
                const uint4 u1 = (half == 0) ? x_lds[sb_off].q0[0][2 * g + 1] : x_lds[sb_off].q1[0][2 * g + 1];
                const float2 ds0 = x_lds[sb_off].ds[0][2 * g + 0];
                const float2 ds1 = x_lds[sb_off].ds[0][2 * g + 1];
                const float s0 = (half == 0) ? ds0.y : 0.0f;
                const float s1 = (half == 0) ? ds1.y : 0.0f;
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    const uint8_t* bp = w_exp + static_cast<size_t>(row) * kRowStride +
                                        static_cast<size_t>(sb_off) * kChunk256Bytes;
                    const float a = dot_q45k_reg<Type, true>(bp, u0, u1, ds0.x, s0, ds1.x, s1, sub8);
                    const float v = subwarp_reduce_sum<16>(a);
                    if (sub16 == 0) {
                        if constexpr (FusedGather) {
                            fast_atomic_add_f32(out + static_cast<size_t>(tok0) * d_model + row, wt0 * v);
                        } else {
                            out[static_cast<size_t>(s_base) * d_model + row] = v;
                        }
                    }
                }
            } else {
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    const uint8_t* wd_row = w_exp + static_cast<size_t>(row) * kRowStride;
                    float acc[1] = {0.0f};
                    dot_chunk256_tile<Type, 1, false, true, MaxTile>(
                        wd_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                        lut_lds, sb_off * 8, 16, sub8, acc, 1);
                    const float v = subwarp_reduce_sum<16>(acc[0]);
                    if (sub16 == 0) {
                        if constexpr (FusedGather) {
                            fast_atomic_add_f32(out + static_cast<size_t>(tok0) * d_model + row, wt0 * v);
                        } else {
                            out[static_cast<size_t>(s_base) * d_model + row] = v;
                        }
                    }
                }
            }
        } else if (t_cur == 2) {
            // 1-step parallel quant of BOTH tokens (qt=0..1) and BOTH superblocks (sb=0..1) across all 256 threads!
            const int sb = tid >> 7;        // 0 or 1
            const int qt = (tid >> 6) & 1;  // 0 or 1
            quant_f32_blk32_to_lds(
                bucket_inter_f32 + static_cast<size_t>(s_base + qt) * 512u + (sb * 8 + q_b) * 32,
                q_sub8, x_lds[sb], qt, q_b);
            __syncthreads();

            int32_t tok[2] = {0, 0};
            float wt[2] = {1.0f, 1.0f};
            if constexpr (FusedGather) {
                tok[0] = bucket_token_ids[s_base + 0];
                tok[1] = bucket_token_ids[s_base + 1];
                wt[0] = bucket_weights[s_base + 0];
                wt[1] = bucket_weights[s_base + 1];
            }
#pragma nounroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r * 16;
                if (row >= d_model) break;
                const uint8_t* wd_row = w_exp + static_cast<size_t>(row) * kRowStride;
                float acc[2] = {0.0f, 0.0f};
                dot_chunk256_tile<Type, 2, false, true, MaxTile>(
                    wd_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                    lut_lds, sb_off * 8, 16, sub8, acc, 2);
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const float v = subwarp_reduce_sum<16>(acc[t]);
                    if (sub16 == 0) {
                        if constexpr (FusedGather) {
                            fast_atomic_add_f32(out + static_cast<size_t>(tok[t]) * d_model + row, wt[t] * v);
                        } else {
                            out[static_cast<size_t>(s_base + t) * d_model + row] = v;
                        }
                    }
                }
            }
        } else if (MaxTile == 4 || t_cur <= 4) {
            if (q_t4 < t_cur) {
#pragma unroll
                for (int sb = 0; sb < 2; ++sb) {
                    quant_f32_blk32_to_lds(
                        bucket_inter_f32 + static_cast<size_t>(s_base + q_t4) * 512u + (sb * 8 + q_b) * 32,
                        q_sub8, x_lds[sb], q_t4, q_b);
                }
            }
            __syncthreads();

            int32_t tok[4];
            float wt[4];
            if constexpr (FusedGather) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    tok[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
                    wt[t]  = (t < t_cur) ? bucket_weights[s_base + t] : 0.0f;
                }
            }
#pragma nounroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r * 16;
                if (row >= d_model) break;
                const uint8_t* wd_row = w_exp + static_cast<size_t>(row) * kRowStride;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                dot_chunk256_tile<Type, 4, true, true, MaxTile>(
                    wd_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                    lut_lds, sb_off * 8, 16, sub8, acc, t_cur);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t >= t_cur) break;
                    const float v = subwarp_reduce_sum<16>(acc[t]);
                    if (sub16 == 0) {
                        if constexpr (FusedGather) {
                            fast_atomic_add_f32(out + static_cast<size_t>(tok[t]) * d_model + row, wt[t] * v);
                        } else {
                            out[static_cast<size_t>(s_base + t) * d_model + row] = v;
                        }
                    }
                }
            }
        } else {
            if constexpr (MaxTile > 4) {
                for (int t_half = 0; t_half < t_cur; t_half += 4) {
                    const int qt = t_half + q_t4;
                    if (qt < t_cur) {
#pragma unroll
                        for (int sb = 0; sb < 2; ++sb) {
                            quant_f32_blk32_to_lds(
                                bucket_inter_f32 + static_cast<size_t>(s_base + qt) * 512u + (sb * 8 + q_b) * 32,
                                q_sub8, x_lds[sb], qt, q_b);
                        }
                    }
                }
                __syncthreads();

                int32_t tok[MaxTile];
                float wt[MaxTile];
                if constexpr (FusedGather) {
#pragma unroll
                    for (int t = 0; t < MaxTile; ++t) {
                        tok[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
                        wt[t]  = (t < t_cur) ? bucket_weights[s_base + t] : 0.0f;
                    }
                }
#pragma nounroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row >= d_model) break;
                    const uint8_t* wd_row = w_exp + static_cast<size_t>(row) * kRowStride;
                    float acc[MaxTile];
#pragma unroll
                    for (int t = 0; t < MaxTile; ++t) acc[t] = 0.0f;
                    dot_chunk256_tile<Type, MaxTile, true, true, MaxTile>(
                        wd_row, x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                        lut_lds, sb_off * 8, 16, sub8, acc, t_cur);
#pragma unroll
                    for (int t = 0; t < MaxTile; ++t) {
                        if (t >= t_cur) break;
                        const float v = subwarp_reduce_sum<16>(acc[t]);
                        if (sub16 == 0) {
                            if constexpr (FusedGather) {
                                fast_atomic_add_f32(out + static_cast<size_t>(tok[t]) * d_model + row, wt[t] * v);
                            } else {
                                out[static_cast<size_t>(s_base + t) * d_model + row] = v;
                            }
                        }
                    }
                }
            }
        }
        if (s_base + MaxTile < s_end) __syncthreads();
    }
}

// General fallback verify Down Projection for arbitrary d_ff != 512 or remaining GgmlTypes (kTTile=4, low VGPR).
template <GgmlType Type, bool FusedGather>
__global__ __launch_bounds__(256)
void k_moe_verify_down_f32(const uint8_t* __restrict__ w_down,
                           const float* __restrict__ bucket_inter_f32,
                           const int32_t* __restrict__ expert_offsets,
                           const int32_t* __restrict__ bucket_token_ids,
                           const float* __restrict__ bucket_weights,
                           const int32_t* __restrict__ active_experts,
                           const int32_t* __restrict__ d_num_active,
                           const void* __restrict__ lut_global,
                           float* __restrict__ out,
                           int d_model, int d_ff) {
    constexpr int kTTile = 4;
    constexpr int kRowsPerSub = 2; // 32 rows/CTA
    constexpr bool kUseNt = (Type == GgmlType::IQ3_XXS || Type == GgmlType::IQ3_S ||
                             Type == GgmlType::IQ4_XS  || Type == GgmlType::IQ4_NL ||
                             Type == GgmlType::Q4_K    || Type == GgmlType::Q5_K   ||
                             Type == GgmlType::Q6_K    || Type == GgmlType::Q8_0);
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    if constexpr (!FusedGather) {
        (void)bucket_token_ids;
        (void)bucket_weights;
    }

    const int act_idx = static_cast<int>(blockIdx.y);
    if (act_idx >= d_num_active[0]) return;
    const int e = active_experts[act_idx];
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    __shared__ SharedXTileSoA<kTTile> x_lds[2]; // 2,560 B LDS

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid       = static_cast<int>(threadIdx.x);
    const int row_local = tid >> 4;   // 0..15
    const int sub16     = tid & 15;   // 0..15
    const int sb_off    = sub16 >> 3; // 0 or 1
    const int sub8      = sub16 & 7;  // 0..7
    const int base_row  = static_cast<int>(blockIdx.x) * (16 * kRowsPerSub) + row_local;

    const int num_blk32 = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;
    const uint8_t* w_exp = w_down + static_cast<size_t>(e) * exp_stride;

    const int q_blk  = tid >> 3;   // 0..31
    const int q_t4   = q_blk >> 3; // 0..3
    const int q_b    = q_blk & 7;  // 0..7
    const int q_sub8 = tid & 7;    // 0..7

    for (int s_base = s_begin; s_base < s_end; s_base += kTTile) {
        const int t_cur = min(kTTile, s_end - s_base);

        float acc[kRowsPerSub][kTTile];
#pragma unroll
        for (int r = 0; r < kRowsPerSub; ++r) {
#pragma unroll
            for (int t = 0; t < kTTile; ++t) acc[r][t] = 0.0f;
        }

        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += 16) {
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int bi = b32_0 + sb * 8 + q_b;
                if (q_t4 < t_cur && bi < num_blk32) {
                    quant_f32_blk32_to_lds(
                        bucket_inter_f32 + static_cast<size_t>(s_base + q_t4) * d_ff + bi * 32,
                        q_sub8, x_lds[sb], q_t4, q_b);
                } else {
                    if (q_sub8 < 4) reinterpret_cast<uint32_t*>(&x_lds[sb].q0[q_t4][q_b])[q_sub8] = 0u;
                    else            reinterpret_cast<uint32_t*>(&x_lds[sb].q1[q_t4][q_b])[q_sub8 - 4] = 0u;
                    if (q_sub8 == 0) x_lds[sb].ds[q_t4][q_b] = make_float2(0.0f, 0.0f);
                }
            }
            __syncthreads();

            const int sb_b32 = b32_0 + sb_off * 8;
            if (sb_b32 < num_blk32) {
#pragma unroll
                for (int r = 0; r < kRowsPerSub; ++r) {
                    const int row = base_row + r * 16;
                    if (row < d_model) {
                        dot_chunk256_tile<Type, kTTile, true, kUseNt, kTTile>(
                            w_exp + static_cast<size_t>(row) * row_stride,
                            x_lds[sb_off].q0, x_lds[sb_off].q1, x_lds[sb_off].ds,
                            lut_lds, sb_b32, num_blk32, sub8, acc[r], t_cur);
                    }
                }
            }
            if (b32_0 + 16 < num_blk32) __syncthreads();
        }

        int32_t tok[kTTile];
        float wt[kTTile];
        if constexpr (FusedGather) {
#pragma unroll
            for (int t = 0; t < kTTile; ++t) {
                tok[t] = (t < t_cur) ? bucket_token_ids[s_base + t] : 0;
                wt[t]  = (t < t_cur) ? bucket_weights[s_base + t] : 0.0f;
            }
        }
        for (int r = 0; r < kRowsPerSub; ++r) {
            const int row = base_row + r * 16;
            if (row >= d_model) break;
#pragma unroll
            for (int t = 0; t < kTTile; ++t) {
                if (t >= t_cur) break;
                const float v = subwarp_reduce_sum<16>(acc[r][t]);
                if (sub16 == 0) {
                    if constexpr (FusedGather) {
                        fast_atomic_add_f32(out + static_cast<size_t>(tok[t]) * d_model + row, wt[t] * v);
                    } else {
                        out[static_cast<size_t>(s_base + t) * d_model + row] = v;
                    }
                }
            }
        }
        if (s_base + kTTile < s_end) __syncthreads();
    }
}

// ============================================================================
// Tier 2 Grouped FP16 WMMA (16x16x16, RDNA3 gfx11 & RDNA4 gfx12) MoE Prefill
// Dequantizes quantized weights on-the-fly directly into bank-conflict-free
// FP16 LDS tiles (stride=72 halfs = 144B) and accumulates in FP32 via WMMA.
// ============================================================================

#if G4_DEVICE_WMMA_GFX11
using ActiveWmma = arch_gfx11::WmmaTraits;
using WmmaFloat8 = arch_gfx11::Float8;
#elif G4_DEVICE_WMMA_GFX12
using ActiveWmma = arch_gfx12::WmmaTraits;
using WmmaFloat8 = arch_gfx12::Float8;
#else
using WmmaFloat8 = float __attribute__((ext_vector_type(8)));
struct ActiveWmma {
    using Frag = int;
    __device__ __forceinline__ static int k_offset(int) { return 0; }
    __device__ __forceinline__ static int c_row(int, int) { return 0; }
    __device__ __forceinline__ static int c_col(int) { return 0; }
    __device__ __forceinline__ static Frag zero_frag() { return 0; }
    __device__ __forceinline__ static Frag load_frag(const _Float16*) { __builtin_trap(); return 0; }
    __device__ __forceinline__ static WmmaFloat8 mma(Frag, Frag, WmmaFloat8) { __builtin_trap(); return WmmaFloat8{}; }
};
#endif

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    uint32_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ uint4 pack_f16x8(float v0, float v1, float v2, float v3,
                                            float v4, float v5, float v6, float v7) {
    return make_uint4(pack_f16x2(v0, v1),
                      pack_f16x2(v2, v3),
                      pack_f16x2(v4, v5),
                      pack_f16x2(v6, v7));
}

__device__ __forceinline__ void store_f16x8_swiz(uint4* row_u4, int col_u4, int swiz,
                                                 float v0, float v1, float v2, float v3,
                                                 float v4, float v5, float v6, float v7) {
    row_u4[col_u4 ^ swiz] = pack_f16x8(v0, v1, v2, v3, v4, v5, v6, v7);
}

__device__ __forceinline__ void store_zero_f16x32_swiz(uint4* row_u4, int col_u4_base, int swiz) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    row_u4[(col_u4_base + 0) ^ swiz] = z;
    row_u4[(col_u4_base + 1) ^ swiz] = z;
    row_u4[(col_u4_base + 2) ^ swiz] = z;
    row_u4[(col_u4_base + 3) ^ swiz] = z;
}

__device__ __forceinline__ void store_u8x8_affine_swiz(uint4* row_u4, int col_u4, int swiz,
                                                       uint32_t w0, uint32_t w1,
                                                       float scale, float bias) {
    store_f16x8_swiz(row_u4, col_u4, swiz,
        __builtin_fmaf(scale, static_cast<float>(w0 & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w0 >> 8) & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w0 >> 16) & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w0 >> 24) & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>(w1 & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w1 >> 8) & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w1 >> 16) & 0xFFu), bias),
        __builtin_fmaf(scale, static_cast<float>((w1 >> 24) & 0xFFu), bias));
}

// Fast signed int8x8 -> FP16x8 via unsigned byte conversion (v_cvt_f32_ubyte0..3 + FMA):
// int8(b) == uint8(b ^ 0x80) - 128 exact for all 256 values; eliminates 8x v_bfe_i32!
__device__ __forceinline__ void store_i8x8_scaled_swiz(uint4* row_u4, int col_u4, int swiz,
                                                       int32_t w0, int32_t w1, float scale) {
    store_u8x8_affine_swiz(row_u4, col_u4, swiz,
                           static_cast<uint32_t>(w0) ^ 0x80808080u,
                           static_cast<uint32_t>(w1) ^ 0x80808080u,
                           scale, -128.0f * scale);
}

// Ultra-fast IQ grid u8x8 + 8 sign bits -> FP16x8: uses v_cvt_f32_ubyte0..3 directly on positive
// grid bytes and flips IEEE-754 FP16 sign bits via XOR (eliminates apply_signs_4bytes + v_bfe_i32!).
__device__ __forceinline__ void store_iq_u8x8_signed_swiz(uint4* row_u4, int col_u4, int swiz,
                                                          uint32_t g0, uint32_t g1,
                                                          uint32_t s8, float scale) {
    const uint32_t h0 = pack_f16x2(static_cast<float>(g0 & 0xFFu) * scale,
                                   static_cast<float>((g0 >> 8) & 0xFFu) * scale) ^
                        (((s8 & 0x01u) << 15) | ((s8 & 0x02u) << 30));
    const uint32_t h1 = pack_f16x2(static_cast<float>((g0 >> 16) & 0xFFu) * scale,
                                   static_cast<float>((g0 >> 24) & 0xFFu) * scale) ^
                        (((s8 & 0x04u) << 13) | ((s8 & 0x08u) << 28));
    const uint32_t h2 = pack_f16x2(static_cast<float>(g1 & 0xFFu) * scale,
                                   static_cast<float>((g1 >> 8) & 0xFFu) * scale) ^
                        (((s8 & 0x10u) << 11) | ((s8 & 0x20u) << 26));
    const uint32_t h3 = pack_f16x2(static_cast<float>((g1 >> 16) & 0xFFu) * scale,
                                   static_cast<float>((g1 >> 24) & 0xFFu) * scale) ^
                        (((s8 & 0x40u) << 9)  | ((s8 & 0x80u) << 24));
    row_u4[col_u4 ^ swiz] = make_uint4(h0, h1, h2, h3);
}

// Loads a 16-elem (gfx11 Half16) or 8-elem (gfx12 Half8) WMMA fragment from an XOR-swizzled
// 64-FP16 (8 uint4) LDS row with zero bank conflicts and zero row padding!
__device__ __forceinline__ ActiveWmma::Frag load_frag_swiz(const uint4* row_u4,
                                                           int ks_u4,
                                                           int lane_hi,
                                                           int swiz) {
#if G4_DEVICE_WMMA_GFX11
    (void)lane_hi;
    const uint4 lo = row_u4[(ks_u4 + 0) ^ swiz];
    const uint4 hi = row_u4[(ks_u4 + 1) ^ swiz];
    ActiveWmma::Frag f;
    __builtin_memcpy(&f, &lo, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &hi, 16);
    return f;
#elif G4_DEVICE_WMMA_GFX12
    const uint4 v = row_u4[(ks_u4 + lane_hi) ^ swiz];
    return __builtin_bit_cast(ActiveWmma::Frag, v);
#else
    (void)row_u4; (void)ks_u4; (void)lane_hi; (void)swiz;
    __builtin_trap();
    return ActiveWmma::zero_frag();
#endif
}

// Dequantizes 32 elements (half in {0, 1}) of a 64-element K-tile starting at k_base
// (multiple of 64) from one weight row into XOR-swizzled FP16 LDS dst_row_u4[0..7]. Covers all 21 types.
// Computes per-row dynamic FP16 scale w_scale_out when |w| could exceed safe FP16 range (16384.0f),
// preventing FP16 overflow to Inf/NaN on large finite F32/BF16/quantized weights with ~0 overhead
// on normal-magnitude inputs (w_scale_out == 1.0f, any_scaled untouched).
template <GgmlType Type, bool HoistPayload = true, bool SoaWeights = false>
__device__ __forceinline__ void dequant_k64_half_to_f16(const uint8_t* __restrict__ w_row,
                                                        int k_base,
                                                        int num_blk32,
                                                        int half,
                                                        int swiz,
                                                        const void* __restrict__ lut_lds,
                                                        uint4* __restrict__ dst_row_u4,
                                                        float& w_scale_out,
                                                        int& any_scaled) {
    constexpr float kSafeWMax = 16384.0f;
    const int bi = (k_base >> 5) + half;
    const int c_half = half * 4;
    if (w_row == nullptr) {
        w_scale_out = 1.0f;
        if constexpr (Type == GgmlType::Q4_K || Type == GgmlType::Q5_K) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dst_row_u4[(2 * half + 0) ^ swiz] = z;
            dst_row_u4[(2 * half + 1) ^ swiz] = z;
            dst_row_u4[(4 + 2 * half + 0) ^ swiz] = z;
            dst_row_u4[(4 + 2 * half + 1) ^ swiz] = z;
        } else {
            store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
        }
        return;
    }

    auto resolve_row_scale = [&](float lmax, float& inv_ws) -> float {
        if (__any(lmax > kSafeWMax)) {
            const float rmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
            if (rmax > kSafeWMax) {
                // Exact power-of-two scale: rmax / ws in [16384, 32768), inv_ws = 1/ws via 1 integer sub (0 divisions!).
                const uint32_t ws_bits = (__float_as_uint(rmax) & 0x7F800000u) - (14u << 23);
                inv_ws = __uint_as_float(0x7F000000u - ws_bits);
                any_scaled = 1;
                return __uint_as_float(ws_bits);
            }
        }
        inv_ws = 1.0f;
        return 1.0f;
    };

    const bool valid = (bi < num_blk32);

    if constexpr (Type == GgmlType::F32) {
        const float* p = reinterpret_cast<const float*>(w_row) + static_cast<size_t>(bi) * 32;
        float lmax = 0.0f;
        if (valid) {
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                float4 v0, v1;
                __builtin_memcpy(&v0, p + j * 8 + 0, sizeof(float4));
                __builtin_memcpy(&v1, p + j * 8 + 4, sizeof(float4));
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            }
        }
        float inv_ws = 1.0f;
        w_scale_out = resolve_row_scale(lmax, inv_ws);
        if (valid) {
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                float4 v0, v1;
                __builtin_memcpy(&v0, p + j * 8 + 0, sizeof(float4));
                __builtin_memcpy(&v1, p + j * 8 + 4, sizeof(float4));
                store_f16x8_swiz(dst_row_u4, c_half + j, swiz,
                    v0.x * inv_ws, v0.y * inv_ws, v0.z * inv_ws, v0.w * inv_ws,
                    v1.x * inv_ws, v1.y * inv_ws, v1.z * inv_ws, v1.w * inv_ws);
            }
        } else {
            store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
        }
    } else if constexpr (Type == GgmlType::F16) {
        w_scale_out = 1.0f;
        if (valid) {
            const uint8_t* p = w_row + static_cast<size_t>(bi) * 64;
            dst_row_u4[(c_half + 0) ^ swiz] = load_u4(p +  0);
            dst_row_u4[(c_half + 1) ^ swiz] = load_u4(p + 16);
            dst_row_u4[(c_half + 2) ^ swiz] = load_u4(p + 32);
            dst_row_u4[(c_half + 3) ^ swiz] = load_u4(p + 48);
        } else {
            store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
        }
    } else if constexpr (Type == GgmlType::BF16) {
        const uint8_t* p = w_row + static_cast<size_t>(bi) * 64;
        float lmax = 0.0f;
        if (valid) {
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                const uint4 wv = load_u4(p + j * 16);
                lmax = fmaxf(lmax, fmaxf(fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu))),
                                         fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16)))));
                lmax = fmaxf(lmax, fmaxf(fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu))),
                                         fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16)))));
                lmax = fmaxf(lmax, fmaxf(fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu))),
                                         fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16)))));
                lmax = fmaxf(lmax, fmaxf(fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu))),
                                         fabsf(bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16)))));
            }
        }
        float inv_ws = 1.0f;
        w_scale_out = resolve_row_scale(lmax, inv_ws);
        if (valid) {
#pragma nounroll
            for (int j = 0; j < 4; ++j) {
                const uint4 wv = load_u4(p + j * 16);
                store_f16x8_swiz(dst_row_u4, c_half + j, swiz,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.x & 0xFFFFu)) * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.x >> 16))      * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.y & 0xFFFFu)) * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.y >> 16))      * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.z & 0xFFFFu)) * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.z >> 16))      * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.w & 0xFFFFu)) * inv_ws,
                    bf16_bits_to_f32(static_cast<uint16_t>(wv.w >> 16))      * inv_ws);
            }
        } else {
            store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
        }
    } else if constexpr (ggml_block_elements(Type) == 32) {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const uint8_t* bp = valid ? (w_row + static_cast<size_t>(bi) * kBlkBytes) : nullptr;
        if constexpr (Type == GgmlType::Q8_0) {
            float d = valid ? fp16_bits_to_f32(load_u16(bp)) : 0.0f;
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(d), inv_ws);
            if (valid) {
                d *= inv_ws;
                const uint4 a0 = load_u4(bp + 2);
                const uint4 a1 = load_u4(bp + 18);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 0, swiz, static_cast<int32_t>(a0.x), static_cast<int32_t>(a0.y), d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 1, swiz, static_cast<int32_t>(a0.z), static_cast<int32_t>(a0.w), d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 2, swiz, static_cast<int32_t>(a1.x), static_cast<int32_t>(a1.y), d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 3, swiz, static_cast<int32_t>(a1.z), static_cast<int32_t>(a1.w), d);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ4_NL || Type == GgmlType::MXFP4) {
            float d = valid ? ((Type == GgmlType::IQ4_NL) ? fp16_bits_to_f32(load_u16(bp)) : e8m0_to_fp32_half(bp[0])) : 0.0f;
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(d), inv_ws);
            if (valid) {
                d *= inv_ws;
                const uint4 qv = load_u4(bp + ((Type == GgmlType::IQ4_NL) ? 2 : 1));
                const uint32_t p0 = (Type == GgmlType::IQ4_NL) ? kIq4nlPerm0 : kMxfp4Perm0;
                const uint32_t p1 = (Type == GgmlType::IQ4_NL) ? kIq4nlPerm1 : kMxfp4Perm1;
                const uint32_t p2 = (Type == GgmlType::IQ4_NL) ? kIq4nlPerm2 : kMxfp4Perm2;
                const uint32_t p3 = (Type == GgmlType::IQ4_NL) ? kIq4nlPerm3 : kMxfp4Perm3;
                const int2 v0 = lut16_perm_pair(qv.x, p0, p1, p2, p3);
                const int2 v1 = lut16_perm_pair(qv.y, p0, p1, p2, p3);
                const int2 v2 = lut16_perm_pair(qv.z, p0, p1, p2, p3);
                const int2 v3 = lut16_perm_pair(qv.w, p0, p1, p2, p3);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 0, swiz, v0.x, v1.x, d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 1, swiz, v2.x, v3.x, d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 2, swiz, v0.y, v1.y, d);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 3, swiz, v2.y, v3.y, d);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::Q4_0 || Type == GgmlType::Q4_1) {
            float d = valid ? fp16_bits_to_f32(load_u16(bp)) : 0.0f;
            float m = valid ? ((Type == GgmlType::Q4_0) ? (-8.0f * d) : fp16_bits_to_f32(load_u16(bp + 2))) : 0.0f;
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(16.0f * fabsf(d) + fabsf(m), inv_ws);
            if (valid) {
                d *= inv_ws; m *= inv_ws;
                const uint4 qv = load_u4(bp + ((Type == GgmlType::Q4_0) ? 2 : 4));
                store_u8x8_affine_swiz(dst_row_u4, c_half + 0, swiz, qv.x & 0x0F0F0F0Fu, qv.y & 0x0F0F0F0Fu, d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 1, swiz, qv.z & 0x0F0F0F0Fu, qv.w & 0x0F0F0F0Fu, d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 2, swiz, (qv.x >> 4) & 0x0F0F0F0Fu, (qv.y >> 4) & 0x0F0F0F0Fu, d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 3, swiz, (qv.z >> 4) & 0x0F0F0F0Fu, (qv.w >> 4) & 0x0F0F0F0Fu, d, m);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::Q5_0 || Type == GgmlType::Q5_1) {
            float d = valid ? fp16_bits_to_f32(load_u16(bp)) : 0.0f;
            float m = valid ? ((Type == GgmlType::Q5_0) ? (-16.0f * d) : fp16_bits_to_f32(load_u16(bp + 2))) : 0.0f;
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(32.0f * fabsf(d) + fabsf(m), inv_ws);
            if (valid) {
                d *= inv_ws; m *= inv_ws;
                const uint32_t qh_all = load_u32(bp + ((Type == GgmlType::Q5_1) ? 4 : 2));
                const uint4 qv = load_u4(bp + ((Type == GgmlType::Q5_1) ? 8 : 6));
                const uint32_t qs[4] = {qv.x, qv.y, qv.z, qv.w};
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int idx = 0; idx < 4; ++idx) {
                    const uint32_t vl = qs[idx];
                    const uint32_t vh = qh_all >> (4 * idx);
                    lo[idx] = (vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x00000010u) | ((vh << 11) & 0x00001000u) |
                              ((vh << 18) & 0x00100000u) | ((vh << 25) & 0x10000000u);
                    hi[idx] = ((vl >> 4) & 0x0F0F0F0Fu) | ((vh >> 12) & 0x00000010u) | ((vh >> 5) & 0x00001000u) |
                              ((vh << 2) & 0x00100000u) | ((vh << 9) & 0x10000000u);
                }
                store_u8x8_affine_swiz(dst_row_u4, c_half + 0, swiz, lo[0], lo[1], d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 1, swiz, lo[2], lo[3], d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 2, swiz, hi[0], hi[1], d, m);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 3, swiz, hi[2], hi[3], d, m);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        }
    } else {
        constexpr int kBlkBytes = ggml_block_bytes(Type);
        const int sb = k_base >> 8;
        const int g = (k_base >> 6) & 3;
        const int ib32 = (g << 1) + half; // 0..7 inside the 256-elem super-block
        const int num_sb = num_blk32 >> 3;
        const uint8_t* bp = valid ? (w_row + static_cast<size_t>(sb) * kBlkBytes) : nullptr;

        if constexpr (Type == GgmlType::IQ3_XXS) {
            const auto* grid = static_cast<const uint32_t*>(lut_lds);
            float db = 0.0f;
            uint32_t aux32 = 0u;
            uint2 q0123 = make_uint2(0u, 0u);
            if (valid) {
                float d;
                if constexpr (SoaWeights) {
                    d = fp16_bits_to_f32(load_a2_u16<false>(w_row + static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 2u));
                    aux32 = load_a4_u32<false>(w_row + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(ib32) * 4u);
                    q0123 = load_a4_u2<false>(w_row + static_cast<size_t>(sb) * 64u + static_cast<size_t>(ib32) * 8u);
                } else {
                    d = fp16_bits_to_f32(load_u16(bp));
                    aux32 = load_u32(bp + 66 + 4 * ib32);
                    q0123 = load_u2(bp + 2 + 8 * ib32);
                }
                db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(db), inv_ws);
            if (valid) {
                db *= inv_ws;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                    const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
                    store_iq_u8x8_signed_swiz(dst_row_u4, c_half + l, swiz,
                                              grid[qw & 0xFFu], grid[(qw >> 8) & 0xFFu], s8, db);
                }
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ3_S) {
            const auto* grid = static_cast<const uint32_t*>(lut_lds);
            float db = 0.0f;
            uint2 q0123 = make_uint2(0u, 0u);
            uint32_t qh = 0u, s4 = 0u;
            if (valid) {
                float d;
                uint8_t sc;
                if constexpr (SoaWeights) {
                    d = fp16_bits_to_f32(load_a2_u16<false>(w_row + static_cast<size_t>(num_sb) * 108u + static_cast<size_t>(sb) * 2u));
                    sc = w_row[static_cast<size_t>(num_sb) * 104u + static_cast<size_t>(sb) * 4u + static_cast<size_t>(ib32 >> 1)];
                    q0123 = load_a4_u2<false>(w_row + static_cast<size_t>(sb) * 64u + static_cast<size_t>(ib32) * 8u);
                    qh = w_row[static_cast<size_t>(num_sb) * 96u + static_cast<size_t>(sb) * 8u + static_cast<size_t>(ib32)];
                    s4 = load_a4_u32<false>(w_row + static_cast<size_t>(num_sb) * 64u + static_cast<size_t>(sb) * 32u + static_cast<size_t>(ib32) * 4u);
                } else {
                    d = fp16_bits_to_f32(load_u16(bp));
                    sc = bp[106 + (ib32 >> 1)];
                    q0123 = load_u2(bp + 2 + 8 * ib32);
                    qh = bp[66 + ib32];
                    s4 = load_u32(bp + 74 + 4 * ib32);
                }
                const uint32_t ls = (ib32 & 1) ? (sc >> 4) : (sc & 0x0Fu);
                db = d * static_cast<float>(1u + 2u * ls);
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(db), inv_ws);
            if (valid) {
                db *= inv_ws;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t qw = (l < 2) ? (q0123.x >> (16 * l)) : (q0123.y >> (16 * (l - 2)));
                    const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
                    const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
                    const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                    store_iq_u8x8_signed_swiz(dst_row_u4, c_half + l, swiz,
                                              grid[idx1], grid[idx2], s8, db);
                }
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ4_XS) {
            float dl = 0.0f;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                uint2 hdr;
                if constexpr (SoaWeights) {
                    hdr = load_aligned_u2<false>(reinterpret_cast<const uint2*>(w_row + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 8u));
                    if constexpr (HoistPayload) {
                        qv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(w_row + static_cast<size_t>(sb) * 128u + static_cast<size_t>(ib32) * 16u));
                    }
                } else {
                    hdr = load_u2(bp);
                    if constexpr (HoistPayload) {
                        qv = load_u4(bp + 8 + 16 * ib32);
                    }
                }
                const float d = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                const uint32_t scales_h = hdr.x >> 16;
                const uint32_t scales_l = hdr.y;
                const int ls = static_cast<int>(((scales_l >> (4 * ib32)) & 0x0Fu) |
                                                (((scales_h >> (2 * ib32)) & 3u) << 4));
                dl = d * static_cast<float>(ls - 32);
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(dl), inv_ws);
            if (valid) {
                dl *= inv_ws;
                if constexpr (!HoistPayload) {
                    if constexpr (SoaWeights) {
                        qv = load_aligned_u4<false>(reinterpret_cast<const uint4*>(w_row + static_cast<size_t>(sb) * 128u + static_cast<size_t>(ib32) * 16u));
                    } else {
                        qv = load_u4(bp + 8 + 16 * ib32);
                    }
                }
                const int2 v0 = lut16_perm_pair(qv.x, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                const int2 v1 = lut16_perm_pair(qv.y, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                const int2 v2 = lut16_perm_pair(qv.z, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                const int2 v3 = lut16_perm_pair(qv.w, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 0, swiz, v0.x, v1.x, dl);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 1, swiz, v2.x, v3.x, dl);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 2, swiz, v0.y, v1.y, dl);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 3, swiz, v2.y, v3.y, dl);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::Q4_K) {
            float d0 = 0.0f, mn0 = 0.0f, d1 = 0.0f, mn1 = 0.0f;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const uint4 hdr4 = load_u4(bp);
                if constexpr (HoistPayload) {
                    qv = load_u4(bp + 16 + 32 * g + 16 * half);
                }
                float d, dmin;
                uint32_t sc0, m0, sc1, m1;
                unpack_q4k_hdr_scales(hdr4, g, d, dmin, sc0, m0, sc1, m1);
                d0 = d * static_cast<float>(sc0);
                mn0 = -dmin * static_cast<float>(m0);
                d1 = d * static_cast<float>(sc1);
                mn1 = -dmin * static_cast<float>(m1);
            }
            const float lmax = 16.0f * fmaxf(fabsf(d0), fabsf(d1)) + fmaxf(fabsf(mn0), fabsf(mn1));
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(lmax, inv_ws);
            if (valid) {
                d0 *= inv_ws; mn0 *= inv_ws; d1 *= inv_ws; mn1 *= inv_ws;
                if constexpr (!HoistPayload) {
                    qv = load_u4(bp + 16 + 32 * g + 16 * half);
                }
                store_u8x8_affine_swiz(dst_row_u4, 2 * half + 0, swiz, qv.x & 0x0F0F0F0Fu, qv.y & 0x0F0F0F0Fu, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, 2 * half + 1, swiz, qv.z & 0x0F0F0F0Fu, qv.w & 0x0F0F0F0Fu, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, 4 + 2 * half + 0, swiz, (qv.x >> 4) & 0x0F0F0F0Fu, (qv.y >> 4) & 0x0F0F0F0Fu, d1, mn1);
                store_u8x8_affine_swiz(dst_row_u4, 4 + 2 * half + 1, swiz, (qv.z >> 4) & 0x0F0F0F0Fu, (qv.w >> 4) & 0x0F0F0F0Fu, d1, mn1);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_row_u4[(2 * half + 0) ^ swiz] = z;
                dst_row_u4[(2 * half + 1) ^ swiz] = z;
                dst_row_u4[(4 + 2 * half + 0) ^ swiz] = z;
                dst_row_u4[(4 + 2 * half + 1) ^ swiz] = z;
            }
        } else if constexpr (Type == GgmlType::Q5_K) {
            float d0 = 0.0f, mn0 = 0.0f, d1 = 0.0f, mn1 = 0.0f;
            if (valid) {
                float d, dmin;
                uint32_t sc0, m0, sc1, m1;
                unpack_q4k_hdr_scales(load_u4(bp), g, d, dmin, sc0, m0, sc1, m1);
                d0 = d * static_cast<float>(sc0);
                mn0 = -dmin * static_cast<float>(m0);
                d1 = d * static_cast<float>(sc1);
                mn1 = -dmin * static_cast<float>(m1);
            }
            const float lmax = 32.0f * fmaxf(fabsf(d0), fabsf(d1)) + fmaxf(fabsf(mn0), fabsf(mn1));
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(lmax, inv_ws);
            if (valid) {
                d0 *= inv_ws; mn0 *= inv_ws; d1 *= inv_ws; mn1 *= inv_ws;
                const uint4 qhv = load_u4(bp + 16 + 16 * half);
                const uint4 qlv = load_u4(bp + 48 + 32 * g + 16 * half);
                const int sh0 = 2 * g;
                const int sh1 = 2 * g + 1;
                const uint32_t lo0 = (qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u);
                const uint32_t lo1 = (qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u);
                const uint32_t lo2 = (qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u);
                const uint32_t lo3 = (qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u);
                const uint32_t hi0 = ((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u);
                const uint32_t hi1 = ((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u);
                const uint32_t hi2 = ((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u);
                const uint32_t hi3 = ((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u);
                store_u8x8_affine_swiz(dst_row_u4, 2 * half + 0, swiz, lo0, lo1, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, 2 * half + 1, swiz, lo2, lo3, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, 4 + 2 * half + 0, swiz, hi0, hi1, d1, mn1);
                store_u8x8_affine_swiz(dst_row_u4, 4 + 2 * half + 1, swiz, hi2, hi3, d1, mn1);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                dst_row_u4[(2 * half + 0) ^ swiz] = z;
                dst_row_u4[(2 * half + 1) ^ swiz] = z;
                dst_row_u4[(4 + 2 * half + 0) ^ swiz] = z;
                dst_row_u4[(4 + 2 * half + 1) ^ swiz] = z;
            }
        } else if constexpr (Type == GgmlType::Q6_K) {
            const int n_half = ib32 >> 2;
            const int sub_q = ib32 & 3;
            float s0 = 0.0f, s1 = 0.0f;
            if (valid) {
                const float d = fp16_bits_to_f32(load_u16(bp + 208));
                const int8_t* sc_p = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n_half + 2 * sub_q);
                s0 = d * static_cast<float>(sc_p[0]);
                s1 = d * static_cast<float>(sc_p[1]);
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(32.0f * fmaxf(fabsf(s0), fabsf(s1)), inv_ws);
            if (valid) {
                s0 *= inv_ws; s1 *= inv_ws;
                const uint8_t* ql_p = bp + 64 * n_half + 32 * (sub_q & 1);
                const uint8_t* qh_p = bp + 128 + 32 * n_half;
                const int ql_sh = (sub_q & 2) ? 4 : 0;
                const int qh_sh = 2 * sub_q;
                const uint4 ql0 = load_u4(ql_p + 0);
                const uint4 qh0 = load_u4(qh_p + 0);
                const uint4 ql1 = load_u4(ql_p + 16);
                const uint4 qh1 = load_u4(qh_p + 16);
                auto q6_word = [&](uint32_t qlw, uint32_t qhw) -> int32_t {
                    return q6_to_signed4(((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) << 4) & 0x30303030u));
                };
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 0, swiz, q6_word(ql0.x, qh0.x), q6_word(ql0.y, qh0.y), s0);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 1, swiz, q6_word(ql0.z, qh0.z), q6_word(ql0.w, qh0.w), s0);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 2, swiz, q6_word(ql1.x, qh1.x), q6_word(ql1.y, qh1.y), s1);
                store_i8x8_scaled_swiz(dst_row_u4, c_half + 3, swiz, q6_word(ql1.z, qh1.z), q6_word(ql1.w, qh1.w), s1);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::Q2_K) {
            const int n_half = ib32 >> 2;
            const int j = ib32 & 3;
            float d0 = 0.0f, mn0 = 0.0f, d1 = 0.0f, mn1 = 0.0f;
            if (valid) {
                const float d = fp16_bits_to_f32(load_u16(bp + 80));
                const float dmin = fp16_bits_to_f32(load_u16(bp + 82));
                const uint8_t sc0 = bp[8 * n_half + 2 * j + 0];
                const uint8_t sc1 = bp[8 * n_half + 2 * j + 1];
                d0 = d * static_cast<float>(sc0 & 0x0Fu);
                mn0 = -dmin * static_cast<float>(sc0 >> 4);
                d1 = d * static_cast<float>(sc1 & 0x0Fu);
                mn1 = -dmin * static_cast<float>(sc1 >> 4);
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(4.0f * fmaxf(fabsf(d0), fabsf(d1)) + fmaxf(fabsf(mn0), fabsf(mn1)), inv_ws);
            if (valid) {
                d0 *= inv_ws; mn0 *= inv_ws; d1 *= inv_ws; mn1 *= inv_ws;
                const uint4 q_lo = load_u4(bp + 16 + 32 * n_half + 0);
                const uint4 q_hi = load_u4(bp + 16 + 32 * n_half + 16);
                const int sh = 2 * j;
                store_u8x8_affine_swiz(dst_row_u4, c_half + 0, swiz, (q_lo.x >> sh) & 0x03030303u, (q_lo.y >> sh) & 0x03030303u, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 1, swiz, (q_lo.z >> sh) & 0x03030303u, (q_lo.w >> sh) & 0x03030303u, d0, mn0);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 2, swiz, (q_hi.x >> sh) & 0x03030303u, (q_hi.y >> sh) & 0x03030303u, d1, mn1);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 3, swiz, (q_hi.z >> sh) & 0x03030303u, (q_hi.w >> sh) & 0x03030303u, d1, mn1);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::Q3_K) {
            const int n_half = ib32 >> 2;
            const int j = ib32 & 3;
            float dl0 = 0.0f, dl1 = 0.0f;
            if (valid) {
                const float d_all = fp16_bits_to_f32(load_u16(bp + 108));
                const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
                const uint32_t s0_raw = load_u32(bp + 96), s1_raw = load_u32(bp + 100), tmp = load_u32(bp + 104);
                const uint32_t a0 = (s0_raw & kmask2) | (((tmp >> 0) & kmask1) << 4);
                const uint32_t a1 = (s1_raw & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const uint32_t a2 = ((s0_raw >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                const uint32_t a3 = ((s1_raw >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                const uint32_t sw = (n_half == 0) ? ((j < 2) ? a0 : a1) : ((j < 2) ? a2 : a3);
                const int sc0_i = static_cast<int>(static_cast<int8_t>((sw >> ((j & 1) << 4)) & 0xFFu)) - 32;
                const int sc1_i = static_cast<int>(static_cast<int8_t>((sw >> (((j & 1) << 4) + 8)) & 0xFFu)) - 32;
                dl0 = d_all * static_cast<float>(sc0_i);
                dl1 = d_all * static_cast<float>(sc1_i);
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(4.0f * fmaxf(fabsf(dl0), fabsf(dl1)), inv_ws);
            if (valid) {
                dl0 *= inv_ws; dl1 *= inv_ws;
                const uint4 hm0 = load_u4(bp + 0);
                const uint4 hm1 = load_u4(bp + 16);
                const uint4 q0 = load_u4(bp + 32 + 32 * n_half + 0);
                const uint4 q1 = load_u4(bp + 32 + 32 * n_half + 16);
                const int sh = 2 * j;
                const int hm_sh = 4 * n_half + j;
                auto q3_word = [&](uint32_t qw, uint32_t hmw) -> uint32_t {
                    return ((qw >> sh) & 0x03030303u) | (((hmw >> hm_sh) << 2) & 0x04040404u);
                };
                store_u8x8_affine_swiz(dst_row_u4, c_half + 0, swiz, q3_word(q0.x, hm0.x), q3_word(q0.y, hm0.y), dl0, -4.0f * dl0);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 1, swiz, q3_word(q0.z, hm0.z), q3_word(q0.w, hm0.w), dl0, -4.0f * dl0);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 2, swiz, q3_word(q1.x, hm1.x), q3_word(q1.y, hm1.y), dl1, -4.0f * dl1);
                store_u8x8_affine_swiz(dst_row_u4, c_half + 3, swiz, q3_word(q1.z, hm1.z), q3_word(q1.w, hm1.w), dl1, -4.0f * dl1);
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ2_XXS) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            float db = 0.0f;
            uint2 aux = make_uint2(0u, 0u);
            if (valid) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                aux = load_u2(bp + 2 + 8 * ib32);
                db = d * (0.5f + static_cast<float>(aux.y >> 28)) * 0.25f;
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fabsf(db), inv_ws);
            if (valid) {
                db *= inv_ws;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = grid[(aux.x >> (8 * l)) & 0xFFu];
                    const uint32_t s8 = unpack_ksigns_7bit(aux.y >> (7 * l));
                    store_iq_u8x8_signed_swiz(dst_row_u4, c_half + l, swiz,
                                              static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32), s8, db);
                }
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ2_XS) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            float db0 = 0.0f, db1 = 0.0f;
            if (valid) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint8_t sc = bp[66 + ib32];
                db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
                db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fmaxf(fabsf(db0), fabsf(db1)), inv_ws);
            if (valid) {
                db0 *= inv_ws; db1 *= inv_ws;
                const uint2 q0123 = load_u2(bp + 2 + 8 * ib32);
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t q16 = (l < 2) ? ((q0123.x >> (16 * l)) & 0xFFFFu) : ((q0123.y >> (16 * (l - 2))) & 0xFFFFu);
                    const uint64_t g64 = grid[q16 & 511u];
                    const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
                    store_iq_u8x8_signed_swiz(dst_row_u4, c_half + l, swiz,
                                              static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32),
                                              s8, (l < 2) ? db0 : db1);
                }
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        } else if constexpr (Type == GgmlType::IQ2_S) {
            const auto* grid = static_cast<const uint64_t*>(lut_lds);
            float db0 = 0.0f, db1 = 0.0f;
            if (valid) {
                const float d = fp16_bits_to_f32(load_u16(bp));
                const uint8_t sc = bp[74 + ib32];
                db0 = d * (0.5f + static_cast<float>(sc & 0x0Fu)) * 0.25f;
                db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            }
            float inv_ws = 1.0f;
            w_scale_out = resolve_row_scale(128.0f * fmaxf(fabsf(db0), fabsf(db1)), inv_ws);
            if (valid) {
                db0 *= inv_ws; db1 *= inv_ws;
                const uint32_t qlo4 = load_u32(bp + 2 + 4 * ib32);
                const uint32_t s4 = load_u32(bp + 34 + 4 * ib32);
                const uint32_t qh = bp[66 + ib32];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t idx = ((qlo4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                    const uint64_t g64 = grid[idx];
                    const uint32_t s8 = (s4 >> (8 * l)) & 0xFFu;
                    store_iq_u8x8_signed_swiz(dst_row_u4, c_half + l, swiz,
                                              static_cast<uint32_t>(g64), static_cast<uint32_t>(g64 >> 32),
                                              s8, (l < 2) ? db0 : db1);
                }
            } else {
                store_zero_f16x32_swiz(dst_row_u4, c_half, swiz);
            }
        }
    }
}

// Branchless 4x K-step (KT=64) WMMA inner loop for ActiveM in {1, 2, 3} interleaved M-tiles
// and 2 N-tiles (gate+up or 2 consecutive down tiles). Reads XOR-swizzled 8-uint4 LDS rows
// with zero bank conflicts and zero row padding (fits 2 CTAs/CU < 32 KiB even with 2 KiB LUT!).
template <int ActiveM, int MT, int MaxM>
__device__ __forceinline__ void wmma_k64_2n(const uint4 (&x_lds)[MT][8],
                                            const uint4 (&w_lds)[128][8],
                                            int m0, int m1, int m2,
                                            int n0, int n1,
                                            int lane_mn, int lane_hi, int swiz,
                                            WmmaFloat8 (&acc0)[MaxM],
                                            WmmaFloat8 (&acc1)[MaxM]) {
#pragma unroll
    for (int ks_u4 = 0; ks_u4 < 8; ks_u4 += 2) {
        const auto b0 = load_frag_swiz(w_lds[n0 + lane_mn], ks_u4, lane_hi, swiz);
        const auto b1 = load_frag_swiz(w_lds[n1 + lane_mn], ks_u4, lane_hi, swiz);
        const auto a0 = load_frag_swiz(x_lds[m0 + lane_mn], ks_u4, lane_hi, swiz);
        if constexpr (ActiveM == 1) {
            acc0[0] = ActiveWmma::mma(a0, b0, acc0[0]);
            acc1[0] = ActiveWmma::mma(a0, b1, acc1[0]);
        } else if constexpr (ActiveM == 2) {
            const auto a1 = load_frag_swiz(x_lds[m1 + lane_mn], ks_u4, lane_hi, swiz);
            acc0[0] = ActiveWmma::mma(a0, b0, acc0[0]);
            acc1[0] = ActiveWmma::mma(a0, b1, acc1[0]);
            acc0[1] = ActiveWmma::mma(a1, b0, acc0[1]);
            acc1[1] = ActiveWmma::mma(a1, b1, acc1[1]);
        } else {
            const auto a1 = load_frag_swiz(x_lds[m1 + lane_mn], ks_u4, lane_hi, swiz);
            acc0[0] = ActiveWmma::mma(a0, b0, acc0[0]);
            acc1[0] = ActiveWmma::mma(a0, b1, acc1[0]);
            const auto a2 = load_frag_swiz(x_lds[m2 + lane_mn], ks_u4, lane_hi, swiz);
            acc0[1] = ActiveWmma::mma(a1, b0, acc0[1]);
            acc1[1] = ActiveWmma::mma(a1, b1, acc1[1]);
            acc0[2] = ActiveWmma::mma(a2, b0, acc0[2]);
            acc1[2] = ActiveWmma::mma(a2, b1, acc1[2]);
        }
    }
}

// In-place per-token / per-row power-of-two FP32 accumulator scaling helper (0 divisions, 0 temp accs!).
// Called ONLY on K-tiles where tile_scaled[parity] != 0: multiplies acc by 1/(sx*sw) before WMMA
// (computed via exact IEEE-754 exponent negation: 0x7F000000u - bits) and by (sx*sw) after WMMA.
template <bool IsPreScale, int MT, int MaxM>
__device__ __forceinline__ void wmma_scale_acc_2n(const float (&x_scale_lds)[MT],
                                                  const float (&w_scale_lds)[128],
                                                  int m0, int m1, int m2,
                                                  int active_m,
                                                  int n0, int n1,
                                                  int lane,
                                                  WmmaFloat8 (&acc0)[MaxM],
                                                  WmmaFloat8 (&acc1)[MaxM]) {
    auto pow2_factor = [](float s) -> float {
        return IsPreScale ? __uint_as_float(0x7F000000u - __float_as_uint(s)) : s;
    };
    const float f_sw0 = pow2_factor(w_scale_lds[n0 + ActiveWmma::c_col(lane)]);
    const float f_sw1 = pow2_factor(w_scale_lds[n1 + ActiveWmma::c_col(lane)]);
    auto apply_one = [&](int mb, WmmaFloat8& d0, WmmaFloat8& d1) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float f_sx = pow2_factor(x_scale_lds[mb + ActiveWmma::c_row(lane, g)]);
            d0[g] = (d0[g] * f_sx) * f_sw0;
            d1[g] = (d1[g] * f_sx) * f_sw1;
        }
    };
    if (active_m >= 1) apply_one(m0, acc0[0], acc1[0]);
    if constexpr (MaxM >= 2) {
        if (active_m >= 2) apply_one(m1, acc0[1], acc1[1]);
    }
    if constexpr (MaxM >= 3) {
        if (active_m >= 3) apply_one(m2, acc0[2], acc1[2]);
    }
}

// Grouped FP16 WMMA (16x16x16) Batched-MoE Prefill Gate + Up + SiLU (+ optional fused BlockQ8_1).
// Grid: (ceil(d_ff / 64), n_experts), Block: 256 (8 waves = 2 M-waves x 4 N-waves).
// Computes 64 gate rows + 64 up rows = 128 effective N rows sharing XOR-swizzled X_lds[MT, 64]
// (total LDS <= 31.1 KiB even for MT=96 + 2 KiB IQ3_S LUT -> 2 CTAs/CU = 16 waves/CU!).
template <GgmlType Type, int MT>
__global__ __launch_bounds__(256)
void k_moe_prefill_gate_up_silu_wmma(const uint8_t* __restrict__ w_gate,
                                     const uint8_t* __restrict__ w_up,
                                     const BlockQ8_1* __restrict__ x_q8,
                                     const int32_t* __restrict__ expert_offsets,
                                     const int32_t* __restrict__ bucket_token_ids,
                                     const void* __restrict__ lut_global,
                                     float* __restrict__ bucket_inter,
                                     BlockQ8_1* __restrict__ bucket_inter_q8,
                                     int d_ff, int d_model) {
    static_assert(MT == 32 || MT == 96);
    constexpr int kMTilesPerWave = MT / 32; // 1 for MT=32, 3 for MT=96
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    struct SharedTile {
        uint4 x[MT][8];   // MT x 64 FP16 (XOR-swizzled: 128B/row, 0 padding, 0 bank conflicts!)
        uint4 w[128][8];  // 128 x 64 FP16 (64 gate + 64 up)
    };
    union alignas(16) SharedBuf {
        SharedTile tile;
        float inter[MT][64];
    };
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    alignas(16) __shared__ SharedBuf smem;
    __shared__ int32_t tok_ids_lds[MT];
    __shared__ float x_scale_lds[MT];
    __shared__ float w_scale_lds[128];
    __shared__ int tile_scaled[2];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wm = wave >> 2;    // 0..1 (interleaved M-tiles: wm*16 + 0, 32, 64)
    const int wn = wave & 3;     // 0..3 (4x 16-col N-tiles for gate + 4x 16-col for up)

    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;

    // 256 threads = 128 weight rows (64 gate + 64 up) x 2 threads/row (1 dequant_k64_half_to_f16/thread!)
    const int w_row_idx = tid >> 1;    // 0..127
    const int w_half = tid & 1;        // 0..1
    const int w_swiz = w_row_idx & 7;
    const int w_is_up = w_row_idx >> 6;
    const int w_n_local = w_row_idx & 63;
    const int w_global_row = n_base + w_n_local;
    const uint8_t* w_my_row = (w_global_row < d_ff)
        ? ((w_is_up ? wu_exp : wg_exp) + static_cast<size_t>(w_global_row) * row_stride)
        : nullptr;

    // Cooperative X load: 256 threads = 32 tokens/pass x 8 threads/token (1 pass for MT=32, 3 passes for MT=96)
    const int x_m_off = tid >> 3;      // 0..31
    const int x_c8 = tid & 7;          // 0..7
    const int x_swiz_col = x_c8 ^ (x_m_off & 7);
    const int x_blk_sub = x_c8 >> 2;   // 0..1
    const int x_qs_off = (x_c8 & 3) * 8;

    const int m0 = wm * 16;
    const int m1 = (kMTilesPerWave >= 2) ? (wm * 16 + 32) : 0;
    const int m2 = (kMTilesPerWave >= 3) ? (wm * 16 + 64) : 0;
    const int n_gate = wn * 16;
    const int n_up = 64 + wn * 16;
    const int lane_mn = lane & 15;
    const int lane_hi = lane >> 4;
    const int lane_swiz = lane & 7;
    const bool want_q8 = (bucket_inter_q8 != nullptr);

    for (int s_base = s_begin; s_base < s_end; s_base += MT) {
        const int t_cur = min(MT, s_end - s_base);
        const int t_pad16 = (t_cur + 15) & ~15;
        if (tid < MT) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
            x_scale_lds[tid] = 1.0f;
        }
        if (tid < 128) {
            w_scale_lds[tid] = 1.0f;
        }
        if (tid == 0) {
            tile_scaled[0] = 0;
            tile_scaled[1] = 0;
        }
        __syncthreads();

        WmmaFloat8 acc_g[kMTilesPerWave];
        WmmaFloat8 acc_u[kMTilesPerWave];
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            acc_g[mi] = WmmaFloat8{};
            acc_u[mi] = WmmaFloat8{};
        }

        const int active_m = (kMTilesPerWave >= 3 && m2 < t_cur) ? 3
                           : (kMTilesPerWave >= 2 && m1 < t_cur) ? 2
                           : (m0 < t_cur) ? 1 : 0;

        const BlockQ8_1* x_tok_ptr[MT / 32];
#pragma unroll
        for (int pass = 0; pass < MT / 32; ++pass) {
            const int m = pass * 32 + x_m_off;
            x_tok_ptr[pass] = (m < t_cur)
                ? (x_q8 + static_cast<size_t>(tok_ids_lds[m]) * num_blk32 + x_blk_sub)
                : nullptr;
        }

        for (int k_base = 0; k_base < d_model; k_base += 64) {
            const int parity = (k_base >> 6) & 1;
            int any_scaled = 0;

            // 1. Batched global loads for all MT/32 X passes (overlaps latency in flight!)
            const bool bi_valid = ((k_base >> 5) + x_blk_sub) < num_blk32;
            uint2 q8_r[MT / 32];
            uint16_t d_r[MT / 32];
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                if (x_tok_ptr[pass] != nullptr && bi_valid) {
                    const BlockQ8_1* p = x_tok_ptr[pass] + (k_base >> 5);
                    d_r[pass] = p->d;
                    q8_r[pass] = load_u2(p->qs + x_qs_off);
                } else {
                    d_r[pass] = 0u;
                    q8_r[pass] = make_uint2(0u, 0u);
                }
            }
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int m = pass * 32 + x_m_off;
                const bool x_valid = (x_tok_ptr[pass] != nullptr && bi_valid);
                const uint16_t d_bits = x_valid ? d_r[pass] : 0u;
                float xd = x_valid ? fp16_bits_to_f32(d_bits) : 0.0f;
                if (__any((d_bits & 0x7FFFu) >= 0x6000u)) {
                    const float xd_abs = fabsf(xd);
                    const float d_max = fmaxf(xd_abs, __shfl_xor(xd_abs, 4, 32));
                    if (d_max >= 512.0f) {
                        // Exact power-of-two scale: d_max / xs in [256, 512) -> |q*xd_scaled| < 65024 <= 65504!
                        const uint32_t xs_bits = (__float_as_uint(d_max) & 0x7F800000u) - (8u << 23);
                        xd *= __uint_as_float(0x7F000000u - xs_bits);
                        any_scaled = 1;
                        if (x_c8 == 0) x_scale_lds[m] = __uint_as_float(xs_bits);
                    }
                }
                if (m < t_pad16) {
                    if (x_valid) {
                        store_i8x8_scaled_swiz(smem.tile.x[m], x_c8, x_m_off & 7,
                                               static_cast<int32_t>(q8_r[pass].x),
                                               static_cast<int32_t>(q8_r[pass].y), xd);
                    } else {
                        smem.tile.x[m][x_swiz_col] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }

            // 2. Cooperative quantized weight dequant into XOR-swizzled smem.tile.w[128][8]
            float w_scale = 1.0f;
            dequant_k64_half_to_f16<Type, true, false>(w_my_row, k_base, num_blk32, w_half, w_swiz, lut_lds,
                                                       smem.tile.w[w_row_idx], w_scale, any_scaled);
            if (w_scale != 1.0f && w_half == 0) {
                w_scale_lds[w_row_idx] = w_scale;
            }
            if (any_scaled) {
                tile_scaled[parity] = 1;
            }
            if (tid == 0) {
                tile_scaled[1 - parity] = 0;
            }
            __syncthreads();

            // 3. Branchless 4x K-step WMMA sharing X across gate & up (zero-overhead unscaled fast path)
            const int is_scaled = tile_scaled[parity];
            if (is_scaled != 0 && active_m > 0) {
                wmma_scale_acc_2n<true>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n_gate, n_up, lane, acc_g, acc_u);
            }
            if constexpr (kMTilesPerWave == 3) {
                if (active_m == 3) {
                    wmma_k64_2n<3>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                } else if (active_m == 2) {
                    wmma_k64_2n<2>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                } else if (active_m == 1) {
                    wmma_k64_2n<1>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                }
            } else {
                if (active_m == 1) {
                    wmma_k64_2n<1>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                }
            }
            if (is_scaled != 0) {
                if (active_m > 0) {
                    wmma_scale_acc_2n<false>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n_gate, n_up, lane, acc_g, acc_u);
                }
                __syncthreads();
                if (tid < MT) x_scale_lds[tid] = 1.0f;
                if (tid < 128) w_scale_lds[tid] = 1.0f;
            }
            if (k_base + 64 < d_model) __syncthreads();
        }

        if (want_q8) __syncthreads(); // Ensure all waves finished reading smem.tile before writing smem.inter

        const int n_local = wn * 16 + ActiveWmma::c_col(lane);
        const int row = n_base + n_local;
        const int m_bases[3] = {m0, m1, m2};
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            if (mi < active_m) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int m_local = m_bases[mi] + ActiveWmma::c_row(lane, g);
                    if (m_local < t_cur) {
                        const float val = (row < d_ff) ? (silu_f32(acc_g[mi][g]) * acc_u[mi][g]) : 0.0f;
                        if (bucket_inter != nullptr && row < d_ff) {
                            bucket_inter[static_cast<size_t>(s_base + m_local) * d_ff + row] = val;
                        }
                        if (want_q8) {
                            smem.inter[m_local][n_local] = val;
                        }
                    }
                }
            }
        }

        if (want_q8) {
            __syncthreads();
            const int grp = tid >> 3; // 0..31
            const int ql = tid & 7;   // 0..7
            const int n_blk_ff = d_ff >> 5;
            const int blk_x0 = static_cast<int>(blockIdx.x) * 2;
            const int total_qblks = t_cur * 2;
            for (int qidx = grp; qidx < total_qblks; qidx += 32) {
                const int qt = qidx >> 1;
                const int qb = qidx & 1;
                const int blk_x = blk_x0 + qb;
                if (blk_x < n_blk_ff) {
                    float4 v;
                    __builtin_memcpy(&v, &smem.inter[qt][qb * 32 + ql * 4], sizeof(float4));
                    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
                    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float d = amax * (1.0f / 127.0f);
                    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int q0 = __float2int_rn(v.x * id);
                    const int q1 = __float2int_rn(v.y * id);
                    const int q2 = __float2int_rn(v.z * id);
                    const int q3 = __float2int_rn(v.w * id);
                    const uint32_t packed =
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
                    BlockQ8_1& out_b = bucket_inter_q8[static_cast<size_t>(s_base + qt) * n_blk_ff + blk_x];
                    __builtin_memcpy(out_b.qs + ql * 4, &packed, sizeof(uint32_t));
                    int sum_q = q0 + q1 + q2 + q3;
                    sum_q += __shfl_xor(sum_q, 4, 32);
                    sum_q += __shfl_xor(sum_q, 2, 32);
                    sum_q += __shfl_xor(sum_q, 1, 32);
                    if (ql == 0) {
                        const __half dh = __float2half(d);
                        const __half sh = __float2half(d * static_cast<float>(sum_q));
                        __builtin_memcpy(&out_b.d, &dh, sizeof(uint16_t));
                        __builtin_memcpy(&out_b.s, &sh, sizeof(uint16_t));
                    }
                }
            }
        }
        if (s_base + MT < s_end) __syncthreads();
    }
}

// Grouped FP16 WMMA (16x16x16) Batched-MoE Prefill Down Projection.
// Grid: (ceil(d_model / 128), n_experts), Block: 256 (8 waves = 2 M-waves x 4 N-waves).
// Computes MT x 128 output tile per CTA (MT = 32 or 96) with XOR-swizzled LDS (<= 31.5 KiB -> 2 CTAs/CU!).
template <GgmlType Type, int MT>
__global__ __launch_bounds__(256)
void k_moe_prefill_down_wmma(const uint8_t* __restrict__ w_down,
                             const BlockQ8_1* __restrict__ bucket_inter_q8,
                             const int32_t* __restrict__ expert_offsets,
                             const int32_t* __restrict__ bucket_token_ids,
                             const float* __restrict__ bucket_weights,
                             const void* __restrict__ lut_global,
                             float* __restrict__ bucket_out,
                             int d_model, int d_ff) {
    static_assert(MT == 32 || MT == 96);
    constexpr int kMTilesPerWave = MT / 32; // 1 for MT=32, 3 for MT=96
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    alignas(16) __shared__ uint4 x_lds[MT][8];
    alignas(16) __shared__ uint4 w_lds[128][8];
    __shared__ int32_t tok_ids_lds[MT];
    __shared__ float wt_lds[MT];
    __shared__ float x_scale_lds[MT];
    __shared__ float w_scale_lds[128];
    __shared__ int tile_scaled[2];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2; // 0..1
    const int wn = wave & 3;  // 0..3

    const int n_base = static_cast<int>(blockIdx.x) * 128;
    const int num_blk32 = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;
    const uint8_t* wd_exp = w_down + static_cast<size_t>(e) * exp_stride;

    const int w_row_idx = tid >> 1; // 0..127
    const int w_half = tid & 1;     // 0..1
    const int w_swiz = w_row_idx & 7;
    const int w_global_row = n_base + w_row_idx;
    const uint8_t* w_my_row = (w_global_row < d_model)
        ? (wd_exp + static_cast<size_t>(w_global_row) * row_stride)
        : nullptr;

    const int x_m_off = tid >> 3; // 0..31
    const int x_c8 = tid & 7;
    const int x_swiz_col = x_c8 ^ (x_m_off & 7);
    const int x_blk_sub = x_c8 >> 2;
    const int x_qs_off = (x_c8 & 3) * 8;

    const int m0 = wm * 16;
    const int m1 = (kMTilesPerWave >= 2) ? (wm * 16 + 32) : 0;
    const int m2 = (kMTilesPerWave >= 3) ? (wm * 16 + 64) : 0;
    const int n0 = wn * 32;
    const int n1 = wn * 32 + 16;
    const int lane_mn = lane & 15;
    const int lane_hi = lane >> 4;
    const int lane_swiz = lane & 7;
    const bool scatter_mode = (bucket_token_ids != nullptr && bucket_weights != nullptr);

    for (int s_base = s_begin; s_base < s_end; s_base += MT) {
        const int t_cur = min(MT, s_end - s_base);
        const int t_pad16 = (t_cur + 15) & ~15;
        if (scatter_mode && tid < MT) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
            wt_lds[tid] = (tid < t_cur) ? bucket_weights[s_base + tid] : 0.0f;
        }
        if (tid < MT) {
            x_scale_lds[tid] = 1.0f;
        }
        if (tid < 128) {
            w_scale_lds[tid] = 1.0f;
        }
        if (tid == 0) {
            tile_scaled[0] = 0;
            tile_scaled[1] = 0;
        }
        __syncthreads();

        WmmaFloat8 acc0[kMTilesPerWave];
        WmmaFloat8 acc1[kMTilesPerWave];
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            acc0[mi] = WmmaFloat8{};
            acc1[mi] = WmmaFloat8{};
        }

        const int active_m = (kMTilesPerWave >= 3 && m2 < t_cur) ? 3
                           : (kMTilesPerWave >= 2 && m1 < t_cur) ? 2
                           : (m0 < t_cur) ? 1 : 0;

        const BlockQ8_1* x_tok_ptr[MT / 32];
#pragma unroll
        for (int pass = 0; pass < MT / 32; ++pass) {
            const int m = pass * 32 + x_m_off;
            x_tok_ptr[pass] = (m < t_cur)
                ? (bucket_inter_q8 + static_cast<size_t>(s_base + m) * num_blk32 + x_blk_sub)
                : nullptr;
        }

        for (int k_base = 0; k_base < d_ff; k_base += 64) {
            const int parity = (k_base >> 6) & 1;
            int any_scaled = 0;

            const bool bi_valid = ((k_base >> 5) + x_blk_sub) < num_blk32;
            uint2 q8_r[MT / 32];
            uint16_t d_r[MT / 32];
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                if (x_tok_ptr[pass] != nullptr && bi_valid) {
                    const BlockQ8_1* p = x_tok_ptr[pass] + (k_base >> 5);
                    d_r[pass] = p->d;
                    q8_r[pass] = load_u2(p->qs + x_qs_off);
                } else {
                    d_r[pass] = 0u;
                    q8_r[pass] = make_uint2(0u, 0u);
                }
            }
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int m = pass * 32 + x_m_off;
                const bool x_valid = (x_tok_ptr[pass] != nullptr && bi_valid);
                const uint16_t d_bits = x_valid ? d_r[pass] : 0u;
                float xd = x_valid ? fp16_bits_to_f32(d_bits) : 0.0f;
                if (__any((d_bits & 0x7FFFu) >= 0x6000u)) {
                    const float xd_abs = fabsf(xd);
                    const float d_max = fmaxf(xd_abs, __shfl_xor(xd_abs, 4, 32));
                    if (d_max >= 512.0f) {
                        // Exact power-of-two scale: d_max / xs in [256, 512) -> |q*xd_scaled| < 65024 <= 65504!
                        const uint32_t xs_bits = (__float_as_uint(d_max) & 0x7F800000u) - (8u << 23);
                        xd *= __uint_as_float(0x7F000000u - xs_bits);
                        any_scaled = 1;
                        if (x_c8 == 0) x_scale_lds[m] = __uint_as_float(xs_bits);
                    }
                }
                if (m < t_pad16) {
                    if (x_valid) {
                        store_i8x8_scaled_swiz(x_lds[m], x_c8, x_m_off & 7,
                                               static_cast<int32_t>(q8_r[pass].x),
                                               static_cast<int32_t>(q8_r[pass].y), xd);
                    } else {
                        x_lds[m][x_swiz_col] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }

            float w_scale = 1.0f;
            dequant_k64_half_to_f16<Type, false, false>(w_my_row, k_base, num_blk32, w_half, w_swiz, lut_lds,
                                                        w_lds[w_row_idx], w_scale, any_scaled);
            if (w_scale != 1.0f && w_half == 0) {
                w_scale_lds[w_row_idx] = w_scale;
            }
            if (any_scaled) {
                tile_scaled[parity] = 1;
            }
            if (tid == 0) {
                tile_scaled[1 - parity] = 0;
            }
            __syncthreads();

            const int is_scaled = tile_scaled[parity];
            if (is_scaled != 0 && active_m > 0) {
                wmma_scale_acc_2n<true>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n0, n1, lane, acc0, acc1);
            }
            if constexpr (kMTilesPerWave == 3) {
                if (active_m == 3) {
                    wmma_k64_2n<3>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                } else if (active_m == 2) {
                    wmma_k64_2n<2>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                } else if (active_m == 1) {
                    wmma_k64_2n<1>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                }
            } else {
                if (active_m == 1) {
                    wmma_k64_2n<1>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                }
            }
            if (is_scaled != 0) {
                if (active_m > 0) {
                    wmma_scale_acc_2n<false>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n0, n1, lane, acc0, acc1);
                }
                __syncthreads();
                if (tid < MT) x_scale_lds[tid] = 1.0f;
                if (tid < 128) w_scale_lds[tid] = 1.0f;
            }
            if (k_base + 64 < d_ff) __syncthreads();
        }

        const int c0 = n_base + n0 + ActiveWmma::c_col(lane);
        const int c1 = n_base + n1 + ActiveWmma::c_col(lane);
        const int m_bases[3] = {m0, m1, m2};
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            if (mi < active_m) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int m_local = m_bases[mi] + ActiveWmma::c_row(lane, g);
                    if (m_local < t_cur) {
                        if (scatter_mode) {
                            const size_t tok_off = static_cast<size_t>(tok_ids_lds[m_local]) * d_model;
                            const float wt = wt_lds[m_local];
                            if (c0 < d_model) atomicAdd(bucket_out + tok_off + c0, wt * acc0[mi][g]);
                            if (c1 < d_model) atomicAdd(bucket_out + tok_off + c1, wt * acc1[mi][g]);
                        } else {
                            const size_t slot_off = static_cast<size_t>(s_base + m_local) * d_model;
                            if (c0 < d_model) bucket_out[slot_off + c0] = acc0[mi][g];
                            if (c1 < d_model) bucket_out[slot_off + c1] = acc1[mi][g];
                        }
                    }
                }
            }
        }
        if (s_base + MT < s_end) __syncthreads();
    }
}

template <GgmlType Type>
void launch_moe_prefill_gate_up_typed(const uint8_t* wg, const uint8_t* wu,
                                      const BlockQ8_1* x_q8,
                                      const int32_t* expert_offsets,
                                      const int32_t* bucket_token_ids,
                                      float* bucket_inter,
                                      BlockQ8_1* bucket_inter_q8,
                                      int experts, int d_ff, int d_model,
                                      int total_assignments,
                                      hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    const bool use_wmma = g4::gpu_arch::is_supported_wmma_arch() &&
                          (total_assignments >= 64) &&
                          (total_assignments >= experts * 8);
    if (use_wmma) {
        const dim3 grid((d_ff + 63) / 64, experts);
        if (total_assignments >= experts * 28) {
            hipLaunchKernelGGL((k_moe_prefill_gate_up_silu_wmma<Type, 96>), grid, dim3(256), 0, stream,
                               wg, wu, x_q8, expert_offsets, bucket_token_ids, lut,
                               bucket_inter, bucket_inter_q8, d_ff, d_model);
        } else {
            hipLaunchKernelGGL((k_moe_prefill_gate_up_silu_wmma<Type, 32>), grid, dim3(256), 0, stream,
                               wg, wu, x_q8, expert_offsets, bucket_token_ids, lut,
                               bucket_inter, bucket_inter_q8, d_ff, d_model);
        }
        return;
    }
    const dim3 grid((d_ff + 31) / 32, experts);
    hipLaunchKernelGGL((k_moe_prefill_gate_up_silu<Type, 8>), grid, dim3(256), 0, stream,
                       wg, wu, x_q8, expert_offsets, bucket_token_ids, lut,
                       bucket_inter, bucket_inter_q8, d_ff, d_model);
}

template <GgmlType Type>
void launch_moe_prefill_down_typed(const uint8_t* wd,
                                   const BlockQ8_1* bucket_inter_q8,
                                   const int32_t* expert_offsets,
                                   const int32_t* bucket_token_ids,
                                   const float* bucket_weights,
                                   float* bucket_out,
                                   int experts, int d_model, int d_ff,
                                   int total_assignments,
                                   hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    const bool use_wmma = g4::gpu_arch::is_supported_wmma_arch() &&
                          (total_assignments >= 64) &&
                          (total_assignments >= experts * 8);
    if (use_wmma) {
        const dim3 grid((d_model + 127) / 128, experts);
        if (total_assignments >= experts * 28) {
            hipLaunchKernelGGL((k_moe_prefill_down_wmma<Type, 96>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights,
                               lut, bucket_out, d_model, d_ff);
        } else {
            hipLaunchKernelGGL((k_moe_prefill_down_wmma<Type, 32>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights,
                               lut, bucket_out, d_model, d_ff);
        }
        return;
    }
    const dim3 grid((d_model + 31) / 32, experts);
    if (total_assignments <= 64) {
        hipLaunchKernelGGL((k_moe_prefill_down<Type, 8>), grid, dim3(256), 0, stream,
                           wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights,
                           lut, bucket_out, d_model, d_ff);
    } else {
        hipLaunchKernelGGL((k_moe_prefill_down<Type, 16>), grid, dim3(256), 0, stream,
                           wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights,
                           lut, bucket_out, d_model, d_ff);
    }
}

// ============================================================================
// Phase 5B: Vectorized FP32 -> FP16 Conversion Kernel
// ============================================================================

__global__ __launch_bounds__(256)
void k_convert_f32_to_f16_vec(const float* __restrict__ src,
                              __half* __restrict__ dst,
                              int n) {
    const int n4 = n >> 2;
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx < n4) {
        float4 v;
        __builtin_memcpy(&v, src + static_cast<size_t>(idx) * 4, sizeof(float4));
        const uint2 out2 = make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
        __builtin_memcpy(dst + static_cast<size_t>(idx) * 4, &out2, sizeof(uint2));
        return;
    }
    const int tail_i = (n4 << 2) + (idx - n4);
    if (tail_i < n) {
        dst[tail_i] = __float2half(src[tail_i]);
    }
}

// ============================================================================
// Phase 5B: FP16-X & FP16 bucket_inter Grouped WMMA MoE Prefill (ALL 21 Types)
// ============================================================================

template <bool IsPreScale, int MaxM>
__device__ __forceinline__ void wmma_scale_acc_2n_wonly(const float (&w_scale_lds)[128],
                                                        int active_m,
                                                        int n0, int n1,
                                                        int lane,
                                                        WmmaFloat8 (&acc0)[MaxM],
                                                        WmmaFloat8 (&acc1)[MaxM]) {
    auto pow2_factor = [](float s) -> float {
        return IsPreScale ? __uint_as_float(0x7F000000u - __float_as_uint(s)) : s;
    };
    const float f_sw0 = pow2_factor(w_scale_lds[n0 + ActiveWmma::c_col(lane)]);
    const float f_sw1 = pow2_factor(w_scale_lds[n1 + ActiveWmma::c_col(lane)]);
    auto apply_one = [&](WmmaFloat8& d0, WmmaFloat8& d1) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            d0[g] *= f_sw0;
            d1[g] *= f_sw1;
        }
    };
    if (active_m >= 1) apply_one(acc0[0], acc1[0]);
    if constexpr (MaxM >= 2) {
        if (active_m >= 2) apply_one(acc0[1], acc1[1]);
    }
    if constexpr (MaxM >= 3) {
        if (active_m >= 3) apply_one(acc0[2], acc1[2]);
    }
}

// Single-launch FP16-X Grouped WMMA MoE Gate+Up+SiLU -> FP16 bucket_inter_f16 + power-of-two inter_scales.
// __launch_bounds__(256, 2) keeps VGPRs <= 192 -> 8 waves/SIMD = 2 CTAs/CU on gfx1100 & gfx1201!
template <GgmlType Type, int MT, bool SoaWeights = false>
__global__ __launch_bounds__(256, 2)
void k_moe_prefill_gate_up_silu_f16_wmma(const uint8_t* __restrict__ w_gate,
                                         const uint8_t* __restrict__ w_up,
                                         const __half* __restrict__ x_f16,
                                         const int32_t* __restrict__ expert_offsets,
                                         const int32_t* __restrict__ bucket_token_ids,
                                         const void* __restrict__ lut_global,
                                         __half* __restrict__ bucket_inter_f16,
                                         float* __restrict__ inter_scales,
                                         int d_ff, int d_model) {
    static_assert(MT == 32 || MT == 96);
    constexpr int kMTilesPerWave = MT / 32;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    struct SharedTile {
        uint4 x[MT][8];   // MT x 64 FP16 (XOR-swizzled)
        uint4 w[128][8];  // 128 x 64 FP16 (64 gate + 64 up)
    };
    union alignas(16) SharedBuf {
        SharedTile tile;
        float inter[MT][64];
    };
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    alignas(16) __shared__ SharedBuf smem;
    __shared__ int32_t tok_ids_lds[MT];
    __shared__ float w_scale_lds[128];
    __shared__ int tile_scaled[2];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int n_k64 = (d_ff + 63) >> 6;
    const int num_blk32 = d_model >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_model);
    const size_t exp_stride = static_cast<size_t>(d_ff) * row_stride;
    const uint8_t* wg_exp = w_gate + static_cast<size_t>(e) * exp_stride;
    const uint8_t* wu_exp = w_up   + static_cast<size_t>(e) * exp_stride;

    const int w_row_idx = tid >> 1;
    const int w_half = tid & 1;
    const int w_swiz = w_row_idx & 7;
    const int w_is_up = w_row_idx >> 6;
    const int w_n_local = w_row_idx & 63;
    const int w_global_row = n_base + w_n_local;
    const uint8_t* w_my_row = (w_global_row < d_ff)
        ? ((w_is_up ? wu_exp : wg_exp) + static_cast<size_t>(w_global_row) * row_stride)
        : nullptr;

    // 256 threads = 32 tokens/pass x 8 threads/token (each thread loads 1 uint4 = 8 FP16 elems!)
    const int x_m_off = tid >> 3;
    const int x_c8 = tid & 7;
    const int x_swiz_col = x_c8 ^ (x_m_off & 7);

    const int m0 = wm * 16;
    const int m1 = (kMTilesPerWave >= 2) ? (wm * 16 + 32) : 0;
    const int m2 = (kMTilesPerWave >= 3) ? (wm * 16 + 64) : 0;
    const int n_gate = wn * 16;
    const int n_up = 64 + wn * 16;
    const int lane_mn = lane & 15;
    const int lane_hi = lane >> 4;
    const int lane_swiz = lane & 7;

    for (int s_base = s_begin; s_base < s_end; s_base += MT) {
        const int t_cur = min(MT, s_end - s_base);
        const int t_pad16 = (t_cur + 15) & ~15;
        if (tid < MT) {
            tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
        }
        if (tid < 128) {
            w_scale_lds[tid] = 1.0f;
        }
        if (tid == 0) {
            tile_scaled[0] = 0;
            tile_scaled[1] = 0;
        }
        __syncthreads();

        WmmaFloat8 acc_g[kMTilesPerWave];
        WmmaFloat8 acc_u[kMTilesPerWave];
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            acc_g[mi] = WmmaFloat8{};
            acc_u[mi] = WmmaFloat8{};
        }

        const int active_m = (kMTilesPerWave >= 3 && m2 < t_cur) ? 3
                           : (kMTilesPerWave >= 2 && m1 < t_cur) ? 2
                           : (m0 < t_cur) ? 1 : 0;

        int32_t x_tok_id[MT / 32];
#pragma unroll
        for (int pass = 0; pass < MT / 32; ++pass) {
            const int m = pass * 32 + x_m_off;
            x_tok_id[pass] = (m < t_cur) ? tok_ids_lds[m] : -1;
        }
        const __half* x_f16_col = x_f16 + x_c8 * 8;

        for (int k_base = 0; k_base < d_model; k_base += 64) {
            const int parity = (k_base >> 6) & 1;
            int any_scaled = 0;

            // 1. Issue batched 16B-aligned FP16 global X loads first, overlap with W global load + dequant!
            const bool k_valid = (k_base + x_c8 * 8) < d_model;
            const __half* x_f16_k = x_f16_col + k_base;
            uint4 x_r[MT / 32];
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int32_t tid_tok = x_tok_id[pass];
                x_r[pass] = (tid_tok >= 0 && k_valid)
                    ? load_u4(x_f16_k + static_cast<size_t>(tid_tok) * d_model)
                    : make_uint4(0u, 0u, 0u, 0u);
            }

            // 2. Cooperative quantized weight dequant into XOR-swizzled smem.tile.w[128][8]
            float w_scale = 1.0f;
            dequant_k64_half_to_f16<Type, true, SoaWeights>(w_my_row, k_base, num_blk32, w_half, w_swiz, lut_lds,
                                                            smem.tile.w[w_row_idx], w_scale, any_scaled);
            if (w_scale != 1.0f && w_half == 0) {
                w_scale_lds[w_row_idx] = w_scale;
            }
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int m = pass * 32 + x_m_off;
                if (m < t_pad16) {
                    smem.tile.x[m][x_swiz_col] = x_r[pass];
                }
            }
            if (any_scaled) {
                tile_scaled[parity] = 1;
            }
            if (tid == 0) {
                tile_scaled[1 - parity] = 0;
            }
            __syncthreads();

            // 3. Branchless 4x K-step WMMA sharing X across gate & up
            const int is_scaled = tile_scaled[parity];
            if (is_scaled != 0 && active_m > 0) {
                wmma_scale_acc_2n_wonly<true>(w_scale_lds, active_m, n_gate, n_up, lane, acc_g, acc_u);
            }
            if constexpr (kMTilesPerWave == 3) {
                if (active_m == 3) {
                    wmma_k64_2n<3>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                } else if (active_m == 2) {
                    wmma_k64_2n<2>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                } else if (active_m == 1) {
                    wmma_k64_2n<1>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                }
            } else {
                if (active_m == 1) {
                    wmma_k64_2n<1>(smem.tile.x, smem.tile.w, m0, m1, m2, n_gate, n_up, lane_mn, lane_hi, lane_swiz, acc_g, acc_u);
                }
            }
            if (is_scaled != 0) {
                if (active_m > 0) {
                    wmma_scale_acc_2n_wonly<false>(w_scale_lds, active_m, n_gate, n_up, lane, acc_g, acc_u);
                }
                __syncthreads();
                if (tid < 128) w_scale_lds[tid] = 1.0f;
            }
            if (k_base + 64 < d_model) __syncthreads();
        }

        // Epilogue: write SiLU(gate)*up to smem.inter, compute exact per-(slot, 64-col tile)
        // power-of-two overflow scale (>32768 -> scale so max in [16384,32768)), and emit
        // 100% coalesced 16B uint4 FP16 stores to bucket_inter_f16!
        __syncthreads();
        const int n_local = wn * 16 + ActiveWmma::c_col(lane);
        const int row = n_base + n_local;
        const int m_bases[3] = {m0, m1, m2};
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            if (mi < active_m) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int m_local = m_bases[mi] + ActiveWmma::c_row(lane, g);
                    if (m_local < t_cur) {
                        const float val = (row < d_ff) ? (silu_f32(acc_g[mi][g]) * acc_u[mi][g]) : 0.0f;
                        smem.inter[m_local][n_local] = val;
                    }
                }
            }
        }
        __syncthreads();

        const int q_tok0 = tid >> 3; // 0..31
        const int ql = tid & 7;      // 0..7 (8 floats per thread -> 64 cols/token)
        const int out_col = n_base + ql * 8;
        const bool col_valid = (out_col < d_ff);
        for (int qt = q_tok0; qt < t_cur; qt += 32) {
            float4 v0, v1;
            __builtin_memcpy(&v0, &smem.inter[qt][ql * 8 + 0], sizeof(float4));
            __builtin_memcpy(&v1, &smem.inter[qt][ql * 8 + 4], sizeof(float4));
            float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

            float scale = 1.0f;
            float inv_scale = 1.0f;
            if (inter_scales != nullptr && amax > 32768.0f && isfinite(amax)) {
                const uint32_t s_bits = (__float_as_uint(amax) & 0x7F800000u) - (14u << 23);
                scale = __uint_as_float(s_bits);
                inv_scale = __uint_as_float(0x7F000000u - s_bits);
            }
            if (col_valid) {
                const uint4 h8 = pack_f16x8(
                    v0.x * inv_scale, v0.y * inv_scale, v0.z * inv_scale, v0.w * inv_scale,
                    v1.x * inv_scale, v1.y * inv_scale, v1.z * inv_scale, v1.w * inv_scale);
                __builtin_memcpy(bucket_inter_f16 + static_cast<size_t>(s_base + qt) * d_ff + out_col,
                                 &h8, sizeof(uint4));
            }
            if (ql == 0 && inter_scales != nullptr) {
                inter_scales[static_cast<size_t>(s_base + qt) * n_k64 + static_cast<int>(blockIdx.x)] = scale;
            }
        }
        if (s_base + MT < s_end) __syncthreads();
    }
}

// Single-launch FP16 Grouped WMMA MoE Down Projection consuming bucket_inter_f16 + inter_scales directly!
// Compile-time ScatterMode eliminates tok_ids_lds/wt_lds overhead when writing contiguous bucket_out!
template <GgmlType Type, int MT, bool ScatterMode, bool SoaWeights = false>
__global__ __launch_bounds__(256, 2)
void k_moe_prefill_down_f16_wmma(const uint8_t* __restrict__ w_down,
                                 const __half* __restrict__ bucket_inter_f16,
                                 const float* __restrict__ inter_scales,
                                 const int32_t* __restrict__ expert_offsets,
                                 const int32_t* __restrict__ bucket_token_ids,
                                 const float* __restrict__ bucket_weights,
                                 const void* __restrict__ lut_global,
                                 float* __restrict__ bucket_out,
                                 int d_model, int d_ff) {
    static_assert(MT == 32 || MT == 96);
    constexpr int kMTilesPerWave = MT / 32;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    const int e = static_cast<int>(blockIdx.y);
    const int s_begin = expert_offsets[e];
    const int s_end = expert_offsets[e + 1];
    if (s_begin >= s_end) return;

    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    alignas(16) __shared__ uint4 x_lds[MT][8];
    alignas(16) __shared__ uint4 w_lds[128][8];
    __shared__ int32_t tok_ids_lds[ScatterMode ? MT : 1];
    __shared__ float wt_lds[ScatterMode ? MT : 1];
    __shared__ float x_scale_lds[MT];
    __shared__ float w_scale_lds[128];
    __shared__ int tile_scaled[2];

    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = wave >> 2;
    const int wn = wave & 3;

    const int n_base = static_cast<int>(blockIdx.x) * 128;
    const int n_k64 = (d_ff + 63) >> 6;
    const int num_blk32 = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;
    const uint8_t* wd_exp = w_down + static_cast<size_t>(e) * exp_stride;

    const int w_row_idx = tid >> 1;
    const int w_half = tid & 1;
    const int w_swiz = w_row_idx & 7;
    const int w_global_row = n_base + w_row_idx;
    const uint8_t* w_my_row = (w_global_row < d_model)
        ? (wd_exp + static_cast<size_t>(w_global_row) * row_stride)
        : nullptr;

    const int x_m_off = tid >> 3;
    const int x_c8 = tid & 7;
    const int x_swiz_col = x_c8 ^ (x_m_off & 7);

    const int m0 = wm * 16;
    const int m1 = (kMTilesPerWave >= 2) ? (wm * 16 + 32) : 0;
    const int m2 = (kMTilesPerWave >= 3) ? (wm * 16 + 64) : 0;
    const int n0 = wn * 32;
    const int n1 = wn * 32 + 16;
    const int lane_mn = lane & 15;
    const int lane_hi = lane >> 4;
    const int lane_swiz = lane & 7;

    for (int s_base = s_begin; s_base < s_end; s_base += MT) {
        const int t_cur = min(MT, s_end - s_base);
        const int t_pad16 = (t_cur + 15) & ~15;
        if constexpr (ScatterMode) {
            if (tid < MT) {
                tok_ids_lds[tid] = (tid < t_cur) ? bucket_token_ids[s_base + tid] : 0;
                wt_lds[tid] = (tid < t_cur) ? bucket_weights[s_base + tid] : 0.0f;
            }
        }
        if (tid < MT) {
            x_scale_lds[tid] = 1.0f;
        }
        if (tid < 128) {
            w_scale_lds[tid] = 1.0f;
        }
        if (tid == 0) {
            tile_scaled[0] = 0;
            tile_scaled[1] = 0;
        }
        __syncthreads();

        WmmaFloat8 acc0[kMTilesPerWave];
        WmmaFloat8 acc1[kMTilesPerWave];
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            acc0[mi] = WmmaFloat8{};
            acc1[mi] = WmmaFloat8{};
        }

        const int active_m = (kMTilesPerWave >= 3 && m2 < t_cur) ? 3
                           : (kMTilesPerWave >= 2 && m1 < t_cur) ? 2
                           : (m0 < t_cur) ? 1 : 0;

        const int s_row0 = s_base + x_m_off;
        const __half* x_col_base = bucket_inter_f16 + x_c8 * 8;

        for (int k_base = 0; k_base < d_ff; k_base += 64) {
            const int k_tile = k_base >> 6;
            const int parity = k_tile & 1;
            int any_scaled = 0;

            const bool k_valid = (k_base + x_c8 * 8) < d_ff;
            const __half* x_col_k = x_col_base + k_base;
            uint4 x_r[MT / 32];
#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int m = pass * 32 + x_m_off;
                x_r[pass] = (m < t_cur && k_valid)
                    ? load_u4(x_col_k + static_cast<size_t>(s_row0 + pass * 32) * d_ff)
                    : make_uint4(0u, 0u, 0u, 0u);
            }

#pragma unroll
            for (int pass = 0; pass < MT / 32; ++pass) {
                const int m = pass * 32 + x_m_off;
                if (m < t_pad16) {
                    x_lds[m][x_swiz_col] = x_r[pass];
                }
            }

            float w_scale = 1.0f;
            dequant_k64_half_to_f16<Type, false, SoaWeights>(w_my_row, k_base, num_blk32, w_half, w_swiz, lut_lds,
                                                             w_lds[w_row_idx], w_scale, any_scaled);
            if (w_scale != 1.0f && w_half == 0) {
                w_scale_lds[w_row_idx] = w_scale;
            }
            if (inter_scales != nullptr && x_c8 == 0) {
#pragma unroll
                for (int pass = 0; pass < MT / 32; ++pass) {
                    const int m = pass * 32 + x_m_off;
                    if (m < t_cur) {
                        const float xs = inter_scales[static_cast<size_t>(s_row0 + pass * 32) * n_k64 + k_tile];
                        if (xs != 1.0f) {
                            x_scale_lds[m] = xs;
                            any_scaled = 1;
                        }
                    }
                }
            }
            if (any_scaled) {
                tile_scaled[parity] = 1;
            }
            if (tid == 0) {
                tile_scaled[1 - parity] = 0;
            }
            __syncthreads();

            const int is_scaled = tile_scaled[parity];
            if (is_scaled != 0 && active_m > 0) {
                wmma_scale_acc_2n<true>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n0, n1, lane, acc0, acc1);
            }
            if constexpr (kMTilesPerWave == 3) {
                if (active_m == 3) {
                    wmma_k64_2n<3>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                } else if (active_m == 2) {
                    wmma_k64_2n<2>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                } else if (active_m == 1) {
                    wmma_k64_2n<1>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                }
            } else {
                if (active_m == 1) {
                    wmma_k64_2n<1>(x_lds, w_lds, m0, m1, m2, n0, n1, lane_mn, lane_hi, lane_swiz, acc0, acc1);
                }
            }
            if (is_scaled != 0) {
                if (active_m > 0) {
                    wmma_scale_acc_2n<false>(x_scale_lds, w_scale_lds, m0, m1, m2, active_m, n0, n1, lane, acc0, acc1);
                }
                __syncthreads();
                if (tid < MT) x_scale_lds[tid] = 1.0f;
                if (tid < 128) w_scale_lds[tid] = 1.0f;
            }
            if (k_base + 64 < d_ff) __syncthreads();
        }

        const int c0 = n_base + n0 + ActiveWmma::c_col(lane);
        const int c1 = n_base + n1 + ActiveWmma::c_col(lane);
        const int m_bases[3] = {m0, m1, m2};
#pragma unroll
        for (int mi = 0; mi < kMTilesPerWave; ++mi) {
            if (mi < active_m) {
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const int m_local = m_bases[mi] + ActiveWmma::c_row(lane, g);
                    if (m_local < t_cur) {
                        if constexpr (ScatterMode) {
                            const size_t tok_off = static_cast<size_t>(tok_ids_lds[m_local]) * d_model;
                            const float wt = wt_lds[m_local];
                            if (c0 < d_model) atomicAdd(bucket_out + tok_off + c0, wt * acc0[mi][g]);
                            if (c1 < d_model) atomicAdd(bucket_out + tok_off + c1, wt * acc1[mi][g]);
                        } else {
                            const size_t slot_off = static_cast<size_t>(s_base + m_local) * d_model;
                            if (c0 < d_model) bucket_out[slot_off + c0] = acc0[mi][g];
                            if (c1 < d_model) bucket_out[slot_off + c1] = acc1[mi][g];
                        }
                    }
                }
            }
        }
        if (s_base + MT < s_end) __syncthreads();
    }
}

template <GgmlType Type, bool SoaWeights = false>
void launch_moe_prefill_gate_up_f16_typed(const uint8_t* wg, const uint8_t* wu,
                                          const __half* x_f16,
                                          const int32_t* expert_offsets,
                                          const int32_t* bucket_token_ids,
                                          __half* bucket_inter_f16,
                                          float* inter_scales,
                                          int experts, int d_ff, int d_model,
                                          int total_assignments,
                                          hipStream_t stream) {
    if (!g4::gpu_arch::is_supported_wmma_arch()) {
        throw std::runtime_error("quant_moe_prefill_gate_up_silu_f16: requires RDNA3/RDNA4 WMMA architecture");
    }
    const void* lut = lut_ptr_for_type(Type);
    const dim3 grid((d_ff + 63) / 64, experts);
    if (total_assignments >= experts * 28) {
        hipLaunchKernelGGL((k_moe_prefill_gate_up_silu_f16_wmma<Type, 96, SoaWeights>), grid, dim3(256), 0, stream,
                           wg, wu, x_f16, expert_offsets, bucket_token_ids, lut,
                           bucket_inter_f16, inter_scales, d_ff, d_model);
    } else {
        hipLaunchKernelGGL((k_moe_prefill_gate_up_silu_f16_wmma<Type, 32, SoaWeights>), grid, dim3(256), 0, stream,
                           wg, wu, x_f16, expert_offsets, bucket_token_ids, lut,
                           bucket_inter_f16, inter_scales, d_ff, d_model);
    }
}

template <GgmlType Type, bool SoaWeights = false>
void launch_moe_prefill_down_f16_typed(const uint8_t* wd,
                                       const __half* bucket_inter_f16,
                                       const float* inter_scales,
                                       const int32_t* expert_offsets,
                                       const int32_t* bucket_token_ids,
                                       const float* bucket_weights,
                                       float* bucket_out,
                                       int experts, int d_model, int d_ff,
                                       int total_assignments,
                                       hipStream_t stream) {
    if (!g4::gpu_arch::is_supported_wmma_arch()) {
        throw std::runtime_error("quant_moe_prefill_down_f16: requires RDNA3/RDNA4 WMMA architecture");
    }
    const void* lut = lut_ptr_for_type(Type);
    const dim3 grid((d_model + 127) / 128, experts);
    const bool scatter = (bucket_token_ids != nullptr && bucket_weights != nullptr);
    if (total_assignments >= experts * 28) {
        if (scatter) {
            hipLaunchKernelGGL((k_moe_prefill_down_f16_wmma<Type, 96, true, SoaWeights>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids,
                               bucket_weights, lut, bucket_out, d_model, d_ff);
        } else {
            hipLaunchKernelGGL((k_moe_prefill_down_f16_wmma<Type, 96, false, SoaWeights>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids,
                               bucket_weights, lut, bucket_out, d_model, d_ff);
        }
    } else {
        if (scatter) {
            hipLaunchKernelGGL((k_moe_prefill_down_f16_wmma<Type, 32, true, SoaWeights>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids,
                               bucket_weights, lut, bucket_out, d_model, d_ff);
        } else {
            hipLaunchKernelGGL((k_moe_prefill_down_f16_wmma<Type, 32, false, SoaWeights>), grid, dim3(256), 0, stream,
                               wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids,
                               bucket_weights, lut, bucket_out, d_model, d_ff);
        }
    }
}

// ============================================================================
// Phase 5B: Lossless 16B-Aligned SoA Repacking & Decode GEMVs (Q8_0 & Q6_K)
// ============================================================================

template <bool RowLocal>
__global__ __launch_bounds__(256)
void k_repack_q8_0_to_soa(const uint8_t* __restrict__ src_packed,
                          uint8_t* __restrict__ dst_soa,
                          int rows,
                          int num_blk32,
                          size_t exp_stride_bytes) {
    const int e = static_cast<int>(blockIdx.y);
    const uint8_t* src_exp = src_packed + static_cast<size_t>(e) * exp_stride_bytes;
    uint8_t* dst_exp = dst_soa + static_cast<size_t>(e) * exp_stride_bytes;
    const size_t total_blk32 = static_cast<size_t>(rows) * static_cast<size_t>(num_blk32);

    const int tid = static_cast<int>(threadIdx.x);
    const size_t blk_idx = static_cast<size_t>(blockIdx.x) * 128u + static_cast<size_t>(tid >> 1);
    const int half = tid & 1;
    if (blk_idx >= total_blk32) return;

    const uint8_t* bp = src_exp + blk_idx * sizeof(BlockQ8_0);
    if constexpr (RowLocal) {
        const size_t row = blk_idx / static_cast<size_t>(num_blk32);
        const size_t bi  = blk_idx - row * static_cast<size_t>(num_blk32);
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
        uint8_t* dst_row = dst_exp + row * row_stride;
        uint4* dst_qs_u4 = reinterpret_cast<uint4*>(dst_row);
        uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_row + static_cast<size_t>(num_blk32) * 32u);
        dst_qs_u4[bi * 2u + static_cast<size_t>(half)] = load_u4(bp + 2 + half * 16);
        if (half == 0) dst_d[bi] = load_u16(bp);
    } else {
        uint4* dst_qs_u4 = reinterpret_cast<uint4*>(dst_exp);
        uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_exp + total_blk32 * 32u);
        dst_qs_u4[blk_idx * 2u + static_cast<size_t>(half)] = load_u4(bp + 2 + half * 16);
        if (half == 0) dst_d[blk_idx] = load_u16(bp);
    }
}

template <bool RowLocal>
__global__ __launch_bounds__(256)
void k_repack_q6_K_to_soa(const uint8_t* __restrict__ src_packed,
                          uint8_t* __restrict__ dst_soa,
                          int rows,
                          int num_sb,
                          size_t exp_stride_bytes) {
    const int e = static_cast<int>(blockIdx.y);
    const uint8_t* src_exp = src_packed + static_cast<size_t>(e) * exp_stride_bytes;
    uint8_t* dst_exp = dst_soa + static_cast<size_t>(e) * exp_stride_bytes;
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    const int tid = static_cast<int>(threadIdx.x);
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(tid >> 3);
    const int sub8 = tid & 7;
    if (sb_idx >= total_sb) return;

    const uint8_t* bp = src_exp + sb_idx * sizeof(BlockQ6_K);
    if constexpr (RowLocal) {
        const size_t row = sb_idx / static_cast<size_t>(num_sb);
        const size_t sb  = sb_idx - row * static_cast<size_t>(num_sb);
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
        uint8_t* dst_row = dst_exp + row * row_stride;
        uint4* dst_ql_u4 = reinterpret_cast<uint4*>(dst_row);
        uint4* dst_qh_u4 = reinterpret_cast<uint4*>(dst_row + static_cast<size_t>(num_sb) * 128u);
        uint4* dst_sc_u4 = reinterpret_cast<uint4*>(dst_row + static_cast<size_t>(num_sb) * 192u);
        uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_row + static_cast<size_t>(num_sb) * 208u);
        dst_ql_u4[sb * 8u + static_cast<size_t>(sub8)] = load_u4(bp + sub8 * 16);
        if (sub8 < 4) {
            dst_qh_u4[sb * 4u + static_cast<size_t>(sub8)] = load_u4(bp + 128 + sub8 * 16);
        } else if (sub8 == 4) {
            dst_sc_u4[sb] = load_u4(bp + 192);
        } else if (sub8 == 5) {
            dst_d[sb] = load_u16(bp + 208);
        }
    } else {
        uint4* dst_ql_u4 = reinterpret_cast<uint4*>(dst_exp);
        uint4* dst_qh_u4 = reinterpret_cast<uint4*>(dst_exp + total_sb * 128u);
        uint4* dst_sc_u4 = reinterpret_cast<uint4*>(dst_exp + total_sb * 192u);
        uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_exp + total_sb * 208u);
        dst_ql_u4[sb_idx * 8u + static_cast<size_t>(sub8)] = load_u4(bp + sub8 * 16);
        if (sub8 < 4) {
            dst_qh_u4[sb_idx * 4u + static_cast<size_t>(sub8)] = load_u4(bp + 128 + sub8 * 16);
        } else if (sub8 == 4) {
            dst_sc_u4[sb_idx] = load_u4(bp + 192);
        } else if (sub8 == 5) {
            dst_d[sb_idx] = load_u16(bp + 208);
        }
    }
}

template <bool RowLocal>
__global__ __launch_bounds__(256)
void k_repack_iq3_xxs_to_soa(const uint8_t* __restrict__ src_packed,
                             uint8_t* __restrict__ dst_soa,
                             int rows,
                             int num_sb,
                             size_t exp_stride_bytes) {
    const int e = static_cast<int>(blockIdx.y);
    const uint8_t* src_exp = src_packed + static_cast<size_t>(e) * exp_stride_bytes;
    uint8_t* dst_exp = dst_soa + static_cast<size_t>(e) * exp_stride_bytes;
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    const int tid = static_cast<int>(threadIdx.x);
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(tid >> 3);
    const int sub8 = tid & 7;
    if (sb_idx >= total_sb) return;

    const uint8_t* bp = src_exp + sb_idx * sizeof(BlockIQ3_XXS);
    const uint2 qv = load_u2(bp + 2 + sub8 * 8);
    const uint32_t aux = load_u32(bp + 66 + sub8 * 4);
    if constexpr (RowLocal) {
        const size_t row = sb_idx / static_cast<size_t>(num_sb);
        const size_t sb  = sb_idx - row * static_cast<size_t>(num_sb);
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_XXS);
        uint8_t* dst_row = dst_exp + row * row_stride;
        __builtin_memcpy(dst_row + sb * 64u + static_cast<size_t>(sub8) * 8u, &qv, sizeof(uint2));
        __builtin_memcpy(dst_row + static_cast<size_t>(num_sb) * 64u + sb * 32u + static_cast<size_t>(sub8) * 4u, &aux, sizeof(uint32_t));
        if (sub8 == 0) {
            const uint16_t d = load_u16(bp);
            __builtin_memcpy(dst_row + static_cast<size_t>(num_sb) * 96u + sb * 2u, &d, sizeof(uint16_t));
        }
    } else {
        __builtin_memcpy(dst_exp + sb_idx * 64u + static_cast<size_t>(sub8) * 8u, &qv, sizeof(uint2));
        __builtin_memcpy(dst_exp + total_sb * 64u + sb_idx * 32u + static_cast<size_t>(sub8) * 4u, &aux, sizeof(uint32_t));
        if (sub8 == 0) {
            const uint16_t d = load_u16(bp);
            __builtin_memcpy(dst_exp + total_sb * 96u + sb_idx * 2u, &d, sizeof(uint16_t));
        }
    }
}

template <bool RowLocal>
__global__ __launch_bounds__(256)
void k_repack_iq3_s_to_soa(const uint8_t* __restrict__ src_packed,
                           uint8_t* __restrict__ dst_soa,
                           int rows,
                           int num_sb,
                           size_t exp_stride_bytes) {
    const int e = static_cast<int>(blockIdx.y);
    const uint8_t* src_exp = src_packed + static_cast<size_t>(e) * exp_stride_bytes;
    uint8_t* dst_exp = dst_soa + static_cast<size_t>(e) * exp_stride_bytes;
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    const int tid = static_cast<int>(threadIdx.x);
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(tid >> 3);
    const int sub8 = tid & 7;
    if (sb_idx >= total_sb) return;

    const uint8_t* bp = src_exp + sb_idx * sizeof(BlockIQ3_S);
    const uint2 qv = load_u2(bp + 2 + sub8 * 8);
    const uint32_t s4 = load_u32(bp + 74 + sub8 * 4);
    const uint8_t qh = bp[66 + sub8];
    if constexpr (RowLocal) {
        const size_t row = sb_idx / static_cast<size_t>(num_sb);
        const size_t sb  = sb_idx - row * static_cast<size_t>(num_sb);
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ3_S);
        uint8_t* dst_row = dst_exp + row * row_stride;
        __builtin_memcpy(dst_row + sb * 64u + static_cast<size_t>(sub8) * 8u, &qv, sizeof(uint2));
        __builtin_memcpy(dst_row + static_cast<size_t>(num_sb) * 64u + sb * 32u + static_cast<size_t>(sub8) * 4u, &s4, sizeof(uint32_t));
        dst_row[static_cast<size_t>(num_sb) * 96u + sb * 8u + static_cast<size_t>(sub8)] = qh;
        if (sub8 == 0) {
            const uint32_t sc32 = load_u32(bp + 106);
            const uint16_t d = load_u16(bp);
            __builtin_memcpy(dst_row + static_cast<size_t>(num_sb) * 104u + sb * 4u, &sc32, sizeof(uint32_t));
            __builtin_memcpy(dst_row + static_cast<size_t>(num_sb) * 108u + sb * 2u, &d, sizeof(uint16_t));
        }
    } else {
        __builtin_memcpy(dst_exp + sb_idx * 64u + static_cast<size_t>(sub8) * 8u, &qv, sizeof(uint2));
        __builtin_memcpy(dst_exp + total_sb * 64u + sb_idx * 32u + static_cast<size_t>(sub8) * 4u, &s4, sizeof(uint32_t));
        dst_exp[total_sb * 96u + sb_idx * 8u + static_cast<size_t>(sub8)] = qh;
        if (sub8 == 0) {
            const uint32_t sc32 = load_u32(bp + 106);
            const uint16_t d = load_u16(bp);
            __builtin_memcpy(dst_exp + total_sb * 104u + sb_idx * 4u, &sc32, sizeof(uint32_t));
            __builtin_memcpy(dst_exp + total_sb * 108u + sb_idx * 2u, &d, sizeof(uint16_t));
        }
    }
}

template <bool RowLocal>
__global__ __launch_bounds__(256)
void k_repack_iq4_xs_to_soa(const uint8_t* __restrict__ src_packed,
                            uint8_t* __restrict__ dst_soa,
                            int rows,
                            int num_sb,
                            size_t exp_stride_bytes) {
    const int e = static_cast<int>(blockIdx.y);
    const uint8_t* src_exp = src_packed + static_cast<size_t>(e) * exp_stride_bytes;
    uint8_t* dst_exp = dst_soa + static_cast<size_t>(e) * exp_stride_bytes;
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);

    const int tid = static_cast<int>(threadIdx.x);
    const size_t sb_idx = static_cast<size_t>(blockIdx.x) * 32u + static_cast<size_t>(tid >> 3);
    const int sub8 = tid & 7;
    if (sb_idx >= total_sb) return;

    const uint8_t* bp = src_exp + sb_idx * sizeof(BlockIQ4_XS);
    const uint4 qv = load_u4(bp + 8 + sub8 * 16);
    if constexpr (RowLocal) {
        const size_t row = sb_idx / static_cast<size_t>(num_sb);
        const size_t sb  = sb_idx - row * static_cast<size_t>(num_sb);
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockIQ4_XS);
        uint8_t* dst_row = dst_exp + row * row_stride;
        reinterpret_cast<uint4*>(dst_row)[sb * 8u + static_cast<size_t>(sub8)] = qv;
        if (sub8 == 0) {
            reinterpret_cast<uint2*>(dst_row + static_cast<size_t>(num_sb) * 128u)[sb] = load_u2(bp);
        }
    } else {
        reinterpret_cast<uint4*>(dst_exp)[sb_idx * 8u + static_cast<size_t>(sub8)] = qv;
        if (sub8 == 0) {
            reinterpret_cast<uint2*>(dst_exp + total_sb * 128u)[sb_idx] = load_u2(bp);
        }
    }
}

// Pure 16B-aligned uint4 Q8_0 SoA dot (2 lanes per 32-elem block, ZERO unaligned byte-stitching!).
// Bulk-only NT: qs (32/34 = 94.1% of weight) bypasses MALL when NonTemporal=true, while small
// shared FP16 scale d (2/34 = 5.9%, shared across 2 lanes & 64 blocks/128B line) stays L1-cached.
template <bool NonTemporal = false>
__device__ __forceinline__ float dot_q8_0_soa_2lanes_reg(const uint4* __restrict__ qs_row_u4,
                                                         const uint16_t* __restrict__ d_row,
                                                         int bi, int sub2,
                                                         int32_t u0, int32_t u1,
                                                         int32_t u2, int32_t u3,
                                                         float dx) {
    const uint4 w4 = load_aligned_u4<NonTemporal>(qs_row_u4 + static_cast<size_t>(bi) * 2u + static_cast<size_t>(sub2));
    const float dw = fp16_bits_to_f32(load_aligned_u16<NonTemporal>(d_row + bi));
    int32_t sumi = arch_dp4a(static_cast<int32_t>(w4.x), u0, 0);
    sumi = arch_dp4a(static_cast<int32_t>(w4.y), u1, sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.z), u2, sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.w), u3, sumi);
    return (dw * dx) * static_cast<float>(sumi);
}

template <int SubwarpSize, int RowsPerSub, int Threads, bool RowLocal, bool NonTemporal = false>
__global__ __launch_bounds__(Threads)
void k_gemv_q8_0_soa_reg(const uint8_t* __restrict__ w_soa,
                         const BlockQ8_1* __restrict__ x_q8_global,
                         float* __restrict__ y,
                         int rows, int cols,
                         int add_residual) {
    static_assert(SubwarpSize == 16 || SubwarpSize == 32);
    constexpr int kSubwarpsPerCta = Threads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarpsPerCta * RowsPerSub;
    constexpr int kBlkStride = SubwarpSize >> 1;

    const int tid = static_cast<int>(threadIdx.x);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;
    const int b = static_cast<int>(blockIdx.y);

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint4* qs_base = reinterpret_cast<const uint4*>(w_soa);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_soa + static_cast<size_t>(rows) * cols);
    const size_t row_u4_stride = static_cast<size_t>(num_blk32) * 2u;

    const int sub2 = sub_lane & 1;
    const int blk_off_lane = sub_lane >> 1;
    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    for (int bi = blk_off_lane; bi < num_blk32; bi += kBlkStride) {
        int32_t u0, u1, u2, u3;
        float dx;
        load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
#pragma unroll
        for (int r = 0; r < RowsPerSub; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        reinterpret_cast<const uint4*>(rp),
                        reinterpret_cast<const uint16_t*>(rp + cols),
                        bi, sub2, u0, u1, u2, u3, dx);
                } else {
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        qs_base + static_cast<size_t>(row) * row_u4_stride,
                        d_base + static_cast<size_t>(row) * num_blk32,
                        bi, sub2, u0, u1, u2, u3, dx);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) {
        acc[r] = subwarp_reduce_sum<SubwarpSize>(acc[r]);
        const int row = base_row + r;
        if (sub_lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + acc[r]) : acc[r];
        }
    }
}

template <int WavesPerRow, int RowsPerCta, bool RowLocal, bool NonTemporal = false>
__global__ __launch_bounds__(WavesPerRow * 32)
void k_gemv_q8_0_soa_multiwave(const uint8_t* __restrict__ w_soa,
                               const BlockQ8_1* __restrict__ x_q8_global,
                               float* __restrict__ y,
                               int rows, int cols,
                               int add_residual) {
    static_assert(WavesPerRow == 2 || WavesPerRow == 4 || WavesPerRow == 8);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * RowsPerCta;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint4* qs_base = reinterpret_cast<const uint4*>(w_soa);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_soa + static_cast<size_t>(rows) * cols);
    const size_t row_u4_stride = static_cast<size_t>(num_blk32) * 2u;

    const int sub2 = lane & 1;
    const int blk_off_lane = wave * 16 + (lane >> 1);
    constexpr int kBlkStride = WavesPerRow * 16;
    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    float acc[RowsPerCta];
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) acc[r] = 0.0f;

    for (int bi = blk_off_lane; bi < num_blk32; bi += kBlkStride) {
        int32_t u0, u1, u2, u3;
        float dx;
        load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
#pragma unroll
        for (int r = 0; r < RowsPerCta; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        reinterpret_cast<const uint4*>(rp),
                        reinterpret_cast<const uint16_t*>(rp + cols),
                        bi, sub2, u0, u1, u2, u3, dx);
                } else {
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        qs_base + static_cast<size_t>(row) * row_u4_stride,
                        d_base + static_cast<size_t>(row) * num_blk32,
                        bi, sub2, u0, u1, u2, u3, dx);
                }
            }
        }
    }

    __shared__ float wave_part[RowsPerCta][WavesPerRow];
#pragma unroll
    for (int r = 0; r < RowsPerCta; ++r) {
        const float v = subwarp_reduce_sum<32>(acc[r]);
        if (lane == 0) wave_part[r][wave] = v;
    }
    __syncthreads();

    if (wave == 0 && lane < RowsPerCta) {
        const int r = lane;
        const int row = base_row + r;
        if (row < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int wi = 0; wi < WavesPerRow; ++wi) sum += wave_part[r][wi];
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + sum) : sum;
        }
    }
}

template <int RowsPerWave, int WavesPerCta, bool RowLocal, bool NonTemporal = false>
__global__ __launch_bounds__(WavesPerCta * 32)
void k_gemv_q8_0_soa_qkv(const uint8_t* __restrict__ w_q_soa,
                         const uint8_t* __restrict__ w_k_soa,
                         const uint8_t* __restrict__ w_v_soa,
                         const BlockQ8_1* __restrict__ x_q8_global,
                         float* __restrict__ y_q,
                         float* __restrict__ y_k,
                         float* __restrict__ y_v,
                         int rows_q, int rows_k, int rows_v,
                         int cta_q, int cta_qk,
                         int cols) {
    constexpr int kRowsPerCta = WavesPerCta * RowsPerWave;
    const int bx = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_cur;
    float* y_cur;
    int rows_cur;
    int local_bx;
    if (bx < cta_q) {
        w_cur = w_q_soa; y_cur = y_q; rows_cur = rows_q; local_bx = bx;
    } else if (bx < cta_qk) {
        w_cur = w_k_soa; y_cur = y_k; rows_cur = rows_k; local_bx = bx - cta_q;
    } else {
        w_cur = w_v_soa; y_cur = y_v; rows_cur = rows_v; local_bx = bx - cta_qk;
    }

    const int base_row = local_bx * kRowsPerCta + wave * RowsPerWave;
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const uint4* qs_base = reinterpret_cast<const uint4*>(w_cur);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_cur + static_cast<size_t>(rows_cur) * cols);
    const size_t row_u4_stride = static_cast<size_t>(num_blk32) * 2u;

    const int sub2 = lane & 1;
    const int blk_off_lane = lane >> 1;
    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    float acc[RowsPerWave];
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) acc[r] = 0.0f;

    for (int bi = blk_off_lane; bi < num_blk32; bi += 16) {
        int32_t u0, u1, u2, u3;
        float dx;
        load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const int row = base_row + r;
            if (row < rows_cur) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_cur + static_cast<size_t>(row) * row_stride;
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        reinterpret_cast<const uint4*>(rp),
                        reinterpret_cast<const uint16_t*>(rp + cols),
                        bi, sub2, u0, u1, u2, u3, dx);
                } else {
                    acc[r] += dot_q8_0_soa_2lanes_reg<NonTemporal>(
                        qs_base + static_cast<size_t>(row) * row_u4_stride,
                        d_base + static_cast<size_t>(row) * num_blk32,
                        bi, sub2, u0, u1, u2, u3, dx);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        acc[r] = subwarp_reduce_sum<32>(acc[r]);
        const int row = base_row + r;
        if (lane == 0 && row < rows_cur) {
            y_cur[static_cast<size_t>(b) * rows_cur + row] = acc[r];
        }
    }
}

// Pure 16B-aligned uint4 Q6_K SoA dot (8 lanes/super-block, 0 shuffles, 4 super-blocks/wave32!).
// Bulk-only NT: ql (128B) & qh (64B) = 91.4% of Q6_K bypass MALL when NonTemporal=true, while
// small shared metadata scales (16B) & d (2B) stay L0/L1-cached (zero extra VGPRs, zero NT stalls).
template <bool NonTemporal>
__device__ __forceinline__ float dot_q6_K_soa_8lanes_compute(uint4 ql_v, uint4 qh_v,
                                                             float s_lo, float s_hi, float d,
                                                             int is_hi32,
                                                             uint4 u_lo, uint4 u_hi,
                                                             float d_lo, float d_hi) {
    const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
    const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
    const uint32_t ul_arr[4] = {u_lo.x, u_lo.y, u_lo.z, u_lo.w};
    const uint32_t uh_arr[4] = {u_hi.x, u_hi.y, u_hi.z, u_hi.w};
    int32_t sumi_lo = 0, sumi_hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
        const int32_t qlo = q6_to_signed4((ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u));
        const int32_t qhi = q6_to_signed4(((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u));
        sumi_lo = arch_dp4a(qlo, static_cast<int32_t>(ul_arr[i]), sumi_lo);
        sumi_hi = arch_dp4a(qhi, static_cast<int32_t>(uh_arr[i]), sumi_hi);
    }
    return d * __builtin_fmaf(d_lo * s_lo, static_cast<float>(sumi_lo),
                              (d_hi * s_hi) * static_cast<float>(sumi_hi));
}

template <bool NonTemporal>
__device__ __forceinline__ float dot_q6_K_soa_8lanes_reg(const uint4* __restrict__ ql_u4,
                                                         const uint4* __restrict__ qh_u4,
                                                         const int8_t* __restrict__ sc_base,
                                                         const uint16_t* __restrict__ d_base,
                                                         size_t sb_idx,
                                                         int sub8,
                                                         int is_hi32,
                                                         int qh_idx,
                                                         int sc_lo_idx,
                                                         uint4 u_lo, uint4 u_hi,
                                                         float d_lo, float d_hi) {
    const uint4 ql_v = load_aligned_u4<NonTemporal>(ql_u4 + sb_idx * 8u + static_cast<size_t>(sub8));
    const uint4 qh_v = load_aligned_u4<NonTemporal>(qh_u4 + sb_idx * 4u + static_cast<size_t>(qh_idx));
    const int8_t* sc_p = sc_base + sb_idx * 16u;
    const float s_lo = static_cast<float>(sc_p[sc_lo_idx]);
    const float s_hi = static_cast<float>(sc_p[sc_lo_idx + 4]);
    const float d = fp16_bits_to_f32(d_base[sb_idx]);
    return dot_q6_K_soa_8lanes_compute<NonTemporal>(ql_v, qh_v, s_lo, s_hi, d, is_hi32, u_lo, u_hi, d_lo, d_hi);
}

template <int RowsPerWave, int WavesPerCta, bool NonTemporal, bool RowLocal>
__global__ __launch_bounds__(WavesPerCta * 32)
void k_gemv_q6_K_soa_reg(const uint8_t* __restrict__ w_soa,
                         const BlockQ8_1* __restrict__ x_q8_global,
                         float* __restrict__ y,
                         int rows, int cols,
                         int add_residual) {
    constexpr int kRowsPerCta = WavesPerCta * RowsPerWave;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + wave * RowsPerWave;

    const int num_blk32 = cols >> 5;
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint4* ql_u4 = reinterpret_cast<const uint4*>(w_soa);
    const uint4* qh_u4 = reinterpret_cast<const uint4*>(w_soa + total_sb * 128u);
    const int8_t* sc_base = reinterpret_cast<const int8_t*>(w_soa + total_sb * 192u);
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_soa + total_sb * 208u);

    const int sub8 = lane & 7;
    const int sb_off = lane >> 3; // 0..3 (4 super-blocks per wave32!)
    const int n_half = sub8 >> 2;
    const int is_hi32 = (sub8 >> 1) & 1;
    const int half16 = sub8 & 1;
    const int qh_idx = (n_half << 1) | half16;
    const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
    const int x_blk_lo = (n_half << 2) + is_hi32;

    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    float acc[RowsPerWave];
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) acc[r] = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += 4) {
        const BlockQ8_1* x8 = x_q8_b + sb * 8;
        const BlockQ8_1& xb_lo = x8[x_blk_lo];
        const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
        const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
        const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
        const float d_lo = fp16_bits_to_f32(xb_lo.d);
        const float d_hi = fp16_bits_to_f32(xb_hi.d);
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const int row = base_row + r;
            if (row < rows) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
                    acc[r] += dot_q6_K_soa_8lanes_reg<NonTemporal>(
                        reinterpret_cast<const uint4*>(rp),
                        reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u),
                        reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u),
                        reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u),
                        static_cast<size_t>(sb),
                        sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                } else {
                    const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                    acc[r] += dot_q6_K_soa_8lanes_reg<NonTemporal>(
                        ql_u4, qh_u4, sc_base, d_base, sb_abs,
                        sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        acc[r] = subwarp_reduce_sum<32>(acc[r]);
        const int row = base_row + r;
        if (lane == 0 && row < rows) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + acc[r]) : acc[r];
        }
    }
}

template <int WavesPerRow, bool NonTemporal, bool RowLocal>
__global__ __launch_bounds__(WavesPerRow * 32)
void k_gemv_q6_K_soa_multiwave(const uint8_t* __restrict__ w_soa,
                               const BlockQ8_1* __restrict__ x_q8_global,
                               float* __restrict__ y,
                               int rows, int cols,
                               int add_residual) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (row >= rows) return;

    const int num_blk32 = cols >> 5;
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const uint4* ql_u4 = RowLocal ? reinterpret_cast<const uint4*>(w_soa + static_cast<size_t>(row) * row_stride)
                                  : reinterpret_cast<const uint4*>(w_soa);
    const uint4* qh_u4 = RowLocal ? reinterpret_cast<const uint4*>(w_soa + static_cast<size_t>(row) * row_stride + static_cast<size_t>(num_sb) * 128u)
                                  : reinterpret_cast<const uint4*>(w_soa + total_sb * 128u);
    const int8_t* sc_base = RowLocal ? reinterpret_cast<const int8_t*>(w_soa + static_cast<size_t>(row) * row_stride + static_cast<size_t>(num_sb) * 192u)
                                     : reinterpret_cast<const int8_t*>(w_soa + total_sb * 192u);
    const uint16_t* d_base = RowLocal ? reinterpret_cast<const uint16_t*>(w_soa + static_cast<size_t>(row) * row_stride + static_cast<size_t>(num_sb) * 208u)
                                      : reinterpret_cast<const uint16_t*>(w_soa + total_sb * 208u);

    const int sub8 = lane & 7;
    const int sb_off = wave * 4 + (lane >> 3);
    constexpr int kSbStride = WavesPerRow * 4;
    const int n_half = sub8 >> 2;
    const int is_hi32 = (sub8 >> 1) & 1;
    const int half16 = sub8 & 1;
    const int qh_idx = (n_half << 1) | half16;
    const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
    const int x_blk_lo = (n_half << 2) + is_hi32;

    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;
    float acc = 0.0f;

    for (int sb = sb_off; sb < num_sb; sb += kSbStride) {
        const BlockQ8_1* x8 = x_q8_b + sb * 8;
        const BlockQ8_1& xb_lo = x8[x_blk_lo];
        const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
        const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
        const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
        const float d_lo = fp16_bits_to_f32(xb_lo.d);
        const float d_hi = fp16_bits_to_f32(xb_hi.d);
        const size_t sb_idx = RowLocal ? static_cast<size_t>(sb)
                                       : (static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb));
        acc += dot_q6_K_soa_8lanes_reg<NonTemporal>(
            ql_u4, qh_u4, sc_base, d_base, sb_idx,
            sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
    }

    __shared__ float wave_part[WavesPerRow];
    const float v = subwarp_reduce_sum<32>(acc);
    if (lane == 0) wave_part[wave] = v;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int wi = 0; wi < WavesPerRow; ++wi) sum += wave_part[wi];
        float* out = y + static_cast<size_t>(b) * rows + row;
        *out = add_residual ? (*out + sum) : sum;
    }
}

template <bool NonTemporalQ6K, bool RowLocalQ6K, bool RowLocalQ80>
__global__ __launch_bounds__(128)
void k_gemv_q6_K_q8_0_pair_soa(const uint8_t* __restrict__ w_q6k_soa,
                               const uint8_t* __restrict__ w_q8_0_soa,
                               const BlockQ8_1* __restrict__ x_q8_global,
                               float* __restrict__ y_q6k,
                               float* __restrict__ y_q8_0,
                               int rows_q6k, int rows_q8_0,
                               int cta_q6k, int cols) {
    const int bx = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_blk32 = cols >> 5;
    const BlockQ8_1* x_q8_b = x_q8_global + static_cast<size_t>(b) * num_blk32;

    if (bx < cta_q6k) {
        constexpr int kRowsPerSub = 2;
        constexpr int kRowsPerCta = 8;
        const int base_row = bx * kRowsPerCta + wave * kRowsPerSub;
        const int num_sb = cols >> 8;
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
        const size_t total_sb = static_cast<size_t>(rows_q6k) * static_cast<size_t>(num_sb);
        const uint4* ql_u4 = reinterpret_cast<const uint4*>(w_q6k_soa);
        const uint4* qh_u4 = reinterpret_cast<const uint4*>(w_q6k_soa + total_sb * 128u);
        const int8_t* sc_base = reinterpret_cast<const int8_t*>(w_q6k_soa + total_sb * 192u);
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_q6k_soa + total_sb * 208u);

        const int sub8 = lane & 7;
        const int sb_off = lane >> 3;
        const int n_half = sub8 >> 2;
        const int is_hi32 = (sub8 >> 1) & 1;
        const int half16 = sub8 & 1;
        const int qh_idx = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int x_blk_lo = (n_half << 2) + is_hi32;

        float acc[kRowsPerSub] = {0.0f, 0.0f};
        for (int sb = sb_off; sb < num_sb; sb += 4) {
            const BlockQ8_1* x8 = x_q8_b + sb * 8;
            const BlockQ8_1& xb_lo = x8[x_blk_lo];
            const BlockQ8_1& xb_hi = x8[x_blk_lo + 2];
            const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
            const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
            const float d_lo = fp16_bits_to_f32(xb_lo.d);
            const float d_hi = fp16_bits_to_f32(xb_hi.d);
#pragma unroll
            for (int r = 0; r < kRowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows_q6k) {
                    if constexpr (RowLocalQ6K) {
                        const uint8_t* rp = w_q6k_soa + static_cast<size_t>(row) * row_stride;
                        acc[r] += dot_q6_K_soa_8lanes_reg<NonTemporalQ6K>(
                            reinterpret_cast<const uint4*>(rp),
                            reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u),
                            reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u),
                            reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u),
                            static_cast<size_t>(sb),
                            sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                    } else {
                        const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                        acc[r] += dot_q6_K_soa_8lanes_reg<NonTemporalQ6K>(
                            ql_u4, qh_u4, sc_base, d_base, sb_abs,
                            sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kRowsPerSub; ++r) {
            acc[r] = subwarp_reduce_sum<32>(acc[r]);
            const int row = base_row + r;
            if (lane == 0 && row < rows_q6k) {
                y_q6k[static_cast<size_t>(b) * rows_q6k + row] = acc[r];
            }
        }
    } else {
        const int row = bx - cta_q6k;
        if (row >= rows_q8_0) return;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
        const uint4* qs_row = RowLocalQ80
            ? reinterpret_cast<const uint4*>(w_q8_0_soa + static_cast<size_t>(row) * row_stride)
            : (reinterpret_cast<const uint4*>(w_q8_0_soa) + static_cast<size_t>(row) * static_cast<size_t>(num_blk32) * 2u);
        const uint16_t* d_row = RowLocalQ80
            ? reinterpret_cast<const uint16_t*>(w_q8_0_soa + static_cast<size_t>(row) * row_stride + cols)
            : (reinterpret_cast<const uint16_t*>(w_q8_0_soa + static_cast<size_t>(rows_q8_0) * cols) + static_cast<size_t>(row) * num_blk32);
        const int sub2 = lane & 1;
        const int blk_off_lane = wave * 16 + (lane >> 1);

        float acc = 0.0f;
        for (int bi = blk_off_lane; bi < num_blk32; bi += 64) {
            int32_t u0, u1, u2, u3;
            float dx;
            load_half_blk32_q8_1(x_q8_b + bi, sub2, u0, u1, u2, u3, dx);
            acc += dot_q8_0_soa_2lanes_reg<NonTemporalQ6K>(qs_row, d_row, bi, sub2, u0, u1, u2, u3, dx);
        }
        __shared__ float wave_part[4];
        const float v = subwarp_reduce_sum<32>(acc);
        if (lane == 0) wave_part[wave] = v;
        __syncthreads();
        if (tid == 0) {
            y_q8_0[static_cast<size_t>(b) * rows_q8_0 + row] =
                wave_part[0] + wave_part[1] + wave_part[2] + wave_part[3];
        }
    }
}

// On-the-fly FP32-input SoA GEMV kernels for Q8_0 and Q6_K (used for T<=4 prefill tail chunks,
// generic quant_gemv_decode callers, and fp32_ref mode; 0 hipMalloc, 100% hipGraph-safe).
template <bool RowLocal, bool Fp32Ref>
__global__ __launch_bounds__(128)
void k_gemv_q8_0_soa_f32(const uint8_t* __restrict__ w_soa,
                         const float* __restrict__ x_f32,
                         float* __restrict__ y,
                         int rows, int cols,
                         int add_residual) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);
    const float* x_row = x_f32 + static_cast<size_t>(b) * static_cast<size_t>(cols);

    if constexpr (Fp32Ref) {
        const int row = static_cast<int>(blockIdx.x) * 4 + wave;
        if (row >= rows) return;
        const int blk_off = lane >> 4;
        const int j = lane & 15;
        float acc = 0.0f;
        const uint8_t* rp = RowLocal ? (w_soa + static_cast<size_t>(row) * row_stride) : nullptr;
        const size_t total_blk32 = static_cast<size_t>(rows) * static_cast<size_t>(num_blk32);
        for (int bi = blk_off; bi < num_blk32; bi += 2) {
            const int8_t* qs = nullptr;
            float d = 0.0f;
            if constexpr (RowLocal) {
                qs = reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(bi) * 32u);
                d = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + cols)[bi]);
            } else {
                const size_t ba = static_cast<size_t>(row) * static_cast<size_t>(num_blk32) + static_cast<size_t>(bi);
                qs = reinterpret_cast<const int8_t*>(w_soa + ba * 32u);
                d = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_soa + total_blk32 * 32u)[ba]);
            }
            const float* xb = x_row + static_cast<size_t>(bi) * 32u;
            acc = __builtin_fmaf(d * static_cast<float>(qs[j]),      xb[j],      acc);
            acc = __builtin_fmaf(d * static_cast<float>(qs[j + 16]), xb[j + 16], acc);
        }
        const float sum = subwarp_reduce_sum<32>(acc);
        if (lane == 0) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + sum) : sum;
        }
    } else {
        const int base_row = static_cast<int>(blockIdx.x) * 8 + wave * 2;
        const int sub2 = lane & 1;
        const int blk_off = lane >> 1;
        const uint4* qs_base = reinterpret_cast<const uint4*>(w_soa);
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_soa + static_cast<size_t>(rows) * cols);
        const size_t row_u4_stride = static_cast<size_t>(num_blk32) * 2u;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int bi = blk_off; bi < num_blk32; bi += 16) {
            int32_t u0, u1, u2, u3;
            float dx;
            quantize_half_blk32_reg(x_row + static_cast<size_t>(bi) * 32u, sub2, u0, u1, u2, u3, dx);
            if (base_row < rows) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_soa + static_cast<size_t>(base_row) * row_stride;
                    acc0 += dot_q8_0_soa_2lanes_reg<false>(
                        reinterpret_cast<const uint4*>(rp), reinterpret_cast<const uint16_t*>(rp + cols),
                        bi, sub2, u0, u1, u2, u3, dx);
                } else {
                    acc0 += dot_q8_0_soa_2lanes_reg<false>(
                        qs_base + static_cast<size_t>(base_row) * row_u4_stride,
                        d_base + static_cast<size_t>(base_row) * num_blk32,
                        bi, sub2, u0, u1, u2, u3, dx);
                }
            }
            if (base_row + 1 < rows) {
                if constexpr (RowLocal) {
                    const uint8_t* rp = w_soa + static_cast<size_t>(base_row + 1) * row_stride;
                    acc1 += dot_q8_0_soa_2lanes_reg<false>(
                        reinterpret_cast<const uint4*>(rp), reinterpret_cast<const uint16_t*>(rp + cols),
                        bi, sub2, u0, u1, u2, u3, dx);
                } else {
                    acc1 += dot_q8_0_soa_2lanes_reg<false>(
                        qs_base + static_cast<size_t>(base_row + 1) * row_u4_stride,
                        d_base + static_cast<size_t>(base_row + 1) * num_blk32,
                        bi, sub2, u0, u1, u2, u3, dx);
                }
            }
        }
        acc0 = subwarp_reduce_sum<32>(acc0);
        acc1 = subwarp_reduce_sum<32>(acc1);
        if (lane == 0) {
            if (base_row < rows) {
                float* out = y + static_cast<size_t>(b) * rows + base_row;
                *out = add_residual ? (*out + acc0) : acc0;
            }
            if (base_row + 1 < rows) {
                float* out = y + static_cast<size_t>(b) * rows + (base_row + 1);
                *out = add_residual ? (*out + acc1) : acc1;
            }
        }
    }
}

template <bool RowLocal, bool Fp32Ref>
__global__ __launch_bounds__(128)
void k_gemv_q6_K_soa_f32(const uint8_t* __restrict__ w_soa,
                         const float* __restrict__ x_f32,
                         float* __restrict__ y,
                         int rows, int cols,
                         int add_residual) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b = static_cast<int>(blockIdx.y);
    const int num_blk32 = cols >> 5;
    const int num_sb = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(BlockQ6_K);
    const size_t total_sb = static_cast<size_t>(rows) * static_cast<size_t>(num_sb);
    const float* x_row = x_f32 + static_cast<size_t>(b) * static_cast<size_t>(cols);

    if constexpr (Fp32Ref) {
        const int row = static_cast<int>(blockIdx.x) * 4 + wave;
        if (row >= rows) return;
        const int is = lane >> 4;
        float acc = 0.0f;
        for (int sb = 0; sb < num_sb; ++sb) {
            const uint8_t* ql_b = nullptr;
            const uint8_t* qh_b = nullptr;
            const int8_t*  sc_b = nullptr;
            float d = 0.0f;
            if constexpr (RowLocal) {
                const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
                ql_b = rp + static_cast<size_t>(sb) * 128u;
                qh_b = rp + static_cast<size_t>(num_sb) * 128u + static_cast<size_t>(sb) * 64u;
                sc_b = reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u + static_cast<size_t>(sb) * 16u);
                d = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u)[sb]);
            } else {
                const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                ql_b = w_soa + sb_abs * 128u;
                qh_b = w_soa + total_sb * 128u + sb_abs * 64u;
                sc_b = reinterpret_cast<const int8_t*>(w_soa + total_sb * 192u + sb_abs * 16u);
                d = fp16_bits_to_f32(reinterpret_cast<const uint16_t*>(w_soa + total_sb * 208u)[sb_abs]);
            }
            const float* xb = x_row + static_cast<size_t>(sb) * 256u;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint8_t* ql = ql_b + 64 * n;
                const uint8_t* qh = qh_b + 32 * n;
                const int8_t*  sc = sc_b + 8 * n;
                const float* xn = xb + 128 * n;
                const uint8_t ql0 = ql[lane];
                const uint8_t ql1 = ql[lane + 32];
                const uint8_t qhv = qh[lane];
                const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;
                acc = __builtin_fmaf(d * sc[is + 0] * static_cast<float>(q1), xn[lane +  0], acc);
                acc = __builtin_fmaf(d * sc[is + 2] * static_cast<float>(q2), xn[lane + 32], acc);
                acc = __builtin_fmaf(d * sc[is + 4] * static_cast<float>(q3), xn[lane + 64], acc);
                acc = __builtin_fmaf(d * sc[is + 6] * static_cast<float>(q4), xn[lane + 96], acc);
            }
        }
        const float sum = subwarp_reduce_sum<32>(acc);
        if (lane == 0) {
            float* out = y + static_cast<size_t>(b) * rows + row;
            *out = add_residual ? (*out + sum) : sum;
        }
    } else {
        __shared__ LdsQ8_1 x_lds[64];
        const int base_row = static_cast<int>(blockIdx.x) * 8 + wave * 2;
        const int sub8 = lane & 7;
        const int sb_off = lane >> 3;
        const int n_half = sub8 >> 2;
        const int is_hi32 = (sub8 >> 1) & 1;
        const int half16 = sub8 & 1;
        const int qh_idx = (n_half << 1) | half16;
        const int sc_lo_idx = (n_half << 3) | (sub8 & 3);
        const int x_blk_lo = (n_half << 2) + is_hi32;

        const uint4* ql_u4 = reinterpret_cast<const uint4*>(w_soa);
        const uint4* qh_u4 = reinterpret_cast<const uint4*>(w_soa + total_sb * 128u);
        const int8_t* sc_base = reinterpret_cast<const int8_t*>(w_soa + total_sb * 192u);
        const uint16_t* d_base = reinterpret_cast<const uint16_t*>(w_soa + total_sb * 208u);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += 64) {
            const int cur_b32 = min(64, num_blk32 - b32_0);
            quantize_slice_to_lds_q8_1(x_row + static_cast<size_t>(b32_0) * 32u, x_lds, cur_b32);
            __syncthreads();
            const int sb_start = b32_0 >> 3;
            const int sb_count = cur_b32 >> 3;
            for (int sb_l = sb_off; sb_l < sb_count; sb_l += 4) {
                const int sb = sb_start + sb_l;
                const LdsQ8_1* x8 = x_lds + sb_l * 8;
                const LdsQ8_1& xb_lo = x8[x_blk_lo];
                const LdsQ8_1& xb_hi = x8[x_blk_lo + 2];
                const uint4 u_lo = load_u4(xb_lo.qs + half16 * 16);
                const uint4 u_hi = load_u4(xb_hi.qs + half16 * 16);
                const float d_lo = xb_lo.d;
                const float d_hi = xb_hi.d;
                auto eval_row = [&](int row) -> float {
                    if constexpr (RowLocal) {
                        const uint8_t* rp = w_soa + static_cast<size_t>(row) * row_stride;
                        return dot_q6_K_soa_8lanes_reg<false>(
                            reinterpret_cast<const uint4*>(rp),
                            reinterpret_cast<const uint4*>(rp + static_cast<size_t>(num_sb) * 128u),
                            reinterpret_cast<const int8_t*>(rp + static_cast<size_t>(num_sb) * 192u),
                            reinterpret_cast<const uint16_t*>(rp + static_cast<size_t>(num_sb) * 208u),
                            static_cast<size_t>(sb), sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                    } else {
                        const size_t sb_abs = static_cast<size_t>(row) * static_cast<size_t>(num_sb) + static_cast<size_t>(sb);
                        return dot_q6_K_soa_8lanes_reg<false>(
                            ql_u4, qh_u4, sc_base, d_base, sb_abs,
                            sub8, is_hi32, qh_idx, sc_lo_idx, u_lo, u_hi, d_lo, d_hi);
                    }
                };
                if (base_row < rows)     acc0 += eval_row(base_row);
                if (base_row + 1 < rows) acc1 += eval_row(base_row + 1);
            }
            if (b32_0 + 64 < num_blk32) __syncthreads();
        }
        acc0 = subwarp_reduce_sum<32>(acc0);
        acc1 = subwarp_reduce_sum<32>(acc1);
        if (lane == 0) {
            if (base_row < rows) {
                float* out = y + static_cast<size_t>(b) * rows + base_row;
                *out = add_residual ? (*out + acc0) : acc0;
            }
            if (base_row + 1 < rows) {
                float* out = y + static_cast<size_t>(b) * rows + (base_row + 1);
                *out = add_residual ? (*out + acc1) : acc1;
            }
        }
    }
}

template <bool RowLocal, bool NonTemporal = false>
void launch_gemv_q8_0_soa_impl(const uint8_t* wp, const BlockQ8_1* x_q8,
                               float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (batch >= 2 && batch <= 32) {
        launch_gemv_q8_0_batched_dispatch<true, RowLocal, NonTemporal>(wp, x_q8, y, rows, cols, batch, add_res, stream);
        return;
    }
    if (rows <= 512 && cols >= 4096) {
        hipLaunchKernelGGL((k_gemv_q8_0_soa_multiwave<8, 1, RowLocal, NonTemporal>), dim3(rows, batch), dim3(256), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (rows <= 512 && cols >= 1024) {
        hipLaunchKernelGGL((k_gemv_q8_0_soa_multiwave<4, 1, RowLocal, NonTemporal>), dim3(rows, batch), dim3(128), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (cols >= 4096 && rows <= 4096) {
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_multiwave<8, 2, RowLocal, NonTemporal>), grid, dim3(256), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (rows >= 32768 && cols >= 1024 && cols <= 2048) {
        const dim3 grid((rows + 15) / 16, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_reg<32, 4, 128, RowLocal, NonTemporal>), grid, dim3(128), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (rows >= 4096 && cols >= 1024) {
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_reg<32, 2, 128, RowLocal, NonTemporal>), grid, dim3(128), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (cols <= 256) {
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_reg<16, 2, 64, RowLocal, NonTemporal>), grid, dim3(64), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else if (cols <= 512) {
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_reg<32, 1, 64, RowLocal, NonTemporal>), grid, dim3(64), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    } else {
        const dim3 grid((rows + 1) / 2, batch);
        hipLaunchKernelGGL((k_gemv_q8_0_soa_multiwave<2, 2, RowLocal, NonTemporal>), grid, dim3(64), 0, stream,
                           wp, x_q8, y, rows, cols, add_res);
    }
}

template <bool NonTemporal, bool RowLocal>
void launch_gemv_q6_K_soa_impl(const uint8_t* w_soa, const BlockQ8_1* x_q8,
                               float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (batch >= 2 && batch <= 32) {
        launch_gemv_q6_K_batched_dispatch<true, RowLocal, NonTemporal>(w_soa, x_q8, y, rows, cols, batch, add_res, stream);
        return;
    }
    if (rows < 1024 && cols >= 2048) {
        hipLaunchKernelGGL((k_gemv_q6_K_soa_multiwave<4, NonTemporal, RowLocal>), dim3(rows, batch), dim3(128), 0, stream,
                           w_soa, x_q8, y, rows, cols, add_res);
    } else if (rows >= 65536 && cols <= 2048) {
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q6_K_soa_reg<2, 4, NonTemporal, RowLocal>), grid, dim3(128), 0, stream,
                           w_soa, x_q8, y, rows, cols, add_res);
    } else {
        const dim3 grid((rows + 7) / 8, batch);
        hipLaunchKernelGGL((k_gemv_q6_K_soa_reg<2, 4, NonTemporal, RowLocal>), grid, dim3(128), 0, stream,
                           w_soa, x_q8, y, rows, cols, add_res);
    }
}

template <GgmlType Type, bool NonTemporal>
void launch_moe_gate_up_nt_typed(const uint8_t* wg, const uint8_t* wu,
                                 const BlockQ8_1* x_q8, const int32_t* ids,
                                 float* out, BlockQ8_1* out_q8_opt,
                                 int experts, int d_ff, int d_model, int batch, int top_k,
                                 hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    if (out_q8_opt != nullptr) {
        const dim3 grid((d_ff + 31) / 32, top_k, batch);
        hipLaunchKernelGGL((k_moe_gate_up_silu_q8_blk32<Type, NonTemporal>), grid, dim3(256), 0, stream,
                           wg, wu, x_q8, ids, lut, out, out_q8_opt, experts, d_ff, d_model, top_k);
        return;
    }
    constexpr int kRowsPerSub = (Type == GgmlType::IQ3_XXS) ? 2 : 1;
    constexpr int kRowsPerCta = 4 * kRowsPerSub;
    const dim3 grid((d_ff + kRowsPerCta - 1) / kRowsPerCta, top_k, batch);
    hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, kRowsPerSub, 64, true, NonTemporal>), grid, dim3(128), 0, stream,
                       wg, wu, nullptr, x_q8, ids, lut, out, experts, d_ff, d_model, top_k);
}

template <GgmlType Type, bool NonTemporal>
void launch_moe_down_nt_typed(const uint8_t* wd, const BlockQ8_1* hidden_q8,
                              const int32_t* ids, const float* weights, float* out,
                              int experts, int d_model, int d_ff, int batch, int top_k,
                              int add_res, hipStream_t stream, const float* cold_outputs) {
    const void* lut = lut_ptr_for_type(Type);
    if (top_k != 8) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1_nt: requires top_k == 8");
    }
    const dim3 grid((d_model + 3) / 4, batch);
    hipLaunchKernelGGL((k_moe_down_wsum_par8<Type, 4, true, NonTemporal>), grid, dim3(128), 0, stream,
                       wd, nullptr, hidden_q8, ids, weights, lut, out, experts, d_model, d_ff, add_res, cold_outputs);
}

template <GgmlType Type, bool NonTemporal, bool RowLocal>
void launch_moe_gate_up_soa_typed(const uint8_t* wg, const uint8_t* wu,
                                  const BlockQ8_1* x_q8, const int32_t* ids,
                                  float* out, BlockQ8_1* out_q8_opt,
                                  int experts, int d_ff, int d_model, int batch, int top_k,
                                  hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    if (out_q8_opt != nullptr) {
        const dim3 grid((d_ff + 31) / 32, top_k, batch);
        hipLaunchKernelGGL((k_moe_gate_up_silu_q8_blk32<Type, NonTemporal, true, RowLocal>), grid, dim3(256), 0, stream,
                           wg, wu, x_q8, ids, lut, out, out_q8_opt, experts, d_ff, d_model, top_k);
        return;
    }
    constexpr int kRowsPerSub = (Type == GgmlType::IQ3_XXS) ? 2 : 1;
    constexpr int kRowsPerCta = 4 * kRowsPerSub;
    const dim3 grid((d_ff + kRowsPerCta - 1) / kRowsPerCta, top_k, batch);
    hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, kRowsPerSub, 64, true, NonTemporal, true, RowLocal>), grid, dim3(128), 0, stream,
                       wg, wu, nullptr, x_q8, ids, lut, out, experts, d_ff, d_model, top_k);
}

template <GgmlType Type, bool FromPreQuant, bool NonTemporal, bool RowLocal>
void launch_moe_down_soa_typed(const uint8_t* wd,
                               const float* hidden_f32, const BlockQ8_1* hidden_q8,
                               const int32_t* ids, const float* weights, float* out,
                               int experts, int d_model, int d_ff, int batch, int top_k,
                               int add_res, hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    if (top_k != 8) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_soa: requires top_k == 8");
    }
    const dim3 grid((d_model + 3) / 4, batch);
    if constexpr (FromPreQuant) {
        hipLaunchKernelGGL((k_moe_down_wsum_par8<Type, 4, true, NonTemporal, true, RowLocal, false>), grid, dim3(128), 0, stream,
                           wd, nullptr, hidden_q8, ids, weights, lut, out, experts, d_model, d_ff, add_res, nullptr);
    } else {
        if (d_ff != 512) {
            throw std::invalid_argument("quant_moe_down_weighted_sum_soa: FP32 hidden path requires d_ff == 512");
        }
        hipLaunchKernelGGL((k_moe_down_wsum_par8<Type, 4, false, NonTemporal, true, RowLocal, true>), grid, dim3(128), 0, stream,
                           wd, hidden_f32, nullptr, ids, weights, lut, out, experts, d_model, d_ff, add_res, nullptr);
    }
}

} // namespace

// ============================================================================
// Public Host APIs
// ============================================================================

void quant_q8_1_vec(const float* x, BlockQ8_1* dst, int rows, int cols, hipStream_t stream) {
    if (!x || !dst) throw std::invalid_argument("quant_q8_1_vec: null pointer");
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        throw std::invalid_argument("quant_q8_1_vec: invalid dimensions (cols must be multiple of 32)");
    }
    const int num_blk32 = cols >> 5;
    const dim3 grid((num_blk32 + 31) / 32, rows);
    hipLaunchKernelGGL(k_quant_q8_1_vec, grid, dim3(256), 0, stream, x, dst, rows, num_blk32);
    hip_check(hipGetLastError(), "quant_q8_1_vec");
}

void quant_gemv_decode(const TensorRef& w,
                       const float* x,
                       float* y,
                       int batch,
                       hipStream_t stream,
                       bool add_residual,
                       GemvActMode mode,
                       int expert_idx) {
    validate_tensor_ref(w, "quant_gemv_decode");
    if (!x || !y) throw std::invalid_argument("quant_gemv_decode: null x or y");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w.experts) {
        throw std::invalid_argument("quant_gemv_decode: expert_idx out of range");
    }

    const uint8_t* wp = w.expert_ptr(expert_idx);
    const int add_res = add_residual ? 1 : 0;

    // Dense types always use direct vectorized FP32 loads.
    if (w.dtype == GgmlType::F32) {
        hipLaunchKernelGGL((k_gemv_dense<0>), dim3((w.rows + 3) / 4, batch), dim3(128), 0, stream,
                           wp, x, y, w.rows, w.cols, add_res);
        hip_check(hipGetLastError(), "quant_gemv_decode F32");
        return;
    }
    if (w.dtype == GgmlType::F16) {
        hipLaunchKernelGGL((k_gemv_dense<1>), dim3((w.rows + 3) / 4, batch), dim3(128), 0, stream,
                           wp, x, y, w.rows, w.cols, add_res);
        hip_check(hipGetLastError(), "quant_gemv_decode F16");
        return;
    }
    if (w.dtype == GgmlType::BF16) {
        const bool aligned_bf16 = ((w.cols & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
        if (aligned_bf16 && batch <= 32) {
            const auto* w16 = reinterpret_cast<const uint16_t*>(wp);
            if (w.cols >= 4096 && w.rows <= 4096) {
                const unsigned gx = static_cast<unsigned>(w.rows);
                if (batch == 1) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<8, 1>), dim3(gx, 1u), dim3(256), 0, stream, w16, x, y, w.rows, w.cols, add_res, 1);
                } else if (batch == 2) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<8, 2>), dim3(gx, 1u), dim3(256), 0, stream, w16, x, y, w.rows, w.cols, add_res, 2);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<8, 4>), dim3(gx, 1u), dim3(256), 0, stream, w16, x, y, w.rows, w.cols, add_res, 4);
                } else if ((batch & 7) == 0) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<8, 8>), dim3(gx, static_cast<unsigned>(batch >> 3)), dim3(256), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                } else {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<8, 0>), dim3(gx, static_cast<unsigned>((batch + 7) / 8)), dim3(256), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                }
            } else if (w.rows <= 512 && w.cols >= 1024) {
                const unsigned gx = static_cast<unsigned>(w.rows);
                if (batch == 1) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<4, 1>), dim3(gx, 1u), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, 1);
                } else if (batch == 2) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<4, 2>), dim3(gx, 1u), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, 2);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<4, 4>), dim3(gx, 1u), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, 4);
                } else if ((batch & 7) == 0) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<4, 8>), dim3(gx, static_cast<unsigned>(batch >> 3)), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                } else {
                    hipLaunchKernelGGL((k_gemv_bf16_b8_mw<4, 0>), dim3(gx, static_cast<unsigned>((batch + 7) / 8)), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                }
            } else if (batch >= 2) {
                const unsigned gx = static_cast<unsigned>((w.rows + 3) / 4);
                if (batch == 2) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8<2>), dim3(gx, 1u), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, 2);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8<4>), dim3(gx, 1u), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, 4);
                } else if ((batch & 7) == 0) {
                    hipLaunchKernelGGL((k_gemv_bf16_b8<8>), dim3(gx, static_cast<unsigned>(batch >> 3)), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                } else {
                    hipLaunchKernelGGL((k_gemv_bf16_b8<0>), dim3(gx, static_cast<unsigned>((batch + 7) / 8)), dim3(128), 0, stream, w16, x, y, w.rows, w.cols, add_res, batch);
                }
            } else {
                hipLaunchKernelGGL((k_gemv_dense<2>), dim3((w.rows + 3) / 4, batch), dim3(128), 0, stream,
                                   wp, x, y, w.rows, w.cols, add_res);
            }
        } else {
            hipLaunchKernelGGL((k_gemv_dense<2>), dim3((w.rows + 3) / 4, batch), dim3(128), 0, stream,
                               wp, x, y, w.rows, w.cols, add_res);
        }
        hip_check(hipGetLastError(), "quant_gemv_decode BF16");
        return;
    }

    if (w.is_soa) {
        if (w.dtype == GgmlType::Q8_0) {
            const bool rl = soa_q8_0_is_row_local(w.cols);
            if (mode == GemvActMode::fp32_ref) {
                const dim3 grid((w.rows + 3) / 4, batch);
                if (rl) hipLaunchKernelGGL((k_gemv_q8_0_soa_f32<true, true>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
                else    hipLaunchKernelGGL((k_gemv_q8_0_soa_f32<false, true>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
            } else {
                const dim3 grid((w.rows + 7) / 8, batch);
                if (rl) hipLaunchKernelGGL((k_gemv_q8_0_soa_f32<true, false>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
                else    hipLaunchKernelGGL((k_gemv_q8_0_soa_f32<false, false>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
            }
            hip_check(hipGetLastError(), "quant_gemv_decode(Q8_0 SoA)");
            return;
        }
        if (w.dtype == GgmlType::Q6_K) {
            const bool rl = soa_q6_K_is_row_local(w.cols);
            if (mode == GemvActMode::fp32_ref) {
                const dim3 grid((w.rows + 3) / 4, batch);
                if (rl) hipLaunchKernelGGL((k_gemv_q6_K_soa_f32<true, true>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
                else    hipLaunchKernelGGL((k_gemv_q6_K_soa_f32<false, true>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
            } else {
                const dim3 grid((w.rows + 7) / 8, batch);
                if (rl) hipLaunchKernelGGL((k_gemv_q6_K_soa_f32<true, false>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
                else    hipLaunchKernelGGL((k_gemv_q6_K_soa_f32<false, false>), grid, dim3(128), 0, stream, wp, x, y, w.rows, w.cols, add_res);
            }
            hip_check(hipGetLastError(), "quant_gemv_decode(Q6_K SoA)");
            return;
        }
        throw std::invalid_argument("quant_gemv_decode: is_soa only supported for Q8_0 and Q6_K");
    }

    if (mode == GemvActMode::fp32_ref) {
        switch (w.dtype) {
            case GgmlType::Q4_0:    launch_gemv_fp32<GgmlType::Q4_0>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q4_1:    launch_gemv_fp32<GgmlType::Q4_1>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q5_0:    launch_gemv_fp32<GgmlType::Q5_0>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q5_1:    launch_gemv_fp32<GgmlType::Q5_1>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q8_0:    launch_gemv_fp32<GgmlType::Q8_0>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q2_K:    launch_gemv_fp32<GgmlType::Q2_K>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q3_K:    launch_gemv_fp32<GgmlType::Q3_K>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q4_K:    launch_gemv_fp32<GgmlType::Q4_K>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q5_K:    launch_gemv_fp32<GgmlType::Q5_K>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::Q6_K:    launch_gemv_fp32<GgmlType::Q6_K>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ2_XXS: launch_gemv_fp32<GgmlType::IQ2_XXS>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ2_XS:  launch_gemv_fp32<GgmlType::IQ2_XS>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ2_S:   launch_gemv_fp32<GgmlType::IQ2_S>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ3_XXS: launch_gemv_fp32<GgmlType::IQ3_XXS>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ3_S:   launch_gemv_fp32<GgmlType::IQ3_S>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ4_NL:  launch_gemv_fp32<GgmlType::IQ4_NL>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::IQ4_XS:  launch_gemv_fp32<GgmlType::IQ4_XS>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            case GgmlType::MXFP4:   launch_gemv_fp32<GgmlType::MXFP4>(wp, x, y, w.rows, w.cols, batch, add_res, stream); break;
            default: throw std::invalid_argument("quant_gemv_decode: unsupported dtype");
        }
        hip_check(hipGetLastError(), "quant_gemv_decode fp32_ref");
        return;
    }

    switch (w.dtype) {
        case GgmlType::Q6_K:    launch_gemv_q6_K<false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q8_0:    launch_gemv_q8_0<false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_0:    launch_gemv_blk32<GgmlType::Q4_0, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_1:    launch_gemv_blk32<GgmlType::Q4_1, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_0:    launch_gemv_blk32<GgmlType::Q5_0, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_1:    launch_gemv_blk32<GgmlType::Q5_1, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_NL:  launch_gemv_blk32<GgmlType::IQ4_NL, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::MXFP4:   launch_gemv_blk32<GgmlType::MXFP4, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q2_K:    launch_gemv_sb256<GgmlType::Q2_K, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q3_K:    launch_gemv_sb256<GgmlType::Q3_K, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_K:    launch_gemv_sb256<GgmlType::Q4_K, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_K:    launch_gemv_sb256<GgmlType::Q5_K, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_XXS: launch_gemv_sb256<GgmlType::IQ2_XXS, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_XS:  launch_gemv_sb256<GgmlType::IQ2_XS, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_S:   launch_gemv_sb256<GgmlType::IQ2_S, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_XXS: launch_gemv_sb256<GgmlType::IQ3_XXS, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_S:   launch_gemv_sb256<GgmlType::IQ3_S, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_XS:  launch_gemv_sb256<GgmlType::IQ4_XS, false>(wp, x, nullptr, y, w.rows, w.cols, batch, add_res, stream); break;
        default: throw std::invalid_argument("quant_gemv_decode: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_gemv_decode");
}

void quant_gemv_decode_q8_1(const TensorRef& w,
                            const BlockQ8_1* x_q8,
                            float* y,
                            int batch,
                            hipStream_t stream,
                            bool add_residual,
                            int expert_idx,
                            bool non_temporal,
                            const HcCombineEpilogue* hc_epilogue) {
    validate_tensor_ref(w, "quant_gemv_decode_q8_1");
    if (!x_q8) throw std::invalid_argument("quant_gemv_decode_q8_1: null x_q8 pointer");
    if (hc_epilogue == nullptr && !y) throw std::invalid_argument("quant_gemv_decode_q8_1: null y pointer");
    if (hc_epilogue != nullptr && (!hc_epilogue->res_hc || !hc_epilogue->inject)) {
        throw std::invalid_argument("quant_gemv_decode_q8_1: null hc_epilogue res_hc/inject");
    }
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_1: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w.experts) {
        throw std::invalid_argument("quant_gemv_decode_q8_1: expert_idx out of range");
    }

    const uint8_t* wp = w.expert_ptr(expert_idx);
    const int add_res = add_residual ? 1 : 0;

    if (hc_epilogue != nullptr && !add_residual &&
        w.dtype == GgmlType::Q8_0 && w.cols >= 4096 && w.rows == 2048) {
        if (hc_epilogue->partial_rms_sq_out != nullptr &&
            (!hc_epilogue->w_norm || !hc_epilogue->y_q8_qs_out || !hc_epilogue->y_q8_d_out)) {
            throw std::invalid_argument("quant_gemv_decode_q8_1: hc_epilogue partial_rms_sq_out requires w_norm/y_q8");
        }
        // Fused 64-CTA x 512T Q8_0 [4096 -> 2048] + coalesced 4-wave HC combine + partial_rms_sq + y_q8!
        const dim3 grid(64u, batch);
        const bool rl_soa = w.is_soa && soa_q8_0_is_row_local(w.cols);
        auto launch_epi = [&]<bool NT, bool RL>() {
            hipLaunchKernelGGL((k_gemv_q8_0_row32_hc_epi<NT, RL>), grid, dim3(512), 0, stream,
                               wp, x_q8, w.rows, w.cols,
                               hc_epilogue->res_hc, hc_epilogue->inject,
                               hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                               hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                               hc_epilogue->y_q8_d_out);
        };
        if (non_temporal) {
            if (rl_soa) launch_epi.template operator()<true, true>();
            else        launch_epi.template operator()<true, false>();
        } else {
            if (rl_soa) launch_epi.template operator()<false, true>();
            else        launch_epi.template operator()<false, false>();
        }
        hip_check(hipGetLastError(), "quant_gemv_decode_q8_1(hc_epilogue)");
        return;
    }
    if (hc_epilogue != nullptr && !y) {
        throw std::invalid_argument("quant_gemv_decode_q8_1: fallback hc_epilogue requires non-null y");
    }

    if (w.is_soa) {
        if (w.dtype == GgmlType::Q8_0) {
            quant_gemv_decode_q8_0_soa_q8_1(w, x_q8, y, batch, stream, add_residual, expert_idx, non_temporal);
        } else if (w.dtype == GgmlType::Q6_K) {
            quant_gemv_decode_q6_K_soa_q8_1(w, x_q8, y, batch, stream, add_residual, expert_idx, non_temporal);
        } else {
            throw std::invalid_argument("quant_gemv_decode_q8_1: is_soa only supported for Q8_0 and Q6_K");
        }
        if (hc_epilogue != nullptr) {
            const unsigned slots = static_cast<unsigned>((w.rows + 31) / 32);
            const dim3 fgrid(slots, batch);
            hipLaunchKernelGGL(k_hc_combine_rms_sq_fallback, fgrid, dim3(128), 0, stream,
                               y, hc_epilogue->res_hc, hc_epilogue->inject,
                               hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                               hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                               hc_epilogue->y_q8_d_out, w.rows);
            hip_check(hipGetLastError(), "quant_gemv_decode_q8_1(hc_epilogue_fallback_soa)");
        }
        return;
    }

    switch (w.dtype) {
        case GgmlType::Q6_K:
            if (non_temporal) launch_gemv_q6_K<true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_q6_K<true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        case GgmlType::Q8_0:
            if (non_temporal) launch_gemv_q8_0<true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_q8_0<true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        case GgmlType::Q4_0:    launch_gemv_blk32<GgmlType::Q4_0, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_1:    launch_gemv_blk32<GgmlType::Q4_1, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_0:    launch_gemv_blk32<GgmlType::Q5_0, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_1:    launch_gemv_blk32<GgmlType::Q5_1, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_NL:
            if (non_temporal) launch_gemv_blk32<GgmlType::IQ4_NL, true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_blk32<GgmlType::IQ4_NL, true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        case GgmlType::MXFP4:   launch_gemv_blk32<GgmlType::MXFP4, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q2_K:    launch_gemv_sb256<GgmlType::Q2_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q3_K:    launch_gemv_sb256<GgmlType::Q3_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_K:
            if (non_temporal) launch_gemv_sb256<GgmlType::Q4_K, true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_sb256<GgmlType::Q4_K, true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        case GgmlType::Q5_K:
            if (non_temporal) launch_gemv_sb256<GgmlType::Q5_K, true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_sb256<GgmlType::Q5_K, true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        case GgmlType::IQ2_XXS: launch_gemv_sb256<GgmlType::IQ2_XXS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_XS:  launch_gemv_sb256<GgmlType::IQ2_XS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_S:   launch_gemv_sb256<GgmlType::IQ2_S, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_XXS: launch_gemv_sb256<GgmlType::IQ3_XXS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_S:   launch_gemv_sb256<GgmlType::IQ3_S, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_XS:
            if (non_temporal) launch_gemv_sb256<GgmlType::IQ4_XS, true, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            else              launch_gemv_sb256<GgmlType::IQ4_XS, true, false>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream);
            break;
        default:
            throw std::invalid_argument("quant_gemv_decode_q8_1: requires a quantized GGML dtype");
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_1");
    if (hc_epilogue != nullptr) {
        const unsigned slots = static_cast<unsigned>((w.rows + 31) / 32);
        const dim3 fgrid(slots, batch);
        hipLaunchKernelGGL(k_hc_combine_rms_sq_fallback, fgrid, dim3(128), 0, stream,
                           y, hc_epilogue->res_hc, hc_epilogue->inject,
                           hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                           hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                           hc_epilogue->y_q8_d_out, w.rows);
        hip_check(hipGetLastError(), "quant_gemv_decode_q8_1(hc_epilogue_fallback)");
    }
}

void quant_gemv_decode_q8_0_qkv(const TensorRef& w_q,
                                const TensorRef& w_k,
                                const TensorRef& w_v,
                                const BlockQ8_1* x_q8,
                                float* y_q,
                                float* y_k,
                                float* y_v,
                                int batch,
                                hipStream_t stream,
                                bool non_temporal) {
    validate_tensor_ref(w_q, "quant_gemv_decode_q8_0_qkv(q)");
    validate_tensor_ref(w_k, "quant_gemv_decode_q8_0_qkv(k)");
    validate_tensor_ref(w_v, "quant_gemv_decode_q8_0_qkv(v)");
    if (!x_q8 || !y_q || !y_k || !y_v) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: batch must be > 0");
    if (w_q.dtype != GgmlType::Q8_0 || w_k.dtype != GgmlType::Q8_0 || w_v.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: all weights must be Q8_0");
    }
    if (w_q.cols != w_k.cols || w_q.cols != w_v.cols) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: cols mismatch");
    }
    if (w_q.is_soa && w_k.is_soa && w_v.is_soa) {
        quant_gemv_decode_q8_0_soa_qkv(w_q, w_k, w_v, x_q8, y_q, y_k, y_v, batch, stream, non_temporal);
        return;
    }
    if (batch >= 2 && batch <= 32) {
        const int cta_q = (w_q.rows + 3) / 4;
        const int cta_k = (w_k.rows + 3) / 4;
        const int cta_v = (w_v.rows + 3) / 4;
        const unsigned gx = static_cast<unsigned>(cta_q + cta_k + cta_v);
        auto launch_b = [&]<bool NT>() {
            if (batch == 2) {
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<false, false, NT, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, cta_q, cta_q + cta_k, w_q.cols, 2);
            } else if (batch == 4) {
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<false, false, NT, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, cta_q, cta_q + cta_k, w_q.cols, 4);
            } else if ((batch & 7) == 0) {
                const unsigned gy = static_cast<unsigned>(batch >> 3);
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<false, false, NT, 8>), dim3(gx, gy), dim3(128), 0, stream,
                                   w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, cta_q, cta_q + cta_k, w_q.cols, batch);
            } else {
                const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<false, false, NT, 0>), dim3(gx, gy), dim3(128), 0, stream,
                                   w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, cta_q, cta_q + cta_k, w_q.cols, batch);
            }
        };
        if (non_temporal) launch_b.template operator()<true>();
        else              launch_b.template operator()<false>();
        hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_qkv(q8_1,b)");
        return;
    }
    constexpr int kRowsPerCta = 8; // 4 waves * 2 rows/wave
    const int cta_q = (w_q.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_k = (w_k.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_v = (w_v.rows + kRowsPerCta - 1) / kRowsPerCta;
    const dim3 grid(cta_q + cta_k + cta_v, batch);
    if (non_temporal) {
        hipLaunchKernelGGL((k_gemv_q8_0_qkv<2, 4, true, true>), grid, dim3(128), 0, stream,
                           w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                           nullptr, x_q8, y_q, y_k, y_v,
                           w_q.rows, w_k.rows, w_v.rows,
                           cta_q, cta_q + cta_k, w_q.cols);
    } else {
        hipLaunchKernelGGL((k_gemv_q8_0_qkv<2, 4, true, false>), grid, dim3(128), 0, stream,
                           w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                           nullptr, x_q8, y_q, y_k, y_v,
                           w_q.rows, w_k.rows, w_v.rows,
                           cta_q, cta_q + cta_k, w_q.cols);
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_qkv(q8_1)");
}

void quant_gemv_decode_q8_0_qkv(const TensorRef& w_q,
                                const TensorRef& w_k,
                                const TensorRef& w_v,
                                const float* x,
                                float* y_q,
                                float* y_k,
                                float* y_v,
                                int batch,
                                hipStream_t stream,
                                GemvActMode mode) {
    validate_tensor_ref(w_q, "quant_gemv_decode_q8_0_qkv(q)");
    validate_tensor_ref(w_k, "quant_gemv_decode_q8_0_qkv(k)");
    validate_tensor_ref(w_v, "quant_gemv_decode_q8_0_qkv(v)");
    if (!x || !y_q || !y_k || !y_v) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: batch must be > 0");
    if (w_q.dtype != GgmlType::Q8_0 || w_k.dtype != GgmlType::Q8_0 || w_v.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: all weights must be Q8_0");
    }
    if (w_q.cols != w_k.cols || w_q.cols != w_v.cols) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_qkv: cols mismatch");
    }
    if (mode == GemvActMode::fp32_ref || w_q.is_soa || w_k.is_soa || w_v.is_soa) {
        quant_gemv_decode(w_q, x, y_q, batch, stream, false, mode);
        quant_gemv_decode(w_k, x, y_k, batch, stream, false, mode);
        quant_gemv_decode(w_v, x, y_v, batch, stream, false, mode);
        return;
    }
    constexpr int kRowsPerCta = 8; // 4 waves * 2 rows/wave
    const int cta_q = (w_q.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_k = (w_k.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_v = (w_v.rows + kRowsPerCta - 1) / kRowsPerCta;
    const dim3 grid(cta_q + cta_k + cta_v, batch);
    hipLaunchKernelGGL((k_gemv_q8_0_qkv<2, 4, false>), grid, dim3(128), 0, stream,
                       w_q.expert_ptr(0), w_k.expert_ptr(0), w_v.expert_ptr(0),
                       x, nullptr, y_q, y_k, y_v,
                       w_q.rows, w_k.rows, w_v.rows,
                       cta_q, cta_q + cta_k, w_q.cols);
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_qkv(fp32)");
}

void quant_gemv_decode_q6_K_q8_0_pair(const TensorRef& w_q6k,
                                      const TensorRef& w_q8_0,
                                      const float* x,
                                      float* y_q6k,
                                      float* y_q8_0,
                                      int batch,
                                      hipStream_t stream,
                                      GemvActMode mode) {
    validate_tensor_ref(w_q6k, "quant_gemv_decode_q6_K_q8_0_pair(q6k)");
    validate_tensor_ref(w_q8_0, "quant_gemv_decode_q6_K_q8_0_pair(q8_0)");
    if (!x || !y_q6k || !y_q8_0) throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair: batch must be > 0");
    if (w_q6k.dtype != GgmlType::Q6_K || w_q8_0.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair: requires Q6_K and Q8_0");
    }
    if (w_q6k.cols != w_q8_0.cols) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair: cols mismatch");
    }
    if (mode == GemvActMode::fp32_ref || w_q6k.is_soa || w_q8_0.is_soa) {
        quant_gemv_decode(w_q6k, x, y_q6k, batch, stream, false, mode);
        quant_gemv_decode(w_q8_0, x, y_q8_0, batch, stream, false, mode);
        return;
    }
    const int cta_q6k = (w_q6k.rows + 7) / 8;
    const dim3 grid(cta_q6k + w_q8_0.rows, batch);
    hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair<false>), grid, dim3(128), 0, stream,
                       w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0),
                       x, nullptr, y_q6k, y_q8_0,
                       w_q6k.rows, w_q8_0.rows, cta_q6k, w_q6k.cols);
    hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_q8_0_pair");
}

void quant_gemv_decode_q6_K_q8_0_pair_q8_1(const TensorRef& w_q6k,
                                           const TensorRef& w_q8_0,
                                           const BlockQ8_1* x_q8,
                                           float* y_q6k,
                                           float* y_q8_0,
                                           int batch,
                                           hipStream_t stream,
                                           bool non_temporal) {
    validate_tensor_ref(w_q6k, "quant_gemv_decode_q6_K_q8_0_pair_q8_1(q6k)");
    validate_tensor_ref(w_q8_0, "quant_gemv_decode_q6_K_q8_0_pair_q8_1(q8_0)");
    if (!x_q8 || !y_q6k || !y_q8_0) throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_q8_1: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_q8_1: batch must be > 0");
    if (w_q6k.dtype != GgmlType::Q6_K || w_q8_0.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_q8_1: requires Q6_K and Q8_0");
    }
    if (w_q6k.cols != w_q8_0.cols) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_q8_1: cols mismatch");
    }
    if (w_q6k.is_soa && w_q8_0.is_soa) {
        quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(
            w_q6k, w_q8_0, x_q8, y_q6k, y_q8_0, batch, stream, non_temporal);
        return;
    }
    if (w_q6k.is_soa != w_q8_0.is_soa) {
        quant_gemv_decode_q8_1(w_q6k, x_q8, y_q6k, batch, stream, false, 0, non_temporal);
        quant_gemv_decode_q8_1(w_q8_0, x_q8, y_q8_0, batch, stream, false, 0, non_temporal);
        return;
    }
    if (batch >= 2 && batch <= 32) {
        const int b8_cta_q6k = (w_q6k.rows + 3) / 4;
        const unsigned gx = static_cast<unsigned>(b8_cta_q6k + w_q8_0.rows);
        auto launch_pair_b8 = [&]<bool NT>() {
            if (batch == 2) {
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<false, false, false, false, NT, 2>),
                                   dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k.rows, w_q8_0.rows, b8_cta_q6k, w_q6k.cols, 2);
            } else if (batch == 4) {
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<false, false, false, false, NT, 4>),
                                   dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k.rows, w_q8_0.rows, b8_cta_q6k, w_q6k.cols, 4);
            } else if ((batch & 7) == 0) {
                const unsigned gy = static_cast<unsigned>(batch >> 3);
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<false, false, false, false, NT, 8>),
                                   dim3(gx, gy), dim3(128), 0, stream,
                                   w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k.rows, w_q8_0.rows, b8_cta_q6k, w_q6k.cols, batch);
            } else {
                const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<false, false, false, false, NT, 0>),
                                   dim3(gx, gy), dim3(128), 0, stream,
                                   w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k.rows, w_q8_0.rows, b8_cta_q6k, w_q6k.cols, batch);
            }
        };
        if (non_temporal) launch_pair_b8.template operator()<true>();
        else              launch_pair_b8.template operator()<false>();
        hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_q8_0_pair_b8_q8_1");
        return;
    }
    const int cta_q6k = (w_q6k.rows + 7) / 8;
    const dim3 grid(cta_q6k + w_q8_0.rows, batch);
    if (non_temporal) {
        hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair<true, true>), grid, dim3(128), 0, stream,
                           w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0),
                           nullptr, x_q8, y_q6k, y_q8_0,
                           w_q6k.rows, w_q8_0.rows, cta_q6k, w_q6k.cols);
    } else {
        hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair<true, false>), grid, dim3(128), 0, stream,
                           w_q6k.expert_ptr(0), w_q8_0.expert_ptr(0),
                           nullptr, x_q8, y_q6k, y_q8_0,
                           w_q6k.rows, w_q8_0.rows, cta_q6k, w_q6k.cols);
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_q8_0_pair_q8_1");
}

namespace {
template <GgmlType TypeA>
void launch_gemv_q45k_q8_0_pair_impl(const TensorRef& w_a,
                                     const TensorRef& w_q8_0,
                                     const BlockQ8_1* x_q8,
                                     float* y_a,
                                     float* y_q8_0,
                                     int batch,
                                     hipStream_t stream,
                                     bool non_temporal) {
    const uint8_t* pa = w_a.expert_ptr(0);
    const uint8_t* p8 = w_q8_0.expert_ptr(0);
    const bool aligned_a = ((reinterpret_cast<uintptr_t>(pa) & 3u) == 0u);
    const bool aligned_8 = !w_q8_0.is_soa || ((reinterpret_cast<uintptr_t>(p8) & 15u) == 0u);
    if (batch > 32 || !aligned_a || !aligned_8) {
        quant_gemv_decode_q8_1(w_a, x_q8, y_a, batch, stream, false, 0, non_temporal);
        quant_gemv_decode_q8_1(w_q8_0, x_q8, y_q8_0, batch, stream, false, 0, false);
        return;
    }

    const bool is_soa8 = w_q8_0.is_soa;
    const bool rl8     = is_soa8 && soa_q8_0_is_row_local(w_q8_0.cols);
    auto launch_pair = [&]<bool SoA8, bool RL8, bool NT>() {
        if (batch == 1) {
            const int cta_a = (w_a.rows + 7) / 8;
            const unsigned gx = static_cast<unsigned>(cta_a + w_q8_0.rows);
            hipLaunchKernelGGL((k_gemv_q45k_q8_0_pair_b<TypeA, SoA8, RL8, NT, 1>),
                               dim3(gx, 1u), dim3(128), 0, stream,
                               pa, p8, x_q8, y_a, y_q8_0,
                               w_a.rows, w_q8_0.rows, cta_a, w_a.cols, 1);
            return;
        }
        const int cta_a = (w_a.rows + 3) / 4;
        const unsigned gx = static_cast<unsigned>(cta_a + w_q8_0.rows);
        if (batch == 2) {
            hipLaunchKernelGGL((k_gemv_q45k_q8_0_pair_b<TypeA, SoA8, RL8, NT, 2>),
                               dim3(gx, 1u), dim3(128), 0, stream,
                               pa, p8, x_q8, y_a, y_q8_0,
                               w_a.rows, w_q8_0.rows, cta_a, w_a.cols, 2);
        } else if (batch == 4) {
            hipLaunchKernelGGL((k_gemv_q45k_q8_0_pair_b<TypeA, SoA8, RL8, NT, 4>),
                               dim3(gx, 1u), dim3(128), 0, stream,
                               pa, p8, x_q8, y_a, y_q8_0,
                               w_a.rows, w_q8_0.rows, cta_a, w_a.cols, 4);
        } else if ((batch & 7) == 0) {
            const unsigned gy = static_cast<unsigned>(batch >> 3);
            hipLaunchKernelGGL((k_gemv_q45k_q8_0_pair_b<TypeA, SoA8, RL8, NT, 8>),
                               dim3(gx, gy), dim3(128), 0, stream,
                               pa, p8, x_q8, y_a, y_q8_0,
                               w_a.rows, w_q8_0.rows, cta_a, w_a.cols, batch);
        } else {
            const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
            hipLaunchKernelGGL((k_gemv_q45k_q8_0_pair_b<TypeA, SoA8, RL8, NT, 0>),
                               dim3(gx, gy), dim3(128), 0, stream,
                               pa, p8, x_q8, y_a, y_q8_0,
                               w_a.rows, w_q8_0.rows, cta_a, w_a.cols, batch);
        }
    };
    if (non_temporal) {
        if (!is_soa8)    launch_pair.template operator()<false, false, true>();
        else if (rl8)    launch_pair.template operator()<true,  true,  true>();
        else             launch_pair.template operator()<true,  false, true>();
    } else {
        if (!is_soa8)    launch_pair.template operator()<false, false, false>();
        else if (rl8)    launch_pair.template operator()<true,  true,  false>();
        else             launch_pair.template operator()<true,  false, false>();
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q45k_q8_0_pair_q8_1");
}
} // namespace

void quant_gemv_decode_q5_K_q8_0_pair_q8_1(const TensorRef& w_q5k,
                                           const TensorRef& w_q8_0,
                                           const BlockQ8_1* x_q8,
                                           float* y_q5k,
                                           float* y_q8_0,
                                           int batch,
                                           hipStream_t stream,
                                           bool non_temporal) {
    validate_tensor_ref(w_q5k, "quant_gemv_decode_q5_K_q8_0_pair_q8_1(q5k)");
    validate_tensor_ref(w_q8_0, "quant_gemv_decode_q5_K_q8_0_pair_q8_1(q8_0)");
    if (!x_q8 || !y_q5k || !y_q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q5_K_q8_0_pair_q8_1: null pointer");
    }
    if (batch <= 0) {
        throw std::invalid_argument("quant_gemv_decode_q5_K_q8_0_pair_q8_1: batch must be > 0");
    }
    if (w_q5k.dtype != GgmlType::Q5_K || w_q8_0.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q5_K_q8_0_pair_q8_1: requires Q5_K and Q8_0");
    }
    if (w_q5k.cols != w_q8_0.cols) {
        throw std::invalid_argument("quant_gemv_decode_q5_K_q8_0_pair_q8_1: cols mismatch");
    }
    launch_gemv_q45k_q8_0_pair_impl<GgmlType::Q5_K>(w_q5k, w_q8_0, x_q8, y_q5k, y_q8_0, batch, stream, non_temporal);
}

void quant_gemv_decode_pair_q8_1(const TensorRef& w_a,
                                 const TensorRef& w_b,
                                 const BlockQ8_1* x_q8,
                                 float* y_a,
                                 float* y_b,
                                 int batch,
                                 hipStream_t stream,
                                 bool non_temporal_a) {
    validate_tensor_ref(w_a, "quant_gemv_decode_pair_q8_1(a)");
    validate_tensor_ref(w_b, "quant_gemv_decode_pair_q8_1(b)");
    if (!x_q8 || !y_a || !y_b) {
        throw std::invalid_argument("quant_gemv_decode_pair_q8_1: null pointer");
    }
    if (batch <= 0) {
        throw std::invalid_argument("quant_gemv_decode_pair_q8_1: batch must be > 0");
    }
    if (w_a.cols != w_b.cols) {
        throw std::invalid_argument("quant_gemv_decode_pair_q8_1: cols mismatch");
    }
    if (w_b.dtype == GgmlType::Q8_0) {
        if (w_a.dtype == GgmlType::Q6_K) {
            if (w_a.is_soa && w_b.is_soa) {
                quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(w_a, w_b, x_q8, y_a, y_b, batch, stream, non_temporal_a);
                return;
            }
            if (!w_a.is_soa && !w_b.is_soa) {
                quant_gemv_decode_q6_K_q8_0_pair_q8_1(w_a, w_b, x_q8, y_a, y_b, batch, stream, non_temporal_a);
                return;
            }
        } else if (w_a.dtype == GgmlType::Q5_K && !w_a.is_soa) {
            launch_gemv_q45k_q8_0_pair_impl<GgmlType::Q5_K>(w_a, w_b, x_q8, y_a, y_b, batch, stream, non_temporal_a);
            return;
        } else if (w_a.dtype == GgmlType::Q4_K && !w_a.is_soa) {
            launch_gemv_q45k_q8_0_pair_impl<GgmlType::Q4_K>(w_a, w_b, x_q8, y_a, y_b, batch, stream, non_temporal_a);
            return;
        } else if (w_a.dtype == GgmlType::Q8_0 && batch <= 32) {
            const uint8_t* pa = w_a.expert_ptr(0);
            const uint8_t* pb = w_b.expert_ptr(0);
            const bool ok_a = !w_a.is_soa || ((reinterpret_cast<uintptr_t>(pa) & 15u) == 0u);
            const bool ok_b = !w_b.is_soa || ((reinterpret_cast<uintptr_t>(pb) & 15u) == 0u);
            if (ok_a && ok_b) {
                const int cta_a = (w_a.rows + 3) / 4;
                const unsigned gx = static_cast<unsigned>(cta_a + w_b.rows);
                const bool sa = w_a.is_soa;
                const bool sb = w_b.is_soa;
                const bool rl = (sa || sb) && soa_q8_0_is_row_local(w_a.cols);
                auto launch_q8_pair = [&]<bool SA, bool SB, bool RL, bool NT>() {
                    if (batch == 1) {
                        hipLaunchKernelGGL((k_gemv_q8_0_pair_b<SA, SB, RL, NT, 1>), dim3(gx, 1u), dim3(128), 0, stream,
                                           pa, pb, x_q8, y_a, y_b, w_a.rows, w_b.rows, cta_a, w_a.cols, 1);
                    } else if (batch == 2) {
                        hipLaunchKernelGGL((k_gemv_q8_0_pair_b<SA, SB, RL, NT, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                                           pa, pb, x_q8, y_a, y_b, w_a.rows, w_b.rows, cta_a, w_a.cols, 2);
                    } else if (batch == 4) {
                        hipLaunchKernelGGL((k_gemv_q8_0_pair_b<SA, SB, RL, NT, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                                           pa, pb, x_q8, y_a, y_b, w_a.rows, w_b.rows, cta_a, w_a.cols, 4);
                    } else if ((batch & 7) == 0) {
                        hipLaunchKernelGGL((k_gemv_q8_0_pair_b<SA, SB, RL, NT, 8>), dim3(gx, static_cast<unsigned>(batch >> 3)), dim3(128), 0, stream,
                                           pa, pb, x_q8, y_a, y_b, w_a.rows, w_b.rows, cta_a, w_a.cols, batch);
                    } else {
                        hipLaunchKernelGGL((k_gemv_q8_0_pair_b<SA, SB, RL, NT, 0>), dim3(gx, static_cast<unsigned>((batch + 7) / 8)), dim3(128), 0, stream,
                                           pa, pb, x_q8, y_a, y_b, w_a.rows, w_b.rows, cta_a, w_a.cols, batch);
                    }
                };
                auto dispatch_soa = [&]<bool NT>() {
                    if (!sa && !sb)      launch_q8_pair.template operator()<false, false, false, NT>();
                    else if (sa && sb)   { if (rl) launch_q8_pair.template operator()<true,  true,  true,  NT>(); else launch_q8_pair.template operator()<true,  true,  false, NT>(); }
                    else if (sa && !sb)  { if (rl) launch_q8_pair.template operator()<true,  false, true,  NT>(); else launch_q8_pair.template operator()<true,  false, false, NT>(); }
                    else                 { if (rl) launch_q8_pair.template operator()<false, true,  true,  NT>(); else launch_q8_pair.template operator()<false, true,  false, NT>(); }
                };
                if (non_temporal_a) dispatch_soa.template operator()<true>();
                else                dispatch_soa.template operator()<false>();
                hip_check(hipGetLastError(), "quant_gemv_decode_pair_q8_1(q8_0)");
                return;
            }
        }
    }
    quant_gemv_decode_q8_1(w_a, x_q8, y_a, batch, stream, false, 0, non_temporal_a);
    quant_gemv_decode_q8_1(w_b, x_q8, y_b, batch, stream, false, 0, false);
}

void quant_moe_gate_up_silu(const TensorRef& w_gate,
                            const TensorRef& w_up,
                            const float* x,
                            const int32_t* expert_ids,
                            float* out,
                            int batch,
                            int top_k,
                            hipStream_t stream,
                            GemvActMode mode) {
    validate_tensor_ref(w_gate, "quant_moe_gate_up_silu(gate)");
    validate_tensor_ref(w_up, "quant_moe_gate_up_silu(up)");
    if (!x || !expert_ids || !out) throw std::invalid_argument("quant_moe_gate_up_silu: null pointer");
    if (batch <= 0 || top_k <= 0) throw std::invalid_argument("quant_moe_gate_up_silu: invalid batch/top_k");
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols || w_gate.experts != w_up.experts) {
        throw std::invalid_argument("quant_moe_gate_up_silu: w_gate and w_up shape mismatch");
    }

    if (w_gate.dtype != w_up.dtype) {
        // Rare mixed gate/up dtype fallback: compute gate & up separately and fuse silu*up.
        const size_t total = static_cast<size_t>(batch) * top_k * w_gate.rows;
        float* tmp_up = nullptr;
        hip_check(hipMalloc(&tmp_up, total * sizeof(float)), "quant_moe_gate_up_silu tmp alloc");
        try {
            std::vector<int32_t> h_ids(static_cast<size_t>(batch) * top_k);
            hip_check(hipMemcpyAsync(h_ids.data(), expert_ids, static_cast<size_t>(batch) * top_k * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream), "quant_moe_gate_up_silu ids");
            hip_check(hipStreamSynchronize(stream), "quant_moe_gate_up_silu sync");
            for (int b = 0; b < batch; ++b) {
                for (int k = 0; k < top_k; ++k) {
                    const int e = h_ids[b * top_k + k];
                    float* g_dst = out + (static_cast<size_t>(b) * top_k + k) * w_gate.rows;
                    float* u_dst = tmp_up + (static_cast<size_t>(b) * top_k + k) * w_up.rows;
                    if (e == -1) {
                        const size_t bytes = size_t(w_gate.rows) * sizeof(float);
                        hip_check(hipMemsetAsync(g_dst, 0, bytes, stream), "zero masked MoE gate");
                        hip_check(hipMemsetAsync(u_dst, 0, bytes, stream), "zero masked MoE up");
                        continue;
                    }
                    quant_gemv_decode(w_gate, x + static_cast<size_t>(b) * w_gate.cols, g_dst, 1, stream, false, mode, e);
                    quant_gemv_decode(w_up, x + static_cast<size_t>(b) * w_up.cols, u_dst, 1, stream, false, mode, e);
                }
            }
            hipLaunchKernelGGL(k_silu_mul_inplace, dim3((total + 255) / 256), dim3(256), 0, stream, out, tmp_up, total);
            hip_check(hipStreamSynchronize(stream), "quant_moe_gate_up_silu finish");
            (void)hipFree(tmp_up);
        } catch (...) {
            (void)hipFree(tmp_up);
            throw;
        }
        return;
    }

    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E = w_gate.experts, d_ff = w_gate.rows, d_model = w_gate.cols;

    switch (w_gate.dtype) {
        case GgmlType::F32:     launch_moe_gate_up_typed<GgmlType::F32, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::F16:     launch_moe_gate_up_typed<GgmlType::F16, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::BF16:    launch_moe_gate_up_typed<GgmlType::BF16, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_0:    launch_moe_gate_up_typed<GgmlType::Q4_0, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_1:    launch_moe_gate_up_typed<GgmlType::Q4_1, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_0:    launch_moe_gate_up_typed<GgmlType::Q5_0, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_1:    launch_moe_gate_up_typed<GgmlType::Q5_1, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q8_0:    launch_moe_gate_up_typed<GgmlType::Q8_0, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q2_K:    launch_moe_gate_up_typed<GgmlType::Q2_K, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q3_K:    launch_moe_gate_up_typed<GgmlType::Q3_K, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_K:    launch_moe_gate_up_typed<GgmlType::Q4_K, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_K:    launch_moe_gate_up_typed<GgmlType::Q5_K, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q6_K:    launch_moe_gate_up_typed<GgmlType::Q6_K, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_gate_up_typed<GgmlType::IQ2_XXS, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_gate_up_typed<GgmlType::IQ2_XS, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_S:   launch_moe_gate_up_typed<GgmlType::IQ2_S, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_gate_up_typed<GgmlType::IQ3_XXS, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ3_S:   launch_moe_gate_up_typed<GgmlType::IQ3_S, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_gate_up_typed<GgmlType::IQ4_NL, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_gate_up_typed<GgmlType::IQ4_XS, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::MXFP4:   launch_moe_gate_up_typed<GgmlType::MXFP4, false>(wg, wu, x, nullptr, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        default: throw std::invalid_argument("quant_moe_gate_up_silu: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu");
}

void quant_moe_gate_up_silu_q8_1(const TensorRef& w_gate,
                                 const TensorRef& w_up,
                                 const BlockQ8_1* x_q8,
                                 const int32_t* expert_ids,
                                 float* out,
                                 int batch,
                                 int top_k,
                                 hipStream_t stream,
                                 BlockQ8_1* out_q8_opt,
                                 bool non_temporal) {
    if (non_temporal) {
        quant_moe_gate_up_silu_q8_1_nt(w_gate, w_up, x_q8, expert_ids, out, batch, top_k, true, stream, out_q8_opt);
        return;
    }
    validate_tensor_ref(w_gate, "quant_moe_gate_up_silu_q8_1(gate)");
    validate_tensor_ref(w_up, "quant_moe_gate_up_silu_q8_1(up)");
    if (!x_q8 || !expert_ids || (!out && !out_q8_opt)) {
        throw std::invalid_argument("quant_moe_gate_up_silu_q8_1: null pointer");
    }
    if (batch <= 0 || top_k <= 0) throw std::invalid_argument("quant_moe_gate_up_silu_q8_1: invalid batch/top_k");
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols ||
        w_gate.experts != w_up.experts || w_gate.dtype != w_up.dtype) {
        throw std::invalid_argument("quant_moe_gate_up_silu_q8_1: w_gate and w_up shape/dtype mismatch");
    }
    if (out_q8_opt != nullptr && (w_gate.rows % 32) != 0) {
        throw std::invalid_argument("quant_moe_gate_up_silu_q8_1: d_ff must be a multiple of 32 for out_q8_opt");
    }

    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E = w_gate.experts, d_ff = w_gate.rows, d_model = w_gate.cols;
    constexpr GemvActMode kMode = GemvActMode::q8_1_dp4a;

    switch (w_gate.dtype) {
        case GgmlType::Q4_0:    launch_moe_gate_up_typed<GgmlType::Q4_0, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q4_1:    launch_moe_gate_up_typed<GgmlType::Q4_1, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q5_0:    launch_moe_gate_up_typed<GgmlType::Q5_0, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q5_1:    launch_moe_gate_up_typed<GgmlType::Q5_1, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q8_0:    launch_moe_gate_up_typed<GgmlType::Q8_0, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q2_K:    launch_moe_gate_up_typed<GgmlType::Q2_K, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q3_K:    launch_moe_gate_up_typed<GgmlType::Q3_K, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q4_K:    launch_moe_gate_up_typed<GgmlType::Q4_K, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q5_K:    launch_moe_gate_up_typed<GgmlType::Q5_K, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::Q6_K:    launch_moe_gate_up_typed<GgmlType::Q6_K, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ2_XXS: launch_moe_gate_up_typed<GgmlType::IQ2_XXS, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ2_XS:  launch_moe_gate_up_typed<GgmlType::IQ2_XS, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ2_S:   launch_moe_gate_up_typed<GgmlType::IQ2_S, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ3_XXS: launch_moe_gate_up_typed<GgmlType::IQ3_XXS, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ3_S:   launch_moe_gate_up_typed<GgmlType::IQ3_S, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ4_NL:  launch_moe_gate_up_typed<GgmlType::IQ4_NL, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::IQ4_XS:  launch_moe_gate_up_typed<GgmlType::IQ4_XS, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        case GgmlType::MXFP4:   launch_moe_gate_up_typed<GgmlType::MXFP4, true>(wg, wu, nullptr, x_q8, expert_ids, out, E, d_ff, d_model, batch, top_k, kMode, stream, out_q8_opt); break;
        default: throw std::invalid_argument("quant_moe_gate_up_silu_q8_1: requires a quantized GGML dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu_q8_1");
}

void quant_moe_down_weighted_sum(const TensorRef& w_down,
                                 const float* hidden,
                                 const int32_t* expert_ids,
                                 const float* expert_weights,
                                 float* out,
                                 int batch,
                                 int top_k,
                                 hipStream_t stream,
                                 bool add_residual,
                                 GemvActMode mode,
                                 bool non_temporal,
                                 const HcCombineEpilogue* hc_epilogue,
                                 const float* cold_outputs) {
    validate_tensor_ref(w_down, "quant_moe_down_weighted_sum");
    if (!hidden || !expert_ids || !expert_weights) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: null pointer");
    }
    if (hc_epilogue == nullptr && !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: null out pointer");
    }
    if (hc_epilogue != nullptr && (!hc_epilogue->res_hc || !hc_epilogue->inject)) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: null hc_epilogue res_hc/inject");
    }
    if (batch <= 0 || top_k <= 0) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: invalid batch/top_k");
    }

    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;
    const int add_res = add_residual ? 1 : 0;

    if (hc_epilogue != nullptr && cold_outputs == nullptr && !add_residual &&
        mode == GemvActMode::q8_1_dp4a && top_k == 8 && d_ff == 512 && d_model == 2048) {
        if (hc_epilogue->partial_rms_sq_out != nullptr &&
            (!hc_epilogue->w_norm || !hc_epilogue->y_q8_qs_out || !hc_epilogue->y_q8_d_out)) {
            throw std::invalid_argument("quant_moe_down_weighted_sum: hc_epilogue partial_rms_sq_out requires w_norm/y_q8");
        }
        auto launch_epi = [&]<GgmlType DT>() {
            const void* lut = lut_ptr_for_type(DT);
            const dim3 grid(64u, batch);
            if (non_temporal) {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_row32_hc_epi<DT, true>),
                                   grid, dim3(512), 0, stream,
                                   wd, hidden, expert_ids, expert_weights, lut,
                                   E, d_model, d_ff,
                                   hc_epilogue->res_hc, hc_epilogue->inject,
                                   hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                                   hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                                   hc_epilogue->y_q8_d_out);
            } else {
                hipLaunchKernelGGL((k_moe_down_wsum_par8_row32_hc_epi<DT, false>),
                                   grid, dim3(512), 0, stream,
                                   wd, hidden, expert_ids, expert_weights, lut,
                                   E, d_model, d_ff,
                                   hc_epilogue->res_hc, hc_epilogue->inject,
                                   hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                                   hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                                   hc_epilogue->y_q8_d_out);
            }
            hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(hc_epilogue)");
        };
        switch (w_down.dtype) {
            case GgmlType::IQ3_XXS: launch_epi.template operator()<GgmlType::IQ3_XXS>(); return;
            case GgmlType::IQ3_S:   launch_epi.template operator()<GgmlType::IQ3_S>();   return;
            case GgmlType::IQ4_XS:  launch_epi.template operator()<GgmlType::IQ4_XS>();  return;
            case GgmlType::Q4_K:    launch_epi.template operator()<GgmlType::Q4_K>();    return;
            case GgmlType::Q5_K:    launch_epi.template operator()<GgmlType::Q5_K>();    return;
            case GgmlType::IQ2_XXS: launch_epi.template operator()<GgmlType::IQ2_XXS>(); return;
            case GgmlType::IQ2_XS:  launch_epi.template operator()<GgmlType::IQ2_XS>();  return;
            case GgmlType::IQ2_S:   launch_epi.template operator()<GgmlType::IQ2_S>();   return;
            default: break;
        }
    }
    if (hc_epilogue != nullptr && !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: fallback hc_epilogue requires non-null out");
    }

    if (non_temporal && mode == GemvActMode::q8_1_dp4a && top_k == 8 && d_ff == 512) {
        switch (w_down.dtype) {
            case GgmlType::IQ3_XXS: launch_moe_down_typed<GgmlType::IQ3_XXS, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(nt)"); return;
            case GgmlType::IQ3_S:   launch_moe_down_typed<GgmlType::IQ3_S, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(nt)"); return;
            case GgmlType::IQ4_XS:  launch_moe_down_typed<GgmlType::IQ4_XS, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(nt)"); return;
            case GgmlType::Q4_K:    launch_moe_down_typed<GgmlType::Q4_K, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(nt)"); return;
            case GgmlType::Q5_K:    launch_moe_down_typed<GgmlType::Q5_K, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(nt)"); return;
            default: break;
        }
    }

    switch (w_down.dtype) {
        case GgmlType::F32:     launch_moe_down_typed<GgmlType::F32, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::F16:     launch_moe_down_typed<GgmlType::F16, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::BF16:    launch_moe_down_typed<GgmlType::BF16, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q4_0:    launch_moe_down_typed<GgmlType::Q4_0, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q4_1:    launch_moe_down_typed<GgmlType::Q4_1, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q5_0:    launch_moe_down_typed<GgmlType::Q5_0, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q5_1:    launch_moe_down_typed<GgmlType::Q5_1, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q8_0:    launch_moe_down_typed<GgmlType::Q8_0, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q2_K:    launch_moe_down_typed<GgmlType::Q2_K, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q3_K:    launch_moe_down_typed<GgmlType::Q3_K, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q4_K:    launch_moe_down_typed<GgmlType::Q4_K, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q5_K:    launch_moe_down_typed<GgmlType::Q5_K, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::Q6_K:    launch_moe_down_typed<GgmlType::Q6_K, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ2_XXS: launch_moe_down_typed<GgmlType::IQ2_XXS, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ2_XS:  launch_moe_down_typed<GgmlType::IQ2_XS, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ2_S:   launch_moe_down_typed<GgmlType::IQ2_S, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ3_XXS: launch_moe_down_typed<GgmlType::IQ3_XXS, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ3_S:   launch_moe_down_typed<GgmlType::IQ3_S, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ4_NL:  launch_moe_down_typed<GgmlType::IQ4_NL, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::IQ4_XS:  launch_moe_down_typed<GgmlType::IQ4_XS, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        case GgmlType::MXFP4:   launch_moe_down_typed<GgmlType::MXFP4, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream, cold_outputs); break;
        default: throw std::invalid_argument("quant_moe_down_weighted_sum: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum");
    if (hc_epilogue != nullptr) {
        const unsigned slots = static_cast<unsigned>((d_model + 31) / 32);
        const dim3 fgrid(slots, batch);
        hipLaunchKernelGGL(k_hc_combine_rms_sq_fallback, fgrid, dim3(128), 0, stream,
                           out, hc_epilogue->res_hc, hc_epilogue->inject,
                           hc_epilogue->block_out2_opt, hc_epilogue->w_norm,
                           hc_epilogue->partial_rms_sq_out, hc_epilogue->y_q8_qs_out,
                           hc_epilogue->y_q8_d_out, d_model);
        hip_check(hipGetLastError(), "quant_moe_down_weighted_sum(hc_epilogue_fallback)");
    }
}

void quant_moe_down_weighted_sum_q8_1(const TensorRef& w_down,
                                      const BlockQ8_1* hidden_q8,
                                      const int32_t* expert_ids,
                                      const float* expert_weights,
                                      float* out,
                                      int batch,
                                      int top_k,
                                      hipStream_t stream,
                                      bool add_residual,
                                      const float* cold_outputs) {
    validate_tensor_ref(w_down, "quant_moe_down_weighted_sum_q8_1");
    if (!hidden_q8 || !expert_ids || !expert_weights || !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1: null pointer");
    }
    if (batch <= 0 || top_k <= 0) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1: invalid batch/top_k");
    }

    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;
    const int add_res = add_residual ? 1 : 0;
    constexpr GemvActMode kMode = GemvActMode::q8_1_dp4a;

    switch (w_down.dtype) {
        case GgmlType::Q4_0:    launch_moe_down_typed<GgmlType::Q4_0, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q4_1:    launch_moe_down_typed<GgmlType::Q4_1, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q5_0:    launch_moe_down_typed<GgmlType::Q5_0, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q5_1:    launch_moe_down_typed<GgmlType::Q5_1, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q8_0:    launch_moe_down_typed<GgmlType::Q8_0, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q2_K:    launch_moe_down_typed<GgmlType::Q2_K, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q3_K:    launch_moe_down_typed<GgmlType::Q3_K, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q4_K:    launch_moe_down_typed<GgmlType::Q4_K, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q5_K:    launch_moe_down_typed<GgmlType::Q5_K, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::Q6_K:    launch_moe_down_typed<GgmlType::Q6_K, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ2_XXS: launch_moe_down_typed<GgmlType::IQ2_XXS, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ2_XS:  launch_moe_down_typed<GgmlType::IQ2_XS, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ2_S:   launch_moe_down_typed<GgmlType::IQ2_S, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ3_XXS: launch_moe_down_typed<GgmlType::IQ3_XXS, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ3_S:   launch_moe_down_typed<GgmlType::IQ3_S, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ4_NL:  launch_moe_down_typed<GgmlType::IQ4_NL, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::IQ4_XS:  launch_moe_down_typed<GgmlType::IQ4_XS, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        case GgmlType::MXFP4:   launch_moe_down_typed<GgmlType::MXFP4, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, kMode, stream, cold_outputs); break;
        default: throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1: requires a quantized GGML dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_q8_1");
}

void quant_moe_prefill_gate_up_silu(const TensorRef& w_gate,
                                    const TensorRef& w_up,
                                    const BlockQ8_1* x_q8,
                                    const int32_t* expert_offsets,
                                    const int32_t* bucket_token_ids,
                                    float* bucket_inter,
                                    BlockQ8_1* bucket_inter_q8,
                                    int tokens,
                                    int total_assignments,
                                    hipStream_t stream) {
    validate_tensor_ref(w_gate, "quant_moe_prefill_gate_up_silu(gate)");
    validate_tensor_ref(w_up, "quant_moe_prefill_gate_up_silu(up)");
    if (!x_q8 || !expert_offsets || !bucket_token_ids || (!bucket_inter && !bucket_inter_q8)) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu: null pointer");
    }
    if (tokens <= 0 || total_assignments < 0) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu: invalid tokens/total_assignments");
    }
    if (total_assignments == 0) return;
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols ||
        w_gate.experts != w_up.experts || w_gate.dtype != w_up.dtype) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu: w_gate and w_up shape/dtype mismatch");
    }
    if ((w_gate.cols % 32) != 0) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu: d_model must be a multiple of 32");
    }
    if (bucket_inter_q8 != nullptr && (w_gate.rows % 32) != 0) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu: d_ff must be a multiple of 32 for bucket_inter_q8");
    }

    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E = w_gate.experts, d_ff = w_gate.rows, d_model = w_gate.cols;

    switch (w_gate.dtype) {
        case GgmlType::F32:     launch_moe_prefill_gate_up_typed<GgmlType::F32>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::F16:     launch_moe_prefill_gate_up_typed<GgmlType::F16>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::BF16:    launch_moe_prefill_gate_up_typed<GgmlType::BF16>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_0:    launch_moe_prefill_gate_up_typed<GgmlType::Q4_0>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_1:    launch_moe_prefill_gate_up_typed<GgmlType::Q4_1>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_0:    launch_moe_prefill_gate_up_typed<GgmlType::Q5_0>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_1:    launch_moe_prefill_gate_up_typed<GgmlType::Q5_1>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q8_0:    launch_moe_prefill_gate_up_typed<GgmlType::Q8_0>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q2_K:    launch_moe_prefill_gate_up_typed<GgmlType::Q2_K>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q3_K:    launch_moe_prefill_gate_up_typed<GgmlType::Q3_K>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_K:    launch_moe_prefill_gate_up_typed<GgmlType::Q4_K>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_K:    launch_moe_prefill_gate_up_typed<GgmlType::Q5_K>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q6_K:    launch_moe_prefill_gate_up_typed<GgmlType::Q6_K>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_prefill_gate_up_typed<GgmlType::IQ2_XXS>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_prefill_gate_up_typed<GgmlType::IQ2_XS>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_S:   launch_moe_prefill_gate_up_typed<GgmlType::IQ2_S>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_prefill_gate_up_typed<GgmlType::IQ3_XXS>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ3_S:   launch_moe_prefill_gate_up_typed<GgmlType::IQ3_S>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_prefill_gate_up_typed<GgmlType::IQ4_NL>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_prefill_gate_up_typed<GgmlType::IQ4_XS>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::MXFP4:   launch_moe_prefill_gate_up_typed<GgmlType::MXFP4>(wg, wu, x_q8, expert_offsets, bucket_token_ids, bucket_inter, bucket_inter_q8, E, d_ff, d_model, total_assignments, stream); break;
        default: throw std::invalid_argument("quant_moe_prefill_gate_up_silu: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_prefill_gate_up_silu");
}

void quant_moe_prefill_down(const TensorRef& w_down,
                            const BlockQ8_1* bucket_inter_q8,
                            const int32_t* expert_offsets,
                            float* bucket_out,
                            int total_assignments,
                            hipStream_t stream,
                            const int32_t* bucket_token_ids,
                            const float* bucket_weights,
                            int scatter_tokens,
                            bool zero_scatter_out) {
    validate_tensor_ref(w_down, "quant_moe_prefill_down");
    if (!bucket_inter_q8 || !expert_offsets || !bucket_out) {
        throw std::invalid_argument("quant_moe_prefill_down: null pointer");
    }
    if (total_assignments < 0) {
        throw std::invalid_argument("quant_moe_prefill_down: negative total_assignments");
    }
    if ((w_down.cols % 32) != 0) {
        throw std::invalid_argument("quant_moe_prefill_down: d_ff must be a multiple of 32");
    }
    const bool scatter_mode = (bucket_token_ids != nullptr && bucket_weights != nullptr);
    if (scatter_mode && zero_scatter_out) {
        if (scatter_tokens <= 0) {
            throw std::invalid_argument("quant_moe_prefill_down: scatter_tokens must be > 0 when zero_scatter_out=true");
        }
        hip_check(hipMemsetAsync(bucket_out, 0,
                                 static_cast<size_t>(scatter_tokens) * w_down.rows * sizeof(float), stream),
                  "quant_moe_prefill_down zero scatter_out");
    }
    if (total_assignments == 0) return;

    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;

    switch (w_down.dtype) {
        case GgmlType::F32:     launch_moe_prefill_down_typed<GgmlType::F32>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::F16:     launch_moe_prefill_down_typed<GgmlType::F16>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::BF16:    launch_moe_prefill_down_typed<GgmlType::BF16>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_0:    launch_moe_prefill_down_typed<GgmlType::Q4_0>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_1:    launch_moe_prefill_down_typed<GgmlType::Q4_1>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_0:    launch_moe_prefill_down_typed<GgmlType::Q5_0>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_1:    launch_moe_prefill_down_typed<GgmlType::Q5_1>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q8_0:    launch_moe_prefill_down_typed<GgmlType::Q8_0>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q2_K:    launch_moe_prefill_down_typed<GgmlType::Q2_K>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q3_K:    launch_moe_prefill_down_typed<GgmlType::Q3_K>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_K:    launch_moe_prefill_down_typed<GgmlType::Q4_K>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_K:    launch_moe_prefill_down_typed<GgmlType::Q5_K>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q6_K:    launch_moe_prefill_down_typed<GgmlType::Q6_K>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_prefill_down_typed<GgmlType::IQ2_XXS>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_prefill_down_typed<GgmlType::IQ2_XS>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_S:   launch_moe_prefill_down_typed<GgmlType::IQ2_S>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_prefill_down_typed<GgmlType::IQ3_XXS>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ3_S:   launch_moe_prefill_down_typed<GgmlType::IQ3_S>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_prefill_down_typed<GgmlType::IQ4_NL>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_prefill_down_typed<GgmlType::IQ4_XS>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::MXFP4:   launch_moe_prefill_down_typed<GgmlType::MXFP4>(wd, bucket_inter_q8, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        default: throw std::invalid_argument("quant_moe_prefill_down: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_prefill_down");
}

void quant_moe_verify_gate_up_silu(const TensorRef& w_gate,
                                   const TensorRef& w_up,
                                   const BlockQ8_1* x_q8,
                                   const int32_t* expert_offsets,
                                   const int32_t* bucket_token_ids,
                                   const int32_t* active_experts,
                                   const int32_t* d_num_active,
                                   float* bucket_inter_f32,
                                   int max_active,
                                   hipStream_t stream) {
    validate_tensor_ref(w_gate, "quant_moe_verify_gate_up_silu(gate)");
    validate_tensor_ref(w_up, "quant_moe_verify_gate_up_silu(up)");
    if (!x_q8 || !expert_offsets || !bucket_token_ids || !active_experts || !d_num_active || !bucket_inter_f32) {
        throw std::invalid_argument("quant_moe_verify_gate_up_silu: null pointer");
    }
    if (w_gate.dtype != w_up.dtype || w_gate.rows != w_up.rows ||
        w_gate.cols != w_up.cols || w_gate.experts != w_up.experts) {
        throw std::invalid_argument("quant_moe_verify_gate_up_silu: gate/up mismatch");
    }
    if (max_active <= 0) return;
    const int d_ff = w_gate.rows;
    const int d_model = w_gate.cols;
    if ((d_model % 32) != 0) {
        throw std::invalid_argument("quant_moe_verify_gate_up_silu: d_model must be multiple of 32");
    }
    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const dim3 grid(static_cast<unsigned>((d_ff + 7) / 8), static_cast<unsigned>(max_active));
    const dim3 grid_direct(static_cast<unsigned>((d_ff + 3) / 4), static_cast<unsigned>(max_active));
    auto launch = [&]<GgmlType T>() {
        if constexpr (T == GgmlType::IQ4_XS || T == GgmlType::Q4_K || T == GgmlType::Q5_K ||
                      T == GgmlType::Q6_K   || T == GgmlType::Q8_0 || T == GgmlType::IQ4_NL ||
                      T == GgmlType::IQ3_XXS || T == GgmlType::IQ3_S) {
            if ((d_model % 256) == 0) {
                if (max_active <= 128) {
                    hipLaunchKernelGGL((k_moe_verify_gate_up_silu_direct<T, 4>), grid_direct, dim3(128), 0, stream,
                                       wg, wu, x_q8, expert_offsets, bucket_token_ids,
                                       active_experts, d_num_active, lut_ptr_for_type(T),
                                       bucket_inter_f32, d_ff, d_model);
                } else {
                    hipLaunchKernelGGL((k_moe_verify_gate_up_silu_direct<T, 8>), grid_direct, dim3(128), 0, stream,
                                       wg, wu, x_q8, expert_offsets, bucket_token_ids,
                                       active_experts, d_num_active, lut_ptr_for_type(T),
                                       bucket_inter_f32, d_ff, d_model);
                }
                return;
            }
        }
        hipLaunchKernelGGL((k_moe_verify_gate_up_silu<T>), grid, dim3(256), 0, stream,
                           wg, wu, x_q8, expert_offsets, bucket_token_ids,
                           active_experts, d_num_active, lut_ptr_for_type(T),
                           bucket_inter_f32, d_ff, d_model);
    };
    switch (w_gate.dtype) {
        case GgmlType::F32:     launch.template operator()<GgmlType::F32>(); break;
        case GgmlType::F16:     launch.template operator()<GgmlType::F16>(); break;
        case GgmlType::BF16:    launch.template operator()<GgmlType::BF16>(); break;
        case GgmlType::Q4_0:    launch.template operator()<GgmlType::Q4_0>(); break;
        case GgmlType::Q4_1:    launch.template operator()<GgmlType::Q4_1>(); break;
        case GgmlType::Q5_0:    launch.template operator()<GgmlType::Q5_0>(); break;
        case GgmlType::Q5_1:    launch.template operator()<GgmlType::Q5_1>(); break;
        case GgmlType::Q8_0:    launch.template operator()<GgmlType::Q8_0>(); break;
        case GgmlType::Q2_K:    launch.template operator()<GgmlType::Q2_K>(); break;
        case GgmlType::Q3_K:    launch.template operator()<GgmlType::Q3_K>(); break;
        case GgmlType::Q4_K:    launch.template operator()<GgmlType::Q4_K>(); break;
        case GgmlType::Q5_K:    launch.template operator()<GgmlType::Q5_K>(); break;
        case GgmlType::Q6_K:    launch.template operator()<GgmlType::Q6_K>(); break;
        case GgmlType::IQ2_XXS: launch.template operator()<GgmlType::IQ2_XXS>(); break;
        case GgmlType::IQ2_XS:  launch.template operator()<GgmlType::IQ2_XS>(); break;
        case GgmlType::IQ2_S:   launch.template operator()<GgmlType::IQ2_S>(); break;
        case GgmlType::IQ3_XXS: launch.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   launch.template operator()<GgmlType::IQ3_S>(); break;
        case GgmlType::IQ4_NL:  launch.template operator()<GgmlType::IQ4_NL>(); break;
        case GgmlType::IQ4_XS:  launch.template operator()<GgmlType::IQ4_XS>(); break;
        case GgmlType::MXFP4:   launch.template operator()<GgmlType::MXFP4>(); break;
        default: throw std::invalid_argument("quant_moe_verify_gate_up_silu: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_verify_gate_up_silu");
}

namespace {
template <bool FusedGather>
void dispatch_moe_verify_down_f32(const TensorRef& w_down,
                                  const float* bucket_inter_f32,
                                  const int32_t* expert_offsets,
                                  const int32_t* bucket_token_ids,
                                  const float* bucket_weights,
                                  const int32_t* active_experts,
                                  const int32_t* d_num_active,
                                  float* out,
                                  int max_active,
                                  hipStream_t stream,
                                  const char* tag) {
    const int d_model = w_down.rows;
    const int d_ff = w_down.cols;
    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const dim3 grid_512(static_cast<unsigned>((d_model + 63) / 64), static_cast<unsigned>(max_active));
    const dim3 grid_gen(static_cast<unsigned>((d_model + 31) / 32), static_cast<unsigned>(max_active));
    auto launch = [&]<GgmlType T>() {
        if constexpr (T == GgmlType::IQ4_XS  || T == GgmlType::Q4_K || T == GgmlType::Q5_K ||
                      T == GgmlType::Q6_K    || T == GgmlType::Q8_0 || T == GgmlType::IQ4_NL ||
                      T == GgmlType::IQ3_XXS || T == GgmlType::IQ3_S) {
            if (d_ff == 512) {
                if (max_active <= 128) {
                    hipLaunchKernelGGL((k_moe_verify_down_f32_512<T, 4, FusedGather>), grid_512, dim3(256), 0, stream,
                                       wd, bucket_inter_f32, expert_offsets,
                                       bucket_token_ids, bucket_weights,
                                       active_experts, d_num_active, lut_ptr_for_type(T),
                                       out, d_model);
                } else {
                    hipLaunchKernelGGL((k_moe_verify_down_f32_512<T, 8, FusedGather>), grid_512, dim3(256), 0, stream,
                                       wd, bucket_inter_f32, expert_offsets,
                                       bucket_token_ids, bucket_weights,
                                       active_experts, d_num_active, lut_ptr_for_type(T),
                                       out, d_model);
                }
                return;
            }
        }
        hipLaunchKernelGGL((k_moe_verify_down_f32<T, FusedGather>), grid_gen, dim3(256), 0, stream,
                           wd, bucket_inter_f32, expert_offsets,
                           bucket_token_ids, bucket_weights,
                           active_experts, d_num_active, lut_ptr_for_type(T),
                           out, d_model, d_ff);
    };
    switch (w_down.dtype) {
        case GgmlType::F32:     launch.template operator()<GgmlType::F32>(); break;
        case GgmlType::F16:     launch.template operator()<GgmlType::F16>(); break;
        case GgmlType::BF16:    launch.template operator()<GgmlType::BF16>(); break;
        case GgmlType::Q4_0:    launch.template operator()<GgmlType::Q4_0>(); break;
        case GgmlType::Q4_1:    launch.template operator()<GgmlType::Q4_1>(); break;
        case GgmlType::Q5_0:    launch.template operator()<GgmlType::Q5_0>(); break;
        case GgmlType::Q5_1:    launch.template operator()<GgmlType::Q5_1>(); break;
        case GgmlType::Q8_0:    launch.template operator()<GgmlType::Q8_0>(); break;
        case GgmlType::Q2_K:    launch.template operator()<GgmlType::Q2_K>(); break;
        case GgmlType::Q3_K:    launch.template operator()<GgmlType::Q3_K>(); break;
        case GgmlType::Q4_K:    launch.template operator()<GgmlType::Q4_K>(); break;
        case GgmlType::Q5_K:    launch.template operator()<GgmlType::Q5_K>(); break;
        case GgmlType::Q6_K:    launch.template operator()<GgmlType::Q6_K>(); break;
        case GgmlType::IQ2_XXS: launch.template operator()<GgmlType::IQ2_XXS>(); break;
        case GgmlType::IQ2_XS:  launch.template operator()<GgmlType::IQ2_XS>(); break;
        case GgmlType::IQ2_S:   launch.template operator()<GgmlType::IQ2_S>(); break;
        case GgmlType::IQ3_XXS: launch.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   launch.template operator()<GgmlType::IQ3_S>(); break;
        case GgmlType::IQ4_NL:  launch.template operator()<GgmlType::IQ4_NL>(); break;
        case GgmlType::IQ4_XS:  launch.template operator()<GgmlType::IQ4_XS>(); break;
        case GgmlType::MXFP4:   launch.template operator()<GgmlType::MXFP4>(); break;
        default: throw std::invalid_argument(std::string(tag) + ": unsupported dtype");
    }
    hip_check(hipGetLastError(), tag);
}
} // namespace

void quant_moe_verify_down_f32(const TensorRef& w_down,
                               const float* bucket_inter_f32,
                               const int32_t* expert_offsets,
                               const int32_t* active_experts,
                               const int32_t* d_num_active,
                               float* bucket_out,
                               int max_active,
                               hipStream_t stream) {
    validate_tensor_ref(w_down, "quant_moe_verify_down_f32");
    if (!bucket_inter_f32 || !expert_offsets || !active_experts || !d_num_active || !bucket_out) {
        throw std::invalid_argument("quant_moe_verify_down_f32: null pointer");
    }
    if (max_active <= 0) return;
    if ((w_down.cols % 32) != 0) {
        throw std::invalid_argument("quant_moe_verify_down_f32: d_ff must be multiple of 32");
    }
    dispatch_moe_verify_down_f32<false>(
        w_down, bucket_inter_f32, expert_offsets,
        nullptr, nullptr, active_experts, d_num_active,
        bucket_out, max_active, stream, "quant_moe_verify_down_f32");
}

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
                                      bool zero_out,
                                      hipStream_t stream) {
    validate_tensor_ref(w_down, "quant_moe_verify_down_gather_f32");
    if (!bucket_inter_f32 || !expert_offsets || !bucket_token_ids || !bucket_weights ||
        !active_experts || !d_num_active || !out) {
        throw std::invalid_argument("quant_moe_verify_down_gather_f32: null pointer");
    }
    if ((w_down.cols % 32) != 0) {
        throw std::invalid_argument("quant_moe_verify_down_gather_f32: d_ff must be multiple of 32");
    }
    if (zero_out && tokens > 0) {
        const size_t n_floats = static_cast<size_t>(tokens) * static_cast<size_t>(w_down.rows);
        const size_t n_items = ((n_floats & 3u) == 0u && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u)
            ? (n_floats >> 2) : n_floats;
        const dim3 zgrid(static_cast<unsigned>((n_items + 255u) / 256u));
        hipLaunchKernelGGL(k_zero_f32_vec4, zgrid, dim3(256), 0, stream, out, n_floats);
        hip_check(hipGetLastError(), "quant_moe_verify_down_gather_f32(zero)");
    }
    if (max_active <= 0 || tokens <= 0) return;
    dispatch_moe_verify_down_f32<true>(
        w_down, bucket_inter_f32, expert_offsets,
        bucket_token_ids, bucket_weights, active_experts, d_num_active,
        out, max_active, stream, "quant_moe_verify_down_gather_f32");
}

void convert_f32_to_f16_vec(const float* src, __half* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    if (!src || !dst) throw std::invalid_argument("convert_f32_to_f16_vec: null pointer");
    const int n4 = n >> 2;
    const int tail = n & 3;
    const int total_threads = n4 + tail;
    const dim3 grid((total_threads + 255) / 256);
    hipLaunchKernelGGL(k_convert_f32_to_f16_vec, grid, dim3(256), 0, stream, src, dst, n);
    hip_check(hipGetLastError(), "convert_f32_to_f16_vec");
}

void quant_moe_prefill_gate_up_silu_f16(const TensorRef& w_gate,
                                        const TensorRef& w_up,
                                        const __half* x_f16,
                                        const int32_t* expert_offsets,
                                        const int32_t* bucket_token_ids,
                                        __half* bucket_inter_f16,
                                        float* inter_scales,
                                        int tokens,
                                        int total_assignments,
                                        hipStream_t stream,
                                        bool weights_soa) {
    validate_tensor_ref(w_gate, "quant_moe_prefill_gate_up_silu_f16(gate)");
    validate_tensor_ref(w_up, "quant_moe_prefill_gate_up_silu_f16(up)");
    if (!x_f16 || !expert_offsets || !bucket_token_ids || !bucket_inter_f16) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: null pointer");
    }
    if (tokens <= 0 || total_assignments < 0) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: invalid tokens/total_assignments");
    }
    if (total_assignments == 0) return;
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols ||
        w_gate.experts != w_up.experts || w_gate.dtype != w_up.dtype) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: w_gate and w_up shape/dtype mismatch");
    }
    if ((w_gate.cols % 32) != 0 || (w_gate.rows % 32) != 0) {
        throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: d_model and d_ff must be multiples of 32");
    }

    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E = w_gate.experts, d_ff = w_gate.rows, d_model = w_gate.cols;

    if (weights_soa) {
        if ((d_model % 512) != 0) {
            throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: weights_soa requires d_model % 512 == 0 (row-local SoA)");
        }
        switch (w_gate.dtype) {
            case GgmlType::IQ3_XXS: launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ3_XXS, true>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_gate_up_silu_f16(soa)"); return;
            case GgmlType::IQ3_S:   launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ3_S, true>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_gate_up_silu_f16(soa)"); return;
            case GgmlType::IQ4_XS:  launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ4_XS, true>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_gate_up_silu_f16(soa)"); return;
            default: throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: weights_soa only supports IQ3_XXS, IQ3_S, IQ4_XS");
        }
    }

    switch (w_gate.dtype) {
        case GgmlType::F32:     launch_moe_prefill_gate_up_f16_typed<GgmlType::F32>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::F16:     launch_moe_prefill_gate_up_f16_typed<GgmlType::F16>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::BF16:    launch_moe_prefill_gate_up_f16_typed<GgmlType::BF16>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_0:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q4_0>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_1:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q4_1>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_0:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q5_0>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_1:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q5_1>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q8_0:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q8_0>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q2_K:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q2_K>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q3_K:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q3_K>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q4_K:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q4_K>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q5_K:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q5_K>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::Q6_K:    launch_moe_prefill_gate_up_f16_typed<GgmlType::Q6_K>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ2_XXS>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ2_XS>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ2_S:   launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ2_S>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ3_XXS>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ3_S:   launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ3_S>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ4_NL>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_prefill_gate_up_f16_typed<GgmlType::IQ4_XS>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        case GgmlType::MXFP4:   launch_moe_prefill_gate_up_f16_typed<GgmlType::MXFP4>(wg, wu, x_f16, expert_offsets, bucket_token_ids, bucket_inter_f16, inter_scales, E, d_ff, d_model, total_assignments, stream); break;
        default: throw std::invalid_argument("quant_moe_prefill_gate_up_silu_f16: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_prefill_gate_up_silu_f16");
}

void quant_moe_prefill_down_f16(const TensorRef& w_down,
                                const __half* bucket_inter_f16,
                                const float* inter_scales,
                                const int32_t* expert_offsets,
                                float* bucket_out,
                                int total_assignments,
                                hipStream_t stream,
                                const int32_t* bucket_token_ids,
                                const float* bucket_weights,
                                int scatter_tokens,
                                bool zero_scatter_out,
                                bool weights_soa) {
    validate_tensor_ref(w_down, "quant_moe_prefill_down_f16");
    if (!bucket_inter_f16 || !expert_offsets || !bucket_out) {
        throw std::invalid_argument("quant_moe_prefill_down_f16: null pointer");
    }
    if (total_assignments < 0) {
        throw std::invalid_argument("quant_moe_prefill_down_f16: negative total_assignments");
    }
    if ((w_down.cols % 32) != 0) {
        throw std::invalid_argument("quant_moe_prefill_down_f16: d_ff must be a multiple of 32");
    }
    const bool scatter_mode = (bucket_token_ids != nullptr && bucket_weights != nullptr);
    if (scatter_mode && zero_scatter_out) {
        if (scatter_tokens <= 0) {
            throw std::invalid_argument("quant_moe_prefill_down_f16: scatter_tokens must be > 0 when zero_scatter_out=true");
        }
        hip_check(hipMemsetAsync(bucket_out, 0,
                                 static_cast<size_t>(scatter_tokens) * w_down.rows * sizeof(float), stream),
                  "quant_moe_prefill_down_f16 zero scatter_out");
    }
    if (total_assignments == 0) return;

    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;

    if (weights_soa) {
        if ((d_ff % 512) != 0) {
            throw std::invalid_argument("quant_moe_prefill_down_f16: weights_soa requires d_ff % 512 == 0 (row-local SoA)");
        }
        switch (w_down.dtype) {
            case GgmlType::IQ3_XXS: launch_moe_prefill_down_f16_typed<GgmlType::IQ3_XXS, true>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_down_f16(soa)"); return;
            case GgmlType::IQ3_S:   launch_moe_prefill_down_f16_typed<GgmlType::IQ3_S, true>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_down_f16(soa)"); return;
            case GgmlType::IQ4_XS:  launch_moe_prefill_down_f16_typed<GgmlType::IQ4_XS, true>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); hip_check(hipGetLastError(), "quant_moe_prefill_down_f16(soa)"); return;
            default: throw std::invalid_argument("quant_moe_prefill_down_f16: weights_soa only supports IQ3_XXS, IQ3_S, IQ4_XS");
        }
    }

    switch (w_down.dtype) {
        case GgmlType::F32:     launch_moe_prefill_down_f16_typed<GgmlType::F32>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::F16:     launch_moe_prefill_down_f16_typed<GgmlType::F16>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::BF16:    launch_moe_prefill_down_f16_typed<GgmlType::BF16>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_0:    launch_moe_prefill_down_f16_typed<GgmlType::Q4_0>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_1:    launch_moe_prefill_down_f16_typed<GgmlType::Q4_1>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_0:    launch_moe_prefill_down_f16_typed<GgmlType::Q5_0>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_1:    launch_moe_prefill_down_f16_typed<GgmlType::Q5_1>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q8_0:    launch_moe_prefill_down_f16_typed<GgmlType::Q8_0>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q2_K:    launch_moe_prefill_down_f16_typed<GgmlType::Q2_K>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q3_K:    launch_moe_prefill_down_f16_typed<GgmlType::Q3_K>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q4_K:    launch_moe_prefill_down_f16_typed<GgmlType::Q4_K>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q5_K:    launch_moe_prefill_down_f16_typed<GgmlType::Q5_K>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::Q6_K:    launch_moe_prefill_down_f16_typed<GgmlType::Q6_K>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_prefill_down_f16_typed<GgmlType::IQ2_XXS>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_prefill_down_f16_typed<GgmlType::IQ2_XS>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ2_S:   launch_moe_prefill_down_f16_typed<GgmlType::IQ2_S>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_prefill_down_f16_typed<GgmlType::IQ3_XXS>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ3_S:   launch_moe_prefill_down_f16_typed<GgmlType::IQ3_S>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_prefill_down_f16_typed<GgmlType::IQ4_NL>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_prefill_down_f16_typed<GgmlType::IQ4_XS>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        case GgmlType::MXFP4:   launch_moe_prefill_down_f16_typed<GgmlType::MXFP4>(wd, bucket_inter_f16, inter_scales, expert_offsets, bucket_token_ids, bucket_weights, bucket_out, E, d_model, d_ff, total_assignments, stream); break;
        default: throw std::invalid_argument("quant_moe_prefill_down_f16: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_prefill_down_f16");
}

void repack_q8_0_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    validate_tensor_ref(src_packed, "repack_q8_0_to_soa");
    if (src_packed.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("repack_q8_0_to_soa: requires Q8_0 dtype");
    }
    if (!dst_soa || dst_soa == src_packed.ptr) {
        throw std::invalid_argument("repack_q8_0_to_soa: dst_soa must be non-null and distinct from src_packed.ptr");
    }
    if ((reinterpret_cast<uintptr_t>(dst_soa) & 15u) != 0u) {
        throw std::invalid_argument("repack_q8_0_to_soa: dst_soa must be 16-byte aligned");
    }
    const size_t exp_stride = src_packed.expert_stride_bytes();
    if (src_packed.experts > 1 && (exp_stride & 15u) != 0u) {
        throw std::invalid_argument("repack_q8_0_to_soa: expert_stride_bytes must be 16-byte aligned for multi-expert SoA");
    }
    const int num_blk32 = src_packed.cols >> 5;
    const size_t total_blk32 = static_cast<size_t>(src_packed.rows) * static_cast<size_t>(num_blk32);
    const dim3 grid(static_cast<unsigned>((total_blk32 + 127u) / 128u), static_cast<unsigned>(src_packed.experts));
    if (soa_q8_0_is_row_local(src_packed.cols)) {
        hipLaunchKernelGGL((k_repack_q8_0_to_soa<true>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_blk32, exp_stride);
    } else {
        hipLaunchKernelGGL((k_repack_q8_0_to_soa<false>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_blk32, exp_stride);
    }
    hip_check(hipGetLastError(), "repack_q8_0_to_soa");
}

void repack_q6_K_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    validate_tensor_ref(src_packed, "repack_q6_K_to_soa");
    if (src_packed.dtype != GgmlType::Q6_K) {
        throw std::invalid_argument("repack_q6_K_to_soa: requires Q6_K dtype");
    }
    if (!dst_soa || dst_soa == src_packed.ptr) {
        throw std::invalid_argument("repack_q6_K_to_soa: dst_soa must be non-null and distinct from src_packed.ptr");
    }
    if ((reinterpret_cast<uintptr_t>(dst_soa) & 15u) != 0u) {
        throw std::invalid_argument("repack_q6_K_to_soa: dst_soa must be 16-byte aligned");
    }
    const size_t exp_stride = src_packed.expert_stride_bytes();
    if (src_packed.experts > 1 && (exp_stride & 15u) != 0u) {
        throw std::invalid_argument("repack_q6_K_to_soa: expert_stride_bytes must be 16-byte aligned for multi-expert SoA");
    }
    const int num_sb = src_packed.cols >> 8;
    const size_t total_sb = static_cast<size_t>(src_packed.rows) * static_cast<size_t>(num_sb);
    const dim3 grid(static_cast<unsigned>((total_sb + 31u) / 32u), static_cast<unsigned>(src_packed.experts));
    if (soa_q6_K_is_row_local(src_packed.cols)) {
        hipLaunchKernelGGL((k_repack_q6_K_to_soa<true>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    } else {
        hipLaunchKernelGGL((k_repack_q6_K_to_soa<false>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    }
    hip_check(hipGetLastError(), "repack_q6_K_to_soa");
}

void repack_iq3_xxs_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    validate_tensor_ref(src_packed, "repack_iq3_xxs_to_soa");
    if (src_packed.dtype != GgmlType::IQ3_XXS) {
        throw std::invalid_argument("repack_iq3_xxs_to_soa: requires IQ3_XXS dtype");
    }
    if (!dst_soa || dst_soa == src_packed.ptr) {
        throw std::invalid_argument("repack_iq3_xxs_to_soa: dst_soa must be non-null and distinct from src_packed.ptr");
    }
    if ((reinterpret_cast<uintptr_t>(dst_soa) & 15u) != 0u) {
        throw std::invalid_argument("repack_iq3_xxs_to_soa: dst_soa must be 16-byte aligned");
    }
    const size_t exp_stride = src_packed.expert_stride_bytes();
    if (src_packed.experts > 1 && (exp_stride & 3u) != 0u) {
        throw std::invalid_argument("repack_iq3_xxs_to_soa: expert_stride_bytes must be 4-byte aligned");
    }
    const int num_sb = src_packed.cols >> 8;
    const size_t total_sb = static_cast<size_t>(src_packed.rows) * static_cast<size_t>(num_sb);
    const dim3 grid(static_cast<unsigned>((total_sb + 31u) / 32u), static_cast<unsigned>(src_packed.experts));
    if (soa_iq3_xxs_is_row_local(src_packed.cols)) {
        hipLaunchKernelGGL((k_repack_iq3_xxs_to_soa<true>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    } else {
        hipLaunchKernelGGL((k_repack_iq3_xxs_to_soa<false>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    }
    hip_check(hipGetLastError(), "repack_iq3_xxs_to_soa");
}

void repack_iq3_s_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    validate_tensor_ref(src_packed, "repack_iq3_s_to_soa");
    if (src_packed.dtype != GgmlType::IQ3_S) {
        throw std::invalid_argument("repack_iq3_s_to_soa: requires IQ3_S dtype");
    }
    if (!dst_soa || dst_soa == src_packed.ptr) {
        throw std::invalid_argument("repack_iq3_s_to_soa: dst_soa must be non-null and distinct from src_packed.ptr");
    }
    if ((reinterpret_cast<uintptr_t>(dst_soa) & 15u) != 0u) {
        throw std::invalid_argument("repack_iq3_s_to_soa: dst_soa must be 16-byte aligned");
    }
    const size_t exp_stride = src_packed.expert_stride_bytes();
    if (src_packed.experts > 1 && (exp_stride & 3u) != 0u) {
        throw std::invalid_argument("repack_iq3_s_to_soa: expert_stride_bytes must be 4-byte aligned");
    }
    const int num_sb = src_packed.cols >> 8;
    const size_t total_sb = static_cast<size_t>(src_packed.rows) * static_cast<size_t>(num_sb);
    const dim3 grid(static_cast<unsigned>((total_sb + 31u) / 32u), static_cast<unsigned>(src_packed.experts));
    if (soa_iq3_s_is_row_local(src_packed.cols)) {
        hipLaunchKernelGGL((k_repack_iq3_s_to_soa<true>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    } else {
        hipLaunchKernelGGL((k_repack_iq3_s_to_soa<false>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    }
    hip_check(hipGetLastError(), "repack_iq3_s_to_soa");
}

void repack_iq4_xs_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    validate_tensor_ref(src_packed, "repack_iq4_xs_to_soa");
    if (src_packed.dtype != GgmlType::IQ4_XS) {
        throw std::invalid_argument("repack_iq4_xs_to_soa: requires IQ4_XS dtype");
    }
    if (!dst_soa || dst_soa == src_packed.ptr) {
        throw std::invalid_argument("repack_iq4_xs_to_soa: dst_soa must be non-null and distinct from src_packed.ptr");
    }
    if ((reinterpret_cast<uintptr_t>(dst_soa) & 15u) != 0u) {
        throw std::invalid_argument("repack_iq4_xs_to_soa: dst_soa must be 16-byte aligned");
    }
    const size_t exp_stride = src_packed.expert_stride_bytes();
    if (src_packed.experts > 1 && (exp_stride & 15u) != 0u) {
        throw std::invalid_argument("repack_iq4_xs_to_soa: expert_stride_bytes must be 16-byte aligned");
    }
    const int num_sb = src_packed.cols >> 8;
    const size_t total_sb = static_cast<size_t>(src_packed.rows) * static_cast<size_t>(num_sb);
    const dim3 grid(static_cast<unsigned>((total_sb + 31u) / 32u), static_cast<unsigned>(src_packed.experts));
    if (soa_iq4_xs_is_row_local(src_packed.cols)) {
        hipLaunchKernelGGL((k_repack_iq4_xs_to_soa<true>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    } else {
        hipLaunchKernelGGL((k_repack_iq4_xs_to_soa<false>), grid, dim3(256), 0, stream,
                           static_cast<const uint8_t*>(src_packed.ptr),
                           static_cast<uint8_t*>(dst_soa),
                           src_packed.rows, num_sb, exp_stride);
    }
    hip_check(hipGetLastError(), "repack_iq4_xs_to_soa");
}

void repack_to_soa(const TensorRef& src_packed, void* dst_soa, hipStream_t stream) {
    switch (src_packed.dtype) {
        case GgmlType::Q8_0:    repack_q8_0_to_soa(src_packed, dst_soa, stream); break;
        case GgmlType::Q6_K:    repack_q6_K_to_soa(src_packed, dst_soa, stream); break;
        case GgmlType::IQ3_XXS: repack_iq3_xxs_to_soa(src_packed, dst_soa, stream); break;
        case GgmlType::IQ3_S:   repack_iq3_s_to_soa(src_packed, dst_soa, stream); break;
        case GgmlType::IQ4_XS:  repack_iq4_xs_to_soa(src_packed, dst_soa, stream); break;
        default: throw std::invalid_argument("repack_to_soa: unsupported dtype");
    }
}

void quant_gemv_decode_q8_0_soa_q8_1(const TensorRef& w_soa,
                                     const BlockQ8_1* x_q8,
                                     float* y,
                                     int batch,
                                     hipStream_t stream,
                                     bool add_residual,
                                     int expert_idx,
                                     bool non_temporal) {
    validate_tensor_ref(w_soa, "quant_gemv_decode_q8_0_soa_q8_1");
    if (w_soa.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_q8_1: requires Q8_0");
    }
    if (!x_q8 || !y) throw std::invalid_argument("quant_gemv_decode_q8_0_soa_q8_1: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_0_soa_q8_1: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w_soa.experts) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_q8_1: expert_idx out of range");
    }
    const uint8_t* wp = w_soa.expert_ptr(expert_idx);
    if ((reinterpret_cast<uintptr_t>(wp) & 15u) != 0u) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_q8_1: SoA weight pointer must be 16-byte aligned");
    }
    const int add_res = add_residual ? 1 : 0;
    const bool rl = soa_q8_0_is_row_local(w_soa.cols);
    if (non_temporal) {
        if (rl) launch_gemv_q8_0_soa_impl<true, true>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
        else    launch_gemv_q8_0_soa_impl<false, true>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
    } else {
        if (rl) launch_gemv_q8_0_soa_impl<true, false>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
        else    launch_gemv_q8_0_soa_impl<false, false>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_soa_q8_1");
}

void quant_gemv_decode_q6_K_soa_q8_1(const TensorRef& w_soa,
                                     const BlockQ8_1* x_q8,
                                     float* y,
                                     int batch,
                                     hipStream_t stream,
                                     bool add_residual,
                                     int expert_idx,
                                     bool non_temporal) {
    validate_tensor_ref(w_soa, "quant_gemv_decode_q6_K_soa_q8_1");
    if (w_soa.dtype != GgmlType::Q6_K) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_soa_q8_1: requires Q6_K");
    }
    if (!x_q8 || !y) throw std::invalid_argument("quant_gemv_decode_q6_K_soa_q8_1: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q6_K_soa_q8_1: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w_soa.experts) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_soa_q8_1: expert_idx out of range");
    }
    const uint8_t* wp = w_soa.expert_ptr(expert_idx);
    if ((reinterpret_cast<uintptr_t>(wp) & 15u) != 0u) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_soa_q8_1: SoA weight pointer must be 16-byte aligned");
    }
    const int add_res = add_residual ? 1 : 0;
    const bool rl = soa_q6_K_is_row_local(w_soa.cols);
    if (non_temporal) {
        if (rl) launch_gemv_q6_K_soa_impl<true, true>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
        else    launch_gemv_q6_K_soa_impl<true, false>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
    } else {
        if (rl) launch_gemv_q6_K_soa_impl<false, true>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
        else    launch_gemv_q6_K_soa_impl<false, false>(wp, x_q8, y, w_soa.rows, w_soa.cols, batch, add_res, stream);
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_soa_q8_1");
}

void quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(const TensorRef& w_q6k_soa,
                                               const TensorRef& w_q8_0_soa,
                                               const BlockQ8_1* x_q8,
                                               float* y_q6k,
                                               float* y_q8_0,
                                               int batch,
                                               hipStream_t stream,
                                               bool non_temporal_q6k) {
    validate_tensor_ref(w_q6k_soa, "quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(q6k)");
    validate_tensor_ref(w_q8_0_soa, "quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1(q8_0)");
    if (!x_q8 || !y_q6k || !y_q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1: null pointer");
    }
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1: batch must be > 0");
    if (w_q6k_soa.dtype != GgmlType::Q6_K || w_q8_0_soa.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1: requires Q6_K and Q8_0");
    }
    if (w_q6k_soa.cols != w_q8_0_soa.cols) {
        throw std::invalid_argument("quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1: cols mismatch");
    }
    if (batch >= 2 && batch <= 32) {
        const int b8_cta_q6k = (w_q6k_soa.rows + 3) / 4;
        const unsigned gx = static_cast<unsigned>(b8_cta_q6k + w_q8_0_soa.rows);
        const bool rl6 = soa_q6_K_is_row_local(w_q6k_soa.cols);
        const bool rl8 = soa_q8_0_is_row_local(w_q8_0_soa.cols);
        auto launch_pair_soa_b8 = [&]<bool NT, bool RL6, bool RL8>() {
            if (batch == 2) {
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<true, RL6, true, RL8, NT, 2>),
                                   dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q6k_soa.expert_ptr(0), w_q8_0_soa.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k_soa.rows, w_q8_0_soa.rows, b8_cta_q6k, w_q6k_soa.cols, 2);
            } else if (batch == 4) {
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<true, RL6, true, RL8, NT, 4>),
                                   dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q6k_soa.expert_ptr(0), w_q8_0_soa.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k_soa.rows, w_q8_0_soa.rows, b8_cta_q6k, w_q6k_soa.cols, 4);
            } else if ((batch & 7) == 0) {
                const unsigned gy = static_cast<unsigned>(batch >> 3);
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<true, RL6, true, RL8, NT, 8>),
                                   dim3(gx, gy), dim3(128), 0, stream,
                                   w_q6k_soa.expert_ptr(0), w_q8_0_soa.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k_soa.rows, w_q8_0_soa.rows, b8_cta_q6k, w_q6k_soa.cols, batch);
            } else {
                const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
                hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_b8<true, RL6, true, RL8, NT, 0>),
                                   dim3(gx, gy), dim3(128), 0, stream,
                                   w_q6k_soa.expert_ptr(0), w_q8_0_soa.expert_ptr(0), x_q8, y_q6k, y_q8_0,
                                   w_q6k_soa.rows, w_q8_0_soa.rows, b8_cta_q6k, w_q6k_soa.cols, batch);
            }
        };
        if (non_temporal_q6k) {
            if (rl6 && rl8)       launch_pair_soa_b8.template operator()<true, true, true>();
            else if (rl6 && !rl8) launch_pair_soa_b8.template operator()<true, true, false>();
            else if (!rl6 && rl8) launch_pair_soa_b8.template operator()<true, false, true>();
            else                  launch_pair_soa_b8.template operator()<true, false, false>();
        } else {
            if (rl6 && rl8)       launch_pair_soa_b8.template operator()<false, true, true>();
            else if (rl6 && !rl8) launch_pair_soa_b8.template operator()<false, true, false>();
            else if (!rl6 && rl8) launch_pair_soa_b8.template operator()<false, false, true>();
            else                  launch_pair_soa_b8.template operator()<false, false, false>();
        }
        hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_q8_0_pair_soa_b8_q8_1");
        return;
    }
    const int cta_q6k = (w_q6k_soa.rows + 7) / 8;
    const dim3 grid(cta_q6k + w_q8_0_soa.rows, batch);
    const bool rl6 = soa_q6_K_is_row_local(w_q6k_soa.cols);
    const bool rl8 = soa_q8_0_is_row_local(w_q8_0_soa.cols);
    auto launch = [&]<bool NT, bool RL6, bool RL8>() {
        hipLaunchKernelGGL((k_gemv_q6_K_q8_0_pair_soa<NT, RL6, RL8>), grid, dim3(128), 0, stream,
                           w_q6k_soa.expert_ptr(0), w_q8_0_soa.expert_ptr(0),
                           x_q8, y_q6k, y_q8_0,
                           w_q6k_soa.rows, w_q8_0_soa.rows, cta_q6k, w_q6k_soa.cols);
    };
    if (non_temporal_q6k) {
        if (rl6 && rl8)       launch.template operator()<true, true, true>();
        else if (rl6 && !rl8) launch.template operator()<true, true, false>();
        else if (!rl6 && rl8) launch.template operator()<true, false, true>();
        else                  launch.template operator()<true, false, false>();
    } else {
        if (rl6 && rl8)       launch.template operator()<false, true, true>();
        else if (rl6 && !rl8) launch.template operator()<false, true, false>();
        else if (!rl6 && rl8) launch.template operator()<false, false, true>();
        else                  launch.template operator()<false, false, false>();
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q6_K_q8_0_pair_soa_q8_1");
}

void quant_gemv_decode_q8_0_soa_qkv(const TensorRef& w_q_soa,
                                    const TensorRef& w_k_soa,
                                    const TensorRef& w_v_soa,
                                    const BlockQ8_1* x_q8,
                                    float* y_q,
                                    float* y_k,
                                    float* y_v,
                                    int batch,
                                    hipStream_t stream,
                                    bool non_temporal) {
    validate_tensor_ref(w_q_soa, "quant_gemv_decode_q8_0_soa_qkv(q)");
    validate_tensor_ref(w_k_soa, "quant_gemv_decode_q8_0_soa_qkv(k)");
    validate_tensor_ref(w_v_soa, "quant_gemv_decode_q8_0_soa_qkv(v)");
    if (!x_q8 || !y_q || !y_k || !y_v) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_qkv: null pointer");
    }
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_0_soa_qkv: batch must be > 0");
    if (w_q_soa.dtype != GgmlType::Q8_0 || w_k_soa.dtype != GgmlType::Q8_0 || w_v_soa.dtype != GgmlType::Q8_0) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_qkv: all weights must be Q8_0");
    }
    if (w_q_soa.cols != w_k_soa.cols || w_q_soa.cols != w_v_soa.cols) {
        throw std::invalid_argument("quant_gemv_decode_q8_0_soa_qkv: cols mismatch");
    }
    const bool rl = soa_q8_0_is_row_local(w_q_soa.cols);
    if (batch >= 2 && batch <= 32) {
        const int cta_q = (w_q_soa.rows + 3) / 4;
        const int cta_k = (w_k_soa.rows + 3) / 4;
        const int cta_v = (w_v_soa.rows + 3) / 4;
        const unsigned gx = static_cast<unsigned>(cta_q + cta_k + cta_v);
        auto launch_b = [&]<bool RL, bool NT>() {
            if (batch == 2) {
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<true, RL, NT, 2>), dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q_soa.expert_ptr(0), w_k_soa.expert_ptr(0), w_v_soa.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q_soa.rows, w_k_soa.rows, w_v_soa.rows, cta_q, cta_q + cta_k, w_q_soa.cols, 2);
            } else if (batch == 4) {
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<true, RL, NT, 4>), dim3(gx, 1u), dim3(128), 0, stream,
                                   w_q_soa.expert_ptr(0), w_k_soa.expert_ptr(0), w_v_soa.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q_soa.rows, w_k_soa.rows, w_v_soa.rows, cta_q, cta_q + cta_k, w_q_soa.cols, 4);
            } else if ((batch & 7) == 0) {
                const unsigned gy = static_cast<unsigned>(batch >> 3);
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<true, RL, NT, 8>), dim3(gx, gy), dim3(128), 0, stream,
                                   w_q_soa.expert_ptr(0), w_k_soa.expert_ptr(0), w_v_soa.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q_soa.rows, w_k_soa.rows, w_v_soa.rows, cta_q, cta_q + cta_k, w_q_soa.cols, batch);
            } else {
                const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
                hipLaunchKernelGGL((k_gemv_q8_0_qkv_b<true, RL, NT, 0>), dim3(gx, gy), dim3(128), 0, stream,
                                   w_q_soa.expert_ptr(0), w_k_soa.expert_ptr(0), w_v_soa.expert_ptr(0),
                                   x_q8, y_q, y_k, y_v, w_q_soa.rows, w_k_soa.rows, w_v_soa.rows, cta_q, cta_q + cta_k, w_q_soa.cols, batch);
            }
        };
        if (non_temporal) {
            if (rl) launch_b.template operator()<true, true>();
            else    launch_b.template operator()<false, true>();
        } else {
            if (rl) launch_b.template operator()<true, false>();
            else    launch_b.template operator()<false, false>();
        }
        hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_soa_qkv(b)");
        return;
    }
    constexpr int kRowsPerCta = 8;
    const int cta_q = (w_q_soa.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_k = (w_k_soa.rows + kRowsPerCta - 1) / kRowsPerCta;
    const int cta_v = (w_v_soa.rows + kRowsPerCta - 1) / kRowsPerCta;
    const dim3 grid(cta_q + cta_k + cta_v, batch);
    auto launch = [&]<bool RL, bool NT>() {
        hipLaunchKernelGGL((k_gemv_q8_0_soa_qkv<2, 4, RL, NT>), grid, dim3(128), 0, stream,
                           w_q_soa.expert_ptr(0), w_k_soa.expert_ptr(0), w_v_soa.expert_ptr(0),
                           x_q8, y_q, y_k, y_v,
                           w_q_soa.rows, w_k_soa.rows, w_v_soa.rows,
                           cta_q, cta_q + cta_k, w_q_soa.cols);
    };
    if (non_temporal) {
        if (rl) launch.template operator()<true, true>();
        else    launch.template operator()<false, true>();
    } else {
        if (rl) launch.template operator()<true, false>();
        else    launch.template operator()<false, false>();
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_0_soa_qkv");
}

void quant_moe_gate_up_silu_soa_q8_1(const TensorRef& w_gate_soa,
                                     const TensorRef& w_up_soa,
                                     const BlockQ8_1* x_q8,
                                     const int32_t* expert_ids,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream,
                                     BlockQ8_1* out_q8_opt,
                                     bool non_temporal) {
    validate_tensor_ref(w_gate_soa, "quant_moe_gate_up_silu_soa_q8_1(gate)");
    validate_tensor_ref(w_up_soa, "quant_moe_gate_up_silu_soa_q8_1(up)");
    if (!x_q8 || !expert_ids || (!out && !out_q8_opt)) {
        throw std::invalid_argument("quant_moe_gate_up_silu_soa_q8_1: null pointer");
    }
    if (batch <= 0 || top_k <= 0) throw std::invalid_argument("quant_moe_gate_up_silu_soa_q8_1: invalid batch/top_k");
    if (w_gate_soa.rows != w_up_soa.rows || w_gate_soa.cols != w_up_soa.cols ||
        w_gate_soa.experts != w_up_soa.experts || w_gate_soa.dtype != w_up_soa.dtype) {
        throw std::invalid_argument("quant_moe_gate_up_silu_soa_q8_1: shape/dtype mismatch");
    }
    const auto* wg = static_cast<const uint8_t*>(w_gate_soa.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up_soa.ptr);
    const int E = w_gate_soa.experts, d_ff = w_gate_soa.rows, d_model = w_gate_soa.cols;
    const bool rl = (d_model % 512) == 0;
    auto dispatch = [&]<GgmlType T>() {
        if (non_temporal) {
            if (rl) launch_moe_gate_up_soa_typed<T, true, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream);
            else    launch_moe_gate_up_soa_typed<T, true, false>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream);
        } else {
            if (rl) launch_moe_gate_up_soa_typed<T, false, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream);
            else    launch_moe_gate_up_soa_typed<T, false, false>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream);
        }
    };
    switch (w_gate_soa.dtype) {
        case GgmlType::IQ3_XXS: dispatch.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   dispatch.template operator()<GgmlType::IQ3_S>(); break;
        case GgmlType::IQ4_XS:  dispatch.template operator()<GgmlType::IQ4_XS>(); break;
        default: throw std::invalid_argument("quant_moe_gate_up_silu_soa_q8_1: only supports IQ3_XXS, IQ3_S, IQ4_XS");
    }
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu_soa_q8_1");
}

void quant_moe_down_weighted_sum_soa(const TensorRef& w_down_soa,
                                     const float* hidden,
                                     const int32_t* expert_ids,
                                     const float* expert_weights,
                                     float* out,
                                     int batch,
                                     int top_k,
                                     hipStream_t stream,
                                     bool add_residual,
                                     bool non_temporal) {
    validate_tensor_ref(w_down_soa, "quant_moe_down_weighted_sum_soa");
    if (!hidden || !expert_ids || !expert_weights || !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_soa: null pointer");
    }
    if (batch <= 0 || top_k != 8) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_soa: requires batch > 0 and top_k == 8");
    }
    const auto* wd = static_cast<const uint8_t*>(w_down_soa.ptr);
    const int E = w_down_soa.experts, d_model = w_down_soa.rows, d_ff = w_down_soa.cols;
    const int add_res = add_residual ? 1 : 0;
    const bool rl = (d_ff % 512) == 0;
    auto dispatch = [&]<GgmlType T>() {
        if (non_temporal) {
            if (rl) launch_moe_down_soa_typed<T, false, true, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
            else    launch_moe_down_soa_typed<T, false, true, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
        } else {
            if (rl) launch_moe_down_soa_typed<T, false, false, true>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
            else    launch_moe_down_soa_typed<T, false, false, false>(wd, hidden, nullptr, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
        }
    };
    switch (w_down_soa.dtype) {
        case GgmlType::IQ3_XXS: dispatch.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   dispatch.template operator()<GgmlType::IQ3_S>(); break;
        case GgmlType::IQ4_XS:  dispatch.template operator()<GgmlType::IQ4_XS>(); break;
        default: throw std::invalid_argument("quant_moe_down_weighted_sum_soa: only supports IQ3_XXS, IQ3_S, IQ4_XS");
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_soa");
}

void quant_moe_down_weighted_sum_soa_q8_1(const TensorRef& w_down_soa,
                                          const BlockQ8_1* hidden_q8,
                                          const int32_t* expert_ids,
                                          const float* expert_weights,
                                          float* out,
                                          int batch,
                                          int top_k,
                                          hipStream_t stream,
                                          bool add_residual,
                                          bool non_temporal) {
    validate_tensor_ref(w_down_soa, "quant_moe_down_weighted_sum_soa_q8_1");
    if (!hidden_q8 || !expert_ids || !expert_weights || !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_soa_q8_1: null pointer");
    }
    if (batch <= 0 || top_k != 8) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_soa_q8_1: requires batch > 0 and top_k == 8");
    }
    const auto* wd = static_cast<const uint8_t*>(w_down_soa.ptr);
    const int E = w_down_soa.experts, d_model = w_down_soa.rows, d_ff = w_down_soa.cols;
    const int add_res = add_residual ? 1 : 0;
    const bool rl = (d_ff % 512) == 0;
    auto dispatch = [&]<GgmlType T>() {
        if (non_temporal) {
            if (rl) launch_moe_down_soa_typed<T, true, true, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
            else    launch_moe_down_soa_typed<T, true, true, false>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
        } else {
            if (rl) launch_moe_down_soa_typed<T, true, false, true>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
            else    launch_moe_down_soa_typed<T, true, false, false>(wd, nullptr, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream);
        }
    };
    switch (w_down_soa.dtype) {
        case GgmlType::IQ3_XXS: dispatch.template operator()<GgmlType::IQ3_XXS>(); break;
        case GgmlType::IQ3_S:   dispatch.template operator()<GgmlType::IQ3_S>(); break;
        case GgmlType::IQ4_XS:  dispatch.template operator()<GgmlType::IQ4_XS>(); break;
        default: throw std::invalid_argument("quant_moe_down_weighted_sum_soa_q8_1: only supports IQ3_XXS, IQ3_S, IQ4_XS");
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_soa_q8_1");
}

void quant_moe_gate_up_silu_q8_1_nt(const TensorRef& w_gate,
                                    const TensorRef& w_up,
                                    const BlockQ8_1* x_q8,
                                    const int32_t* expert_ids,
                                    float* out,
                                    int batch,
                                    int top_k,
                                    bool non_temporal,
                                    hipStream_t stream,
                                    BlockQ8_1* out_q8_opt) {
    if (!non_temporal) {
        quant_moe_gate_up_silu_q8_1(w_gate, w_up, x_q8, expert_ids, out, batch, top_k, stream, out_q8_opt);
        return;
    }
    validate_tensor_ref(w_gate, "quant_moe_gate_up_silu_q8_1_nt(gate)");
    validate_tensor_ref(w_up, "quant_moe_gate_up_silu_q8_1_nt(up)");
    if (!x_q8 || !expert_ids || (!out && !out_q8_opt)) {
        throw std::invalid_argument("quant_moe_gate_up_silu_q8_1_nt: null pointer");
    }
    if (batch <= 0 || top_k <= 0) throw std::invalid_argument("quant_moe_gate_up_silu_q8_1_nt: invalid batch/top_k");
    if (w_gate.rows != w_up.rows || w_gate.cols != w_up.cols ||
        w_gate.experts != w_up.experts || w_gate.dtype != w_up.dtype) {
        throw std::invalid_argument("quant_moe_gate_up_silu_q8_1_nt: shape/dtype mismatch");
    }
    const auto* wg = static_cast<const uint8_t*>(w_gate.ptr);
    const auto* wu = static_cast<const uint8_t*>(w_up.ptr);
    const int E = w_gate.experts, d_ff = w_gate.rows, d_model = w_gate.cols;
    switch (w_gate.dtype) {
        case GgmlType::IQ3_XXS: launch_moe_gate_up_nt_typed<GgmlType::IQ3_XXS, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::IQ3_S:   launch_moe_gate_up_nt_typed<GgmlType::IQ3_S, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_gate_up_nt_typed<GgmlType::IQ4_XS, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_gate_up_nt_typed<GgmlType::IQ4_NL, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::Q4_K:    launch_moe_gate_up_nt_typed<GgmlType::Q4_K, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::Q5_K:    launch_moe_gate_up_nt_typed<GgmlType::Q5_K, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::Q6_K:    launch_moe_gate_up_nt_typed<GgmlType::Q6_K, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        case GgmlType::Q8_0:    launch_moe_gate_up_nt_typed<GgmlType::Q8_0, true>(wg, wu, x_q8, expert_ids, out, out_q8_opt, E, d_ff, d_model, batch, top_k, stream); break;
        default:
            quant_moe_gate_up_silu_q8_1(w_gate, w_up, x_q8, expert_ids, out, batch, top_k, stream, out_q8_opt);
            return;
    }
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu_q8_1_nt");
}

static void validate_lora_epilogue(const LoraOutputEpilogue* lora) {
    if (!lora) return;
    if (!lora->lora_b || !lora->z ||
        reinterpret_cast<uintptr_t>(lora->lora_b) % 16 != 0 ||
        lora->rank_pad < 8 || lora->rank_pad % 8 != 0 || lora->rank_pad > kLoraFusedMaxRankPad ||
        (lora->b_dtype != GgmlType::F16 && lora->b_dtype != GgmlType::BF16 && lora->b_dtype != GgmlType::F32))
        throw std::invalid_argument("LM-head LoRA epilogue requires aligned B, Z, supported dtype, and padded rank in 8..256");
}

void quant_gemv_decode_q6_K_soa_q8_1_topk16(const TensorRef& w_soa,
                                            const BlockQ8_1* x_q8,
                                            int32_t* cand_ids_out,
                                            float* unary_vals_out,
                                            void* workspace,
                                            int batch,
                                            float logit_scale,
                                            hipStream_t stream,
                                            bool non_temporal,
                                            const LoraOutputEpilogue* lora) {
    validate_tensor_ref(w_soa, "quant_gemv_decode_lm_head_q8_1_topk16");
    if (w_soa.dtype != GgmlType::Q6_K && w_soa.dtype != GgmlType::Q8_0 &&
        w_soa.dtype != GgmlType::Q5_K && w_soa.dtype != GgmlType::Q4_K) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_topk16: weight must be Q6_K, Q8_0, Q5_K, or Q4_K");
    }
    if (!x_q8 || !cand_ids_out || !unary_vals_out || !workspace) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_topk16: null pointer");
    }
    if (batch < 1 || batch > 32) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_topk16: requires batch in 1..32");
    }
    const int k_req = (w_soa.dtype == GgmlType::Q8_0) ? 32 : 256;
    if ((w_soa.cols % k_req) != 0) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_topk16: cols not aligned to block size");
    }
    validate_lora_epilogue(lora);
    const auto* wp = static_cast<const uint8_t*>(w_soa.ptr);
    const size_t part_elems = static_cast<size_t>(batch) * 192u * 16u;
    auto* p_vals = static_cast<float*>(workspace);
    auto* p_ids  = reinterpret_cast<int32_t*>(p_vals + part_elems);

    auto launch_typed = [&]<GgmlType Type, bool IsSoA, bool RL, bool NT>() {
        if (lora) {
            auto launch_lora = [&]<typename Epilogue>(Epilogue epilogue) {
                auto launch_tile = [&]<int StaticB>() {
                    const unsigned gy = StaticB > 0 ? 1u : static_cast<unsigned>((batch + 7) / 8);
                    hipLaunchKernelGGL(
                        (k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, StaticB, true, Epilogue>),
                        dim3(192u, gy), dim3(256u), 0, stream,
                        wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, batch, epilogue);
                };
                switch (batch) {
                    case 1: launch_tile.template operator()<1>(); break;
                    case 2: launch_tile.template operator()<2>(); break;
                    case 4: launch_tile.template operator()<4>(); break;
                    default: launch_tile.template operator()<0>(); break;
                }
            };
            if (lora->rank_pad == 32) launch_lora(LoraOutputRank32{*lora});
            else launch_lora(*lora);
            return;
        }
        if (batch == 1) {
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 1>),
                               dim3(192u, 1u), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, 1);
        } else if (batch == 2) {
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 2>),
                               dim3(192u, 1u), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, 2);
        } else if (batch == 4) {
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 4>),
                               dim3(192u, 1u), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, 4);
        } else if (batch == 7) {
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 7>),
                               dim3(192u, 1u), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, 7);
        } else if ((batch & 7) == 0) {
            const unsigned gy = static_cast<unsigned>(batch >> 3);
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 8>),
                               dim3(192u, gy), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, batch);
        } else {
            const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
            hipLaunchKernelGGL((k_gemv_lm_head_topk16_stage1<Type, IsSoA, RL, NT, 0>),
                               dim3(192u, gy), dim3(256u), 0, stream,
                               wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, logit_scale, batch);
        }
    };

    if (w_soa.dtype == GgmlType::Q6_K) {
        const bool is_soa = w_soa.is_soa;
        const bool rl = is_soa && soa_q6_K_is_row_local(w_soa.cols);
        if (!is_soa) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, false, false, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, false, false, false>();
        } else if (rl) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, true, true, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, true, true, false>();
        } else {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, true, false, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, true, false, false>();
        }
    } else if (w_soa.dtype == GgmlType::Q8_0) {
        const bool is_soa = w_soa.is_soa;
        const bool rl = is_soa && soa_q8_0_is_row_local(w_soa.cols);
        if (!is_soa) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, false, false, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, false, false, false>();
        } else if (rl) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, true, true, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, true, true, false>();
        } else {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, true, false, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, true, false, false>();
        }
    } else if (w_soa.dtype == GgmlType::Q5_K) {
        if (non_temporal) launch_typed.template operator()<GgmlType::Q5_K, false, false, true>();
        else              launch_typed.template operator()<GgmlType::Q5_K, false, false, false>();
    } else {
        if (non_temporal) launch_typed.template operator()<GgmlType::Q4_K, false, false, true>();
        else              launch_typed.template operator()<GgmlType::Q4_K, false, false, false>();
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_lm_head_q8_1_topk16(stage1)");

    hipLaunchKernelGGL(k_q6_K_topk16_stage2, dim3(static_cast<unsigned>(batch)), dim3(256u), 0, stream,
                       p_vals, p_ids, cand_ids_out, unary_vals_out);
    hip_check(hipGetLastError(), "quant_gemv_decode_lm_head_q8_1_topk16(stage2)");
}

void quant_gemv_decode_lm_head_q8_1_topk16(const TensorRef& w,
                                           const BlockQ8_1* x_q8,
                                           int32_t* cand_ids_out,
                                           float* unary_vals_out,
                                           void* workspace,
                                           int batch,
                                           float logit_scale,
                                           hipStream_t stream,
                                           bool non_temporal,
                                            const LoraOutputEpilogue* lora) {
    quant_gemv_decode_q6_K_soa_q8_1_topk16(w, x_q8, cand_ids_out, unary_vals_out, workspace, batch, logit_scale, stream, non_temporal, lora);
}

void quant_gemv_decode_q6_K_soa_q8_1_argmax(const TensorRef& w_soa,
                                            const BlockQ8_1* x_q8,
                                            int32_t* out_ids,
                                            void* workspace,
                                            int batch,
                                            hipStream_t stream,
                                            bool non_temporal,
                                            const LoraOutputEpilogue* lora) {
    validate_tensor_ref(w_soa, "quant_gemv_decode_lm_head_q8_1_argmax");
    if (w_soa.dtype != GgmlType::Q6_K && w_soa.dtype != GgmlType::Q8_0 &&
        w_soa.dtype != GgmlType::Q5_K && w_soa.dtype != GgmlType::Q4_K) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_argmax: weight must be Q6_K, Q8_0, Q5_K, or Q4_K");
    }
    if (!x_q8 || !out_ids || !workspace) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_argmax: null pointer");
    }
    if (batch < 1 || batch > 32) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_argmax: requires batch in 1..32");
    }
    const int k_req = (w_soa.dtype == GgmlType::Q8_0) ? 32 : 256;
    if ((w_soa.cols % k_req) != 0) {
        throw std::invalid_argument("quant_gemv_decode_lm_head_q8_1_argmax: cols not aligned to block size");
    }
    validate_lora_epilogue(lora);
    const auto* wp = static_cast<const uint8_t*>(w_soa.ptr);
    const size_t part_elems = static_cast<size_t>(batch) * 192u;
    auto* p_vals = static_cast<float*>(workspace);
    auto* p_ids  = reinterpret_cast<int32_t*>(p_vals + part_elems);

    auto launch_typed = [&]<GgmlType Type, bool IsSoA, bool RL, bool NT>() {
        if (lora) {
            auto launch_lora = [&]<typename Epilogue>(Epilogue epilogue) {
                auto launch_tile = [&]<int MaxB, bool ExactB>() {
                    const unsigned gy = static_cast<unsigned>((batch + MaxB - 1) / MaxB);
                    hipLaunchKernelGGL(
                        (k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, MaxB, ExactB, true, Epilogue>),
                        dim3(192u, gy), dim3(256u), 0, stream,
                        wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, batch, epilogue);
                };
                switch (batch) {
                    case 1: launch_tile.template operator()<1, true>(); break;
                    case 2: launch_tile.template operator()<2, true>(); break;
                    case 4: launch_tile.template operator()<4, true>(); break;
                    default: launch_tile.template operator()<8, false>(); break;
                }
            };
            if (lora->rank_pad == 32) launch_lora(LoraOutputRank32{*lora});
            else launch_lora(*lora);
            return;
        }
        if (batch == 1) {
            hipLaunchKernelGGL((k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, 1, true>),
                               dim3(192u, 1u), dim3(256u), 0, stream, wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, 1);
        } else if (batch == 2) {
            hipLaunchKernelGGL((k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, 2, true>),
                               dim3(192u, 1u), dim3(256u), 0, stream, wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, 2);
        } else if (batch == 4) {
            hipLaunchKernelGGL((k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, 4, true>),
                               dim3(192u, 1u), dim3(256u), 0, stream, wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, 4);
        } else if ((batch & 7) == 0) {
            const unsigned gy = static_cast<unsigned>(batch >> 3);
            hipLaunchKernelGGL((k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, 8, true>),
                               dim3(192u, gy), dim3(256u), 0, stream, wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, batch);
        } else {
            const unsigned gy = static_cast<unsigned>((batch + 7) / 8);
            hipLaunchKernelGGL((k_gemv_lm_head_argmax_stage1<Type, IsSoA, RL, NT, 8, false>),
                               dim3(192u, gy), dim3(256u), 0, stream, wp, x_q8, p_vals, p_ids, w_soa.rows, w_soa.cols, batch);
        }
    };

    if (w_soa.dtype == GgmlType::Q6_K) {
        const bool is_soa = w_soa.is_soa;
        const bool rl = is_soa && soa_q6_K_is_row_local(w_soa.cols);
        if (!is_soa) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, false, false, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, false, false, false>();
        } else if (rl) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, true, true, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, true, true, false>();
        } else {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q6_K, true, false, true>();
            else              launch_typed.template operator()<GgmlType::Q6_K, true, false, false>();
        }
    } else if (w_soa.dtype == GgmlType::Q8_0) {
        const bool is_soa = w_soa.is_soa;
        const bool rl = is_soa && soa_q8_0_is_row_local(w_soa.cols);
        if (!is_soa) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, false, false, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, false, false, false>();
        } else if (rl) {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, true, true, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, true, true, false>();
        } else {
            if (non_temporal) launch_typed.template operator()<GgmlType::Q8_0, true, false, true>();
            else              launch_typed.template operator()<GgmlType::Q8_0, true, false, false>();
        }
    } else if (w_soa.dtype == GgmlType::Q5_K) {
        if (non_temporal) launch_typed.template operator()<GgmlType::Q5_K, false, false, true>();
        else              launch_typed.template operator()<GgmlType::Q5_K, false, false, false>();
    } else {
        if (non_temporal) launch_typed.template operator()<GgmlType::Q4_K, false, false, true>();
        else              launch_typed.template operator()<GgmlType::Q4_K, false, false, false>();
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_lm_head_q8_1_argmax(stage1)");

    hipLaunchKernelGGL(k_q6_K_argmax_stage2, dim3(static_cast<unsigned>(batch)), dim3(256u), 0, stream,
                       p_vals, p_ids, out_ids);
    hip_check(hipGetLastError(), "quant_gemv_decode_lm_head_q8_1_argmax(stage2)");
}

void quant_gemv_decode_lm_head_q8_1_argmax(const TensorRef& w,
                                           const BlockQ8_1* x_q8,
                                           int32_t* out_ids,
                                           void* workspace,
                                           int batch,
                                           hipStream_t stream,
                                           bool non_temporal,
                                            const LoraOutputEpilogue* lora) {
    quant_gemv_decode_q6_K_soa_q8_1_argmax(w, x_q8, out_ids, workspace, batch, stream, non_temporal, lora);
}

void quant_moe_down_weighted_sum_q8_1_nt(const TensorRef& w_down,
                                         const BlockQ8_1* hidden_q8,
                                         const int32_t* expert_ids,
                                         const float* expert_weights,
                                         float* out,
                                         int batch,
                                         int top_k,
                                         bool non_temporal,
                                         hipStream_t stream,
                                         bool add_residual,
                                         const float* cold_outputs) {
    if (!non_temporal || top_k != 8) {
        quant_moe_down_weighted_sum_q8_1(w_down, hidden_q8, expert_ids, expert_weights, out, batch, top_k, stream, add_residual, cold_outputs);
        return;
    }
    validate_tensor_ref(w_down, "quant_moe_down_weighted_sum_q8_1_nt");
    if (!hidden_q8 || !expert_ids || !expert_weights || !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1_nt: null pointer");
    }
    if (batch <= 0) throw std::invalid_argument("quant_moe_down_weighted_sum_q8_1_nt: invalid batch");
    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;
    const int add_res = add_residual ? 1 : 0;
    switch (w_down.dtype) {
        case GgmlType::IQ3_XXS: launch_moe_down_nt_typed<GgmlType::IQ3_XXS, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::IQ3_S:   launch_moe_down_nt_typed<GgmlType::IQ3_S, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::IQ4_XS:  launch_moe_down_nt_typed<GgmlType::IQ4_XS, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::IQ4_NL:  launch_moe_down_nt_typed<GgmlType::IQ4_NL, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::Q4_K:    launch_moe_down_nt_typed<GgmlType::Q4_K, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::Q5_K:    launch_moe_down_nt_typed<GgmlType::Q5_K, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::Q6_K:    launch_moe_down_nt_typed<GgmlType::Q6_K, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        case GgmlType::Q8_0:    launch_moe_down_nt_typed<GgmlType::Q8_0, true>(wd, hidden_q8, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, stream, cold_outputs); break;
        default:
            quant_moe_down_weighted_sum_q8_1(w_down, hidden_q8, expert_ids, expert_weights, out, batch, top_k, stream, add_residual, cold_outputs);
            return;
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum_q8_1_nt");
}

} // namespace g4::quant
