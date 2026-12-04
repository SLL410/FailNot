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
#include "g4/quant/lut_tables.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx11/dot_ops.hpp"
#include "arch/gfx12/dot_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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

__device__ __forceinline__ uint4 load_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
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
__device__ __forceinline__ int32_t q6_to_signed4(uint32_t q6_u4) {
    const uint32_t neg = (~q6_u4) & 0x20202020u;
    return static_cast<int32_t>((q6_u4 & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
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

// --- Q8_0: 2 lanes per 32-elem block using 128-bit uint4 loads (sub2 in 0..1) ---
__device__ __forceinline__ float dot_q8_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8,
                                                 int sub2) {
    const float dw = fp16_bits_to_f32(load_u16(bp));
    const uint4 w4 = load_u4(bp + 2 + sub2 * 16);
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs) + sub2 * 4;
    int32_t sumi = arch_dp4a(static_cast<int32_t>(w4.x), u[0], 0);
    sumi = arch_dp4a(static_cast<int32_t>(w4.y), u[1], sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.z), u[2], sumi);
    sumi = arch_dp4a(static_cast<int32_t>(w4.w), u[3], sumi);
    return (dw * x8.d) * static_cast<float>(sumi);
}

// --- Q8_0: 4 lanes per 32-elem block (sub4 in 0..3) ---
__device__ __forceinline__ float dot_q8_0_4lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8,
                                                 int sub4) {
    const float dw = fp16_bits_to_f32(load_u16(bp));
    const int32_t w0 = static_cast<int32_t>(load_u32(bp + 2 + sub4 * 8 + 0));
    const int32_t w1 = static_cast<int32_t>(load_u32(bp + 2 + sub4 * 8 + 4));
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
    int32_t sumi = arch_dp4a(w0, u[sub4 * 2 + 0], 0);
    sumi = arch_dp4a(w1, u[sub4 * 2 + 1], sumi);
    return (dw * x8.d) * static_cast<float>(sumi);
}

// --- Block-32 family: 2 lanes per 32-elem block (sub2 in 0..1) ---
__device__ __forceinline__ float dot_q4_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q = load_u32(bp + 2 + idx * 4);
        sumi = arch_dp4a(static_cast<int32_t>(q & 0x0F0F0F0Fu), u[idx], sumi);
        sumi = arch_dp4a(static_cast<int32_t>((q >> 4) & 0x0F0F0F0Fu), u[idx + 4], sumi);
    }
    const float corr = (sub2 == 0) ? (-8.0f * x8.s) : 0.0f;
    return d * __builtin_fmaf(x8.d, static_cast<float>(sumi), corr);
}

__device__ __forceinline__ float dot_q4_1_2lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float m = fp16_bits_to_f32(load_u16(bp + 2));
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q = load_u32(bp + 4 + idx * 4);
        sumi = arch_dp4a(static_cast<int32_t>(q & 0x0F0F0F0Fu), u[idx], sumi);
        sumi = arch_dp4a(static_cast<int32_t>((q >> 4) & 0x0F0F0F0Fu), u[idx + 4], sumi);
    }
    const float corr = (sub2 == 0) ? (m * x8.s) : 0.0f;
    return __builtin_fmaf(d * x8.d, static_cast<float>(sumi), corr);
}

__device__ __forceinline__ float dot_q5_0_2lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t qh_all = load_u32(bp + 2);
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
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
        sumi = arch_dp4a(static_cast<int32_t>(vi0), u[idx], sumi);
        sumi = arch_dp4a(static_cast<int32_t>(vi1), u[idx + 4], sumi);
    }
    const float corr = (sub2 == 0) ? (-16.0f * x8.s) : 0.0f;
    return d * __builtin_fmaf(x8.d, static_cast<float>(sumi), corr);
}

__device__ __forceinline__ float dot_q5_1_2lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float m = fp16_bits_to_f32(load_u16(bp + 2));
    const uint32_t qh_all = load_u32(bp + 4);
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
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
        sumi = arch_dp4a(static_cast<int32_t>(vi0), u[idx], sumi);
        sumi = arch_dp4a(static_cast<int32_t>(vi1), u[idx + 4], sumi);
    }
    const float corr = (sub2 == 0) ? (m * x8.s) : 0.0f;
    return __builtin_fmaf(d * x8.d, static_cast<float>(sumi), corr);
}

__device__ __forceinline__ float dot_iq4_nl_2lanes(const uint8_t* __restrict__ bp,
                                                   const LdsQ8_1& x8, int sub2) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q4 = load_u32(bp + 2 + idx * 4);
        const int2 v = lut16_perm_pair(q4, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        sumi = arch_dp4a(v.x, u[idx], sumi);
        sumi = arch_dp4a(v.y, u[idx + 4], sumi);
    }
    return (d * x8.d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_mxfp4_2lanes(const uint8_t* __restrict__ bp,
                                                  const LdsQ8_1& x8, int sub2) {
    const float d = e8m0_to_fp32_half(bp[0]);
    const int32_t* u = reinterpret_cast<const int32_t*>(x8.qs);
    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int idx = sub2 * 2 + l;
        const uint32_t q4 = load_u32(bp + 1 + idx * 4);
        const int2 v = lut16_perm_pair(q4, kMxfp4Perm0, kMxfp4Perm1, kMxfp4Perm2, kMxfp4Perm3);
        sumi = arch_dp4a(v.x, u[idx], sumi);
        sumi = arch_dp4a(v.y, u[idx + 4], sumi);
    }
    return (d * x8.d) * static_cast<float>(sumi);
}

// --- Super-block (256-elem) K/IQ family: 8 lanes per super-block (sub8 in 0..7) ---

__device__ __forceinline__ float dot_q2_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1* __restrict__ x8, int sub8) {
    const int n_half = sub8 >> 2;         // 0..1
    const int chunk  = sub8 & 3;          // 0..3 (8 bytes of qs)
    const int sub_hi = chunk >> 1;        // 0..1 (16-elem half)
    const int w_off  = (chunk & 1) << 1;  // 0 or 2

    const uint32_t q0 = load_u32(bp + 16 + 32 * n_half + 8 * chunk + 0);
    const uint32_t q1 = load_u32(bp + 16 + 32 * n_half + 8 * chunk + 4);
    const float d = fp16_bits_to_f32(load_u16(bp + 80));
    const float dmin = fp16_bits_to_f32(load_u16(bp + 82));

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t sc = bp[8 * n_half + 2 * j + sub_hi];
        const LdsQ8_1& xb = x8[4 * n_half + j];
        const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);
        const int32_t u0 = u[4 * sub_hi + w_off + 0];
        const int32_t u1 = u[4 * sub_hi + w_off + 1];
        const int32_t v0 = static_cast<int32_t>((q0 >> (2 * j)) & 0x03030303u);
        const int32_t v1 = static_cast<int32_t>((q1 >> (2 * j)) & 0x03030303u);
        const int32_t sd = arch_dp4a(v1, u1, arch_dp4a(v0, u0, 0));
        const int32_t sm = arch_dp4a(0x01010101, u1, arch_dp4a(0x01010101, u0, 0));
        sumf_d = __builtin_fmaf(xb.d, static_cast<float>(sd * static_cast<int>(sc & 0x0Fu)), sumf_d);
        sumf_m = __builtin_fmaf(xb.d, static_cast<float>(sm * static_cast<int>(sc >> 4)), sumf_m);
    }
    return d * sumf_d - dmin * sumf_m;
}

__device__ __forceinline__ float dot_q3_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1* __restrict__ x8, int sub8) {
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
        const LdsQ8_1& xb = x8[4 * n_half + j];
        const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);
        const int32_t u0 = u[4 * sub_hi + w_off + 0];
        const int32_t u1 = u[4 * sub_hi + w_off + 1];
        const int hm_sh = 4 * n_half + j;
        const int32_t v0 = static_cast<int32_t>(((q0 >> (2 * j)) & 0x03030303u) |
                                                (((hm0 >> hm_sh) << 2) & 0x04040404u));
        const int32_t v1 = static_cast<int32_t>(((q1 >> (2 * j)) & 0x03030303u) |
                                                (((hm1 >> hm_sh) << 2) & 0x04040404u));
        int32_t sumi = arch_dp4a(v0, u0, 0);
        sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u0, sumi);
        sumi = arch_dp4a(v1, u1, sumi);
        sumi = arch_dp4a(static_cast<int32_t>(0xFCFCFCFCu), u1, sumi);
        sumf = __builtin_fmaf(xb.d, static_cast<float>(sumi * sc), sumf);
    }
    return d_all * sumf;
}

__device__ __forceinline__ float dot_q4_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1* __restrict__ x8, int sub8) {
    const int g = sub8 >> 1;      // 0..3 (64-elem group)
    const int half = sub8 & 1;    // 0..1 (16-byte slice of qs)
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float dmin = fp16_bits_to_f32(load_u16(bp + 2));

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
    get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);

    const LdsQ8_1& xb0 = x8[2 * g + 0];
    const LdsQ8_1& xb1 = x8[2 * g + 1];
    const int32_t* u0_ptr = reinterpret_cast<const int32_t*>(xb0.qs) + half * 4;
    const int32_t* u1_ptr = reinterpret_cast<const int32_t*>(xb1.qs) + half * 4;
    const uint8_t* qs_ptr = bp + 16 + 32 * g + 16 * half;

    int32_t sumi0 = 0, sumi1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q4 = load_u32(qs_ptr + 4 * j);
        const int32_t u0 = u0_ptr[j];
        const int32_t u1 = u1_ptr[j];
        sumi0  = arch_dp4a(static_cast<int32_t>(q4 & 0x0F0F0F0Fu), u0, sumi0);
        sum_u0 = arch_dp4a(0x01010101, u0, sum_u0);
        sumi1  = arch_dp4a(static_cast<int32_t>((q4 >> 4) & 0x0F0F0F0Fu), u1, sumi1);
        sum_u1 = arch_dp4a(0x01010101, u1, sum_u1);
    }
    const float fd = xb0.d * static_cast<float>(sumi0 * static_cast<int>(sc0))
                   + xb1.d * static_cast<float>(sumi1 * static_cast<int>(sc1));
    const float fm = xb0.d * static_cast<float>(sum_u0 * static_cast<int>(m0))
                   + xb1.d * static_cast<float>(sum_u1 * static_cast<int>(m1));
    return d * fd - dmin * fm;
}

__device__ __forceinline__ float dot_q5_K_8lanes(const uint8_t* __restrict__ bp,
                                                 const LdsQ8_1* __restrict__ x8, int sub8) {
    const int g = sub8 >> 1;
    const int half = sub8 & 1;
    const float d = fp16_bits_to_f32(load_u16(bp));
    const float dmin = fp16_bits_to_f32(load_u16(bp + 2));

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_dev(2 * g + 0, bp + 4, sc0, m0);
    get_scale_min_k4_dev(2 * g + 1, bp + 4, sc1, m1);

    const LdsQ8_1& xb0 = x8[2 * g + 0];
    const LdsQ8_1& xb1 = x8[2 * g + 1];
    const int32_t* u0_ptr = reinterpret_cast<const int32_t*>(xb0.qs) + half * 4;
    const int32_t* u1_ptr = reinterpret_cast<const int32_t*>(xb1.qs) + half * 4;
    const uint8_t* qh_ptr = bp + 16 + 16 * half;
    const uint8_t* qs_ptr = bp + 48 + 32 * g + 16 * half;
    const int sh0 = 2 * g;
    const int sh1 = 2 * g + 1;

    int32_t sumi0 = 0, sumi1 = 0, sum_u0 = 0, sum_u1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t ql = load_u32(qs_ptr + 4 * j);
        const uint32_t qh = load_u32(qh_ptr + 4 * j);
        const int32_t v0 = static_cast<int32_t>((ql & 0x0F0F0F0Fu) | (((qh >> sh0) << 4) & 0x10101010u));
        const int32_t v1 = static_cast<int32_t>(((ql >> 4) & 0x0F0F0F0Fu) | (((qh >> sh1) << 4) & 0x10101010u));
        const int32_t u0 = u0_ptr[j];
        const int32_t u1 = u1_ptr[j];
        sumi0  = arch_dp4a(v0, u0, sumi0);
        sum_u0 = arch_dp4a(0x01010101, u0, sum_u0);
        sumi1  = arch_dp4a(v1, u1, sumi1);
        sum_u1 = arch_dp4a(0x01010101, u1, sum_u1);
    }
    const float fd = xb0.d * static_cast<float>(sumi0 * static_cast<int>(sc0))
                   + xb1.d * static_cast<float>(sumi1 * static_cast<int>(sc1));
    const float fm = xb0.d * static_cast<float>(sum_u0 * static_cast<int>(m0))
                   + xb1.d * static_cast<float>(sum_u1 * static_cast<int>(m1));
    return d * fd - dmin * fm;
}

__device__ __forceinline__ float dot_iq4_xs_8lanes(const uint8_t* __restrict__ bp,
                                                   const LdsQ8_1* __restrict__ x8, int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint16_t scales_h = load_u16(bp + 2);
    const int ls = static_cast<int>(((bp[4 + (sub8 >> 1)] >> (4 * (sub8 & 1))) & 0x0Fu) |
                                    (((scales_h >> (2 * sub8)) & 3u) << 4));
    const LdsQ8_1& xb = x8[sub8];
    const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);
    const uint8_t* qs = bp + 8 + 16 * sub8;

    int32_t sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q4 = load_u32(qs + 4 * j);
        const int2 v = lut16_perm_pair(q4, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        sumi = arch_dp4a(v.x, u[j], sumi);
        sumi = arch_dp4a(v.y, u[j + 4], sumi);
    }
    return (d * xb.d) * static_cast<float>((ls - 32) * sumi);
}

__device__ __forceinline__ float dot_iq2_xxs_8lanes(const uint8_t* __restrict__ bp,
                                                    const LdsQ8_1* __restrict__ x8,
                                                    const uint64_t* __restrict__ grid_lds,
                                                    int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t aux0 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t aux1 = load_u32(bp + 2 + 8 * sub8 + 4);
    const LdsQ8_1& xb = x8[sub8];
    const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint64_t g64 = grid_lds[(aux0 >> (8 * l)) & 0xFFu];
        const uint32_t s8 = unpack_ksigns_7bit(aux1 >> (7 * l));
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        sumi = arch_dp4a(g0, u[2 * l + 0], sumi);
        sumi = arch_dp4a(g1, u[2 * l + 1], sumi);
    }
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
    return (db * xb.d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_iq2_xs_8lanes(const uint8_t* __restrict__ bp,
                                                   const LdsQ8_1* __restrict__ x8,
                                                   const uint64_t* __restrict__ grid_lds,
                                                   int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t q01 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t q23 = load_u32(bp + 2 + 8 * sub8 + 4);
    const uint8_t sc = bp[66 + sub8];
    const LdsQ8_1& xb = x8[sub8];
    const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);

    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t q16 = (l < 2) ? ((q01 >> (16 * l)) & 0xFFFFu) : ((q23 >> (16 * (l - 2))) & 0xFFFFu);
        const uint64_t g64 = grid_lds[q16 & 511u];
        const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        if (l < 2) {
            sumi0 = arch_dp4a(g0, u[2 * l + 0], sumi0);
            sumi0 = arch_dp4a(g1, u[2 * l + 1], sumi0);
        } else {
            sumi1 = arch_dp4a(g0, u[2 * l + 0], sumi1);
            sumi1 = arch_dp4a(g1, u[2 * l + 1], sumi1);
        }
    }
    const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
    const float s1 = 0.5f + static_cast<float>(sc >> 4);
    return (d * xb.d * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
}

__device__ __forceinline__ float dot_iq2_s_8lanes(const uint8_t* __restrict__ bp,
                                                  const LdsQ8_1* __restrict__ x8,
                                                  const uint64_t* __restrict__ grid_lds,
                                                  int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t qlo4 = load_u32(bp + 2 + 4 * sub8);
    const uint32_t s4   = load_u32(bp + 34 + 4 * sub8);
    const uint32_t qh   = bp[66 + sub8];
    const uint8_t  sc   = bp[74 + sub8];
    const LdsQ8_1& xb   = x8[sub8];
    const int32_t* u    = reinterpret_cast<const int32_t*>(xb.qs);

    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = ((qlo4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
        const uint64_t g64 = grid_lds[idx];
        const uint32_t s8  = (s4 >> (8 * l)) & 0xFFu;
        const int32_t g0 = apply_signs_4bytes(static_cast<uint32_t>(g64), s8);
        const int32_t g1 = apply_signs_4bytes(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
        if (l < 2) {
            sumi0 = arch_dp4a(g0, u[2 * l + 0], sumi0);
            sumi0 = arch_dp4a(g1, u[2 * l + 1], sumi0);
        } else {
            sumi1 = arch_dp4a(g0, u[2 * l + 0], sumi1);
            sumi1 = arch_dp4a(g1, u[2 * l + 1], sumi1);
        }
    }
    const float s0 = 0.5f + static_cast<float>(sc & 0x0Fu);
    const float s1 = 0.5f + static_cast<float>(sc >> 4);
    return (d * xb.d * 0.25f) * (s0 * static_cast<float>(sumi0) + s1 * static_cast<float>(sumi1));
}

__device__ __forceinline__ float dot_iq3_xxs_8lanes(const uint8_t* __restrict__ bp,
                                                    const LdsQ8_1* __restrict__ x8,
                                                    const uint32_t* __restrict__ grid_lds,
                                                    int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t q01 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t q23 = load_u32(bp + 2 + 8 * sub8 + 4);
    const uint32_t aux32 = load_u32(bp + 66 + 4 * sub8);
    const LdsQ8_1& xb = x8[sub8];
    const int32_t* u = reinterpret_cast<const int32_t*>(xb.qs);

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)));
        const uint32_t g1 = grid_lds[qw & 0xFFu];
        const uint32_t g2 = grid_lds[(qw >> 8) & 0xFFu];
        const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));
        const int32_t v1 = apply_signs_4bytes(g1, s8);
        const int32_t v2 = apply_signs_4bytes(g2, s8 >> 4);
        sumi = arch_dp4a(v1, u[2 * l + 0], sumi);
        sumi = arch_dp4a(v2, u[2 * l + 1], sumi);
    }
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    return (db * xb.d) * static_cast<float>(sumi);
}

__device__ __forceinline__ float dot_iq3_s_8lanes(const uint8_t* __restrict__ bp,
                                                  const LdsQ8_1* __restrict__ x8,
                                                  const uint32_t* __restrict__ grid_lds,
                                                  int sub8) {
    const float d = fp16_bits_to_f32(load_u16(bp));
    const uint32_t q01 = load_u32(bp + 2 + 8 * sub8 + 0);
    const uint32_t q23 = load_u32(bp + 2 + 8 * sub8 + 4);
    const uint32_t qh  = bp[66 + sub8];
    const uint32_t s4  = load_u32(bp + 74 + 4 * sub8);
    const uint8_t  sc  = bp[106 + (sub8 >> 1)];
    const uint32_t ls  = (sub8 & 1) ? (sc >> 4) : (sc & 0x0Fu);
    const LdsQ8_1& xb  = x8[sub8];
    const int32_t* u   = reinterpret_cast<const int32_t*>(xb.qs);

    int32_t sumi = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t qw = (l < 2) ? (q01 >> (16 * l)) : (q23 >> (16 * (l - 2)));
        const uint32_t idx1 = (qw & 0xFFu)        | ((qh << (8 - 2 * l)) & 0x100u);
        const uint32_t idx2 = ((qw >> 8) & 0xFFu) | ((qh << (7 - 2 * l)) & 0x100u);
        const uint32_t s8   = (s4 >> (8 * l)) & 0xFFu;
        const int32_t v1 = apply_signs_4bytes(grid_lds[idx1], s8);
        const int32_t v2 = apply_signs_4bytes(grid_lds[idx2], s8 >> 4);
        sumi = arch_dp4a(v1, u[2 * l + 0], sumi);
        sumi = arch_dp4a(v2, u[2 * l + 1], sumi);
    }
    return (d * xb.d) * static_cast<float>(static_cast<int>(1u + 2u * ls) * sumi);
}

// ============================================================================
// Specialized High-Bandwidth Q6_K Decode GEMV (Target: >= 780-830 GB/s)
// ============================================================================

template <int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant>
__global__ __launch_bounds__(128)
void k_gemv_q6_K(const uint8_t* __restrict__ w,
                 const float* __restrict__ x_f32,
                 const BlockQ8_1* __restrict__ x_q8_global,
                 float* __restrict__ y,
                 int rows, int cols,
                 int add_residual) {
    static_assert(SubwarpSize == 16 || SubwarpSize == 32 || SubwarpSize == 128);
    constexpr int kThreads = 128;
    constexpr int kSubwarpsPerCta = kThreads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarpsPerCta * RowsPerSub;

    __shared__ LdsQ8_1 x_lds[ChunkBlk32];

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(cols >> 8) * sizeof(BlockQ6_K);

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    const int sub16 = sub_lane & 15;
    const int blk_lane_off = sub_lane >> 4;
    const int blk_lane_stride = SubwarpSize >> 4; // 1 for 16, 2 for 32, 8 for 128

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

// ============================================================================
// Specialized High-Bandwidth Q8_0 Decode GEMV (Target: >= 780-830 GB/s)
// ============================================================================

template <int SubwarpSize, int RowsPerSub, int ChunkBlk32, bool FromPreQuant, int Threads = 128>
__global__ __launch_bounds__(Threads)
void k_gemv_q8_0(const uint8_t* __restrict__ w,
                 const float* __restrict__ x_f32,
                 const BlockQ8_1* __restrict__ x_q8_global,
                 float* __restrict__ y,
                 int rows, int cols,
                 int add_residual) {
    static_assert(SubwarpSize == 16 || SubwarpSize == 32 || SubwarpSize == 128);
    constexpr int kSubwarpsPerCta = Threads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarpsPerCta * RowsPerSub;

    __shared__ LdsQ8_1 x_lds[ChunkBlk32];

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int base_row = static_cast<int>(blockIdx.x) * kRowsPerCta + sub_id * RowsPerSub;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(BlockQ8_0);

    float acc[RowsPerSub];
#pragma unroll
    for (int r = 0; r < RowsPerSub; ++r) acc[r] = 0.0f;

    const int sub2 = sub_lane & 1;
    const int blk_off_lane = sub_lane >> 1;
    const int blk_stride_lane = SubwarpSize >> 1; // 8, 16, or 64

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

        for (int bi = blk_off_lane; bi < cur_b32; bi += blk_stride_lane) {
            const LdsQ8_1& xb = x_lds[bi];
            const size_t blk_off = static_cast<size_t>(b32_0 + bi) * sizeof(BlockQ8_0);
#pragma unroll
            for (int r = 0; r < RowsPerSub; ++r) {
                const int row = base_row + r;
                if (row < rows) {
                    const uint8_t* bp = w + static_cast<size_t>(row) * row_stride + blk_off;
                    acc[r] += dot_q8_0_2lanes(bp, xb, sub2);
                }
            }
        }
        if (b32_0 + ChunkBlk32 < num_blk32) __syncthreads();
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

template <GgmlType Type>
__device__ __forceinline__ float dot_sb256_dispatch(const uint8_t* __restrict__ bp,
                                                    const LdsQ8_1* __restrict__ x8,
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

template <GgmlType Type>
__device__ __forceinline__ float dot_blk32_dispatch(const uint8_t* __restrict__ bp,
                                                    const LdsQ8_1& x8, int sub2) {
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
// Tier 2 Fused MoE Gate + Up + SiLU Kernel (ALL 21 Types)
// Grid: (ceil(d_ff / RowsPerCta), top_k, batch)
// Reads x[b] ONCE into LDS per CTA, fuses gate + up + silu(g) * u!
// ============================================================================

template <GgmlType Type, int SubwarpSize, int RowsPerSub, int ChunkBlk32>
__global__ __launch_bounds__(128)
void k_moe_gate_up_silu_q8(const uint8_t* __restrict__ w_gate,
                           const uint8_t* __restrict__ w_up,
                           const float* __restrict__ x,
                           const int32_t* __restrict__ expert_ids,
                           const void* __restrict__ lut_global,
                           float* __restrict__ out,
                           int experts, int d_ff, int d_model, int top_k) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kRowsPerCta = kSubwarps * RowsPerSub;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    __shared__ LdsQ8_1 x_lds[ChunkBlk32];
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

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

    for (int b32_0 = 0; b32_0 < num_blk32; b32_0 += ChunkBlk32) {
        const int cur_b32 = min(ChunkBlk32, num_blk32 - b32_0);
        quantize_slice_to_lds_q8_1(x + static_cast<size_t>(b) * d_model + static_cast<size_t>(b32_0) * 32,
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

// ============================================================================
// Tier 2 Fused MoE Down-Projection + Weighted Sum Kernel (ALL 21 Types)
// Grid: (ceil(d_model / RowsPerCta), batch)
// Quantizes all top_k hidden vectors into LDS once (when top_k*(d_ff/32) <= 128),
// loops over all top_k experts in registers, writes out[b, r] ONCE (0 atomics!).
// ============================================================================

template <GgmlType Type, int SubwarpSize, int MaxHiddenBlk32>
__global__ __launch_bounds__(128)
void k_moe_down_wsum_q8(const uint8_t* __restrict__ w_down,
                        const float* __restrict__ hidden,
                        const int32_t* __restrict__ expert_ids,
                        const float* __restrict__ expert_weights,
                        const void* __restrict__ lut_global,
                        float* __restrict__ out,
                        int experts, int d_model, int d_ff, int top_k,
                        int add_residual) {
    constexpr int kThreads = 128;
    constexpr int kSubwarps = kThreads / SubwarpSize;
    constexpr int kLutCount = LutSpec<Type>::Count;
    using LutElem = typename LutSpec<Type>::Elem;

    __shared__ LdsQ8_1 h_lds[MaxHiddenBlk32];
    alignas(16) __shared__ LutElem lut_lds[kLutCount > 0 ? kLutCount : 1];
    if constexpr (kLutCount > 0) {
        load_lut_to_lds<LutElem, kLutCount>(lut_lds, static_cast<const LutElem*>(lut_global));
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int sub_id = tid / SubwarpSize;
    const int sub_lane = tid % SubwarpSize;
    const int row = static_cast<int>(blockIdx.x) * kSubwarps + sub_id;

    const int blk32_per_exp = d_ff >> 5;
    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    const int total_h_blk32 = top_k * blk32_per_exp;
    const bool all_in_lds = (total_h_blk32 <= MaxHiddenBlk32);

    float total_acc = 0.0f;

    if (all_in_lds) {
        // Fast path (Qwen4: 8 experts * 16 blocks = 128 blocks = 5 KiB LDS!):
        // Quantize ALL top_k hidden vectors in ONE cooperative sweep!
        quantize_slice_to_lds_q8_1(
            hidden + static_cast<size_t>(b) * top_k * d_ff, h_lds, total_h_blk32);
        __syncthreads();

        if (row < d_model) {
            for (int k = 0; k < top_k; ++k) {
                const int e = expert_ids[b * top_k + k];
                if (e < 0 || e >= experts) continue;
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
        // Streaming fallback when top_k * d_ff > MaxHiddenBlk32 * 32:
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
            if (w_row) total_acc = __builtin_fmaf(wt, exp_acc, total_acc);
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
    if (row >= d_model) return;

    const size_t row_stride = ggml_row_bytes(Type, d_ff);
    const size_t exp_stride = static_cast<size_t>(d_model) * row_stride;

    float total_acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int e = expert_ids[b * top_k + k];
        if (e < 0 || e >= experts) continue;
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

template <bool FromPreQuant>
void launch_gemv_q6_K(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (rows < 1024 && cols >= 2048) {
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q6_K<128, 1, 64, FromPreQuant>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q6_K<128, 1, 128, FromPreQuant>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    } else if (rows >= 4096 && cols <= 2048) {
        // Hot Q6_K decode shapes ([2048->12288] qkv_gate, [2048->248320] lm_head):
        // 32 lanes/subwarp, 4 rows/subwarp = 16 rows/CTA -> 4x memory ILP & 4x x_lds reuse!
        const dim3 grid((rows + 15) / 16, batch);
        hipLaunchKernelGGL((k_gemv_q6_K<32, 4, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else {
        // General Q6_K shapes: 32 lanes/subwarp, 2 rows/subwarp = 8 rows/CTA.
        const dim3 grid((rows + 7) / 8, batch);
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q6_K<32, 2, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q6_K<32, 2, 128, FromPreQuant>), grid, dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    }
}

template <bool FromPreQuant>
void launch_gemv_q8_0(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                      float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
    if (rows < 1024 && cols >= 2048) {
        // Tall-skinny shapes like [8192 -> 260] and [2048 -> 512]: 4 warps/row = full GPU saturation!
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q8_0<128, 1, 64, FromPreQuant>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else if (cols <= 4096) {
            hipLaunchKernelGGL((k_gemv_q8_0<128, 1, 128, FromPreQuant>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q8_0<128, 1, 256, FromPreQuant>), dim3(rows, batch), dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    } else if (rows >= 4096 && cols >= 1024 && cols <= 2048) {
        // Shapes like [2048 -> 8192]: 32 lanes/subwarp, 4 rows/subwarp = 16 rows/CTA (4x ILP & x_lds reuse).
        const dim3 grid((rows + 15) / 16, batch);
        hipLaunchKernelGGL((k_gemv_q8_0<32, 4, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (cols >= 4096 && rows <= 4096) {
        // Shapes like [4096 -> 2048]: 64 threads/CTA (2 warps, 4 rows/CTA -> 512 CTAs across 96 CUs!).
        const dim3 grid((rows + 3) / 4, batch);
        hipLaunchKernelGGL((k_gemv_q8_0<32, 2, 128, FromPreQuant, 64>), grid, dim3(64), 0, stream,
                           w, x_f32, x_q8, y, rows, cols, add_res);
    } else if (rows >= 4096) {
        // Wide compact-K shapes like [256 -> 8192]: 16 lanes/subwarp, 4 rows/subwarp = 32 rows/CTA (256 CTAs).
        const dim3 grid((rows + 31) / 32, batch);
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q8_0<16, 4, 64, FromPreQuant>), grid, dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q8_0<16, 4, 128, FromPreQuant>), grid, dim3(128), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    } else {
        // Medium/compact shapes like [512 -> 2048]: 64 threads/CTA, 16 lanes/subwarp, 2 rows/subwarp = 8 rows/CTA (256 CTAs!).
        const dim3 grid((rows + 7) / 8, batch);
        if (cols <= 2048) {
            hipLaunchKernelGGL((k_gemv_q8_0<16, 2, 64, FromPreQuant, 64>), grid, dim3(64), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        } else {
            hipLaunchKernelGGL((k_gemv_q8_0<16, 2, 128, FromPreQuant, 64>), grid, dim3(64), 0, stream,
                               w, x_f32, x_q8, y, rows, cols, add_res);
        }
    }
}

template <GgmlType Type, bool FromPreQuant>
void launch_gemv_sb256(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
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

template <GgmlType Type, bool FromPreQuant>
void launch_gemv_blk32(const uint8_t* w, const float* x_f32, const BlockQ8_1* x_q8,
                       float* y, int rows, int cols, int batch, int add_res, hipStream_t stream) {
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

template <GgmlType Type>
void launch_moe_gate_up_typed(const uint8_t* wg, const uint8_t* wu, const float* x,
                              const int32_t* ids, float* out,
                              int experts, int d_ff, int d_model, int batch, int top_k,
                              GemvActMode mode, hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    if (mode == GemvActMode::fp32_ref ||
        Type == GgmlType::F32 || Type == GgmlType::F16 || Type == GgmlType::BF16) {
        const dim3 grid((d_ff + 3) / 4, top_k, batch);
        hipLaunchKernelGGL((k_moe_gate_up_silu_fp32<Type>), grid, dim3(128), 0, stream,
                           wg, wu, x, ids, lut, out, experts, d_ff, d_model, top_k);
    } else {
        // 32 lanes/row, 2 rows/subwarp = 8 rows/CTA -> 512 CTAs for d_ff=512, top_k=8 (2x x_lds reuse + 4x row*mat ILP!)
        const dim3 grid((d_ff + 7) / 8, top_k, batch);
        if (d_model <= 2048) {
            hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, 2, 64>), grid, dim3(128), 0, stream,
                               wg, wu, x, ids, lut, out, experts, d_ff, d_model, top_k);
        } else {
            hipLaunchKernelGGL((k_moe_gate_up_silu_q8<Type, 32, 2, 128>), grid, dim3(128), 0, stream,
                               wg, wu, x, ids, lut, out, experts, d_ff, d_model, top_k);
        }
    }
}

template <GgmlType Type>
void launch_moe_down_typed(const uint8_t* wd, const float* hidden,
                           const int32_t* ids, const float* weights, float* out,
                           int experts, int d_model, int d_ff, int batch, int top_k,
                           int add_res, GemvActMode mode, hipStream_t stream) {
    const void* lut = lut_ptr_for_type(Type);
    if (mode == GemvActMode::fp32_ref ||
        Type == GgmlType::F32 || Type == GgmlType::F16 || Type == GgmlType::BF16) {
        const dim3 grid((d_model + 3) / 4, batch);
        hipLaunchKernelGGL((k_moe_down_wsum_fp32<Type>), grid, dim3(128), 0, stream,
                           wd, hidden, ids, weights, lut, out, experts, d_model, d_ff, top_k, add_res);
    } else {
        // 16 lanes/row -> 8 rows/CTA; MaxHiddenBlk32 = 128 (fits top_k=8 * d_ff=512 in 5 KiB LDS!)
        const dim3 grid((d_model + 7) / 8, batch);
        hipLaunchKernelGGL((k_moe_down_wsum_q8<Type, 16, 128>), grid, dim3(128), 0, stream,
                           wd, hidden, ids, weights, lut, out, experts, d_model, d_ff, top_k, add_res);
    }
}

// Elementwise helper for heterogeneous w_gate.dtype != w_up.dtype fallback.
__global__ __launch_bounds__(256)
void k_silu_mul_inplace(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        gate[i] = silu_f32(gate[i]) * up[i];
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
        hipLaunchKernelGGL((k_gemv_dense<2>), dim3((w.rows + 3) / 4, batch), dim3(128), 0, stream,
                           wp, x, y, w.rows, w.cols, add_res);
        hip_check(hipGetLastError(), "quant_gemv_decode BF16");
        return;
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
                            int expert_idx) {
    validate_tensor_ref(w, "quant_gemv_decode_q8_1");
    if (!x_q8 || !y) throw std::invalid_argument("quant_gemv_decode_q8_1: null pointer");
    if (batch <= 0) throw std::invalid_argument("quant_gemv_decode_q8_1: batch must be > 0");
    if (expert_idx < 0 || expert_idx >= w.experts) {
        throw std::invalid_argument("quant_gemv_decode_q8_1: expert_idx out of range");
    }

    const uint8_t* wp = w.expert_ptr(expert_idx);
    const int add_res = add_residual ? 1 : 0;

    switch (w.dtype) {
        case GgmlType::Q6_K:    launch_gemv_q6_K<true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q8_0:    launch_gemv_q8_0<true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_0:    launch_gemv_blk32<GgmlType::Q4_0, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_1:    launch_gemv_blk32<GgmlType::Q4_1, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_0:    launch_gemv_blk32<GgmlType::Q5_0, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_1:    launch_gemv_blk32<GgmlType::Q5_1, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_NL:  launch_gemv_blk32<GgmlType::IQ4_NL, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::MXFP4:   launch_gemv_blk32<GgmlType::MXFP4, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q2_K:    launch_gemv_sb256<GgmlType::Q2_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q3_K:    launch_gemv_sb256<GgmlType::Q3_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q4_K:    launch_gemv_sb256<GgmlType::Q4_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::Q5_K:    launch_gemv_sb256<GgmlType::Q5_K, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_XXS: launch_gemv_sb256<GgmlType::IQ2_XXS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_XS:  launch_gemv_sb256<GgmlType::IQ2_XS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ2_S:   launch_gemv_sb256<GgmlType::IQ2_S, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_XXS: launch_gemv_sb256<GgmlType::IQ3_XXS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ3_S:   launch_gemv_sb256<GgmlType::IQ3_S, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        case GgmlType::IQ4_XS:  launch_gemv_sb256<GgmlType::IQ4_XS, true>(wp, nullptr, x_q8, y, w.rows, w.cols, batch, add_res, stream); break;
        default:
            throw std::invalid_argument("quant_gemv_decode_q8_1: requires a quantized GGML dtype");
    }
    hip_check(hipGetLastError(), "quant_gemv_decode_q8_1");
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
            int32_t* h_ids = new int32_t[static_cast<size_t>(batch) * top_k];
            hip_check(hipMemcpyAsync(h_ids, expert_ids, static_cast<size_t>(batch) * top_k * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream), "quant_moe_gate_up_silu ids");
            hip_check(hipStreamSynchronize(stream), "quant_moe_gate_up_silu sync");
            for (int b = 0; b < batch; ++b) {
                for (int k = 0; k < top_k; ++k) {
                    const int e = h_ids[b * top_k + k];
                    float* g_dst = out + (static_cast<size_t>(b) * top_k + k) * w_gate.rows;
                    float* u_dst = tmp_up + (static_cast<size_t>(b) * top_k + k) * w_up.rows;
                    quant_gemv_decode(w_gate, x + static_cast<size_t>(b) * w_gate.cols, g_dst, 1, stream, false, mode, e);
                    quant_gemv_decode(w_up, x + static_cast<size_t>(b) * w_up.cols, u_dst, 1, stream, false, mode, e);
                }
            }
            delete[] h_ids;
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
        case GgmlType::F32:     launch_moe_gate_up_typed<GgmlType::F32>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::F16:     launch_moe_gate_up_typed<GgmlType::F16>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::BF16:    launch_moe_gate_up_typed<GgmlType::BF16>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_0:    launch_moe_gate_up_typed<GgmlType::Q4_0>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_1:    launch_moe_gate_up_typed<GgmlType::Q4_1>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_0:    launch_moe_gate_up_typed<GgmlType::Q5_0>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_1:    launch_moe_gate_up_typed<GgmlType::Q5_1>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q8_0:    launch_moe_gate_up_typed<GgmlType::Q8_0>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q2_K:    launch_moe_gate_up_typed<GgmlType::Q2_K>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q3_K:    launch_moe_gate_up_typed<GgmlType::Q3_K>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q4_K:    launch_moe_gate_up_typed<GgmlType::Q4_K>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q5_K:    launch_moe_gate_up_typed<GgmlType::Q5_K>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::Q6_K:    launch_moe_gate_up_typed<GgmlType::Q6_K>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_gate_up_typed<GgmlType::IQ2_XXS>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_gate_up_typed<GgmlType::IQ2_XS>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ2_S:   launch_moe_gate_up_typed<GgmlType::IQ2_S>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_gate_up_typed<GgmlType::IQ3_XXS>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ3_S:   launch_moe_gate_up_typed<GgmlType::IQ3_S>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_gate_up_typed<GgmlType::IQ4_NL>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_gate_up_typed<GgmlType::IQ4_XS>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        case GgmlType::MXFP4:   launch_moe_gate_up_typed<GgmlType::MXFP4>(wg, wu, x, expert_ids, out, E, d_ff, d_model, batch, top_k, mode, stream); break;
        default: throw std::invalid_argument("quant_moe_gate_up_silu: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_gate_up_silu");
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
                                 GemvActMode mode) {
    validate_tensor_ref(w_down, "quant_moe_down_weighted_sum");
    if (!hidden || !expert_ids || !expert_weights || !out) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: null pointer");
    }
    if (batch <= 0 || top_k <= 0) {
        throw std::invalid_argument("quant_moe_down_weighted_sum: invalid batch/top_k");
    }

    const auto* wd = static_cast<const uint8_t*>(w_down.ptr);
    const int E = w_down.experts, d_model = w_down.rows, d_ff = w_down.cols;
    const int add_res = add_residual ? 1 : 0;

    switch (w_down.dtype) {
        case GgmlType::F32:     launch_moe_down_typed<GgmlType::F32>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::F16:     launch_moe_down_typed<GgmlType::F16>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::BF16:    launch_moe_down_typed<GgmlType::BF16>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q4_0:    launch_moe_down_typed<GgmlType::Q4_0>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q4_1:    launch_moe_down_typed<GgmlType::Q4_1>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q5_0:    launch_moe_down_typed<GgmlType::Q5_0>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q5_1:    launch_moe_down_typed<GgmlType::Q5_1>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q8_0:    launch_moe_down_typed<GgmlType::Q8_0>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q2_K:    launch_moe_down_typed<GgmlType::Q2_K>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q3_K:    launch_moe_down_typed<GgmlType::Q3_K>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q4_K:    launch_moe_down_typed<GgmlType::Q4_K>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q5_K:    launch_moe_down_typed<GgmlType::Q5_K>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::Q6_K:    launch_moe_down_typed<GgmlType::Q6_K>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ2_XXS: launch_moe_down_typed<GgmlType::IQ2_XXS>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ2_XS:  launch_moe_down_typed<GgmlType::IQ2_XS>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ2_S:   launch_moe_down_typed<GgmlType::IQ2_S>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ3_XXS: launch_moe_down_typed<GgmlType::IQ3_XXS>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ3_S:   launch_moe_down_typed<GgmlType::IQ3_S>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ4_NL:  launch_moe_down_typed<GgmlType::IQ4_NL>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::IQ4_XS:  launch_moe_down_typed<GgmlType::IQ4_XS>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        case GgmlType::MXFP4:   launch_moe_down_typed<GgmlType::MXFP4>(wd, hidden, expert_ids, expert_weights, out, E, d_model, d_ff, batch, top_k, add_res, mode, stream); break;
        default: throw std::invalid_argument("quant_moe_down_weighted_sum: unsupported dtype");
    }
    hip_check(hipGetLastError(), "quant_moe_down_weighted_sum");
}

} // namespace g4::quant
