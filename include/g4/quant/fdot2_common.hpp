#pragma once

// Shared RDNA3 (gfx1100 v_dot2acc_f32_f16) & RDNA4 (gfx1201 v_dot2_f32_f16)
// FP16-activation x integer-weight dot-product device primitives for D5 decode.
//
// Design notes:
// - Quantized integer weights in [-2048, 2048] are 100% exact in IEEE binary16.
// - Magic-bias unpack (`v_perm_b32` + `v_pk_add_f16` against 1024.0h = 0x6400)
//   converts 4 packed bytes to 2x f16x2 in 2 instructions with zero integer
//   conversion overhead, hoisted once per weight K-block across the batch tile.
// - Block scales are multiplied in FP32 AFTER block fdot2 accumulation.
// - Safe to include from plain C++20 host translation units (all __device__
//   helpers are guarded under `#if defined(__HIPCC__)`).

#include <cstddef>
#include <cstdint>

#include "g4/quant/lut_tables.hpp"
#include "g4/quant/types.hpp"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace g4::quant::fdot2 {

// Host-safe IEEE binary16 bit helpers (for tests and host reference utilities).
inline constexpr uint16_t kFp16MagicBias1024 = 0x6400u; // +1024.0h

#if defined(__HIPCC__)

// Portable 2x FP16 vector type accepted by __builtin_amdgcn_fdot2 on both
// gfx1100 (emits v_dot2acc_f32_f16) and gfx1201 (emits v_dot2_f32_f16).
using f16x2 = _Float16 __attribute__((ext_vector_type(2)));

namespace fdot2_detail {
using u32x4_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using u32x4_a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using u32x4_a1  = uint32_t __attribute__((ext_vector_type(4), aligned(1)));
using u32x2_a8  = uint32_t __attribute__((ext_vector_type(2), aligned(8)));
using u32x2_a4  = uint32_t __attribute__((ext_vector_type(2), aligned(4)));
using u32x2_a1  = uint32_t __attribute__((ext_vector_type(2), aligned(1)));
using u32_a4    = uint32_t __attribute__((aligned(4)));
using u32_a1    = uint32_t __attribute__((aligned(1)));
using u16_a2    = uint16_t __attribute__((aligned(2)));
using u16_a1    = uint16_t __attribute__((aligned(1)));
} // namespace fdot2_detail

// ============================================================================
// Core Hardware Intrinsics & Bit-Exact Conversions
// ============================================================================

__device__ __forceinline__ float dev_fdot2(f16x2 a, f16x2 b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

__device__ __forceinline__ uint32_t dev_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}

__device__ __forceinline__ f16x2 u32_to_f16x2(uint32_t u) {
    f16x2 r;
    __builtin_memcpy(&r, &u, sizeof(r));
    return r;
}

__device__ __forceinline__ uint32_t f16x2_to_u32(f16x2 v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ f16x2 half2_to_f16x2(__half2 h) {
    f16x2 r;
    __builtin_memcpy(&r, &h, sizeof(r));
    return r;
}

__device__ __forceinline__ __half2 f16x2_to_half2(f16x2 v) {
    __half2 h;
    __builtin_memcpy(&h, &v, sizeof(h));
    return h;
}

__device__ __forceinline__ __half2 f32x2_to_half2_rn(float a, float b) {
    return __float22half2_rn(make_float2(a, b));
}

__device__ __forceinline__ uint32_t f32x2_to_u32_rn(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(a, b));
    uint32_t u;
    __builtin_memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ f16x2 f32x2_to_f16x2_rn(float a, float b) {
    return half2_to_f16x2(__float22half2_rn(make_float2(a, b)));
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// 128-bit load of 8 consecutive __half elements (= 4x f16x2) from 16B-aligned pointer.
__device__ __forceinline__ uint4 half_load_u4(const __half* p) {
    return *reinterpret_cast<const uint4*>(p);
}

// ============================================================================
// Templated Cached / Non-Temporal Memory Loaders
// ============================================================================

template <bool NonTemporal = false>
__device__ __forceinline__ uint4 ld_a16_u4(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x4_a16 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x4_a16*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *static_cast<const uint4*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint4 ld_a4_u4(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x4_a4 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x4_a4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        const fdot2_detail::u32x4_a4 v = *static_cast<const fdot2_detail::u32x4_a4*>(p);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint4 ld_u4(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x4_a1 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x4_a1*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        const fdot2_detail::u32x4_a1 v = *static_cast<const fdot2_detail::u32x4_a1*>(p);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint2 ld_a8_u2(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x2_a8 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x2_a8*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *static_cast<const uint2*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint2 ld_a4_u2(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x2_a4 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x2_a4*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        const fdot2_detail::u32x2_a4 v = *static_cast<const fdot2_detail::u32x2_a4*>(p);
        return make_uint2(v[0], v[1]);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint2 ld_u2(const void* p) {
    if constexpr (NonTemporal) {
        const fdot2_detail::u32x2_a1 v = __builtin_nontemporal_load(static_cast<const fdot2_detail::u32x2_a1*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        const fdot2_detail::u32x2_a1 v = *static_cast<const fdot2_detail::u32x2_a1*>(p);
        return make_uint2(v[0], v[1]);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint32_t ld_a4_u32(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const fdot2_detail::u32_a4*>(p));
    } else {
        return *static_cast<const fdot2_detail::u32_a4*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint32_t ld_u32(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const fdot2_detail::u32_a1*>(p));
    } else {
        return *static_cast<const fdot2_detail::u32_a1*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint16_t ld_a2_u16(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const fdot2_detail::u16_a2*>(p));
    } else {
        return *static_cast<const fdot2_detail::u16_a2*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint16_t ld_u16(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const fdot2_detail::u16_a1*>(p));
    } else {
        return *static_cast<const fdot2_detail::u16_a1*>(p);
    }
}

template <bool NonTemporal = false>
__device__ __forceinline__ uint8_t ld_u8(const void* p) {
    if constexpr (NonTemporal) {
        return __builtin_nontemporal_load(static_cast<const uint8_t*>(p));
    } else {
        return *static_cast<const uint8_t*>(p);
    }
}

// ============================================================================
// Verified 2-Op Magic-Bias Integer -> f16x2 Unpackers
// ============================================================================

// Exact bit-for-bit unpack of 4 unsigned bytes [0..255] in u4 -> 2x f16x2 with offset neg_bias.
// 0x6400 | u = 1024.0h + u (exact integer spacing 1.0 in [1024, 2048)).
// Common neg_bias values:
//   -1024.0f -> unsigned u in [0, 255]
//   -1032.0f -> unsigned nibble minus 8 ([-8, 7])
//   -1056.0f -> Q6_K 6-bit unsigned minus 32 ([-32, 31])
//   -1152.0f -> XOR-biased signed int8 (s ^ 0x80) -> [-128, 127]
__device__ __forceinline__ void unpack_u8x4_f16x2(uint32_t u4, _Float16 neg_bias,
                                                  f16x2& r01, f16x2& r23) {
    const uint32_t p01 = dev_perm(0x00006464u, u4, 0x05010400u);
    const uint32_t p23 = dev_perm(0x00006464u, u4, 0x05030402u);
    const f16x2 bias = {neg_bias, neg_bias};
    r01 = u32_to_f16x2(p01) + bias;
    r23 = u32_to_f16x2(p23) + bias;
}

// Exact bit-for-bit unpack of 4 signed int8 bytes [-128..127] in s4 -> 2x f16x2.
__device__ __forceinline__ void unpack_i8x4_f16x2(uint32_t s4, f16x2& r01, f16x2& r23) {
    unpack_u8x4_f16x2(s4 ^ 0x80808080u, static_cast<_Float16>(-1152.0f), r01, r23);
}

// Exact unpack of 8 packed 4-bit unsigned nibbles in q4 (low nibbles -> lo01, lo23; high -> hi01, hi23).
__device__ __forceinline__ void unpack_u4x8_f16x2(uint32_t q4, _Float16 neg_bias,
                                                  f16x2& lo01, f16x2& lo23,
                                                  f16x2& hi01, f16x2& hi23) {
    unpack_u8x4_f16x2(q4 & 0x0F0F0F0Fu, neg_bias, lo01, lo23);
    unpack_u8x4_f16x2((q4 >> 4) & 0x0F0F0F0Fu, neg_bias, hi01, hi23);
}

// Exact unpack of 8 packed 4-bit signed (q - 8) nibbles in q4.
__device__ __forceinline__ void unpack_i4x8_f16x2(uint32_t q4,
                                                  f16x2& lo01, f16x2& lo23,
                                                  f16x2& hi01, f16x2& hi23) {
    unpack_u4x8_f16x2(q4, static_cast<_Float16>(-1032.0f), lo01, lo23, hi01, hi23);
}

// Unpack 16 signed int8 bytes (uint4) into 8x f16x2.
__device__ __forceinline__ void unpack_i8x16_f16x2(uint4 wv, f16x2 (&wf)[8]) {
    unpack_i8x4_f16x2(wv.x, wf[0], wf[1]);
    unpack_i8x4_f16x2(wv.y, wf[2], wf[3]);
    unpack_i8x4_f16x2(wv.z, wf[4], wf[5]);
    unpack_i8x4_f16x2(wv.w, wf[6], wf[7]);
}

// Unpack 16 unsigned bytes (uint4) with neg_bias into 8x f16x2.
__device__ __forceinline__ void unpack_u8x16_f16x2(uint4 wv, _Float16 neg_bias, f16x2 (&wf)[8]) {
    unpack_u8x4_f16x2(wv.x, neg_bias, wf[0], wf[1]);
    unpack_u8x4_f16x2(wv.y, neg_bias, wf[2], wf[3]);
    unpack_u8x4_f16x2(wv.z, neg_bias, wf[4], wf[5]);
    unpack_u8x4_f16x2(wv.w, neg_bias, wf[6], wf[7]);
}

// ============================================================================
// Block-Dot & Reduction Primitives
// ============================================================================

__device__ __forceinline__ float dot8_f16x2(f16x2 w0, f16x2 w1, f16x2 w2, f16x2 w3,
                                            uint4 xv, float acc = 0.0f) {
    acc = dev_fdot2(w0, u32_to_f16x2(xv.x), acc);
    acc = dev_fdot2(w1, u32_to_f16x2(xv.y), acc);
    acc = dev_fdot2(w2, u32_to_f16x2(xv.z), acc);
    acc = dev_fdot2(w3, u32_to_f16x2(xv.w), acc);
    return acc;
}

__device__ __forceinline__ float dot16_f16x2(const f16x2 (&w)[8], uint4 x0, uint4 x1,
                                             float acc = 0.0f) {
    acc = dev_fdot2(w[0], u32_to_f16x2(x0.x), acc);
    acc = dev_fdot2(w[1], u32_to_f16x2(x0.y), acc);
    acc = dev_fdot2(w[2], u32_to_f16x2(x0.z), acc);
    acc = dev_fdot2(w[3], u32_to_f16x2(x0.w), acc);
    acc = dev_fdot2(w[4], u32_to_f16x2(x1.x), acc);
    acc = dev_fdot2(w[5], u32_to_f16x2(x1.y), acc);
    acc = dev_fdot2(w[6], u32_to_f16x2(x1.z), acc);
    acc = dev_fdot2(w[7], u32_to_f16x2(x1.w), acc);
    return acc;
}

__device__ __forceinline__ float sum16_f16(uint4 x0, uint4 x1) {
    const f16x2 ones = {static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f)};
    float s = 0.0f;
    s = dev_fdot2(ones, u32_to_f16x2(x0.x), s);
    s = dev_fdot2(ones, u32_to_f16x2(x0.y), s);
    s = dev_fdot2(ones, u32_to_f16x2(x0.z), s);
    s = dev_fdot2(ones, u32_to_f16x2(x0.w), s);
    s = dev_fdot2(ones, u32_to_f16x2(x1.x), s);
    s = dev_fdot2(ones, u32_to_f16x2(x1.y), s);
    s = dev_fdot2(ones, u32_to_f16x2(x1.z), s);
    s = dev_fdot2(ones, u32_to_f16x2(x1.w), s);
    return s;
}

__device__ __forceinline__ float wave32_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// Shared Quantization Format Unpack Helpers (Q4_K / Q5_K / Q6_K / IQ4_* / IQ3_*)
// ============================================================================

// Single-load 16B header scale unpack for Q4_K & Q5_K ({d, dmin, scales[12]}).
__device__ __forceinline__ void unpack_q4k_scales(uint4 hdr, int g,
                                                  float& d, float& dmin,
                                                  uint32_t& sc0, uint32_t& m0,
                                                  uint32_t& sc1, uint32_t& m1) {
    d    = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    dmin = fp16_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    const int sh = (g & 1) << 4;
    const uint32_t s0_p = s0 >> sh, s1_p = s1 >> sh, s2_p = s2 >> sh;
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

// Q6_K low-16 or high-16 unpack ([-32..31] exact in FP16 via -1056.0h bias).
__device__ __forceinline__ void unpack_q6_lo_f16x2(uint4 ql_v, uint4 qh_v, int is_hi32,
                                                   f16x2 (&wf)[8]) {
    const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
    const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
        const uint32_t u_lo = (ql_arr[i] & 0x0F0F0F0Fu) | ((qhw << 4) & 0x30303030u);
        unpack_u8x4_f16x2(u_lo, static_cast<_Float16>(-1056.0f), wf[2 * i], wf[2 * i + 1]);
    }
}

__device__ __forceinline__ void unpack_q6_hi_f16x2(uint4 ql_v, uint4 qh_v, int is_hi32,
                                                   f16x2 (&wf)[8]) {
    const uint32_t ql_arr[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
    const uint32_t qh_arr[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t qhw = is_hi32 ? (qh_arr[i] >> 2) : qh_arr[i];
        const uint32_t u_hi = ((ql_arr[i] >> 4) & 0x0F0F0F0Fu) | (qhw & 0x30303030u);
        unpack_u8x4_f16x2(u_hi, static_cast<_Float16>(-1056.0f), wf[2 * i], wf[2 * i + 1]);
    }
}

// Q5_K sub-block 2*g+0 / 2*g+1 unpack ([0..31] exact in FP16 via -1024.0h bias).
__device__ __forceinline__ void unpack_q5_lo_f16x2(uint4 qlv, uint4 qhv, int sh0,
                                                   f16x2 (&wf)[8]) {
    unpack_u8x4_f16x2((qlv.x & 0x0F0F0F0Fu) | (((qhv.x >> sh0) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[0], wf[1]);
    unpack_u8x4_f16x2((qlv.y & 0x0F0F0F0Fu) | (((qhv.y >> sh0) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[2], wf[3]);
    unpack_u8x4_f16x2((qlv.z & 0x0F0F0F0Fu) | (((qhv.z >> sh0) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[4], wf[5]);
    unpack_u8x4_f16x2((qlv.w & 0x0F0F0F0Fu) | (((qhv.w >> sh0) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[6], wf[7]);
}

__device__ __forceinline__ void unpack_q5_hi_f16x2(uint4 qlv, uint4 qhv, int sh1,
                                                   f16x2 (&wf)[8]) {
    unpack_u8x4_f16x2(((qlv.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> sh1) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[0], wf[1]);
    unpack_u8x4_f16x2(((qlv.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> sh1) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[2], wf[3]);
    unpack_u8x4_f16x2(((qlv.z >> 4) & 0x0F0F0F0Fu) | (((qhv.z >> sh1) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[4], wf[5]);
    unpack_u8x4_f16x2(((qlv.w >> 4) & 0x0F0F0F0Fu) | (((qhv.w >> sh1) << 4) & 0x10101010u), static_cast<_Float16>(-1024.0f), wf[6], wf[7]);
}

// Q4_K sub-block 2*g+0 / 2*g+1 unpack ([0..15] exact in FP16 via -1024.0h bias).
__device__ __forceinline__ void unpack_q4_lo_f16x2(uint4 qlv, f16x2 (&wf)[8]) {
    unpack_u8x4_f16x2(qlv.x & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[0], wf[1]);
    unpack_u8x4_f16x2(qlv.y & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[2], wf[3]);
    unpack_u8x4_f16x2(qlv.z & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[4], wf[5]);
    unpack_u8x4_f16x2(qlv.w & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[6], wf[7]);
}

__device__ __forceinline__ void unpack_q4_hi_f16x2(uint4 qlv, f16x2 (&wf)[8]) {
    unpack_u8x4_f16x2((qlv.x >> 4) & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[0], wf[1]);
    unpack_u8x4_f16x2((qlv.y >> 4) & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[2], wf[3]);
    unpack_u8x4_f16x2((qlv.z >> 4) & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[4], wf[5]);
    unpack_u8x4_f16x2((qlv.w >> 4) & 0x0F0F0F0Fu, static_cast<_Float16>(-1024.0f), wf[6], wf[7]);
}

// Zero-LDS v_perm_b32 lookup for IQ4_NL / IQ4_XS 16-entry signed int8 codebook.
// Returns int2{4 low-nibble int8s, 4 high-nibble int8s}.
__device__ __forceinline__ int2 iq4nl_perm_pair(uint32_t q4) {
    const uint32_t qe = q4;
    const uint32_t qo = q4 >> 4;
    const uint32_t el = dev_perm(kIq4nlPerm1, kIq4nlPerm0, qe & 0x07070707u);
    const uint32_t ol = dev_perm(kIq4nlPerm1, kIq4nlPerm0, qo & 0x07070707u);
    const uint32_t eh = dev_perm(kIq4nlPerm3, kIq4nlPerm2, qe & 0x07070707u);
    const uint32_t oh = dev_perm(kIq4nlPerm3, kIq4nlPerm2, qo & 0x07070707u);
    const uint32_t me = 0x03020100u | ((qe & 0x08080808u) >> 1);
    const uint32_t mo = 0x03020100u | ((qo & 0x08080808u) >> 1);
    return make_int2(static_cast<int>(dev_perm(eh, el, me)),
                     static_cast<int>(dev_perm(oh, ol, mo)));
}

// IQ3_XXS / IQ2_XXS / IQ2_XS 7-bit parity-extended sign byte.
__device__ __forceinline__ uint32_t unpack_signs_7bit(uint32_t v7) {
    const uint32_t v = v7 & 0x7Fu;
    return v | ((__popc(v) & 1u) << 7);
}

// Negate each of 4 unsigned bytes in grid32 according to the low 4 bits of s4 -> signed int8x4.
__device__ __forceinline__ uint32_t apply_signs_4b(uint32_t grid32, uint32_t s4) {
    const uint32_t b = __mul24(static_cast<int>(s4 & 0x0Fu), 0x00204081) & 0x01010101u;
    const uint32_t mask = (b << 8) - b;
    return (grid32 ^ mask) + b;
}

#endif // defined(__HIPCC__)

} // namespace g4::quant::fdot2
