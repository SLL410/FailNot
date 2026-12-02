#pragma once

#include "g4/gpu_arch.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// RDNA4 (gfx12 / gfx1200 / gfx1201) Wave32 16x16x16 WMMA primitives.
// Hardware layout (D = A * B + C, wave32):
//   - A (16x16, M x K): non-replicated K-split; lane l holds row m = l % 16,
//                       k = (l / 16) * 8 + i for i = 0..7 (8 elems, 4 VGPRs).
//   - B (16x16, K x N): non-replicated K-split; lane l holds col n = l % 16,
//                       k = (l / 16) * 8 + i for i = 0..7 (8 elems, 4 VGPRs).
//   - C/D (16x16, M x N): lane l holds col n = l % 16,
//                         contiguous rows m = (l / 16) * 8 + g for g = 0..7 (8 elems, 8 VGPRs).
namespace g4::gpu::arch_gfx12 {

#if G4_DEVICE_WMMA_GFX12
using Half8 = _Float16 __attribute__((ext_vector_type(8)));
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using Float8 = float __attribute__((ext_vector_type(8)));
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
using Words4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int kFragElems = 8;

__device__ __forceinline__ int k_offset(int lane) { return (lane >> 4) * 8; }
__device__ __forceinline__ int c_row(int lane, int g) { return (lane >> 4) * 8 + g; }
__device__ __forceinline__ int c_col(int lane) { return lane & 15; }

__device__ __forceinline__ Float8 wmma_f32_16x16x16_f16(Half8 a, Half8 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ Float8 wmma_f32_16x16x16_bf16(Bf16x8 a, Bf16x8 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ HalfPair q4_pair(uint32_t bytes, unsigned shift) {
    // At 1024, one half ULP is 1. Insert two unsigned nibbles and subtract 1032.
    const uint32_t nibbles = ((bytes >> shift) & 15u) | (((bytes >> (shift + 8)) & 15u) << 16);
    return __builtin_bit_cast(HalfPair, 0x64006400u | nibbles) - HalfPair{1032, 1032};
}

// Unpack 8 Q4_0 payload bytes (2 dwords -> 8 low nibbles + 8 high nibbles) directly
// into RDNA4 Half8 fragments for k=[half*8..half*8+7] and k=[16+half*8..16+half*8+7].
__device__ __forceinline__ void unpack_q4_half8_from_words(
    uint16_t scale, const uint32_t words[2],
    Half8& low, Half8& high, uint32_t& err_bits, bool allow_fp16_round,
    uint32_t flag_nonfinite, uint32_t flag_overflow, uint32_t flag_recon) {
    const unsigned exponent = (scale >> 10) & 31u;
    if (__builtin_expect(
            (exponent > 0 && exponent <= 27 && (allow_fp16_round || (scale & 7u) == 0)) ||
            (scale & 0x7fffu) == 0, 1)) {
        const auto factors = __builtin_bit_cast(HalfPair, uint32_t(scale) * 0x10001u);
        Words4 lo, hi;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            lo[j * 2] = __builtin_bit_cast(uint32_t, q4_pair(words[j], 0) * factors);
            lo[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_pair(words[j], 16) * factors);
            hi[j * 2] = __builtin_bit_cast(uint32_t, q4_pair(words[j], 4) * factors);
            hi[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_pair(words[j], 20) * factors);
        }
        low = __builtin_bit_cast(Half8, lo);
        high = __builtin_bit_cast(Half8, hi);
        return;
    }
    const float d = __half2float(__ushort_as_half(scale));
    bool mismatch = false;
    bool overflow = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned q = (words[j >> 2] >> ((j & 3) * 8)) & 255u;
        const float a = d * float(int(q & 15u) - 8);
        const float b = d * float(int(q >> 4) - 8);
        low[j] = _Float16(a);
        high[j] = _Float16(b);
        overflow |= __builtin_fabsf(a) > 65504.f || __builtin_fabsf(b) > 65504.f;
        mismatch |= float(low[j]) != a || float(high[j]) != b;
    }
    if (!__builtin_isfinite(d)) err_bits |= flag_nonfinite;
    else if (overflow) err_bits |= flag_overflow;
    if (!allow_fp16_round && mismatch) err_bits |= flag_recon;
}

// Zero-shuffle RDNA4 Q4_0 weight loader: lane r (half=0) loads bytes 0..7 (k=0..7, 16..23)
// and lane r+16 (half=1) loads bytes 8..15 (k=8..15, 24..31), matching gfx12 WMMA directly.
template <bool Aligned>
__device__ __forceinline__ void routed_weight_gfx12(
    const unsigned char* p, int lane, Half8& low, Half8& high,
    uint32_t& err_bits, bool allow_fp16_round,
    uint32_t flag_nonfinite, uint32_t flag_overflow, uint32_t flag_recon) {
    uint32_t words[2] = {0u, 0u};
    uint16_t scale = 0u;
    if (p) {
        if constexpr (Aligned) p = static_cast<const unsigned char*>(__builtin_assume_aligned(p, 2));
        __builtin_memcpy(&scale, p, 2);
        __builtin_memcpy(&words[0], p + 2 + (lane >> 4) * 8, 4);
        __builtin_memcpy(&words[1], p + 6 + (lane >> 4) * 8, 4);
    }
    unpack_q4_half8_from_words(scale, words, low, high, err_bits, allow_fp16_round,
                               flag_nonfinite, flag_overflow, flag_recon);
}

// 4-byte-aligned 36-byte (2 Q4_0 blocks) cooperative loader for RDNA4.
// Lane r loads bytes 0..19 (v0, v4) and lane r+16 loads bytes 20..35 (v1).
// Each half only shuffles the 2 payload dwords it does not own locally.
__device__ __forceinline__ void routed_weight_load_pair_aligned4_gfx12(
    const unsigned char* p, int lane, uint4& v0, uint32_t& v4, uint4& v1) {
    v0 = {0, 0, 0, 0};
    v4 = 0;
    v1 = {0, 0, 0, 0};
    if (p) {
        const auto* dw = reinterpret_cast<const uint32_t*>(__builtin_assume_aligned(p, 4));
        if (lane < 16) {
            __builtin_memcpy(&v0, dw, 16);
            v4 = dw[4];
        } else {
            __builtin_memcpy(&v1, dw + 5, 16);
        }
    }
}

__device__ __forceinline__ uint16_t routed_weight_unpack_even_gfx12(
    uint4 v0, uint32_t v4, int lane, Half8& low0, Half8& high0,
    uint32_t& err_bits, bool allow_fp16_round,
    uint32_t flag_nonfinite, uint32_t flag_overflow, uint32_t flag_recon) {
    const int row = lane & 15;
    const uint32_t d0 = __shfl(v0.x, row, 32);
    const uint32_t d1 = __shfl(v0.y, row, 32);
    const uint32_t d2 = __shfl(v0.z, row, 32);
    const uint32_t d3 = __shfl(v0.w, row, 32);
    const uint32_t d4 = __shfl(v4, row, 32);
    const uint32_t words0[2] = {
        (lane < 16) ? ((d0 >> 16) | (d1 << 16)) : ((d2 >> 16) | (d3 << 16)),
        (lane < 16) ? ((d1 >> 16) | (d2 << 16)) : ((d3 >> 16) | (d4 << 16)),
    };
    unpack_q4_half8_from_words(uint16_t(d0), words0, low0, high0, err_bits, allow_fp16_round,
                               flag_nonfinite, flag_overflow, flag_recon);
    return uint16_t(d4 >> 16);
}

__device__ __forceinline__ void routed_weight_unpack_odd_gfx12(
    uint16_t scale1, uint4 v1, int lane, Half8& low1, Half8& high1,
    uint32_t& err_bits, bool allow_fp16_round,
    uint32_t flag_nonfinite, uint32_t flag_overflow, uint32_t flag_recon) {
    const int row = lane & 15;
    const uint32_t w_lo0 = __shfl(v1.x, row + 16, 32);
    const uint32_t w_lo1 = __shfl(v1.y, row + 16, 32);
    const uint32_t words1[2] = {
        (lane < 16) ? w_lo0 : v1.z,
        (lane < 16) ? w_lo1 : v1.w,
    };
    unpack_q4_half8_from_words(scale1, words1, low1, high1, err_bits, allow_fp16_round,
                               flag_nonfinite, flag_overflow, flag_recon);
}

// Single-ds_load_b128 LDS fragment loaders for RDNA4 (each uint4 = 8 fp16s).
__device__ __forceinline__ Half8 load_lds_half8_swz(const uint4* row_base, int tok_mod8, int u4_idx) {
    const uint4 v = row_base[(u4_idx + tok_mod8) & 7];
    return __builtin_bit_cast(Half8, v);
}

__device__ __forceinline__ void routed_partial_lds_swz_gfx12(
    Float8& acc, const uint4* row_base, int tok_mod8, int half, Half8 w0, Half8 w1) {
    Float8 lo{};
    Half8 x0 = load_lds_half8_swz(row_base, tok_mod8, 0 + half);
    Half8 x1 = load_lds_half8_swz(row_base, tok_mod8, 2 + half);
    acc = wmma_f32_16x16x16_f16(x0, w0, acc);
    acc = wmma_f32_16x16x16_f16(x1, w1, acc);
    x0 = load_lds_half8_swz(row_base, tok_mod8, 4 + half);
    x1 = load_lds_half8_swz(row_base, tok_mod8, 6 + half);
    lo = wmma_f32_16x16x16_f16(x0, w0, lo);
    lo = wmma_f32_16x16x16_f16(x1, w1, lo);
    acc += lo * (1.f / 256.f);
}

__device__ __forceinline__ Half8 load_lds_half8_hi(const uint4* row_base, int swz_shift, int u4_idx) {
    const uint4 v = row_base[(u4_idx + swz_shift) & 3];
    return __builtin_bit_cast(Half8, v);
}

__device__ __forceinline__ void routed_partial_lds_hi_gfx12(
    Float8& acc, const uint4* row_base, int swz_shift, int half, Half8 w0, Half8 w1) {
    Half8 x0 = load_lds_half8_hi(row_base, swz_shift, 0 + half);
    Half8 x1 = load_lds_half8_hi(row_base, swz_shift, 2 + half);
    acc = wmma_f32_16x16x16_f16(x0, w0, acc);
    acc = wmma_f32_16x16x16_f16(x1, w1, acc);
}
#endif

} // namespace g4::gpu::arch_gfx12
