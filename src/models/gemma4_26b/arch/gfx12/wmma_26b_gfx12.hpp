#pragma once

#include "g4/gpu_arch.hpp"
#include "g4/models/gemma4_26b_verify_linear.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// Dedicated RDNA4 (gfx12 / gfx1200 / gfx1201 wave32) Gemma 4 26B-A4B Verify & LM-Head Fused
// Register-Dequant Q4_0 -> FP16 WMMA kernels (native 4-VGPR Half8 non-replicated K-split
// __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 + contiguous row mapping half_w * 8 + i).
// Strictly isolated from gfx11 and 31B; fail-closed (#else __builtin_trap()) on non-gfx12.
// All dimensions (M, K, B, vocab) are runtime-parameterized for single-GPU and TP shards.
namespace g4::gpu::m26b::arch_gfx12 {

struct QkvDesc26B {
    const unsigned char* weights[3]{};
    float* output[3]{};
    int rows[3]{};
    uint32_t tile_ends[3]{};
    int count = 0;
};

struct alignas(16) LmArgmaxPartial26B {
    float max_v;
    int32_t best_id;
    float sum_exp;
    uint32_t bad;
};
static_assert(sizeof(LmArgmaxPartial26B) == 16, "LmArgmaxPartial26B must be 16 bytes");

#if G4_DEVICE_WMMA_GFX12

using Half2   = _Float16 __attribute__((ext_vector_type(2)));
using Half8   = _Float16 __attribute__((ext_vector_type(8)));
using Float8  = float    __attribute__((ext_vector_type(8)));
using Words4  = uint32_t __attribute__((ext_vector_type(4)));
using U32x4A4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ void flag_status(uint32_t bits, uint32_t* status) {
    if (status && bits) atomicOr(status, bits);
}

__device__ __forceinline__ float gelu_tanh_exact(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__device__ __forceinline__ Float8 wmma_f16_gfx12(Half8 a, Half8 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ Half2 q4_nibble_pair_i4(uint32_t bytes, unsigned shift) {
    const uint32_t nibs = ((bytes >> shift) & 15u) | (((bytes >> (shift + 8)) & 15u) << 16);
    return __builtin_bit_cast(Half2, 0x64006400u | nibs) - Half2{_Float16(1032.0f), _Float16(1032.0f)};
}

__device__ __forceinline__ void unpack_q4_i4_words_gfx12(
    const uint32_t words[2], Half8& q_lo, Half8& q_hi) {
    Words4 lo, hi;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        lo[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 0));
        lo[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 16));
        hi[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 4));
        hi[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 20));
    }
    q_lo = __builtin_bit_cast(Half8, lo);
    q_hi = __builtin_bit_cast(Half8, hi);
}

__device__ __forceinline__ void unpack_q4_scaled_words_gfx12(
    uint16_t scale, const uint32_t words[2], Half8& w_lo, Half8& w_hi, uint32_t& err_bits) {
    const unsigned exp = (scale >> 10) & 31u;
    if (__builtin_expect((exp > 0u && exp <= 27u) || (scale & 0x7fffu) == 0u, 1)) {
        const Half2 d2 = __builtin_bit_cast(Half2, uint32_t(scale) * 0x10001u);
        Words4 lo, hi;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            lo[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 0) * d2);
            lo[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 16) * d2);
            hi[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 4) * d2);
            hi[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 20) * d2);
        }
        w_lo = __builtin_bit_cast(Half8, lo);
        w_hi = __builtin_bit_cast(Half8, hi);
        return;
    }
    const float d = __half2float(__ushort_as_half(scale));
    if (!__builtin_isfinite(d)) err_bits |= kStatusNonFinite;
    bool ovf = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned q = (words[j >> 2] >> ((j & 3) * 8)) & 255u;
        const float a = d * float(int(q & 15u) - 8);
        const float b = d * float(int(q >> 4) - 8);
        w_lo[j] = _Float16(a);
        w_hi[j] = _Float16(b);
        ovf |= (__builtin_fabsf(a) > 65504.0f || __builtin_fabsf(b) > 65504.0f);
    }
    if (ovf) err_bits |= kStatusHalfOverflow;
}

__device__ __forceinline__ void load_q4_pair_aligned4_gfx12(
    const unsigned char* p, int lane, uint4& v0, uint32_t& v4, uint4& v1) {
    v0 = {0u, 0u, 0u, 0u};
    v4 = 0u;
    v1 = {0u, 0u, 0u, 0u};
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

__device__ __forceinline__ void load_q4_pair_lds_gfx12(
    const uint32_t* dw, int half_w, uint16_t& scale0, uint16_t& scale1,
    uint32_t words0[2], uint32_t words1[2]) {
    const uint32_t d0 = dw[0];
    const uint32_t d4 = dw[4];
    scale0 = uint16_t(d0);
    scale1 = uint16_t(d4 >> 16);
    if (half_w == 0) {
        const uint32_t d1 = dw[1];
        const uint32_t d2 = dw[2];
        words0[0] = (d0 >> 16) | (d1 << 16);
        words0[1] = (d1 >> 16) | (d2 << 16);
        words1[0] = dw[5];
        words1[1] = dw[6];
    } else {
        const uint32_t d2 = dw[2];
        const uint32_t d3 = dw[3];
        words0[0] = (d2 >> 16) | (d3 << 16);
        words0[1] = (d3 >> 16) | (d4 << 16);
        words1[0] = dw[7];
        words1[1] = dw[8];
    }
}

__device__ __forceinline__ void shfl_q4_even_gfx12(
    uint4 v0, uint32_t v4, int lane,
    uint16_t& scale0, uint16_t& scale1, uint32_t words0[2]) {
    const int row = lane & 15;
    const uint32_t d0 = __shfl(v0.x, row, 32);
    const uint32_t d1 = __shfl(v0.y, row, 32);
    const uint32_t d2 = __shfl(v0.z, row, 32);
    const uint32_t d3 = __shfl(v0.w, row, 32);
    const uint32_t d4 = __shfl(v4, row, 32);
    scale0 = uint16_t(d0);
    scale1 = uint16_t(d4 >> 16);
    words0[0] = (lane < 16) ? ((d0 >> 16) | (d1 << 16)) : ((d2 >> 16) | (d3 << 16));
    words0[1] = (lane < 16) ? ((d1 >> 16) | (d2 << 16)) : ((d3 >> 16) | (d4 << 16));
}

__device__ __forceinline__ void shfl_q4_odd_gfx12(
    uint4 v1, int lane, uint32_t words1[2]) {
    const int src = (lane & 15) + 16;
    const uint32_t lo0 = __shfl(v1.x, src, 32);
    const uint32_t lo1 = __shfl(v1.y, src, 32);
    words1[0] = (lane < 16) ? lo0 : v1.z;
    words1[1] = (lane < 16) ? lo1 : v1.w;
}

__device__ __forceinline__ void load_q4_single_gfx12(
    const unsigned char* p, int lane, uint16_t& scale, uint32_t words[2]) {
    words[0] = 0u;
    words[1] = 0u;
    scale = 0u;
    if (p) {
        __builtin_memcpy(&scale, p, 2);
        __builtin_memcpy(&words[0], p + 2 + (lane >> 4) * 8, 4);
        __builtin_memcpy(&words[1], p + 6 + (lane >> 4) * 8, 4);
    }
}

template <bool TwoPass>
__device__ __forceinline__ void load_x8_pack_lds(
    const float* src, uint4& out_hi, uint4& out_lo, uint32_t& err_bits, bool check_status) {
    float4 a, b;
    __builtin_memcpy(&a, src, 16);
    __builtin_memcpy(&b, src + 4, 16);
    const float vals[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    _Float16 h[8];
    _Float16 l[8];
    if (__builtin_expect(check_status, 0)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = vals[i];
            if (!__builtin_isfinite(v)) err_bits |= kStatusNonFinite;
            else if (__builtin_fabsf(v) > 65504.0f) err_bits |= kStatusHalfOverflow;
            const _Float16 hi = _Float16(v);
            h[i] = hi;
            if constexpr (TwoPass) l[i] = _Float16((v - float(hi)) * 256.0f);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = vals[i];
            const _Float16 hi = _Float16(v);
            h[i] = hi;
            if constexpr (TwoPass) l[i] = _Float16((v - float(hi)) * 256.0f);
        }
    }
    __builtin_memcpy(&out_hi, h, 16);
    if constexpr (TwoPass) {
        __builtin_memcpy(&out_lo, l, 16);
    }
}

__device__ __forceinline__ void load_x8_fp16_lds(
    const _Float16* src, uint4& out_hi, uint32_t& err_bits, bool check_status) {
    __builtin_memcpy(&out_hi, src, 16);
    if (__builtin_expect(check_status, 0)) {
        const uint32_t u[4] = {out_hi.x, out_hi.y, out_hi.z, out_hi.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (((u[i] & 0x7c00u) == 0x7c00u) || (((u[i] >> 16) & 0x7c00u) == 0x7c00u)) {
                err_bits |= kStatusNonFinite;
            }
        }
    }
}

__device__ __forceinline__ Half8 load_lds_half8_gfx12(
    const uint4* row_base, int swz_shift, int u4_idx) {
    return __builtin_bit_cast(Half8, row_base[(u4_idx + swz_shift) & 3]);
}

__device__ __forceinline__ void wmma_panel_1pass_gfx12(
    Float8& acc, const uint4* xh_row, int swz_shift, int half_w, Half8 w0, Half8 w1) {
    const Half8 x0 = load_lds_half8_gfx12(xh_row, swz_shift, 0 + half_w);
    const Half8 x1 = load_lds_half8_gfx12(xh_row, swz_shift, 2 + half_w);
    acc = wmma_f16_gfx12(x0, w0, acc);
    acc = wmma_f16_gfx12(x1, w1, acc);
}

__device__ __forceinline__ void wmma_panel_2pass_scaled_gfx12(
    Float8& acc, const uint4* xh_row, const uint4* xl_row, int swz_shift, int half_w,
    Half8 q0, Half8 q1, float d, float d_lo) {
    Float8 p{};
    {
        const Half8 xh0 = load_lds_half8_gfx12(xh_row, swz_shift, 0 + half_w);
        const Half8 xh1 = load_lds_half8_gfx12(xh_row, swz_shift, 2 + half_w);
        p = wmma_f16_gfx12(xh0, q0, p);
        p = wmma_f16_gfx12(xh1, q1, p);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        acc[g] = __builtin_fmaf(d, p[g], acc[g]);
    }
    p = Float8{};
    {
        const Half8 xl0 = load_lds_half8_gfx12(xl_row, swz_shift, 0 + half_w);
        const Half8 xl1 = load_lds_half8_gfx12(xl_row, swz_shift, 2 + half_w);
        p = wmma_f16_gfx12(xl0, q0, p);
        p = wmma_f16_gfx12(xl1, q1, p);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        acc[g] = __builtin_fmaf(d_lo, p[g], acc[g]);
    }
}

template <bool TwoPass>
__device__ __forceinline__ void wmma_verify_lds_block_gfx12(
    Float8& acc, uint16_t scale, const uint32_t words[2],
    const uint4* xh_row, const uint4* xl_row, int swz_shift, int half_w,
    uint32_t& err_bits, bool check_status) {
    if constexpr (!TwoPass) {
        Half8 w0, w1;
        unpack_q4_scaled_words_gfx12(scale, words, w0, w1, err_bits);
        wmma_panel_1pass_gfx12(acc, xh_row, swz_shift, half_w, w0, w1);
    } else {
        const float d = __half2float(__ushort_as_half(scale));
        if (__builtin_expect(check_status && !__builtin_isfinite(d), 0)) err_bits |= kStatusNonFinite;
        const float d_lo = d * (1.0f / 256.0f);
        Half8 q0, q1;
        unpack_q4_i4_words_gfx12(words, q0, q1);
        wmma_panel_2pass_scaled_gfx12(acc, xh_row, xl_row, swz_shift, half_w, q0, q1, d, d_lo);
    }
}

template <int BM, int kThreads, int TileBlocks, bool NonTemporal = false>
__device__ __forceinline__ void load_w_tile_regs(
    const unsigned char* __restrict__ w, size_t row_bytes, int m0, int M,
    int blk0, int tid, uint4 regs[(BM * ((TileBlocks / 8) * 9) + kThreads - 1) / kThreads]) {
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kTotal = BM * kU4PerRow;
    constexpr int kIters = (kTotal + kThreads - 1) / kThreads;
    constexpr bool kExact = (kTotal % kThreads) == 0;
    const size_t blk_byte_off = size_t(blk0) * 18;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int idx = tid + i * kThreads;
        uint4 val{0u, 0u, 0u, 0u};
        if (kExact || idx < kTotal) {
            const int r = idx / kU4PerRow;
            const int u4 = idx - r * kU4PerRow;
            const int gr = m0 + r;
            if (gr < M) {
                const unsigned char* p = w + size_t(gr) * row_bytes + blk_byte_off + size_t(u4) * 16;
                if constexpr (NonTemporal) {
                    const U32x4A4 t = __builtin_nontemporal_load(
                        reinterpret_cast<const U32x4A4*>(__builtin_assume_aligned(p, 4)));
                    val = {t[0], t[1], t[2], t[3]};
                } else {
                    __builtin_memcpy(&val, __builtin_assume_aligned(p, 4), 16);
                }
            }
        }
        regs[i] = val;
    }
}

template <int BM, int kThreads, int TileBlocks, int LdsStride>
__device__ __forceinline__ void store_w_tile_lds(
    const uint4 regs[(BM * ((TileBlocks / 8) * 9) + kThreads - 1) / kThreads],
    uint32_t s_w[BM][LdsStride], int tid) {
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kTotal = BM * kU4PerRow;
    constexpr int kIters = (kTotal + kThreads - 1) / kThreads;
    constexpr bool kExact = (kTotal % kThreads) == 0;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int idx = tid + i * kThreads;
        if (kExact || idx < kTotal) {
            const int r = idx / kU4PerRow;
            const int u4 = idx - r * kU4PerRow;
            uint32_t* dst = &s_w[r][u4 * 4];
            dst[0] = regs[i].x;
            dst[1] = regs[i].y;
            dst[2] = regs[i].z;
            dst[3] = regs[i].w;
        }
    }
}

template <int BM, int kThreads, int TileBlocks, int LdsStride, bool NonTemporal = false>
__device__ __forceinline__ void stage_w_tile_lds(
    const unsigned char* __restrict__ w, size_t row_bytes, int m0, int M,
    int blk0, uint32_t s_w[BM][LdsStride], int tid) {
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kIters = (BM * kU4PerRow + kThreads - 1) / kThreads;
    uint4 regs[kIters];
    load_w_tile_regs<BM, kThreads, TileBlocks, NonTemporal>(w, row_bytes, m0, M, blk0, tid, regs);
    store_w_tile_lds<BM, kThreads, TileBlocks, LdsStride>(regs, s_w, tid);
}

template <bool TwoPass, int MaxB, int kThreads>
__device__ __forceinline__ void stage_x_tile_lds(
    const float* __restrict__ x, const _Float16* __restrict__ x_fp16,
    int K, int B, int blk0, int nb, int tid,
    uint4 (*s_xh)[MaxB * 4], uint4 (*s_xl)[TwoPass ? (MaxB * 4) : 1],
    uint32_t& err_bits, bool check_status) {
    constexpr int kTokShift = (MaxB == 16) ? 6 : 5;
    const int total_slots = nb * (MaxB * 4);
    for (int idx = tid; idx < total_slots; idx += kThreads) {
        const int u4 = idx & 3;
        const int tok = (idx >> 2) & (MaxB - 1);
        const int kb = idx >> kTokShift;
        const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
        uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
        if (tok < B) {
            if constexpr (!TwoPass) {
                if (x_fp16 != nullptr) {
                    load_x8_fp16_lds(x_fp16 + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                                     h_u4, err_bits, check_status);
                } else {
                    load_x8_pack_lds<false>(x + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                                            h_u4, l_u4, err_bits, check_status);
                }
            } else {
                load_x8_pack_lds<true>(x + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                                       h_u4, l_u4, err_bits, check_status);
            }
        }
        s_xh[kb][swz] = h_u4;
        if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
    }
}

__device__ __forceinline__ Half2 u32_as_h2_dx_gfx12(uint32_t u) {
    Half2 r;
    __builtin_memcpy(&r, &u, 4);
    return r;
}

__device__ __forceinline__ uint4 load_u4_partial_dx_gfx12(const unsigned char* src, int avail) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < avail) w0 |= uint32_t(src[q]) << (q * 8);
        if (q + 4 < avail) w1 |= uint32_t(src[q + 4]) << (q * 8);
        if (q + 8 < avail) w2 |= uint32_t(src[q + 8]) << (q * 8);
        if (q + 12 < avail) w3 |= uint32_t(src[q + 12]) << (q * 8);
    }
    return {w0, w1, w2, w3};
}

__device__ __forceinline__ void unpack_q4_u32_to_4h2_dx_gfx12(
    uint32_t w, Half2& ql0, Half2& ql1, Half2& qh0, Half2& qh1) {
    const uint32_t lo_b = w & 0x0F0F0F0Fu;
    const uint32_t hi_b = (w >> 4) & 0x0F0F0F0Fu;
    const Half2 bias = {_Float16(-1032.0f), _Float16(-1032.0f)};
    ql0 = u32_as_h2_dx_gfx12(__builtin_amdgcn_perm(0x64646464u, lo_b, 0x04010400u)) + bias;
    ql1 = u32_as_h2_dx_gfx12(__builtin_amdgcn_perm(0x64646464u, lo_b, 0x04030402u)) + bias;
    qh0 = u32_as_h2_dx_gfx12(__builtin_amdgcn_perm(0x64646464u, hi_b, 0x04010400u)) + bias;
    qh1 = u32_as_h2_dx_gfx12(__builtin_amdgcn_perm(0x64646464u, hi_b, 0x04030402u)) + bias;
}

__device__ __forceinline__ void unpack_q4_blk_scaled_dx_gfx12(
    const unsigned char* __restrict__ blk_ptr, int half_w, Half8& a_lo, Half8& a_hi,
    uint32_t& err_bits, bool check_status) {
    uint16_t sc_bits;
    uint32_t w0, w1;
    __builtin_memcpy(&sc_bits, blk_ptr, 2);
    __builtin_memcpy(&w0, blk_ptr + 2 + half_w * 8, 4);
    __builtin_memcpy(&w1, blk_ptr + 6 + half_w * 8, 4);
    const float df = __half2float(__ushort_as_half(sc_bits));
    if (__builtin_expect(check_status, 0)) {
        if (!__builtin_isfinite(df)) err_bits |= kStatusNonFinite;
        else if (__builtin_fabsf(df) * 8.0f > 65504.0f) err_bits |= kStatusHalfOverflow;
    }
    const _Float16 d = _Float16(df);
    const Half2 d2 = {d, d};
    const uint32_t ws[2] = {w0, w1};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        Half2 ql0, ql1, qh0, qh1;
        unpack_q4_u32_to_4h2_dx_gfx12(ws[j], ql0, ql1, qh0, qh1);
        ql0 = ql0 * d2; ql1 = ql1 * d2;
        qh0 = qh0 * d2; qh1 = qh1 * d2;
        a_lo[j * 4 + 0] = ql0[0]; a_lo[j * 4 + 1] = ql0[1];
        a_lo[j * 4 + 2] = ql1[0]; a_lo[j * 4 + 3] = ql1[1];
        a_hi[j * 4 + 0] = qh0[0]; a_hi[j * 4 + 1] = qh0[1];
        a_hi[j * 4 + 2] = qh1[0]; a_hi[j * 4 + 3] = qh1[1];
    }
}

template <bool UseFp16X>
__device__ __forceinline__ void load_x_block32_dx_gfx12(
    const float* __restrict__ x, const _Float16* __restrict__ x_fp16,
    int K, int B, int b_lane, int half_w, int k_off, Half8& x_lo, Half8& x_hi,
    uint32_t& err_bits, bool check_status) {
    if (b_lane < B) {
        const int ko = k_off + half_w * 8;
        if constexpr (UseFp16X) {
            const _Float16* xp = x_fp16 + size_t(b_lane) * K + ko;
            __builtin_memcpy(&x_lo, xp, 16);
            __builtin_memcpy(&x_hi, xp + 16, 16);
            if (__builtin_expect(check_status, 0)) {
                uint32_t u0[4], u1[4];
                __builtin_memcpy(u0, &x_lo, 16);
                __builtin_memcpy(u1, &x_hi, 16);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (((u0[i] & 0x7c00u) == 0x7c00u) || (((u0[i] >> 16) & 0x7c00u) == 0x7c00u) ||
                        ((u1[i] & 0x7c00u) == 0x7c00u) || (((u1[i] >> 16) & 0x7c00u) == 0x7c00u)) {
                        err_bits |= kStatusNonFinite;
                    }
                }
            }
        } else {
            const float* xp = x + size_t(b_lane) * K + ko;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float4 v0, v1;
                __builtin_memcpy(&v0, xp + i * 4, 16);
                __builtin_memcpy(&v1, xp + 16 + i * 4, 16);
                if (__builtin_expect(check_status, 0)) {
                    const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        if (!__builtin_isfinite(vs[q])) err_bits |= kStatusNonFinite;
                        else if (__builtin_fabsf(vs[q]) > 65504.0f) err_bits |= kStatusHalfOverflow;
                    }
                }
                x_lo[i * 4 + 0] = _Float16(v0.x); x_lo[i * 4 + 1] = _Float16(v0.y);
                x_lo[i * 4 + 2] = _Float16(v0.z); x_lo[i * 4 + 3] = _Float16(v0.w);
                x_hi[i * 4 + 0] = _Float16(v1.x); x_hi[i * 4 + 1] = _Float16(v1.y);
                x_hi[i * 4 + 2] = _Float16(v1.z); x_hi[i * 4 + 3] = _Float16(v1.w);
            }
        }
    } else {
        x_lo = Half8{};
        x_hi = Half8{};
    }
}

template <bool ComputeProb>
__device__ __forceinline__ void lse_combine_gfx12(
    float& mv, int32_t& bi, float& se, uint32_t& bad,
    float omv, int32_t obi, float ose, uint32_t obad) {
    bad |= obad;
    if (obi < 0) return;
    if (bi < 0) {
        mv = omv;
        bi = obi;
        if constexpr (ComputeProb) se = ose;
        return;
    }
    const bool other_better = (omv > mv) || (omv == mv && obi < bi);
    if constexpr (ComputeProb) {
        if (other_better) {
            const float diff = mv - omv;
            se = (diff > -36.0f ? se * __expf(diff) : 0.0f) + ose;
            mv = omv;
            bi = obi;
        } else {
            const float diff = omv - mv;
            if (diff > -36.0f) se += ose * __expf(diff);
        }
    } else if (other_better) {
        mv = omv;
        bi = obi;
    }
}

#endif // G4_DEVICE_WMMA_GFX12

// ============================================================================
// 1. 26B Verify Fused Q4_0 -> FP16 WMMA GEMM (B = 1..8, RDNA4 gfx12)
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gemm_gfx12(const unsigned char* __restrict__ w,
                       const float* __restrict__ x,
                       const _Float16* __restrict__ x_fp16,
                       float* __restrict__ y,
                       int M, int K, int B,
                       uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kMaxXBlocks = (TwoPass ? 16 : 32) * 8 / MaxB;
    constexpr int kXBlocks = Aligned4 ? ((TileBlocks < kMaxXBlocks) ? TileBlocks : kMaxXBlocks) : 4;

    __shared__ uint4 s_xh[kXBlocks][MaxB * 4];
    __shared__ uint4 s_xl[TwoPass ? kXBlocks : 1][TwoPass ? (MaxB * 4) : 1];
    __shared__ union {
        uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? kLdsStride : 1];
        float s_red[KWaves > 1 ? KWaves : 1][BM * MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int m0 = int(blockIdx.x) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ row_base_w = (wr < M) ? (w + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & (MaxB - 1);
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    Float8 acc{};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * kU4PerRow + kThreads - 1) / kThreads;
        constexpr int kPairsPerXChunk = kXBlocks / 2;
        constexpr int kPairsPerWave = kPairsPerXChunk / KWaves;
        const int pair_begin = k_wave * kPairsPerWave;

        const int num_full_tiles = blocks / TileBlocks;
        int rem_blocks = blocks - num_full_tiles * TileBlocks;

        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(
                w, row_bytes, m0, M, cur_tile * TileBlocks, smem.s_w, tid);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, cur_tile * TileBlocks, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();

            const uint32_t* row_dw = &smem.s_w[local_r][0];

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                const int blk_base = cur_tile * TileBlocks;

                uint4 w_next[kWRegs];
                #pragma unroll
                for (int x_off = 0; x_off < TileBlocks; x_off += kXBlocks) {
                    const bool is_last_x = (x_off + kXBlocks == TileBlocks);
                    if (x_off > 0) {
                        __syncthreads();
                        stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                            x, x_fp16, K, B, blk_base + x_off, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
                        __syncthreads();
                    }
                    if (is_last_x && has_next) {
                        load_w_tile_regs<BM, kThreads, TileBlocks>(
                            w, row_bytes, m0, M, next_tile * TileBlocks, tid, w_next);
                    }
                    #pragma unroll 1
                    for (int ip = 0; ip < kPairsPerWave; ++ip) {
                        const int pair_in_x = pair_begin + ip;
                        const int pair_in_w = (x_off >> 1) + pair_in_x;
                        const int kb0 = pair_in_x * 2;
                        uint16_t s0, s1;
                        uint32_t w0[2], w1[2];
                        load_q4_pair_lds_gfx12(row_dw + pair_in_w * 9, half_w, s0, s1, w0, w1);
                        wmma_verify_lds_block_gfx12<TwoPass>(
                            acc, s0, w0, &s_xh[kb0][lds_row0],
                            TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                        wmma_verify_lds_block_gfx12<TwoPass>(
                            acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                            TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }

                if (has_next) {
                    __syncthreads();
                    store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_next, smem.s_w, tid);
                    stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                        x, x_fp16, K, B, next_tile * TileBlocks, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if (__builtin_expect(rem_blocks > 0, 0)) {
            int blk0 = num_full_tiles * TileBlocks;
            while (rem_blocks >= 8) {
                __syncthreads();
                stage_w_tile_lds<BM, kThreads, 8, kLdsStride>(w, row_bytes, m0, M, blk0, smem.s_w, tid);
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, 8, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const uint32_t* row_dw = &smem.s_w[local_r][0];
                for (int pair = k_wave; pair < 4; pair += KWaves) {
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
                blk0 += 8;
                rem_blocks -= 8;
            }
            if (rem_blocks > 0) {
                __syncthreads();
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, rem_blocks, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const int num_pairs = rem_blocks >> 1;
                for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                    const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + pair * 2) * 18) : nullptr;
                    uint4 v0, v1;
                    uint32_t v4;
                    load_q4_pair_aligned4_gfx12(p, lane, v0, v4, v1);
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    shfl_q4_even_gfx12(v0, v4, lane, s0, s1, w0);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    shfl_q4_odd_gfx12(v1, lane, w1);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kXBlocks) {
            const int nb = min(kXBlocks, blocks - blk0);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, blk0, nb, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + kb) * 18) : nullptr;
                uint16_t s0;
                uint32_t w0[2];
                load_q4_single_gfx12(p, lane, s0, w0);
                wmma_verify_lds_block_gfx12<TwoPass>(
                    acc, s0, w0, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
            }
            __syncthreads();
        }
    }

    // RDNA4 contiguous accumulator row mapping: b = half_w * 8 + i.
    if constexpr (KWaves == 1) {
        if ((MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    const float v = acc[i];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    } else {
        __syncthreads();
        if (MaxB == 16 || half_w == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                smem.s_red[k_wave][local_r * MaxB + b] = acc[i];
            }
        }
        __syncthreads();
        if (k_wave == 0 && (MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    float sum = smem.s_red[0][local_r * MaxB + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) sum += smem.s_red[kw][local_r * MaxB + b];
                    if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = sum;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w; (void)x; (void)x_fp16; (void)y; (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 2. 26B Verify Fused QKV WMMA (B = 1..8, RDNA4 gfx12)
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_qkv_gfx12(QkvDesc26B desc,
                      const float* __restrict__ x,
                      const _Float16* __restrict__ x_fp16,
                      int K, int B,
                      uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kMaxXBlocks = (TwoPass ? 16 : 32) * 8 / MaxB;
    constexpr int kXBlocks = Aligned4 ? ((TileBlocks < kMaxXBlocks) ? TileBlocks : kMaxXBlocks) : 4;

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

    __shared__ uint4 s_xh[kXBlocks][MaxB * 4];
    __shared__ uint4 s_xl[TwoPass ? kXBlocks : 1][TwoPass ? (MaxB * 4) : 1];
    __shared__ union {
        uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? kLdsStride : 1];
        float s_red[KWaves > 1 ? KWaves : 1][BM * MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int m0 = int(local_tile) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ row_base_w = (wr < M) ? (w + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & (MaxB - 1);
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    Float8 acc{};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * kU4PerRow + kThreads - 1) / kThreads;
        constexpr int kPairsPerXChunk = kXBlocks / 2;
        constexpr int kPairsPerWave = kPairsPerXChunk / KWaves;
        const int pair_begin = k_wave * kPairsPerWave;

        const int num_full_tiles = blocks / TileBlocks;
        int rem_blocks = blocks - num_full_tiles * TileBlocks;

        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(
                w, row_bytes, m0, M, cur_tile * TileBlocks, smem.s_w, tid);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, cur_tile * TileBlocks, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();

            const uint32_t* row_dw = &smem.s_w[local_r][0];

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                const int blk_base = cur_tile * TileBlocks;

                uint4 w_next[kWRegs];
                #pragma unroll
                for (int x_off = 0; x_off < TileBlocks; x_off += kXBlocks) {
                    const bool is_last_x = (x_off + kXBlocks == TileBlocks);
                    if (x_off > 0) {
                        __syncthreads();
                        stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                            x, x_fp16, K, B, blk_base + x_off, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
                        __syncthreads();
                    }
                    if (is_last_x && has_next) {
                        load_w_tile_regs<BM, kThreads, TileBlocks>(
                            w, row_bytes, m0, M, next_tile * TileBlocks, tid, w_next);
                    }
                    #pragma unroll 1
                    for (int ip = 0; ip < kPairsPerWave; ++ip) {
                        const int pair_in_x = pair_begin + ip;
                        const int pair_in_w = (x_off >> 1) + pair_in_x;
                        const int kb0 = pair_in_x * 2;
                        uint16_t s0, s1;
                        uint32_t w0[2], w1[2];
                        load_q4_pair_lds_gfx12(row_dw + pair_in_w * 9, half_w, s0, s1, w0, w1);
                        wmma_verify_lds_block_gfx12<TwoPass>(
                            acc, s0, w0, &s_xh[kb0][lds_row0],
                            TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                        wmma_verify_lds_block_gfx12<TwoPass>(
                            acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                            TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }

                if (has_next) {
                    __syncthreads();
                    store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_next, smem.s_w, tid);
                    stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                        x, x_fp16, K, B, next_tile * TileBlocks, kXBlocks, tid, s_xh, s_xl, err_bits, check_status);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if (__builtin_expect(rem_blocks > 0, 0)) {
            int blk0 = num_full_tiles * TileBlocks;
            while (rem_blocks >= 8) {
                __syncthreads();
                stage_w_tile_lds<BM, kThreads, 8, kLdsStride>(w, row_bytes, m0, M, blk0, smem.s_w, tid);
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, 8, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const uint32_t* row_dw = &smem.s_w[local_r][0];
                for (int pair = k_wave; pair < 4; pair += KWaves) {
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
                blk0 += 8;
                rem_blocks -= 8;
            }
            if (rem_blocks > 0) {
                __syncthreads();
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, rem_blocks, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const int num_pairs = rem_blocks >> 1;
                for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                    const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + pair * 2) * 18) : nullptr;
                    uint4 v0, v1;
                    uint32_t v4;
                    load_q4_pair_aligned4_gfx12(p, lane, v0, v4, v1);
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    shfl_q4_even_gfx12(v0, v4, lane, s0, s1, w0);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    shfl_q4_odd_gfx12(v1, lane, w1);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kXBlocks) {
            const int nb = min(kXBlocks, blocks - blk0);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, blk0, nb, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + kb) * 18) : nullptr;
                uint16_t s0;
                uint32_t w0[2];
                load_q4_single_gfx12(p, lane, s0, w0);
                wmma_verify_lds_block_gfx12<TwoPass>(
                    acc, s0, w0, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
            }
            __syncthreads();
        }
    }

    if constexpr (KWaves == 1) {
        if ((MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    const float v = acc[i];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    } else {
        __syncthreads();
        if (MaxB == 16 || half_w == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                smem.s_red[k_wave][local_r * MaxB + b] = acc[i];
            }
        }
        __syncthreads();
        if (k_wave == 0 && (MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    float sum = smem.s_red[0][local_r * MaxB + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) sum += smem.s_red[kw][local_r * MaxB + b];
                    if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = sum;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)desc; (void)x; (void)x_fp16; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 3. 26B Verify Fused Gate + Up + tanh-GeGLU WMMA (B = 1..8, RDNA4 gfx12)
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, int TileBlocks, int MaxB, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gate_up_gelu_gfx12(const unsigned char* __restrict__ w_gate,
                               const unsigned char* __restrict__ w_up,
                               const float* __restrict__ x,
                               const _Float16* __restrict__ x_fp16,
                               float* __restrict__ y,
                               _Float16* __restrict__ out_fp16,
                               int M, int K, int B,
                               uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kU4PerRow = (TileBlocks / 8) * 9;
    constexpr int kLdsStride = kU4PerRow * 4 + 1;
    constexpr int kXBlocks = Aligned4 ? TileBlocks : 4;

    __shared__ uint4 s_xh[kXBlocks][MaxB * 4];
    __shared__ uint4 s_xl[TwoPass ? kXBlocks : 1][TwoPass ? (MaxB * 4) : 1];
    __shared__ union {
        uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? kLdsStride : 1];
        struct {
            float g[KWaves > 1 ? KWaves : 1][BM * MaxB];
            float u[KWaves > 1 ? KWaves : 1][BM * MaxB];
        } s_red;
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int m0 = int(blockIdx.x) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ gp_base = (wr < M) ? (w_gate + size_t(wr) * row_bytes) : nullptr;
    const unsigned char* __restrict__ up_base = (wr < M) ? (w_up + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & (MaxB - 1);
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    Float8 acc_g{};
    Float8 acc_u{};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * kU4PerRow + kThreads - 1) / kThreads;
        constexpr int kPairsPerTile = TileBlocks / 2;
        constexpr int kPairsPerWave = kPairsPerTile / KWaves;
        const int pair_begin = k_wave * kPairsPerWave;

        const int num_full_tiles = blocks / TileBlocks;
        int rem_blocks = blocks - num_full_tiles * TileBlocks;

        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(
                w_gate, row_bytes, m0, M, cur_tile * TileBlocks, smem.s_w, tid);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, cur_tile * TileBlocks, TileBlocks, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();

            const uint32_t* row_dw = &smem.s_w[local_r][0];
            auto run_staged = [&](Float8& dst) {
                #pragma unroll 1
                for (int ip = 0; ip < kPairsPerWave; ++ip) {
                    const int pair = pair_begin + ip;
                    const int kb0 = pair * 2;
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        dst, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        dst, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    __builtin_amdgcn_sched_barrier(0);
                }
            };

            for (int step = 0; step < num_full_tiles; ++step) {
                const int blk_base = cur_tile * TileBlocks;
                uint4 w_up_regs[kWRegs];
                load_w_tile_regs<BM, kThreads, TileBlocks>(
                    w_up, row_bytes, m0, M, blk_base, tid, w_up_regs);
                run_staged(acc_g);
                __syncthreads();
                store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_up_regs, smem.s_w, tid);
                __syncthreads();

                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                uint4 w_gate_next[kWRegs];
                if (has_next) {
                    load_w_tile_regs<BM, kThreads, TileBlocks>(
                        w_gate, row_bytes, m0, M, next_tile * TileBlocks, tid, w_gate_next);
                }
                run_staged(acc_u);
                if (has_next) {
                    __syncthreads();
                    store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_gate_next, smem.s_w, tid);
                    stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                        x, x_fp16, K, B, next_tile * TileBlocks, TileBlocks, tid, s_xh, s_xl, err_bits, check_status);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }

        if (__builtin_expect(rem_blocks > 0, 0)) {
            int blk0 = num_full_tiles * TileBlocks;
            while (rem_blocks >= 8) {
                __syncthreads();
                stage_w_tile_lds<BM, kThreads, 8, kLdsStride>(w_gate, row_bytes, m0, M, blk0, smem.s_w, tid);
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, 8, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const uint32_t* row_dw = &smem.s_w[local_r][0];
                for (int pair = k_wave; pair < 4; pair += KWaves) {
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_g, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_g, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
                __syncthreads();
                stage_w_tile_lds<BM, kThreads, 8, kLdsStride>(w_up, row_bytes, m0, M, blk0, smem.s_w, tid);
                __syncthreads();
                for (int pair = k_wave; pair < 4; pair += KWaves) {
                    uint16_t s0, s1;
                    uint32_t w0[2], w1[2];
                    load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_u, s0, w0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_u, s1, w1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
                blk0 += 8;
                rem_blocks -= 8;
            }
            if (rem_blocks > 0) {
                __syncthreads();
                stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                    x, x_fp16, K, B, blk0, rem_blocks, tid, s_xh, s_xl, err_bits, check_status);
                __syncthreads();
                const int num_pairs = rem_blocks >> 1;
                for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                    const size_t byte_off = size_t(blk0 + pair * 2) * 18;
                    uint4 gv0, gv1, uv0, uv1;
                    uint32_t gv4, uv4;
                    load_q4_pair_aligned4_gfx12(gp_base ? (gp_base + byte_off) : nullptr, lane, gv0, gv4, gv1);
                    load_q4_pair_aligned4_gfx12(up_base ? (up_base + byte_off) : nullptr, lane, uv0, uv4, uv1);
                    uint16_t gs0, gs1, us0, us1;
                    uint32_t gw0[2], uw0[2], gw1[2], uw1[2];
                    shfl_q4_even_gfx12(gv0, gv4, lane, gs0, gs1, gw0);
                    shfl_q4_even_gfx12(uv0, uv4, lane, us0, us1, uw0);
                    const int kb0 = pair * 2;
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_g, gs0, gw0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_u, us0, uw0, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    shfl_q4_odd_gfx12(gv1, lane, gw1);
                    shfl_q4_odd_gfx12(uv1, lane, uw1);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_g, gs1, gw1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                    wmma_verify_lds_block_gfx12<TwoPass>(
                        acc_u, us1, uw1, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                }
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kXBlocks) {
            const int nb = min(kXBlocks, blocks - blk0);
            stage_x_tile_lds<TwoPass, MaxB, kThreads>(
                x, x_fp16, K, B, blk0, nb, tid, s_xh, s_xl, err_bits, check_status);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const size_t byte_off = size_t(blk0 + kb) * 18;
                uint16_t gs, us;
                uint32_t gw[2], uw[2];
                load_q4_single_gfx12(gp_base ? (gp_base + byte_off) : nullptr, lane, gs, gw);
                load_q4_single_gfx12(up_base ? (up_base + byte_off) : nullptr, lane, us, uw);
                wmma_verify_lds_block_gfx12<TwoPass>(
                    acc_g, gs, gw, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
                wmma_verify_lds_block_gfx12<TwoPass>(
                    acc_u, us, uw, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr, swz_shift, half_w, err_bits, check_status);
            }
            __syncthreads();
        }
    }

    if constexpr (KWaves == 1) {
        if ((MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    const float v = gelu_tanh_exact(acc_g[i]) * acc_u[i];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    const size_t out_idx = size_t(b) * M + wr;
                    if (y) y[out_idx] = v;
                    if (out_fp16) out_fp16[out_idx] = _Float16(v);
                }
            }
        }
    } else {
        __syncthreads();
        if (MaxB == 16 || half_w == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                smem.s_red.g[k_wave][local_r * MaxB + b] = acc_g[i];
                smem.s_red.u[k_wave][local_r * MaxB + b] = acc_u[i];
            }
        }
        __syncthreads();
        if (k_wave == 0 && (MaxB == 16 || half_w == 0) && wr < M) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    float sg = smem.s_red.g[0][local_r * MaxB + b];
                    float su = smem.s_red.u[0][local_r * MaxB + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) {
                        sg += smem.s_red.g[kw][local_r * MaxB + b];
                        su += smem.s_red.u[kw][local_r * MaxB + b];
                    }
                    const float v = gelu_tanh_exact(sg) * su;
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    const size_t out_idx = size_t(b) * M + wr;
                    if (y) y[out_idx] = v;
                    if (out_fp16) out_fp16[out_idx] = _Float16(v);
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w_gate; (void)w_up; (void)x; (void)x_fp16; (void)y; (void)out_fp16;
    (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 4. High-BW Pipelined Direct-X fast_fp16 Verify WMMA (B = 1..16, RDNA4 gfx12)
// ============================================================================
template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gemm_fast_dx_gfx12(const unsigned char* __restrict__ w,
                               const float* __restrict__ x,
                               const _Float16* __restrict__ x_fp16,
                               float* __restrict__ y,
                               int M, int K, int B,
                               uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int kBM = MWaves * 16;
    constexpr int kRowTileBytes = TileBlocks * 18;
    constexpr int kU4Row = kRowTileBytes / 16;
    constexpr int kU4PerTile = kBM * kU4Row;
    constexpr int kRegPerThr = (kU4PerTile + kThreads - 1) / kThreads;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int mw = wave / KWaves;
    const int kw = wave % KWaves;
    const int m_base = int(blockIdx.x) * kBM;
    const int lane_m = lane & 15;
    const int half_w = lane >> 4;
    const int lr = mw * 16 + lane_m;

    const int total_blocks = K >> 5;
    const size_t row_bytes = size_t(total_blocks) * 18;
    const int kw_blks = TileBlocks / KWaves;
    const int num_tiles = (total_blocks + TileBlocks - 1) / TileBlocks;
    const int tile_shift = (num_tiles > 1) ? (int(blockIdx.x) % num_tiles) : 0;
    const bool check_status = (status != nullptr);
    uint32_t err_bits = 0u;

    __shared__ union {
        alignas(16) unsigned char s_w[2][kBM][kRowTileBytes];
        float s_red[KWaves][kBM][16];
    } smem;

    auto load_tile_regs = [&](int k_blk, uint4 dst[kRegPerThr]) {
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        if (__builtin_expect(rem_blks == TileBlocks && (m_base + kBM) <= M, 1)) {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    __builtin_memcpy(&dst[it], w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + c * 16, 16);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                uint4 v = {0u, 0u, 0u, 0u};
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    const int byte_off = c * 16;
                    if (m_base + r < M && byte_off < rem_blks * 18) {
                        const int avail = min(16, rem_blks * 18 - byte_off);
                        if (avail == 16) {
                            __builtin_memcpy(&v, w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, 16);
                        } else {
                            v = load_u4_partial_dx_gfx12(w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, avail);
                        }
                    }
                }
                dst[it] = v;
            }
        }
    };

    auto store_tile_lds = [&](int buf, const uint4 src[kRegPerThr]) {
        #pragma unroll
        for (int it = 0; it < kRegPerThr; ++it) {
            const int idx = tid + it * kThreads;
            if (idx < kU4PerTile) {
                const int r = idx / kU4Row;
                const int c = idx % kU4Row;
                __builtin_memcpy(&smem.s_w[buf][r][c * 16], &src[it], 16);
            }
        }
    };

    Float8 acc = Float8{};
    auto compute_tile = [&](int buf, int k_blk) {
        const unsigned char* row_p = &smem.s_w[buf][lr][0];
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        const int b_start = kw * kw_blks;
        const int b_end = min(b_start + kw_blks, rem_blks);
        #pragma unroll 1
        for (int b = b_start; b < b_end; ++b) {
            const int k_off = (k_blk + b) * 32;
            Half8 x_lo, x_hi, a_lo, a_hi;
            load_x_block32_dx_gfx12<UseFp16X>(x, x_fp16, K, B, lane_m, half_w, k_off, x_lo, x_hi, err_bits, check_status);
            unpack_q4_blk_scaled_dx_gfx12(row_p + b * 18, half_w, a_lo, a_hi, err_bits, check_status);
            acc = wmma_f16_gfx12(x_lo, a_lo, acc);
            acc = wmma_f16_gfx12(x_hi, a_hi, acc);
        }
    };

    int cur_t = tile_shift;
    uint4 w_reg[kRegPerThr];
    load_tile_regs(cur_t * TileBlocks, w_reg);
    store_tile_lds(0, w_reg);
    __syncthreads();

    for (int step = 0; step < num_tiles; ++step) {
        const int cur_buf = step & 1;
        const int next_buf = cur_buf ^ 1;
        int next_t = cur_t + 1;
        if (next_t >= num_tiles) next_t = 0;
        if (step + 1 < num_tiles) {
            load_tile_regs(next_t * TileBlocks, w_reg);
        }
        compute_tile(cur_buf, cur_t * TileBlocks);
        if (step + 1 < num_tiles) {
            store_tile_lds(next_buf, w_reg);
            __syncthreads();
        }
        cur_t = next_t;
    }

    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem.s_red[kw][lr][half_w * 8 + i] = acc[i];
    __syncthreads();
    for (int idx = tid; idx < kBM * B; idx += kThreads) {
        const int b = idx / kBM;
        const int lm = idx % kBM;
        const int row = m_base + lm;
        if (row < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < KWaves; ++k) sum += smem.s_red[k][lm][b];
            if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
            y[size_t(b) * M + row] = sum;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w; (void)x; (void)x_fp16; (void)y; (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_qkv_fast_dx_gfx12(QkvDesc26B desc,
                              const float* __restrict__ x,
                              const _Float16* __restrict__ x_fp16,
                              int K, int B,
                              uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int kBM = MWaves * 16;
    constexpr int kRowTileBytes = TileBlocks * 18;
    constexpr int kU4Row = kRowTileBytes / 16;
    constexpr int kU4PerTile = kBM * kU4Row;
    constexpr int kRegPerThr = (kU4PerTile + kThreads - 1) / kThreads;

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

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int mw = wave / KWaves;
    const int kw = wave % KWaves;
    const int m_base = int(local_tile) * kBM;
    const int lane_m = lane & 15;
    const int half_w = lane >> 4;
    const int lr = mw * 16 + lane_m;

    const int total_blocks = K >> 5;
    const size_t row_bytes = size_t(total_blocks) * 18;
    const int kw_blks = TileBlocks / KWaves;
    const int num_tiles = (total_blocks + TileBlocks - 1) / TileBlocks;
    const int tile_shift = (num_tiles > 1) ? (int(tile) % num_tiles) : 0;
    const bool check_status = (status != nullptr);
    uint32_t err_bits = 0u;

    __shared__ union {
        alignas(16) unsigned char s_w[2][kBM][kRowTileBytes];
        float s_red[KWaves][kBM][16];
    } smem;

    auto load_tile_regs = [&](int k_blk, uint4 dst[kRegPerThr]) {
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        if (__builtin_expect(rem_blks == TileBlocks && (m_base + kBM) <= M, 1)) {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    __builtin_memcpy(&dst[it], w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + c * 16, 16);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                uint4 v = {0u, 0u, 0u, 0u};
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    const int byte_off = c * 16;
                    if (m_base + r < M && byte_off < rem_blks * 18) {
                        const int avail = min(16, rem_blks * 18 - byte_off);
                        if (avail == 16) {
                            __builtin_memcpy(&v, w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, 16);
                        } else {
                            v = load_u4_partial_dx_gfx12(w + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, avail);
                        }
                    }
                }
                dst[it] = v;
            }
        }
    };

    auto store_tile_lds = [&](int buf, const uint4 src[kRegPerThr]) {
        #pragma unroll
        for (int it = 0; it < kRegPerThr; ++it) {
            const int idx = tid + it * kThreads;
            if (idx < kU4PerTile) {
                const int r = idx / kU4Row;
                const int c = idx % kU4Row;
                __builtin_memcpy(&smem.s_w[buf][r][c * 16], &src[it], 16);
            }
        }
    };

    Float8 acc = Float8{};
    auto compute_tile = [&](int buf, int k_blk) {
        const unsigned char* row_p = &smem.s_w[buf][lr][0];
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        const int b_start = kw * kw_blks;
        const int b_end = min(b_start + kw_blks, rem_blks);
        #pragma unroll 1
        for (int b = b_start; b < b_end; ++b) {
            const int k_off = (k_blk + b) * 32;
            Half8 x_lo, x_hi, a_lo, a_hi;
            load_x_block32_dx_gfx12<UseFp16X>(x, x_fp16, K, B, lane_m, half_w, k_off, x_lo, x_hi, err_bits, check_status);
            unpack_q4_blk_scaled_dx_gfx12(row_p + b * 18, half_w, a_lo, a_hi, err_bits, check_status);
            acc = wmma_f16_gfx12(x_lo, a_lo, acc);
            acc = wmma_f16_gfx12(x_hi, a_hi, acc);
        }
    };

    int cur_t = tile_shift;
    uint4 w_reg[kRegPerThr];
    load_tile_regs(cur_t * TileBlocks, w_reg);
    store_tile_lds(0, w_reg);
    __syncthreads();

    for (int step = 0; step < num_tiles; ++step) {
        const int cur_buf = step & 1;
        const int next_buf = cur_buf ^ 1;
        int next_t = cur_t + 1;
        if (next_t >= num_tiles) next_t = 0;
        if (step + 1 < num_tiles) {
            load_tile_regs(next_t * TileBlocks, w_reg);
        }
        compute_tile(cur_buf, cur_t * TileBlocks);
        if (step + 1 < num_tiles) {
            store_tile_lds(next_buf, w_reg);
            __syncthreads();
        }
        cur_t = next_t;
    }

    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem.s_red[kw][lr][half_w * 8 + i] = acc[i];
    __syncthreads();
    for (int idx = tid; idx < kBM * B; idx += kThreads) {
        const int b = idx / kBM;
        const int lm = idx % kBM;
        const int row = m_base + lm;
        if (row < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < KWaves; ++k) sum += smem.s_red[k][lm][b];
            if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
            y[size_t(b) * M + row] = sum;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)desc; (void)x; (void)x_fp16; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

template <int MWaves, int KWaves, int TileBlocks, bool UseFp16X>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gate_up_gelu_fast_dx_gfx12(const unsigned char* __restrict__ w_gate,
                                       const unsigned char* __restrict__ w_up,
                                       const float* __restrict__ x,
                                       const _Float16* __restrict__ x_fp16,
                                       float* __restrict__ y,
                                       _Float16* __restrict__ out_fp16,
                                       int M, int K, int B,
                                       uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int kBM = MWaves * 16;
    constexpr int kRowTileBytes = TileBlocks * 18;
    constexpr int kU4Row = kRowTileBytes / 16;
    constexpr int kU4PerTile = kBM * kU4Row;
    constexpr int kRegPerThr = (kU4PerTile + kThreads - 1) / kThreads;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int mw = wave / KWaves;
    const int kw = wave % KWaves;
    const int m_base = int(blockIdx.x) * kBM;
    const int lane_m = lane & 15;
    const int half_w = lane >> 4;
    const int lr = mw * 16 + lane_m;

    const int total_blocks = K >> 5;
    const size_t row_bytes = size_t(total_blocks) * 18;
    const int kw_blks = TileBlocks / KWaves;
    const int num_tiles = (total_blocks + TileBlocks - 1) / TileBlocks;
    const int tile_shift = (num_tiles > 1) ? (int(blockIdx.x) % num_tiles) : 0;
    const bool check_status = (status != nullptr);
    uint32_t err_bits = 0u;

    __shared__ union {
        struct {
            alignas(16) unsigned char g[2][kBM][kRowTileBytes];
            alignas(16) unsigned char u[2][kBM][kRowTileBytes];
        } w;
        struct {
            float g[KWaves][kBM][16];
            float u[KWaves][kBM][16];
        } red;
    } smem;

    auto load_w = [&](const unsigned char* wp, int k_blk, uint4 dst[kRegPerThr]) {
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        if (__builtin_expect(rem_blks == TileBlocks && (m_base + kBM) <= M, 1)) {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    __builtin_memcpy(&dst[it], wp + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + c * 16, 16);
                }
            }
        } else {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                uint4 v = {0u, 0u, 0u, 0u};
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    const int byte_off = c * 16;
                    if (m_base + r < M && byte_off < rem_blks * 18) {
                        const int avail = min(16, rem_blks * 18 - byte_off);
                        if (avail == 16) {
                            __builtin_memcpy(&v, wp + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, 16);
                        } else {
                            v = load_u4_partial_dx_gfx12(wp + size_t(m_base + r) * row_bytes + size_t(k_blk) * 18 + byte_off, avail);
                        }
                    }
                }
                dst[it] = v;
            }
        }
    };

    Float8 acc_g = Float8{}, acc_u = Float8{};
    int cur_t = tile_shift;
    uint4 rg[kRegPerThr], ru[kRegPerThr];
    load_w(w_gate, cur_t * TileBlocks, rg);
    load_w(w_up, cur_t * TileBlocks, ru);
    #pragma unroll
    for (int it = 0; it < kRegPerThr; ++it) {
        const int idx = tid + it * kThreads;
        if (idx < kU4PerTile) {
            const int r = idx / kU4Row;
            const int c = idx % kU4Row;
            __builtin_memcpy(&smem.w.g[0][r][c * 16], &rg[it], 16);
            __builtin_memcpy(&smem.w.u[0][r][c * 16], &ru[it], 16);
        }
    }
    __syncthreads();

    for (int step = 0; step < num_tiles; ++step) {
        const int cur_buf = step & 1;
        const int next_buf = cur_buf ^ 1;
        int next_t = cur_t + 1;
        if (next_t >= num_tiles) next_t = 0;
        if (step + 1 < num_tiles) {
            load_w(w_gate, next_t * TileBlocks, rg);
            load_w(w_up, next_t * TileBlocks, ru);
        }
        const unsigned char* pg = &smem.w.g[cur_buf][lr][0];
        const unsigned char* pu = &smem.w.u[cur_buf][lr][0];
        const int k_blk = cur_t * TileBlocks;
        const int rem_blks = min(TileBlocks, total_blocks - k_blk);
        const int b_start = kw * kw_blks;
        const int b_end = min(b_start + kw_blks, rem_blks);
        #pragma unroll 1
        for (int b = b_start; b < b_end; ++b) {
            const int k_off = (k_blk + b) * 32;
            Half8 x_lo, x_hi, a_lo, a_hi;
            load_x_block32_dx_gfx12<UseFp16X>(x, x_fp16, K, B, lane_m, half_w, k_off, x_lo, x_hi, err_bits, check_status);
            unpack_q4_blk_scaled_dx_gfx12(pg + b * 18, half_w, a_lo, a_hi, err_bits, check_status);
            acc_g = wmma_f16_gfx12(x_lo, a_lo, acc_g);
            acc_g = wmma_f16_gfx12(x_hi, a_hi, acc_g);
            unpack_q4_blk_scaled_dx_gfx12(pu + b * 18, half_w, a_lo, a_hi, err_bits, check_status);
            acc_u = wmma_f16_gfx12(x_lo, a_lo, acc_u);
            acc_u = wmma_f16_gfx12(x_hi, a_hi, acc_u);
        }
        if (step + 1 < num_tiles) {
            #pragma unroll
            for (int it = 0; it < kRegPerThr; ++it) {
                const int idx = tid + it * kThreads;
                if (idx < kU4PerTile) {
                    const int r = idx / kU4Row;
                    const int c = idx % kU4Row;
                    __builtin_memcpy(&smem.w.g[next_buf][r][c * 16], &rg[it], 16);
                    __builtin_memcpy(&smem.w.u[next_buf][r][c * 16], &ru[it], 16);
                }
            }
            __syncthreads();
        }
        cur_t = next_t;
    }

    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        smem.red.g[kw][lr][half_w * 8 + i] = acc_g[i];
        smem.red.u[kw][lr][half_w * 8 + i] = acc_u[i];
    }
    __syncthreads();
    for (int idx = tid; idx < kBM * B; idx += kThreads) {
        const int b = idx / kBM;
        const int lm = idx % kBM;
        const int row = m_base + lm;
        if (row < M) {
            float sg = 0.0f, su = 0.0f;
            #pragma unroll
            for (int k = 0; k < KWaves; ++k) {
                sg += smem.red.g[k][lm][b];
                su += smem.red.u[k][lm][b];
            }
            const float v = gelu_tanh_exact(sg) * su;
            if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
            const size_t oi = size_t(b) * M + row;
            if (y) y[oi] = v;
            if (out_fp16) out_fp16[oi] = _Float16(v);
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w_gate; (void)w_up; (void)x; (void)x_fp16; (void)y; (void)out_fp16;
    (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

#if G4_DEVICE_WMMA_GFX12
template <int MaxB, int kThreads>
__device__ __forceinline__ void stage_x_prepacked_lds_gfx12(
    const uint4* __restrict__ pxh, const uint4* __restrict__ pxl,
    int blk0, int nb, int tid,
    uint4 (*s_xh)[MaxB * 4], uint4 (*s_xl)[MaxB * 4]) {
    constexpr int kPerBlk = MaxB * 4;
    const int total = nb * kPerBlk;
    const size_t base = size_t(blk0) * kPerBlk;
    for (int idx = tid; idx < total; idx += kThreads) {
        const int kb = idx / kPerBlk;
        const int swz = idx - kb * kPerBlk;
        s_xh[kb][swz] = pxh[base + idx];
        s_xl[kb][swz] = pxl[base + idx];
    }
}

__device__ __forceinline__ void wmma_lm_2pass_lds_block_gfx12(
    Float8& acc, uint16_t scale, const uint32_t words[2],
    const uint4* xh_row, const uint4* xl_row, int swz_shift, int half_w) {
    const float d = __half2float(__ushort_as_half(scale));
    const float d_lo = d * (1.0f / 256.0f);
    Half8 q0, q1;
    unpack_q4_i4_words_gfx12(words, q0, q1);
    Float8 p{};
    {
        const Half8 x0 = load_lds_half8_gfx12(xh_row, swz_shift, 0 + half_w);
        const Half8 x1 = load_lds_half8_gfx12(xh_row, swz_shift, 2 + half_w);
        p = wmma_f16_gfx12(x0, q0, p);
        p = wmma_f16_gfx12(x1, q1, p);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = __builtin_fmaf(d, p[g], acc[g]);
    __builtin_amdgcn_sched_barrier(0);
    p = Float8{};
    {
        const Half8 x0 = load_lds_half8_gfx12(xl_row, swz_shift, 0 + half_w);
        const Half8 x1 = load_lds_half8_gfx12(xl_row, swz_shift, 2 + half_w);
        p = wmma_f16_gfx12(x0, q0, p);
        p = wmma_f16_gfx12(x1, q1, p);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = __builtin_fmaf(d_lo, p[g], acc[g]);
}
#endif // G4_DEVICE_WMMA_GFX12

// ============================================================================
// 5. Fused Non-Temporal Verify LM Head + Softcap + Exact Argmax + Online LSE Stage 1
//    (B = 3..8, RDNA4 gfx12, 128T, BM=64, TB=8, 13.5 KB LDS -> 2 CTAs/CU, pre-packed X)
// ============================================================================
template <int MaxB, bool Aligned4, bool NonTemporal, bool ComputeProb>
__global__ __launch_bounds__(128, 2)
void verify_lm_head_argmax_stage1_gfx12(const unsigned char* __restrict__ w_embd,
                                        const float* __restrict__ x,
                                        const uint4* __restrict__ pre_xh,
                                        const uint4* __restrict__ pre_xl,
                                        int vocab, int K, int B,
                                        float softcap,
                                        float* __restrict__ raw_logits_out,
                                        LmArgmaxPartial26B* __restrict__ partials) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int kThreads = 128;
    constexpr int BM = 64;
    constexpr int TileBlocks = 8;
    constexpr int kXBlocks = 4; // 13.5 KB total LDS <= 16 KB -> 4 CTAs/WGP (2 CTAs/CU)
    constexpr int kLdsStride = 37;

    __shared__ uint4 s_xh[kXBlocks][MaxB * 4];
    __shared__ uint4 s_xl[kXBlocks][MaxB * 4];
    __shared__ union {
        uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? kLdsStride : 1];
        LmArgmaxPartial26B red[4][MaxB];
    } smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lane16 = lane & 15;
    const int half_w = lane >> 4;
    const int local_r = wave * 16 + lane16;
    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const int tok_safe = lane & (MaxB - 1);
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;
    const bool use_pre = (pre_xh != nullptr);

    float best_v[8];
    float best_raw[8];
    int32_t best_i[8];
    float sum_exp[8];
    uint32_t bad_mask = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        best_v[i] = -INFINITY;
        best_raw[i] = -INFINITY;
        best_i[i] = -1;
        sum_exp[i] = 0.0f;
    }
    const float sat_thresh = softcap * 8.5f;

    const int stride_m = int(gridDim.x) * BM;
    const int first_m0 = int(blockIdx.x) * BM;
    constexpr int kWRegs = (BM * 9 + kThreads - 1) / kThreads;
    const int num_full_tiles = blocks / TileBlocks;
    const int rem_blocks = blocks - num_full_tiles * TileBlocks;
    const bool use_cross_m0 = Aligned4 && (num_full_tiles > 0) && (rem_blocks == 0);

    auto load_x_4 = [&](int blk_off, int nb, uint32_t& dummy_err) {
        if (__builtin_expect(use_pre, 1)) {
            stage_x_prepacked_lds_gfx12<MaxB, kThreads>(pre_xh, pre_xl, blk_off, nb, tid, s_xh, s_xl);
        } else {
            stage_x_tile_lds<true, MaxB, kThreads>(x, nullptr, K, B, blk_off, nb, tid, s_xh, s_xl, dummy_err, false);
        }
    };

    uint4 w_pref[kWRegs];
    if constexpr (Aligned4) {
        if (use_cross_m0 && first_m0 < vocab) {
            load_w_tile_regs<BM, kThreads, TileBlocks, NonTemporal>(
                w_embd, row_bytes, first_m0, vocab, 0, tid, w_pref);
        }
    }

    for (int m0 = first_m0; m0 < vocab; m0 += stride_m) {
        const int wr = m0 + local_r;
        const unsigned char* __restrict__ row_base_w = (wr < vocab) ? (w_embd + size_t(wr) * row_bytes) : nullptr;
        Float8 acc{};
        uint32_t dummy_err = 0u;

        if constexpr (Aligned4) {
            if (num_full_tiles > 0) {
                if (use_cross_m0) {
                    store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_pref, smem.s_w, tid);
                } else {
                    stage_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride, NonTemporal>(
                        w_embd, row_bytes, m0, vocab, 0, smem.s_w, tid);
                }
                load_x_4(0, 4, dummy_err);
                __syncthreads();

                const uint32_t* row_dw = &smem.s_w[local_r][0];
                for (int tile = 0; tile < num_full_tiles; ++tile) {
                    const int tile_blk = tile * TileBlocks;
                    const bool has_next_k = (tile + 1 < num_full_tiles);
                    const bool has_next_m = (!has_next_k) && use_cross_m0 && (m0 + stride_m < vocab);
                    if (has_next_k) {
                        load_w_tile_regs<BM, kThreads, TileBlocks, NonTemporal>(
                            w_embd, row_bytes, m0, vocab, (tile + 1) * TileBlocks, tid, w_pref);
                    } else if (has_next_m) {
                        load_w_tile_regs<BM, kThreads, TileBlocks, NonTemporal>(
                            w_embd, row_bytes, m0 + stride_m, vocab, 0, tid, w_pref);
                    }
                    #pragma unroll 1
                    for (int pair = 0; pair < 2; ++pair) {
                        const int kb0 = pair * 2;
                        uint16_t s0, s1;
                        uint32_t w0[2], w1[2];
                        load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s0, w0, &s_xh[kb0][lds_row0], &s_xl[kb0][lds_row0], swz_shift, half_w);
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s1, w1, &s_xh[kb0 + 1][lds_row0], &s_xl[kb0 + 1][lds_row0], swz_shift, half_w);
                    }
                    __syncthreads();
                    load_x_4(tile_blk + 4, 4, dummy_err);
                    __syncthreads();
                    #pragma unroll 1
                    for (int pair = 2; pair < 4; ++pair) {
                        const int kb0 = (pair - 2) * 2;
                        uint16_t s0, s1;
                        uint32_t w0[2], w1[2];
                        load_q4_pair_lds_gfx12(row_dw + pair * 9, half_w, s0, s1, w0, w1);
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s0, w0, &s_xh[kb0][lds_row0], &s_xl[kb0][lds_row0], swz_shift, half_w);
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s1, w1, &s_xh[kb0 + 1][lds_row0], &s_xl[kb0 + 1][lds_row0], swz_shift, half_w);
                    }
                    if (has_next_k) {
                        __syncthreads();
                        store_w_tile_lds<BM, kThreads, TileBlocks, kLdsStride>(w_pref, smem.s_w, tid);
                        load_x_4((tile + 1) * TileBlocks, 4, dummy_err);
                        __syncthreads();
                    }
                }
                __syncthreads();
            }
            if (__builtin_expect(rem_blocks > 0, 0)) {
                const int blk_start = num_full_tiles * TileBlocks;
                for (int off = 0; off < rem_blocks; off += 4) {
                    const int nb = min(4, rem_blocks - off);
                    load_x_4(blk_start + off, nb, dummy_err);
                    __syncthreads();
                    const int num_pairs = nb >> 1;
                    for (int pair = 0; pair < num_pairs; ++pair) {
                        const unsigned char* p = row_base_w ? (row_base_w + size_t(blk_start + off + pair * 2) * 18) : nullptr;
                        uint4 v0, v1;
                        uint32_t v4;
                        load_q4_pair_aligned4_gfx12(p, lane, v0, v4, v1);
                        uint16_t s0, s1;
                        uint32_t w0[2], w1[2];
                        shfl_q4_even_gfx12(v0, v4, lane, s0, s1, w0);
                        const int kb0 = pair * 2;
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s0, w0, &s_xh[kb0][lds_row0], &s_xl[kb0][lds_row0], swz_shift, half_w);
                        shfl_q4_odd_gfx12(v1, lane, w1);
                        wmma_lm_2pass_lds_block_gfx12(
                            acc, s1, w1, &s_xh[kb0 + 1][lds_row0], &s_xl[kb0 + 1][lds_row0], swz_shift, half_w);
                    }
                    __syncthreads();
                }
            }
        } else {
            for (int blk0 = 0; blk0 < blocks; blk0 += kXBlocks) {
                const int nb = min(kXBlocks, blocks - blk0);
                load_x_4(blk0, nb, dummy_err);
                __syncthreads();
                for (int kb = 0; kb < nb; ++kb) {
                    const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + kb) * 18) : nullptr;
                    uint16_t s0;
                    uint32_t w0[2];
                    load_q4_single_gfx12(p, lane, s0, w0);
                    wmma_lm_2pass_lds_block_gfx12(
                        acc, s0, w0, &s_xh[kb][lds_row0], &s_xl[kb][lds_row0], swz_shift, half_w);
                }
                __syncthreads();
            }
        }

        if ((MaxB == 16 || half_w == 0) && wr < vocab) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int b = half_w * 8 + i;
                if (b < B) {
                    const float raw = acc[i];
                    if (raw_logits_out) raw_logits_out[size_t(b) * vocab + wr] = raw;
                    if (__builtin_expect(!__builtin_isfinite(raw), 0)) {
                        bad_mask |= (1u << i);
                    } else if constexpr (!ComputeProb) {
                        if (softcap > 0.0f) {
                            if (__builtin_expect(best_i[i] >= 0 && raw < best_raw[i] && __builtin_fabsf(raw) < sat_thresh, 1)) {
                                continue;
                            }
                            const float val = softcap * tanhf(raw / softcap);
                            if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && wr < best_i[i])) {
                                best_v[i] = val;
                                best_raw[i] = raw;
                                best_i[i] = wr;
                            }
                        } else {
                            if (best_i[i] < 0 || raw > best_v[i] || (raw == best_v[i] && wr < best_i[i])) {
                                best_v[i] = raw;
                                best_i[i] = wr;
                            }
                        }
                    } else {
                        const float val = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
                        if (__builtin_expect(best_i[i] < 0, 0)) {
                            best_v[i] = val;
                            best_i[i] = wr;
                            sum_exp[i] = 1.0f;
                        } else if (val > best_v[i] || (val == best_v[i] && wr < best_i[i])) {
                            const float diff = best_v[i] - val;
                            sum_exp[i] = (diff > -36.0f ? sum_exp[i] * __expf(diff) : 0.0f) + 1.0f;
                            best_v[i] = val;
                            best_i[i] = wr;
                        } else {
                            const float diff = val - best_v[i];
                            if (diff > -36.0f) sum_exp[i] += __expf(diff);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float bv = best_v[i];
        int32_t bi = best_i[i];
        float se = ComputeProb ? sum_exp[i] : 0.0f;
        uint32_t bd = (bad_mask >> i) & 1u;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            const float ose = ComputeProb ? __shfl_xor(se, off, 32) : 0.0f;
            const uint32_t ob = __shfl_xor(bd, off, 32);
            lse_combine_gfx12<ComputeProb>(bv, bi, se, bd, ov, oi, ose, ob);
        }
        best_v[i] = bv;
        best_i[i] = bi;
        if constexpr (ComputeProb) sum_exp[i] = se;
        if (bd) bad_mask |= (1u << i);
    }

    __syncthreads();
    if (lane16 == 0 && (MaxB == 16 || half_w == 0)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int b = half_w * 8 + i;
            smem.red[wave][b] = LmArgmaxPartial26B{
                best_v[i], best_i[i], ComputeProb ? sum_exp[i] : 0.0f, (bad_mask >> i) & 1u};
        }
    }
    __syncthreads();

    if (tid < B) {
        LmArgmaxPartial26B p0 = smem.red[0][tid];
        #pragma unroll
        for (int wv = 1; wv < 4; ++wv) {
            const LmArgmaxPartial26B p1 = smem.red[wv][tid];
            lse_combine_gfx12<ComputeProb>(p0.max_v, p0.best_id, p0.sum_exp, p0.bad,
                                           p1.max_v, p1.best_id, p1.sum_exp, p1.bad);
        }
        partials[size_t(tid) * gridDim.x + blockIdx.x] = p0;
    }
#else
    (void)w_embd; (void)x; (void)pre_xh; (void)pre_xl; (void)vocab; (void)K; (void)B;
    (void)softcap; (void)raw_logits_out; (void)partials;
    __builtin_trap();
#endif
}

} // namespace g4::gpu::m26b::arch_gfx12
