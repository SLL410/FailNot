#pragma once

#include "g4/gpu_arch.hpp"
#include "g4/models/gemma4_31b_wmma.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// Dedicated RDNA3 (gfx11 / gfx1100 wave32) Gemma 4 31B Fused Register-Dequant
// Q4_0 -> FP16 WMMA kernels for Prefill (N=16..1024+) and MTP Verify (B=2..8).
// All dimensions (M, N, K) are runtime-parameterized for single-GPU and TP=2/TP=4 shards.
namespace g4::gpu::m31b::arch_gfx11 {

struct QkvDesc31B {
    const unsigned char* weights[3]{};
    float* output[3]{};
    int rows[3]{};
    uint32_t tile_ends[3]{};
    int count = 0;
};

#if G4_DEVICE_WMMA_GFX11

using Half2  = _Float16 __attribute__((ext_vector_type(2)));
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float    __attribute__((ext_vector_type(8)));
using Words8 = uint32_t __attribute__((ext_vector_type(8)));
using U32x4A4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ void flag_status(uint32_t bits, uint32_t* status) {
    if (status && bits) atomicOr(status, bits);
}

__device__ __forceinline__ float gelu_tanh_exact(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__device__ __forceinline__ Half2 q4_nibble_pair_i4(uint32_t bytes, unsigned shift) {
    const uint32_t nibs = ((bytes >> shift) & 15u) | (((bytes >> (shift + 8)) & 15u) << 16);
    return __builtin_bit_cast(Half2, 0x64006400u | nibs) - Half2{_Float16(1032.0f), _Float16(1032.0f)};
}

__device__ __forceinline__ void unpack_q4_i4_words_gfx11(
    const uint32_t words[4], Half16& q_lo, Half16& q_hi) {
    Words8 lo, hi;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lo[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 0));
        lo[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 16));
        hi[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 4));
        hi[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 20));
    }
    q_lo = __builtin_bit_cast(Half16, lo);
    q_hi = __builtin_bit_cast(Half16, hi);
}

__device__ __forceinline__ void unpack_q4_scaled_words_gfx11(
    uint16_t scale, const uint32_t words[4], Half16& w_lo, Half16& w_hi, uint32_t& err_bits) {
    const unsigned exp = (scale >> 10) & 31u;
    if (__builtin_expect((exp > 0u && exp <= 27u) || (scale & 0x7fffu) == 0u, 1)) {
        const Half2 d2 = __builtin_bit_cast(Half2, uint32_t(scale) * 0x10001u);
        Words8 lo, hi;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lo[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 0) * d2);
            lo[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 16) * d2);
            hi[j * 2]     = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 4) * d2);
            hi[j * 2 + 1] = __builtin_bit_cast(uint32_t, q4_nibble_pair_i4(words[j], 20) * d2);
        }
        w_lo = __builtin_bit_cast(Half16, lo);
        w_hi = __builtin_bit_cast(Half16, hi);
        return;
    }
    const float d = __half2float(__ushort_as_half(scale));
    if (!__builtin_isfinite(d)) err_bits |= kStatusNonFinite;
    bool ovf = false;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const unsigned q = (words[j >> 2] >> ((j & 3) * 8)) & 255u;
        const float a = d * float(int(q & 15u) - 8);
        const float b = d * float(int(q >> 4) - 8);
        w_lo[j] = _Float16(a);
        w_hi[j] = _Float16(b);
        ovf |= (__builtin_fabsf(a) > 65504.0f || __builtin_fabsf(b) > 65504.0f);
    }
    if (ovf) err_bits |= kStatusHalfOverflow;
}

__device__ __forceinline__ void load_q4_pair_aligned4_gfx11(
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

// Read 36 bytes (2 Q4_0 blocks) directly from CTA-staged LDS (zero global wait, zero shuffles!).
__device__ __forceinline__ void load_q4_pair_lds_gfx11(
    const uint32_t* dw, uint16_t& scale0, uint16_t& scale1,
    uint32_t words0[4], uint32_t words1[4]) {
    const uint32_t d0 = dw[0];
    const uint32_t d1 = dw[1];
    const uint32_t d2 = dw[2];
    const uint32_t d3 = dw[3];
    const uint32_t d4 = dw[4];
    scale0 = uint16_t(d0);
    scale1 = uint16_t(d4 >> 16);
    words0[0] = (d0 >> 16) | (d1 << 16);
    words0[1] = (d1 >> 16) | (d2 << 16);
    words0[2] = (d2 >> 16) | (d3 << 16);
    words0[3] = (d3 >> 16) | (d4 << 16);
    words1[0] = dw[5];
    words1[1] = dw[6];
    words1[2] = dw[7];
    words1[3] = dw[8];
}

__device__ __forceinline__ void shfl_q4_even_gfx11(
    uint4 v0, uint32_t v4, int lane,
    uint16_t& scale0, uint16_t& scale1, uint32_t words0[4]) {
    const int row = lane & 15;
    const uint32_t d0 = __shfl(v0.x, row, 32);
    const uint32_t d1 = __shfl(v0.y, row, 32);
    const uint32_t d2 = __shfl(v0.z, row, 32);
    const uint32_t d3 = __shfl(v0.w, row, 32);
    const uint32_t d4 = __shfl(v4, row, 32);
    scale0 = uint16_t(d0);
    scale1 = uint16_t(d4 >> 16);
    words0[0] = (d0 >> 16) | (d1 << 16);
    words0[1] = (d1 >> 16) | (d2 << 16);
    words0[2] = (d2 >> 16) | (d3 << 16);
    words0[3] = (d3 >> 16) | (d4 << 16);
}

__device__ __forceinline__ void shfl_q4_odd_gfx11(
    uint4 v1, int lane, uint32_t words1[4]) {
    const int src = (lane & 15) + 16;
    words1[0] = __shfl(v1.x, src, 32);
    words1[1] = __shfl(v1.y, src, 32);
    words1[2] = __shfl(v1.z, src, 32);
    words1[3] = __shfl(v1.w, src, 32);
}

__device__ __forceinline__ void load_q4_single_gfx11(
    const unsigned char* p, int lane, uint16_t& scale, uint32_t words[4]) {
    uint32_t q0 = 0u, q1 = 0u;
    scale = 0u;
    if (p) {
        __builtin_memcpy(&scale, p, 2);
        __builtin_memcpy(&q0, p + 2 + (lane >> 4) * 8, 4);
        __builtin_memcpy(&q1, p + 6 + (lane >> 4) * 8, 4);
    }
    const int row = lane & 15;
    words[0] = __shfl(q0, row, 32);
    words[1] = __shfl(q1, row, 32);
    words[2] = __shfl(q0, row + 16, 32);
    words[3] = __shfl(q1, row + 16, 32);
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

__device__ __forceinline__ Half16 load_lds_half16_gfx11(
    const uint4* row_base, int swz_shift, int u4_base) {
    struct alignas(16) PairU4 { uint4 a, b; };
    PairU4 v{row_base[(u4_base + swz_shift) & 3], row_base[(u4_base + 1 + swz_shift) & 3]};
    return __builtin_bit_cast(Half16, v);
}

__device__ __forceinline__ void wmma_panel_1pass_gfx11(
    Float8& acc, const uint4* xh_row, int swz_shift, Half16 w0, Half16 w1) {
    const Half16 x0 = load_lds_half16_gfx11(xh_row, swz_shift, 0);
    const Half16 x1 = load_lds_half16_gfx11(xh_row, swz_shift, 2);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, w0, acc);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, w1, acc);
}

__device__ __forceinline__ void wmma_panel_2pass_scaled_gfx11(
    Float8& acc, const uint4* xh_row, const uint4* xl_row, int swz_shift,
    Half16 q0, Half16 q1, float d, float d_lo) {
    Float8 ph{};
    {
        const Half16 xh0 = load_lds_half16_gfx11(xh_row, swz_shift, 0);
        const Half16 xh1 = load_lds_half16_gfx11(xh_row, swz_shift, 2);
        ph = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh0, q0, ph);
        ph = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh1, q1, ph);
    }
    Float8 pl{};
    {
        const Half16 xl0 = load_lds_half16_gfx11(xl_row, swz_shift, 0);
        const Half16 xl1 = load_lds_half16_gfx11(xl_row, swz_shift, 2);
        pl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl0, q0, pl);
        pl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl1, q1, pl);
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        acc[g] = __builtin_fmaf(d, ph[g], __builtin_fmaf(d_lo, pl[g], acc[g]));
    }
}

template <bool TwoPass>
__device__ __forceinline__ void wmma_verify_b8_gfx11(
    float acc[4], const uint4* xh_row, const uint4* xl_row, int swz_shift,
    Half16 q0, Half16 q1, float d) {
    Float8 ph{};
    {
        const Half16 xh0 = load_lds_half16_gfx11(xh_row, swz_shift, 0);
        const Half16 xh1 = load_lds_half16_gfx11(xh_row, swz_shift, 2);
        ph = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh0, q0, ph);
        ph = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xh1, q1, ph);
    }
    if constexpr (TwoPass) {
        Float8 pl{};
        {
            const Half16 xl0 = load_lds_half16_gfx11(xl_row, swz_shift, 0);
            const Half16 xl1 = load_lds_half16_gfx11(xl_row, swz_shift, 2);
            pl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl0, q0, pl);
            pl = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xl1, q1, pl);
        }
        const float d_lo = d * (1.0f / 256.0f);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            acc[g] = __builtin_fmaf(d, ph[g], __builtin_fmaf(d_lo, pl[g], acc[g]));
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            acc[g] = __builtin_fmaf(d, ph[g], acc[g]);
        }
    }
}

// Software-pipelined 144-byte (8 Q4_0 blocks = 9 uint4) weight prefetch into registers
// and commit to bank-conflict-free LDS (row stride = 37 dwords, gcd(37, 32) = 1).
template <int BM, int kThreads>
__device__ __forceinline__ void load_w_144b_regs(
    const unsigned char* __restrict__ w, size_t row_bytes, int m0, int M,
    int blk0, int tid, uint4 regs[(BM * 9 + kThreads - 1) / kThreads]) {
    constexpr int kTotal = BM * 9;
    constexpr int kIters = (kTotal + kThreads - 1) / kThreads;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int idx = tid + i * kThreads;
        uint4 val{0u, 0u, 0u, 0u};
        if (idx < kTotal) {
            const int r = idx / 9;
            const int u4 = idx - r * 9;
            const int gr = m0 + r;
            if (gr < M) {
                const unsigned char* p = w + size_t(gr) * row_bytes + size_t(blk0) * 18;
                __builtin_memcpy(&val, __builtin_assume_aligned(p + u4 * 16, 4), 16);
            }
        }
        regs[i] = val;
    }
}

template <int BM, int kThreads>
__device__ __forceinline__ void store_w_144b_lds(
    const uint4 regs[(BM * 9 + kThreads - 1) / kThreads], uint32_t s_w[BM][37], int tid) {
    constexpr int kTotal = BM * 9;
    constexpr int kIters = (kTotal + kThreads - 1) / kThreads;
    #pragma unroll
    for (int i = 0; i < kIters; ++i) {
        const int idx = tid + i * kThreads;
        if (idx < kTotal) {
            const int r = idx / 9;
            const int u4 = idx - r * 9;
            uint32_t* dst = &s_w[r][u4 * 4];
            dst[0] = regs[i].x;
            dst[1] = regs[i].y;
            dst[2] = regs[i].z;
            dst[3] = regs[i].w;
        }
    }
}

template <int BM, int kThreads>
__device__ __forceinline__ void stage_w_144b_lds(
    const unsigned char* __restrict__ w, size_t row_bytes, int m0, int M,
    int blk0, uint32_t s_w[BM][37], int tid) {
    constexpr int kIters = (BM * 9 + kThreads - 1) / kThreads;
    uint4 regs[kIters];
    load_w_144b_regs<BM, kThreads>(w, row_bytes, m0, M, blk0, tid, regs);
    store_w_144b_lds<BM, kThreads>(regs, s_w, tid);
}

#endif // G4_DEVICE_WMMA_GFX11

// ============================================================================
// 1. 31B Prefill Fused Register-Dequant Q4_0 -> FP16 WMMA GEMM (RDNA3 gfx11)
//    BM in {64, 128}, BN in {16, 32, 64, 128}. Zero spills, branchless inner WMMA.
// ============================================================================
template <bool TwoPass, int BM, int BN, bool Aligned4>
__global__ __launch_bounds__((BM / 16) * 32)
void prefill_gemm_gfx11(const unsigned char* __restrict__ w,
                        const float* __restrict__ x,
                        float* __restrict__ y,
                        int M, int N, int K,
                        uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX11
    constexpr int kThreads = (BM / 16) * 32;
    constexpr int NPanels = BN / 16;
    constexpr int KBlocks = Aligned4 ? 2 : 1;
    constexpr int kGroupM = 8;

    __shared__ uint4 s_xh[KBlocks][BN * 4];
    __shared__ uint4 s_xl[TwoPass ? KBlocks : 1][TwoPass ? (BN * 4) : 1];

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int linear = int(blockIdx.x);
    const int group_size = kGroupM * tiles_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * kGroupM;
    const int m_in_group = min(kGroupM, tiles_m - first_m);
    const int rem = linear - group_id * group_size;
    const int m_tile = first_m + (rem % m_in_group);
    const int n_tile = rem / m_in_group;
    if (m_tile >= tiles_m || n_tile >= tiles_n) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lane16 = lane & 15;
    const int n0 = n_tile * BN;
    const int n_valid = N - n0;
    const int wr = m_tile * BM + wave * 16 + lane16;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ wr_p = (wr < M) ? (w + size_t(wr) * row_bytes) : nullptr;

    const int lds_row0 = lane16 * 4;
    const int swz_shift = (lane16 >> 1) & 3;

    Float8 acc[NPanels]{};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    constexpr int kTotalSlots = KBlocks * BN * 4;
    for (int block = 0; block < blocks; block += KBlocks) {
        const int k_base = block << 5;
        #pragma unroll
        for (int idx = tid; idx < kTotalSlots; idx += kThreads) {
            const int u4 = idx & 3;
            const int tok_kb = idx >> 2;
            const int tok = tok_kb & (BN - 1);
            const int kb = tok_kb / BN;
            const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
            uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
            if (tok < n_valid) {
                load_x8_pack_lds<TwoPass>(
                    x + size_t(n0 + tok) * K + k_base + kb * 32 + u4 * 8,
                    h_u4, l_u4, err_bits, check_status);
            }
            s_xh[kb][swz] = h_u4;
            if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
        }
        __syncthreads();

        if constexpr (Aligned4) {
            uint4 v0, v1;
            uint32_t v4;
            load_q4_pair_aligned4_gfx11(wr_p, lane, v0, v4, v1);
            if (wr_p) wr_p += 36;

            uint16_t scale0, scale1;
            uint32_t words0[4], words1[4];
            shfl_q4_even_gfx11(v0, v4, lane, scale0, scale1, words0);

            if constexpr (TwoPass) {
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                const float d0_lo = d0 * (1.0f / 256.0f);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_2pass_scaled_gfx11(
                        acc[p], &s_xh[0][lds_row0 + p * 64], &s_xl[0][lds_row0 + p * 64],
                        swz_shift, q0, q1, d0, d0_lo);
                    __builtin_amdgcn_sched_barrier(0);
                }
                shfl_q4_odd_gfx11(v1, lane, words1);
                const float d1 = __half2float(__ushort_as_half(scale1));
                if (__builtin_expect(check_status && !__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                const float d1_lo = d1 * (1.0f / 256.0f);
                unpack_q4_i4_words_gfx11(words1, q0, q1);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_2pass_scaled_gfx11(
                        acc[p], &s_xh[1][lds_row0 + p * 64], &s_xl[1][lds_row0 + p * 64],
                        swz_shift, q0, q1, d1, d1_lo);
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                Half16 w0, w1;
                unpack_q4_scaled_words_gfx11(scale0, words0, w0, w1, err_bits);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_1pass_gfx11(acc[p], &s_xh[0][lds_row0 + p * 64], swz_shift, w0, w1);
                    __builtin_amdgcn_sched_barrier(0);
                }
                shfl_q4_odd_gfx11(v1, lane, words1);
                unpack_q4_scaled_words_gfx11(scale1, words1, w0, w1, err_bits);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_1pass_gfx11(acc[p], &s_xh[1][lds_row0 + p * 64], swz_shift, w0, w1);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else {
            uint16_t scale0;
            uint32_t words0[4];
            load_q4_single_gfx11(wr_p, lane, scale0, words0);
            if (wr_p) wr_p += 18;
            if constexpr (TwoPass) {
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                const float d0_lo = d0 * (1.0f / 256.0f);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_2pass_scaled_gfx11(
                        acc[p], &s_xh[0][lds_row0 + p * 64], &s_xl[0][lds_row0 + p * 64],
                        swz_shift, q0, q1, d0, d0_lo);
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
                Half16 w0, w1;
                unpack_q4_scaled_words_gfx11(scale0, words0, w0, w1, err_bits);
                #pragma unroll
                for (int p = 0; p < NPanels; ++p) {
                    wmma_panel_1pass_gfx11(acc[p], &s_xh[0][lds_row0 + p * 64], swz_shift, w0, w1);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    }

    if (wr < M) {
        #pragma unroll
        for (int p = 0; p < NPanels; ++p) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int n = n0 + p * 16 + 2 * g + (lane >> 4);
                if (n < N) {
                    const float v = acc[p][g];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(n) * M + wr] = v;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w; (void)x; (void)y; (void)M; (void)N; (void)K; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 2. 31B Prefill Fused Gate + Up + tanh-GeGLU WMMA (RDNA3 gfx11)
// ============================================================================
template <bool TwoPass, int BM, int BN, bool Aligned4>
__global__ __launch_bounds__((BM / 16) * 32)
void prefill_gate_up_gelu_gfx11(const unsigned char* __restrict__ w_gate,
                                const unsigned char* __restrict__ w_up,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int M, int N, int K,
                                uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX11
    constexpr int kThreads = (BM / 16) * 32;
    constexpr int NPanels = BN / 16;
    constexpr int KBlocks = Aligned4 ? 2 : 1;
    constexpr int kGroupM = 8;

    __shared__ uint4 s_xh[KBlocks][BN * 4];
    __shared__ uint4 s_xl[TwoPass ? KBlocks : 1][TwoPass ? (BN * 4) : 1];

    const int tiles_m = (M + BM - 1) / BM;
    const int tiles_n = (N + BN - 1) / BN;
    const int linear = int(blockIdx.x);
    const int group_size = kGroupM * tiles_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * kGroupM;
    const int m_in_group = min(kGroupM, tiles_m - first_m);
    const int rem = linear - group_id * group_size;
    const int m_tile = first_m + (rem % m_in_group);
    const int n_tile = rem / m_in_group;
    if (m_tile >= tiles_m || n_tile >= tiles_n) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lane16 = lane & 15;
    const int n0 = n_tile * BN;
    const int n_valid = N - n0;
    const int wr = m_tile * BM + wave * 16 + lane16;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ gp = (wr < M) ? (w_gate + size_t(wr) * row_bytes) : nullptr;
    const unsigned char* __restrict__ up = (wr < M) ? (w_up + size_t(wr) * row_bytes) : nullptr;

    const int lds_row0 = lane16 * 4;
    const int swz_shift = (lane16 >> 1) & 3;

    Float8 acc_g[NPanels]{};
    Float8 acc_u[NPanels]{};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    constexpr int kTotalSlots = KBlocks * BN * 4;
    for (int block = 0; block < blocks; block += KBlocks) {
        const int k_base = block << 5;
        #pragma unroll
        for (int idx = tid; idx < kTotalSlots; idx += kThreads) {
            const int u4 = idx & 3;
            const int tok_kb = idx >> 2;
            const int tok = tok_kb & (BN - 1);
            const int kb = tok_kb / BN;
            const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
            uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
            if (tok < n_valid) {
                load_x8_pack_lds<TwoPass>(
                    x + size_t(n0 + tok) * K + k_base + kb * 32 + u4 * 8,
                    h_u4, l_u4, err_bits, check_status);
            }
            s_xh[kb][swz] = h_u4;
            if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
        }
        __syncthreads();

        auto run_proj = [&](const unsigned char* __restrict__& ptr, Float8 dst[NPanels]) {
            if constexpr (Aligned4) {
                uint4 v0, v1;
                uint32_t v4;
                load_q4_pair_aligned4_gfx11(ptr, lane, v0, v4, v1);
                if (ptr) ptr += 36;
                uint16_t scale0, scale1;
                uint32_t words0[4], words1[4];
                shfl_q4_even_gfx11(v0, v4, lane, scale0, scale1, words0);
                if constexpr (TwoPass) {
                    const float d0 = __half2float(__ushort_as_half(scale0));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                    const float d0_lo = d0 * (1.0f / 256.0f);
                    Half16 q0, q1;
                    unpack_q4_i4_words_gfx11(words0, q0, q1);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_2pass_scaled_gfx11(
                            dst[p], &s_xh[0][lds_row0 + p * 64], &s_xl[0][lds_row0 + p * 64],
                            swz_shift, q0, q1, d0, d0_lo);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    shfl_q4_odd_gfx11(v1, lane, words1);
                    const float d1 = __half2float(__ushort_as_half(scale1));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                    const float d1_lo = d1 * (1.0f / 256.0f);
                    unpack_q4_i4_words_gfx11(words1, q0, q1);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_2pass_scaled_gfx11(
                            dst[p], &s_xh[1][lds_row0 + p * 64], &s_xl[1][lds_row0 + p * 64],
                            swz_shift, q0, q1, d1, d1_lo);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    Half16 w0, w1;
                    unpack_q4_scaled_words_gfx11(scale0, words0, w0, w1, err_bits);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_1pass_gfx11(dst[p], &s_xh[0][lds_row0 + p * 64], swz_shift, w0, w1);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    shfl_q4_odd_gfx11(v1, lane, words1);
                    unpack_q4_scaled_words_gfx11(scale1, words1, w0, w1, err_bits);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_1pass_gfx11(dst[p], &s_xh[1][lds_row0 + p * 64], swz_shift, w0, w1);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            } else {
                uint16_t scale0;
                uint32_t words0[4];
                load_q4_single_gfx11(ptr, lane, scale0, words0);
                if (ptr) ptr += 18;
                if constexpr (TwoPass) {
                    const float d0 = __half2float(__ushort_as_half(scale0));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                    const float d0_lo = d0 * (1.0f / 256.0f);
                    Half16 q0, q1;
                    unpack_q4_i4_words_gfx11(words0, q0, q1);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_2pass_scaled_gfx11(
                            dst[p], &s_xh[0][lds_row0 + p * 64], &s_xl[0][lds_row0 + p * 64],
                            swz_shift, q0, q1, d0, d0_lo);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    Half16 w0, w1;
                    unpack_q4_scaled_words_gfx11(scale0, words0, w0, w1, err_bits);
                    #pragma unroll
                    for (int p = 0; p < NPanels; ++p) {
                        wmma_panel_1pass_gfx11(dst[p], &s_xh[0][lds_row0 + p * 64], swz_shift, w0, w1);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        };

        run_proj(gp, acc_g);
        run_proj(up, acc_u);
        __syncthreads();
    }

    if (wr < M) {
        #pragma unroll
        for (int p = 0; p < NPanels; ++p) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int n = n0 + p * 16 + 2 * g + (lane >> 4);
                if (n < N) {
                    const float v = gelu_tanh_exact(acc_g[p][g]) * acc_u[p][g];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(n) * M + wr] = v;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w_gate; (void)w_up; (void)x; (void)y; (void)M; (void)N; (void)K; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 3. 31B MTP Verify Fused Register-Dequant Q4_0 -> FP16 WMMA (B = 2..8, gfx11)
//    CTA-wide 100% coalesced 144-byte uint4 staging into s_w[BM][9] eliminates
//    strided 16-row L0/L1 cache thrashing AND wave shuffles!
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gemm_gfx11(const unsigned char* __restrict__ w,
                       const float* __restrict__ x,
                       float* __restrict__ y,
                       int M, int K, int B,
                       uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX11
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kTileBlocks = Aligned4 ? 8 : 4;

    __shared__ uint4 s_xh[kTileBlocks][8 * 4];
    __shared__ uint4 s_xl[TwoPass ? kTileBlocks : 1][TwoPass ? (8 * 4) : 1];
    __shared__ uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? 37 : 1];
    __shared__ float s_red[KWaves > 1 ? KWaves : 1][MWaves * 16 * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int m0 = int(blockIdx.x) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ row_base_w = (wr < M) ? (w + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & 7;
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    auto stage_x_tile = [&](int blk0, int nb) {
        const int total_slots = nb * 32;
        for (int idx = tid; idx < total_slots; idx += kThreads) {
            const int u4 = idx & 3;
            const int tok = (idx >> 2) & 7;
            const int kb = idx >> 5;
            const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
            uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
            if (tok < B) {
                load_x8_pack_lds<TwoPass>(
                    x + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                    h_u4, l_u4, err_bits, check_status);
            }
            s_xh[kb][swz] = h_u4;
            if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
        }
    };

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * 9 + kThreads - 1) / kThreads;
        const int num_full_tiles = blocks >> 3;
        const int rem_blocks = blocks & 7;
        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_144b_lds<BM, kThreads>(w, row_bytes, m0, M, cur_tile << 3, s_w, tid);
            stage_x_tile(cur_tile << 3, 8);
            __syncthreads();

            const uint32_t* row_dw = &s_w[local_r][0];
            constexpr int kPairsPerWave = 4 / KWaves;
            const int pair_begin = k_wave * kPairsPerWave;

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                uint4 w_next[kWRegs];
                if (has_next) {
                    load_w_144b_regs<BM, kThreads>(w, row_bytes, m0, M, next_tile << 3, tid, w_next);
                }

                #pragma unroll
                for (int ip = 0; ip < kPairsPerWave; ++ip) {
                    const int pair = pair_begin + ip;
                    const int kb0 = pair * 2;
                    uint16_t scale0, scale1;
                    uint32_t words0[4], words1[4];
                    load_q4_pair_lds_gfx11(row_dw + pair * 9, scale0, scale1, words0, words1);

                    Half16 q0, q1;
                    unpack_q4_i4_words_gfx11(words0, q0, q1);
                    const float d0 = __half2float(__ushort_as_half(scale0));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        acc, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr,
                        swz_shift, q0, q1, d0);

                    unpack_q4_i4_words_gfx11(words1, q0, q1);
                    const float d1 = __half2float(__ushort_as_half(scale1));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        acc, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr,
                        swz_shift, q0, q1, d1);
                    __builtin_amdgcn_sched_barrier(0);
                }

                if (has_next) {
                    __syncthreads();
                    store_w_144b_lds<BM, kThreads>(w_next, s_w, tid);
                    stage_x_tile(next_tile << 3, 8);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }
        if (__builtin_expect(rem_blocks > 0, 0)) {
            if (num_full_tiles > 0) __syncthreads();
            const int blk0 = num_full_tiles << 3;
            stage_x_tile(blk0, rem_blocks);
            __syncthreads();
            const int num_pairs = rem_blocks >> 1;
            for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + pair * 2) * 18) : nullptr;
                uint4 v0, v1;
                uint32_t v4;
                load_q4_pair_aligned4_gfx11(p, lane, v0, v4, v1);
                uint16_t scale0, scale1;
                uint32_t words0[4], words1[4];
                shfl_q4_even_gfx11(v0, v4, lane, scale0, scale1, words0);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(!__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                const int kb0 = pair * 2;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb0][lds_row0],
                    TwoPass ? &s_xl[kb0][lds_row0] : nullptr,
                    swz_shift, q0, q1, d0);
                shfl_q4_odd_gfx11(v1, lane, words1);
                unpack_q4_i4_words_gfx11(words1, q0, q1);
                const float d1 = __half2float(__ushort_as_half(scale1));
                if (__builtin_expect(!__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb0 + 1][lds_row0],
                    TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr,
                    swz_shift, q0, q1, d1);
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kTileBlocks) {
            const int nb = min(kTileBlocks, blocks - blk0);
            stage_x_tile(blk0, nb);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + kb) * 18) : nullptr;
                uint16_t scale0;
                uint32_t words0[4];
                load_q4_single_gfx11(p, lane, scale0, words0);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(!__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr,
                    swz_shift, q0, q1, d0);
            }
            __syncthreads();
        }
    }

    if constexpr (KWaves == 1) {
        if (wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    const float v = acc[g];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int b = 2 * g + (lane >> 4);
            s_red[k_wave][local_r * 8 + b] = acc[g];
        }
        __syncthreads();
        if (k_wave == 0 && wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    float sum = s_red[0][local_r * 8 + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) {
                        sum += s_red[kw][local_r * 8 + b];
                    }
                    if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = sum;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w; (void)x; (void)y; (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 4. 31B MTP Verify Fused QKV (2 or 3 projections) WMMA (B = 2..8, gfx11)
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_qkv_gfx11(QkvDesc31B desc, const float* __restrict__ x,
                      int K, int B, uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX11
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kTileBlocks = Aligned4 ? 8 : 4;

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

    __shared__ uint4 s_xh[kTileBlocks][8 * 4];
    __shared__ uint4 s_xl[TwoPass ? kTileBlocks : 1][TwoPass ? (8 * 4) : 1];
    __shared__ uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? 37 : 1];
    __shared__ float s_red[KWaves > 1 ? KWaves : 1][MWaves * 16 * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int m0 = int(local_tile) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ row_base_w = (wr < M) ? (w + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & 7;
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    auto stage_x_tile = [&](int blk0, int nb) {
        const int total_slots = nb * 32;
        for (int idx = tid; idx < total_slots; idx += kThreads) {
            const int u4 = idx & 3;
            const int tok = (idx >> 2) & 7;
            const int kb = idx >> 5;
            const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
            uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
            if (tok < B) {
                load_x8_pack_lds<TwoPass>(
                    x + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                    h_u4, l_u4, err_bits, check_status);
            }
            s_xh[kb][swz] = h_u4;
            if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
        }
    };

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * 9 + kThreads - 1) / kThreads;
        const int num_full_tiles = blocks >> 3;
        const int rem_blocks = blocks & 7;
        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_144b_lds<BM, kThreads>(w, row_bytes, m0, M, cur_tile << 3, s_w, tid);
            stage_x_tile(cur_tile << 3, 8);
            __syncthreads();

            const uint32_t* row_dw = &s_w[local_r][0];
            constexpr int kPairsPerWave = 4 / KWaves;
            const int pair_begin = k_wave * kPairsPerWave;

            for (int step = 0; step < num_full_tiles; ++step) {
                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                uint4 w_next[kWRegs];
                if (has_next) {
                    load_w_144b_regs<BM, kThreads>(w, row_bytes, m0, M, next_tile << 3, tid, w_next);
                }

                #pragma unroll
                for (int ip = 0; ip < kPairsPerWave; ++ip) {
                    const int pair = pair_begin + ip;
                    const int kb0 = pair * 2;
                    uint16_t scale0, scale1;
                    uint32_t words0[4], words1[4];
                    load_q4_pair_lds_gfx11(row_dw + pair * 9, scale0, scale1, words0, words1);

                    Half16 q0, q1;
                    unpack_q4_i4_words_gfx11(words0, q0, q1);
                    const float d0 = __half2float(__ushort_as_half(scale0));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        acc, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr,
                        swz_shift, q0, q1, d0);

                    unpack_q4_i4_words_gfx11(words1, q0, q1);
                    const float d1 = __half2float(__ushort_as_half(scale1));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        acc, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr,
                        swz_shift, q0, q1, d1);
                    __builtin_amdgcn_sched_barrier(0);
                }

                if (has_next) {
                    __syncthreads();
                    store_w_144b_lds<BM, kThreads>(w_next, s_w, tid);
                    stage_x_tile(next_tile << 3, 8);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }
        if (__builtin_expect(rem_blocks > 0, 0)) {
            if (num_full_tiles > 0) __syncthreads();
            const int blk0 = num_full_tiles << 3;
            stage_x_tile(blk0, rem_blocks);
            __syncthreads();
            const int num_pairs = rem_blocks >> 1;
            for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + pair * 2) * 18) : nullptr;
                uint4 v0, v1;
                uint32_t v4;
                load_q4_pair_aligned4_gfx11(p, lane, v0, v4, v1);
                uint16_t scale0, scale1;
                uint32_t words0[4], words1[4];
                shfl_q4_even_gfx11(v0, v4, lane, scale0, scale1, words0);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(!__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                const int kb0 = pair * 2;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb0][lds_row0],
                    TwoPass ? &s_xl[kb0][lds_row0] : nullptr,
                    swz_shift, q0, q1, d0);
                shfl_q4_odd_gfx11(v1, lane, words1);
                unpack_q4_i4_words_gfx11(words1, q0, q1);
                const float d1 = __half2float(__ushort_as_half(scale1));
                if (__builtin_expect(!__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb0 + 1][lds_row0],
                    TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr,
                    swz_shift, q0, q1, d1);
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kTileBlocks) {
            const int nb = min(kTileBlocks, blocks - blk0);
            stage_x_tile(blk0, nb);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const unsigned char* p = row_base_w ? (row_base_w + size_t(blk0 + kb) * 18) : nullptr;
                uint16_t scale0;
                uint32_t words0[4];
                load_q4_single_gfx11(p, lane, scale0, words0);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(words0, q0, q1);
                const float d0 = __half2float(__ushort_as_half(scale0));
                if (__builtin_expect(!__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc, &s_xh[kb][lds_row0],
                    TwoPass ? &s_xl[kb][lds_row0] : nullptr,
                    swz_shift, q0, q1, d0);
            }
            __syncthreads();
        }
    }

    if constexpr (KWaves == 1) {
        if (wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    const float v = acc[g];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int b = 2 * g + (lane >> 4);
            s_red[k_wave][local_r * 8 + b] = acc[g];
        }
        __syncthreads();
        if (k_wave == 0 && wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    float sum = s_red[0][local_r * 8 + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) {
                        sum += s_red[kw][local_r * 8 + b];
                    }
                    if (__builtin_expect(!__builtin_isfinite(sum), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = sum;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)desc; (void)x; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

// ============================================================================
// 5. 31B MTP Verify Fused Gate + Up + tanh-GeGLU WMMA (B = 2..8, gfx11)
//    CTA-wide coalesced 144B staging for BOTH W_gate and W_up!
// ============================================================================
template <bool TwoPass, int MWaves, int KWaves, bool Aligned4>
__global__ __launch_bounds__(MWaves * KWaves * 32)
void verify_gate_up_gelu_gfx11(const unsigned char* __restrict__ w_gate,
                               const unsigned char* __restrict__ w_up,
                               const float* __restrict__ x,
                               float* __restrict__ y,
                               int M, int K, int B,
                               uint32_t* __restrict__ status) {
#if G4_DEVICE_WMMA_GFX11
    constexpr int kThreads = MWaves * KWaves * 32;
    constexpr int BM = MWaves * 16;
    constexpr int kTileBlocks = Aligned4 ? 8 : 4;

    __shared__ uint4 s_xh[kTileBlocks][8 * 4];
    __shared__ uint4 s_xl[TwoPass ? kTileBlocks : 1][TwoPass ? (8 * 4) : 1];
    // Share ONE bank-conflict-free s_w[BM][37] buffer sequentially between W_gate and W_up
    // to preserve 2x higher CTA occupancy (13.5 KiB vs 26 KiB LDS)!
    __shared__ uint32_t s_w[Aligned4 ? BM : 1][Aligned4 ? 37 : 1];
    __shared__ float s_red_g[KWaves > 1 ? KWaves : 1][MWaves * 16 * 8];
    __shared__ float s_red_u[KWaves > 1 ? KWaves : 1][MWaves * 16 * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int m_wave = wave / KWaves;
    const int k_wave = wave % KWaves;
    const int lane16 = lane & 15;
    const int m0 = int(blockIdx.x) * BM;
    const int local_r = m_wave * 16 + lane16;
    const int wr = m0 + local_r;

    const int blocks = K >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* __restrict__ gp_base = (wr < M) ? (w_gate + size_t(wr) * row_bytes) : nullptr;
    const unsigned char* __restrict__ up_base = (wr < M) ? (w_up + size_t(wr) * row_bytes) : nullptr;

    const int tok_safe = lane & 7;
    const int lds_row0 = tok_safe * 4;
    const int swz_shift = (tok_safe >> 1) & 3;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t err_bits = 0u;
    const bool check_status = (status != nullptr);

    auto stage_x_tile = [&](int blk0, int nb) {
        const int total_slots = nb * 32;
        for (int idx = tid; idx < total_slots; idx += kThreads) {
            const int u4 = idx & 3;
            const int tok = (idx >> 2) & 7;
            const int kb = idx >> 5;
            const int swz = tok * 4 + ((u4 + (tok >> 1)) & 3);
            uint4 h_u4{0u, 0u, 0u, 0u}, l_u4{0u, 0u, 0u, 0u};
            if (tok < B) {
                load_x8_pack_lds<TwoPass>(
                    x + size_t(tok) * K + (blk0 + kb) * 32 + u4 * 8,
                    h_u4, l_u4, err_bits, check_status);
            }
            s_xh[kb][swz] = h_u4;
            if constexpr (TwoPass) s_xl[kb][swz] = l_u4;
        }
    };

    if constexpr (Aligned4) {
        constexpr int kWRegs = (BM * 9 + kThreads - 1) / kThreads;
        const int num_full_tiles = blocks >> 3;
        const int rem_blocks = blocks & 7;
        if (num_full_tiles > 0) {
            const int tile_shift = int(blockIdx.x) % num_full_tiles;
            int cur_tile = tile_shift;
            stage_w_144b_lds<BM, kThreads>(w_gate, row_bytes, m0, M, cur_tile << 3, s_w, tid);
            stage_x_tile(cur_tile << 3, 8);
            __syncthreads();

            const uint32_t* row_dw = &s_w[local_r][0];
            constexpr int kPairsPerWave = 4 / KWaves;
            const int pair_begin = k_wave * kPairsPerWave;

            auto run_staged = [&](float dst[4]) {
                #pragma unroll
                for (int ip = 0; ip < kPairsPerWave; ++ip) {
                    const int pair = pair_begin + ip;
                    const int kb0 = pair * 2;
                    uint16_t scale0, scale1;
                    uint32_t words0[4], words1[4];
                    load_q4_pair_lds_gfx11(row_dw + pair * 9, scale0, scale1, words0, words1);

                    Half16 q0, q1;
                    unpack_q4_i4_words_gfx11(words0, q0, q1);
                    const float d0 = __half2float(__ushort_as_half(scale0));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d0), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        dst, &s_xh[kb0][lds_row0],
                        TwoPass ? &s_xl[kb0][lds_row0] : nullptr,
                        swz_shift, q0, q1, d0);

                    unpack_q4_i4_words_gfx11(words1, q0, q1);
                    const float d1 = __half2float(__ushort_as_half(scale1));
                    if (__builtin_expect(check_status && !__builtin_isfinite(d1), 0)) err_bits |= kStatusNonFinite;
                    wmma_verify_b8_gfx11<TwoPass>(
                        dst, &s_xh[kb0 + 1][lds_row0],
                        TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr,
                        swz_shift, q0, q1, d1);
                    __builtin_amdgcn_sched_barrier(0);
                }
            };

            for (int step = 0; step < num_full_tiles; ++step) {
                uint4 w_up_regs[kWRegs];
                load_w_144b_regs<BM, kThreads>(w_up, row_bytes, m0, M, cur_tile << 3, tid, w_up_regs);
                run_staged(acc_g);
                __syncthreads();
                store_w_144b_lds<BM, kThreads>(w_up_regs, s_w, tid);
                __syncthreads();

                const bool has_next = (step + 1 < num_full_tiles);
                int next_tile = cur_tile + 1;
                if (next_tile == num_full_tiles) next_tile = 0;
                uint4 w_gate_next[kWRegs];
                if (has_next) {
                    load_w_144b_regs<BM, kThreads>(w_gate, row_bytes, m0, M, next_tile << 3, tid, w_gate_next);
                }
                run_staged(acc_u);
                if (has_next) {
                    __syncthreads();
                    store_w_144b_lds<BM, kThreads>(w_gate_next, s_w, tid);
                    stage_x_tile(next_tile << 3, 8);
                    __syncthreads();
                    cur_tile = next_tile;
                }
            }
        }
        if (__builtin_expect(rem_blocks > 0, 0)) {
            if (num_full_tiles > 0) __syncthreads();
            const int blk0 = num_full_tiles << 3;
            stage_x_tile(blk0, rem_blocks);
            __syncthreads();
            const int num_pairs = rem_blocks >> 1;
            for (int pair = k_wave; pair < num_pairs; pair += KWaves) {
                const size_t byte_off = size_t(blk0 + pair * 2) * 18;
                uint4 gv0, gv1, uv0, uv1;
                uint32_t gv4, uv4;
                load_q4_pair_aligned4_gfx11(gp_base ? (gp_base + byte_off) : nullptr, lane, gv0, gv4, gv1);
                load_q4_pair_aligned4_gfx11(up_base ? (up_base + byte_off) : nullptr, lane, uv0, uv4, uv1);
                uint16_t gs0, gs1, us0, us1;
                uint32_t gw0[4], uw0[4], gw1[4], uw1[4];
                shfl_q4_even_gfx11(gv0, gv4, lane, gs0, gs1, gw0);
                shfl_q4_even_gfx11(uv0, uv4, lane, us0, us1, uw0);
                const int kb0 = pair * 2;
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(gw0, q0, q1);
                wmma_verify_b8_gfx11<TwoPass>(acc_g, &s_xh[kb0][lds_row0], TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, q0, q1, __half2float(__ushort_as_half(gs0)));
                unpack_q4_i4_words_gfx11(uw0, q0, q1);
                wmma_verify_b8_gfx11<TwoPass>(acc_u, &s_xh[kb0][lds_row0], TwoPass ? &s_xl[kb0][lds_row0] : nullptr, swz_shift, q0, q1, __half2float(__ushort_as_half(us0)));
                shfl_q4_odd_gfx11(gv1, lane, gw1);
                shfl_q4_odd_gfx11(uv1, lane, uw1);
                unpack_q4_i4_words_gfx11(gw1, q0, q1);
                wmma_verify_b8_gfx11<TwoPass>(acc_g, &s_xh[kb0 + 1][lds_row0], TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, q0, q1, __half2float(__ushort_as_half(gs1)));
                unpack_q4_i4_words_gfx11(uw1, q0, q1);
                wmma_verify_b8_gfx11<TwoPass>(acc_u, &s_xh[kb0 + 1][lds_row0], TwoPass ? &s_xl[kb0 + 1][lds_row0] : nullptr, swz_shift, q0, q1, __half2float(__ushort_as_half(us1)));
            }
        }
    } else {
        for (int blk0 = 0; blk0 < blocks; blk0 += kTileBlocks) {
            const int nb = min(kTileBlocks, blocks - blk0);
            stage_x_tile(blk0, nb);
            __syncthreads();
            for (int kb = k_wave; kb < nb; kb += KWaves) {
                const size_t byte_off = size_t(blk0 + kb) * 18;
                uint16_t gs, us;
                uint32_t gw[4], uw[4];
                load_q4_single_gfx11(gp_base ? (gp_base + byte_off) : nullptr, lane, gs, gw);
                load_q4_single_gfx11(up_base ? (up_base + byte_off) : nullptr, lane, us, uw);
                Half16 q0, q1;
                unpack_q4_i4_words_gfx11(gw, q0, q1);
                const float dg = __half2float(__ushort_as_half(gs));
                if (__builtin_expect(!__builtin_isfinite(dg), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc_g, &s_xh[kb][lds_row0], TwoPass ? &s_xl[kb][lds_row0] : nullptr,
                    swz_shift, q0, q1, dg);
                unpack_q4_i4_words_gfx11(uw, q0, q1);
                const float du = __half2float(__ushort_as_half(us));
                if (__builtin_expect(!__builtin_isfinite(du), 0)) err_bits |= kStatusNonFinite;
                wmma_verify_b8_gfx11<TwoPass>(
                    acc_u, &s_xh[kb][lds_row0], TwoPass ? &s_xl[kb][lds_row0] : nullptr,
                    swz_shift, q0, q1, du);
            }
            __syncthreads();
        }
    }

    if constexpr (KWaves == 1) {
        if (wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    const float v = gelu_tanh_exact(acc_g[g]) * acc_u[g];
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int b = 2 * g + (lane >> 4);
            s_red_g[k_wave][local_r * 8 + b] = acc_g[g];
            s_red_u[k_wave][local_r * 8 + b] = acc_u[g];
        }
        __syncthreads();
        if (k_wave == 0 && wr < M) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int b = 2 * g + (lane >> 4);
                if (b < B) {
                    float sg = s_red_g[0][local_r * 8 + b];
                    float su = s_red_u[0][local_r * 8 + b];
                    #pragma unroll
                    for (int kw = 1; kw < KWaves; ++kw) {
                        sg += s_red_g[kw][local_r * 8 + b];
                        su += s_red_u[kw][local_r * 8 + b];
                    }
                    const float v = gelu_tanh_exact(sg) * su;
                    if (__builtin_expect(!__builtin_isfinite(v), 0)) err_bits |= kStatusNonFinite;
                    y[size_t(b) * M + wr] = v;
                }
            }
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_status(err_bits, status);
#else
    (void)w_gate; (void)w_up; (void)x; (void)y; (void)M; (void)K; (void)B; (void)status;
    __builtin_trap();
#endif
}

} // namespace g4::gpu::m31b::arch_gfx11
