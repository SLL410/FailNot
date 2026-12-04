// Tier 1 universal multi-quant GPU dequantization (-> FP16), K/M-tiled
// dequantization for QuantBlas, and indexed embedding lookup (-> FP32)
// across all 21 standard GGML types.
//
// Quantization math verified against vendor/llama.cpp/ggml/src/ggml-quants.c
// at commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License).

#include "g4/quant/dequant_fp16.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx11/dot_ops.hpp"
#include "arch/gfx12/dot_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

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

__device__ __forceinline__ uint32_t load_u32_unaligned(const void* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const void* p) {
    uint16_t v;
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

// Exact GGML_E8M0_TO_FP32_HALF (0.5 * 2^(e - 127))
__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

// 4-SGPR zero-LDS 16-entry int8 LUT lookup using v_perm_b32 (RDNA3/RDNA4).
// Returns int2{even_nibbles_4bytes, odd_nibbles_4bytes}.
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

template <typename OutT>
__device__ __forceinline__ OutT store_cast(float v, float scale);

template <>
__device__ __forceinline__ __half store_cast<__half>(float v, float /*scale*/) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float store_cast<float>(float v, float scale) {
    return v * scale;
}

template <bool Indexed>
__device__ __forceinline__ int resolve_src_row(int out_row, int row_start,
                                               const uint32_t* ids, int total_rows) {
    if constexpr (Indexed) {
        const uint32_t id = ids[out_row];
        return (id < static_cast<uint32_t>(total_rows)) ? static_cast<int>(id) : -1;
    } else {
        return row_start + out_row;
    }
}

// ============================================================================
// 1. Dense scalar formats: F32, F16, BF16
// ============================================================================

template <typename OutT, bool Indexed, int Mode>
__global__ __launch_bounds__(256)
void k_dequant_dense(const uint8_t* __restrict__ src,
                     OutT* __restrict__ dst,
                     const uint32_t* __restrict__ ids,
                     int total_rows, int src_cols,
                     int row_start, int row_count,
                     int col_start, int col_count,
                     float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= col_count) return;

    OutT* out_ptr = dst + static_cast<size_t>(out_row) * col_count + c;
    if (src_row < 0) {
        *out_ptr = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const size_t src_idx = static_cast<size_t>(src_row) * src_cols + (col_start + c);
    if constexpr (Mode == 0) { // F32
        const float v = reinterpret_cast<const float*>(src)[src_idx];
        *out_ptr = store_cast<OutT>(v, scale);
    } else if constexpr (Mode == 1) { // F16
        const uint16_t bits = reinterpret_cast<const uint16_t*>(src)[src_idx];
        if constexpr (sizeof(OutT) == 2) {
            __half_raw raw;
            raw.x = bits;
            *out_ptr = static_cast<__half>(raw);
        } else {
            *out_ptr = store_cast<OutT>(fp16_bits_to_f32(bits), scale);
        }
    } else { // BF16
        const uint16_t bits = reinterpret_cast<const uint16_t*>(src)[src_idx];
        *out_ptr = store_cast<OutT>(bf16_bits_to_f32(bits), scale);
    }
}

// ============================================================================
// 2. Block-32 formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4
//    Each CTA (256 threads) processes 8 blocks (32 threads/block or 16 threads/block).
//    Here: 16 threads per 32-element block -> 16 blocks per CTA (256 threads).
// ============================================================================

template <typename OutT, bool Indexed, int Kind>
__global__ __launch_bounds__(256)
void k_dequant_blk32(const uint8_t* __restrict__ src,
                     OutT* __restrict__ dst,
                     const uint32_t* __restrict__ ids,
                     int total_rows, size_t row_stride_bytes,
                     int row_start, int row_count,
                     int blk_start, int blk_count,
                     float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 16 + (static_cast<int>(threadIdx.x) >> 4);
    const int j = static_cast<int>(threadIdx.x) & 15;
    if (blk_in_tile >= blk_count) return;

    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 32)
                        + static_cast<size_t>(blk_in_tile) * 32;
    if (src_row < 0) {
        out_blk[j] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[j + 16] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const int blk_idx = blk_start + blk_in_tile;
    const uint8_t* row_ptr = src + static_cast<size_t>(src_row) * row_stride_bytes;

    if constexpr (Kind == 0) { // Q4_0 (18B)
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 18;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const uint8_t q = bp[2 + j];
        const int x0 = static_cast<int>(q & 0x0Fu) - 8;
        const int x1 = static_cast<int>(q >> 4) - 8;
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(x0), scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(x1), scale);
    } else if constexpr (Kind == 1) { // Q4_1 (20B)
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 20;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const float m = fp16_bits_to_f32(load_u16_unaligned(bp + 2));
        const uint8_t q = bp[4 + j];
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(q & 0x0Fu) + m, scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(q >> 4) + m, scale);
    } else if constexpr (Kind == 2) { // Q5_0 (22B)
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 22;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const uint32_t qh = load_u32_unaligned(bp + 2);
        const uint8_t q = bp[6 + j];
        const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
        const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
        const int x0 = static_cast<int>((q & 0x0Fu) | xh0) - 16;
        const int x1 = static_cast<int>((q >> 4)    | xh1) - 16;
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(x0), scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(x1), scale);
    } else if constexpr (Kind == 3) { // Q5_1 (24B)
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 24;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const float m = fp16_bits_to_f32(load_u16_unaligned(bp + 2));
        const uint32_t qh = load_u32_unaligned(bp + 4);
        const uint8_t q = bp[8 + j];
        const uint32_t xh0 = ((qh >> j) << 4) & 0x10u;
        const uint32_t xh1 = (qh >> (j + 12)) & 0x10u;
        const int x0 = static_cast<int>((q & 0x0Fu) | xh0);
        const int x1 = static_cast<int>((q >> 4)    | xh1);
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(x0) + m, scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(x1) + m, scale);
    } else if constexpr (Kind == 4) { // Q8_0 (34B)
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 34;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const int8_t q0 = static_cast<int8_t>(bp[2 + j]);
        const int8_t q1 = static_cast<int8_t>(bp[2 + j + 16]);
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(q0), scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(q1), scale);
    } else if constexpr (Kind == 5) { // IQ4_NL (18B) - zero-LDS v_perm_b32
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 18;
        const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
        const uint32_t q = bp[2 + j];
        const int2 v = lut16_perm_pair(q, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
        const int8_t x0 = static_cast<int8_t>(v.x & 0xFF);
        const int8_t x1 = static_cast<int8_t>(v.y & 0xFF);
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(x0), scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(x1), scale);
    } else { // MXFP4 (17B) - zero-LDS v_perm_b32
        const uint8_t* bp = row_ptr + static_cast<size_t>(blk_idx) * 17;
        const float d = e8m0_to_fp32_half(bp[0]);
        const uint32_t q = bp[1 + j];
        const int2 v = lut16_perm_pair(q, kMxfp4Perm0, kMxfp4Perm1, kMxfp4Perm2, kMxfp4Perm3);
        const int8_t x0 = static_cast<int8_t>(v.x & 0xFF);
        const int8_t x1 = static_cast<int8_t>(v.y & 0xFF);
        out_blk[j]      = store_cast<OutT>(d * static_cast<float>(x0), scale);
        out_blk[j + 16] = store_cast<OutT>(d * static_cast<float>(x1), scale);
    }
}

// ============================================================================
// 3. Super-block (256-elem) K-quants: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS
//    Each CTA (256 threads) processes 4 super-blocks (64 threads/super-block,
//    each thread emits 4 elements).
// ============================================================================

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_q2_K(const uint8_t* __restrict__ src,
                    OutT* __restrict__ dst,
                    const uint32_t* __restrict__ ids,
                    int total_rows, size_t row_stride_bytes,
                    int row_start, int row_count,
                    int blk_start, int blk_count,
                    float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int tid = static_cast<int>(threadIdx.x) & 63; // 0..63
    if (blk_in_tile >= blk_count) return;

    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256;
    const int n_half = tid >> 5;   // 0..1
    const int l32 = tid & 31;      // 0..31
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out_blk[128 * n_half + 32 * j + l32] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const auto* blk = reinterpret_cast<const BlockQ2_K*>(
        src + static_cast<size_t>(src_row) * row_stride_bytes + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockQ2_K));
    const float d = fp16_bits_to_f32(blk->d);
    const float dmin = fp16_bits_to_f32(blk->dmin);
    const uint8_t q = blk->qs[32 * n_half + l32];
    const int sub_hi = l32 >> 4; // 0 or 1

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t sc = blk->scales[8 * n_half + 2 * j + sub_hi];
        const float dl = d * static_cast<float>(sc & 0x0Fu);
        const float ml = dmin * static_cast<float>(sc >> 4);
        const int qv = (q >> (2 * j)) & 3;
        out_blk[128 * n_half + 32 * j + l32] = store_cast<OutT>(dl * static_cast<float>(qv) - ml, scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_q3_K(const uint8_t* __restrict__ src,
                    OutT* __restrict__ dst,
                    const uint32_t* __restrict__ ids,
                    int total_rows, size_t row_stride_bytes,
                    int row_start, int row_count,
                    int blk_start, int blk_count,
                    float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int tid = static_cast<int>(threadIdx.x) & 63;
    if (blk_in_tile >= blk_count) return;

    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256;
    const int n_half = tid >> 5;
    const int l32 = tid & 31;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out_blk[128 * n_half + 32 * j + l32] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockQ3_K);
    const uint8_t* hmask = bp;
    const uint8_t* qs = bp + 32;
    const uint8_t* sc_raw = bp + 96;
    const float d_all = fp16_bits_to_f32(load_u16_unaligned(bp + 108));

    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = load_u32_unaligned(sc_raw + 0);
    aux[1] = load_u32_unaligned(sc_raw + 4);
    const uint32_t tmp = load_u32_unaligned(sc_raw + 8);
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    const uint8_t q = qs[32 * n_half + l32];
    const uint8_t hm = hmask[l32];
    const int sub_hi = l32 >> 4;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int is = 8 * n_half + 2 * j + sub_hi;
        const float dl = d_all * static_cast<float>(scales[is] - 32);
        const uint8_t m = static_cast<uint8_t>(1u << (4 * n_half + j));
        const int qv = static_cast<int>((q >> (2 * j)) & 3u) - ((hm & m) ? 0 : 4);
        out_blk[128 * n_half + 32 * j + l32] = store_cast<OutT>(dl * static_cast<float>(qv), scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_q4_K(const uint8_t* __restrict__ src,
                    OutT* __restrict__ dst,
                    const uint32_t* __restrict__ ids,
                    int total_rows, size_t row_stride_bytes,
                    int row_start, int row_count,
                    int blk_start, int blk_count,
                    float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    // 128 threads per super-block (2 super-blocks per 256-thread CTA): each thread outputs 2 elements.
    const int blk_in_tile = static_cast<int>(blockIdx.x) * 2 + (static_cast<int>(threadIdx.x) >> 7);
    const int tid = static_cast<int>(threadIdx.x) & 127;
    if (blk_in_tile >= blk_count) return;

    const int g = tid >> 5;   // 0..3 (each g covers 64 elems = 32 bytes)
    const int l = tid & 31;   // 0..31
    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256;
    if (src_row < 0) {
        out_blk[64 * g + l]      = store_cast<OutT>(0.0f, 1.0f);
        out_blk[64 * g + 32 + l] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockQ4_K);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const float dmin = fp16_bits_to_f32(load_u16_unaligned(bp + 2));
    const uint8_t* scales = bp + 4;
    const uint8_t q = bp[16 + 32 * g + l];

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_dev(2 * g + 0, scales, sc0, m0);
    get_scale_min_k4_dev(2 * g + 1, scales, sc1, m1);

    out_blk[64 * g + l]      = store_cast<OutT>(d * sc0 * static_cast<float>(q & 0x0Fu) - dmin * m0, scale);
    out_blk[64 * g + 32 + l] = store_cast<OutT>(d * sc1 * static_cast<float>(q >> 4)    - dmin * m1, scale);
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_q5_K(const uint8_t* __restrict__ src,
                    OutT* __restrict__ dst,
                    const uint32_t* __restrict__ ids,
                    int total_rows, size_t row_stride_bytes,
                    int row_start, int row_count,
                    int blk_start, int blk_count,
                    float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 2 + (static_cast<int>(threadIdx.x) >> 7);
    const int tid = static_cast<int>(threadIdx.x) & 127;
    if (blk_in_tile >= blk_count) return;

    const int g = tid >> 5;
    const int l = tid & 31;
    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256;
    if (src_row < 0) {
        out_blk[64 * g + l]      = store_cast<OutT>(0.0f, 1.0f);
        out_blk[64 * g + 32 + l] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockQ5_K);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const float dmin = fp16_bits_to_f32(load_u16_unaligned(bp + 2));
    const uint8_t* scales = bp + 4;
    const uint8_t qh = bp[16 + l];
    const uint8_t ql = bp[48 + 32 * g + l];

    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4_dev(2 * g + 0, scales, sc0, m0);
    get_scale_min_k4_dev(2 * g + 1, scales, sc1, m1);

    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * g));
    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * g));
    const int v0 = static_cast<int>(ql & 0x0Fu) + ((qh & u1) ? 16 : 0);
    const int v1 = static_cast<int>(ql >> 4)    + ((qh & u2) ? 16 : 0);

    out_blk[64 * g + l]      = store_cast<OutT>(d * sc0 * static_cast<float>(v0) - dmin * m0, scale);
    out_blk[64 * g + 32 + l] = store_cast<OutT>(d * sc1 * static_cast<float>(v1) - dmin * m1, scale);
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_q6_K(const uint8_t* __restrict__ src,
                    OutT* __restrict__ dst,
                    const uint32_t* __restrict__ ids,
                    int total_rows, size_t row_stride_bytes,
                    int row_start, int row_count,
                    int blk_start, int blk_count,
                    float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    // 64 threads per super-block -> 4 super-blocks per CTA; each thread writes 4 elements.
    const int blk_in_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int tid = static_cast<int>(threadIdx.x) & 63;
    if (blk_in_tile >= blk_count) return;

    const int n_half = tid >> 5;
    const int l = tid & 31;
    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256 + 128 * n_half;
    if (src_row < 0) {
        out_blk[l +  0] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 32] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 64] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 96] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockQ6_K);
    const uint8_t* ql = bp + 64 * n_half;
    const uint8_t* qh = bp + 128 + 32 * n_half;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n_half);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp + 208));

    const int is = l >> 4;
    const uint8_t ql0 = ql[l];
    const uint8_t ql1 = ql[l + 32];
    const uint8_t qhv = qh[l];

    const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
    const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
    const int q3 = static_cast<int>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
    const int q4 = static_cast<int>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

    out_blk[l +  0] = store_cast<OutT>(d * sc[is + 0] * static_cast<float>(q1), scale);
    out_blk[l + 32] = store_cast<OutT>(d * sc[is + 2] * static_cast<float>(q2), scale);
    out_blk[l + 64] = store_cast<OutT>(d * sc[is + 4] * static_cast<float>(q3), scale);
    out_blk[l + 96] = store_cast<OutT>(d * sc[is + 6] * static_cast<float>(q4), scale);
}

// ============================================================================
// 3B. Aligned SoA Dequantizers for Q8_0 and Q6_K (Row-Local & Planar)
// ============================================================================

template <typename OutT, bool Indexed, bool RowLocal>
__global__ __launch_bounds__(256)
void k_dequant_q8_0_soa(const uint8_t* __restrict__ src,
                        OutT* __restrict__ dst,
                        const uint32_t* __restrict__ ids,
                        int total_rows, int total_cols,
                        size_t row_stride_bytes,
                        int row_start, int row_count,
                        int blk_start, int blk_count,
                        float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    // 8 threads per 32-element block -> 32 blocks per 256-thread CTA; each thread emits 4 elements
    // (100% coalesced 32-bit int8 reads and contiguous 4-element writes).
    const int blk_in_tile = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int j4 = static_cast<int>(threadIdx.x) & 7; // 0..7 -> elements [4*j4 .. 4*j4+3]
    if (blk_in_tile >= blk_count) return;

    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 32u)
                        + static_cast<size_t>(blk_in_tile) * 32u;
    if (src_row < 0) {
        out_blk[j4 * 4 + 0] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[j4 * 4 + 1] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[j4 * 4 + 2] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[j4 * 4 + 3] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const int blk_idx = blk_start + blk_in_tile;
    const int num_blk32 = total_cols >> 5;
    uint32_t q4_word = 0u;
    uint16_t d_bits  = 0u;
    if constexpr (RowLocal) {
        const uint8_t* row_ptr = src + static_cast<size_t>(src_row) * row_stride_bytes;
        q4_word = reinterpret_cast<const uint32_t*>(row_ptr)[static_cast<size_t>(blk_idx) * 8u + static_cast<size_t>(j4)];
        d_bits  = reinterpret_cast<const uint16_t*>(row_ptr + static_cast<size_t>(total_cols))[blk_idx];
    } else {
        const size_t total_blk32 = static_cast<size_t>(total_rows) * static_cast<size_t>(num_blk32);
        const size_t blk_abs = static_cast<size_t>(src_row) * static_cast<size_t>(num_blk32) + static_cast<size_t>(blk_idx);
        q4_word = reinterpret_cast<const uint32_t*>(src)[blk_abs * 8u + static_cast<size_t>(j4)];
        d_bits  = reinterpret_cast<const uint16_t*>(src + total_blk32 * 32u)[blk_abs];
    }

    const float d = fp16_bits_to_f32(d_bits);
    const int8_t q0 = static_cast<int8_t>(q4_word & 0xFFu);
    const int8_t q1 = static_cast<int8_t>((q4_word >> 8) & 0xFFu);
    const int8_t q2 = static_cast<int8_t>((q4_word >> 16) & 0xFFu);
    const int8_t q3 = static_cast<int8_t>(q4_word >> 24);
    out_blk[j4 * 4 + 0] = store_cast<OutT>(d * static_cast<float>(q0), scale);
    out_blk[j4 * 4 + 1] = store_cast<OutT>(d * static_cast<float>(q1), scale);
    out_blk[j4 * 4 + 2] = store_cast<OutT>(d * static_cast<float>(q2), scale);
    out_blk[j4 * 4 + 3] = store_cast<OutT>(d * static_cast<float>(q3), scale);
}

template <typename OutT, bool Indexed, bool RowLocal>
__global__ __launch_bounds__(256)
void k_dequant_q6_K_soa(const uint8_t* __restrict__ src,
                        OutT* __restrict__ dst,
                        const uint32_t* __restrict__ ids,
                        int total_rows, int total_cols,
                        size_t row_stride_bytes,
                        int row_start, int row_count,
                        int blk_start, int blk_count,
                        float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 6);
    const int tid = static_cast<int>(threadIdx.x) & 63;
    if (blk_in_tile >= blk_count) return;

    const int n_half = tid >> 5;
    const int l = tid & 31;
    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256u)
                        + static_cast<size_t>(blk_in_tile) * 256u + 128 * n_half;
    if (src_row < 0) {
        out_blk[l +  0] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 32] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 64] = store_cast<OutT>(0.0f, 1.0f);
        out_blk[l + 96] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const size_t num_sb = static_cast<size_t>(total_cols >> 8);
    const size_t sb = static_cast<size_t>(blk_start + blk_in_tile);
    const uint8_t* ql = nullptr;
    const uint8_t* qh = nullptr;
    const int8_t*  sc = nullptr;
    uint16_t d_bits = 0u;
    if constexpr (RowLocal) {
        const uint8_t* rp = src + static_cast<size_t>(src_row) * row_stride_bytes;
        ql = rp + sb * 128u + 64 * n_half;
        qh = rp + num_sb * 128u + sb * 64u + 32 * n_half;
        sc = reinterpret_cast<const int8_t*>(rp + num_sb * 192u + sb * 16u + 8 * n_half);
        d_bits = reinterpret_cast<const uint16_t*>(rp + num_sb * 208u)[sb];
    } else {
        const size_t total_sb = static_cast<size_t>(total_rows) * num_sb;
        const size_t sb_abs = static_cast<size_t>(src_row) * num_sb + sb;
        ql = src + sb_abs * 128u + 64 * n_half;
        qh = src + total_sb * 128u + sb_abs * 64u + 32 * n_half;
        sc = reinterpret_cast<const int8_t*>(src + total_sb * 192u + sb_abs * 16u + 8 * n_half);
        d_bits = reinterpret_cast<const uint16_t*>(src + total_sb * 208u)[sb_abs];
    }

    const float d = fp16_bits_to_f32(d_bits);
    const int is = l >> 4;
    const uint8_t ql0 = ql[l];
    const uint8_t ql1 = ql[l + 32];
    const uint8_t qhv = qh[l];

    const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
    const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
    const int q3 = static_cast<int>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
    const int q4 = static_cast<int>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

    out_blk[l +  0] = store_cast<OutT>(d * sc[is + 0] * static_cast<float>(q1), scale);
    out_blk[l + 32] = store_cast<OutT>(d * sc[is + 2] * static_cast<float>(q2), scale);
    out_blk[l + 64] = store_cast<OutT>(d * sc[is + 4] * static_cast<float>(q3), scale);
    out_blk[l + 96] = store_cast<OutT>(d * sc[is + 6] * static_cast<float>(q4), scale);
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq4_xs(const uint8_t* __restrict__ src,
                      OutT* __restrict__ dst,
                      const uint32_t* __restrict__ ids,
                      int total_rows, size_t row_stride_bytes,
                      int row_start, int row_count,
                      int blk_start, int blk_count,
                      float scale) {
    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    // 128 threads per super-block -> 2 super-blocks per CTA; each thread writes 2 elements.
    const int blk_in_tile = static_cast<int>(blockIdx.x) * 2 + (static_cast<int>(threadIdx.x) >> 7);
    const int tid = static_cast<int>(threadIdx.x) & 127;
    if (blk_in_tile >= blk_count) return;

    const int ib = tid >> 4; // 0..7
    const int j  = tid & 15; // 0..15
    OutT* out_blk = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                        + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib;
    if (src_row < 0) {
        out_blk[j]      = store_cast<OutT>(0.0f, 1.0f);
        out_blk[j + 16] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ4_XS);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint16_t scales_h = load_u16_unaligned(bp + 2);
    const uint8_t* scales_l = bp + 4;
    const uint8_t q = bp[8 + 16 * ib + j];

    const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                    (((scales_h >> (2 * ib)) & 3u) << 4));
    const float dl = d * static_cast<float>(ls - 32);
    const int2 v = lut16_perm_pair(q, kIq4nlPerm0, kIq4nlPerm1, kIq4nlPerm2, kIq4nlPerm3);
    const int8_t x0 = static_cast<int8_t>(v.x & 0xFF);
    const int8_t x1 = static_cast<int8_t>(v.y & 0xFF);

    out_blk[j]      = store_cast<OutT>(dl * static_cast<float>(x0), scale);
    out_blk[j + 16] = store_cast<OutT>(dl * static_cast<float>(x1), scale);
}

// ============================================================================
// 4. Super-block (256-elem) IQ2/IQ3 formats with CTA-prologue LDS LUT preload:
//    IQ2_XXS (2 KiB), IQ2_XS (4 KiB), IQ2_S (8 KiB), IQ3_XXS (1 KiB), IQ3_S (2 KiB)
//    32 threads per super-block -> 8 super-blocks per 256-thread CTA;
//    each thread handles 1 group of 8 elements (ib32 = tid >> 2, l = tid & 3).
// ============================================================================

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq2_xxs(const uint8_t* __restrict__ src,
                       OutT* __restrict__ dst,
                       const uint32_t* __restrict__ ids,
                       const uint64_t* __restrict__ grid_global,
                       int total_rows, size_t row_stride_bytes,
                       int row_start, int row_count,
                       int blk_start, int blk_count,
                       float scale) {
    alignas(16) __shared__ uint64_t grid_lds[kIq2xxsGridSize];
    load_lut_to_lds<uint64_t, kIq2xxsGridSize>(grid_lds, grid_global);

    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int tid = static_cast<int>(threadIdx.x) & 31; // 0..31 -> 8 elements each
    if (blk_in_tile >= blk_count) return;

    const int ib32 = tid >> 2; // 0..7
    const int l = tid & 3;     // 0..3
    OutT* out8 = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                     + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib32 + 8 * l;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ2_XXS);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint32_t aux0 = load_u32_unaligned(bp + 2 + 8 * ib32);
    const uint32_t aux1 = load_u32_unaligned(bp + 2 + 8 * ib32 + 4);
    const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;

    const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
    const uint64_t g64 = grid_lds[idx];
    const uint32_t s8 = unpack_ksigns_7bit(aux1 >> (7 * l));

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
        const float val = ((s8 >> j) & 1u) ? (-db * mag) : (db * mag);
        out8[j] = store_cast<OutT>(val, scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq2_xs(const uint8_t* __restrict__ src,
                      OutT* __restrict__ dst,
                      const uint32_t* __restrict__ ids,
                      const uint64_t* __restrict__ grid_global,
                      int total_rows, size_t row_stride_bytes,
                      int row_start, int row_count,
                      int blk_start, int blk_count,
                      float scale) {
    alignas(16) __shared__ uint64_t grid_lds[kIq2xsGridSize];
    load_lut_to_lds<uint64_t, kIq2xsGridSize>(grid_lds, grid_global);

    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int tid = static_cast<int>(threadIdx.x) & 31;
    if (blk_in_tile >= blk_count) return;

    const int ib32 = tid >> 2;
    const int l = tid & 3;
    OutT* out8 = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                     + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib32 + 8 * l;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ2_XS);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint16_t q16 = load_u16_unaligned(bp + 2 + 2 * (4 * ib32 + l));
    const uint8_t sc_byte = bp[66 + ib32];
    const uint32_t ls = (l < 2) ? (sc_byte & 0x0Fu) : (sc_byte >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;

    const uint64_t g64 = grid_lds[q16 & 511u];
    const uint32_t s8 = unpack_ksigns_7bit(q16 >> 9);

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
        const float val = ((s8 >> j) & 1u) ? (-db * mag) : (db * mag);
        out8[j] = store_cast<OutT>(val, scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq2_s(const uint8_t* __restrict__ src,
                     OutT* __restrict__ dst,
                     const uint32_t* __restrict__ ids,
                     const uint64_t* __restrict__ grid_global,
                     int total_rows, size_t row_stride_bytes,
                     int row_start, int row_count,
                     int blk_start, int blk_count,
                     float scale) {
    alignas(16) __shared__ uint64_t grid_lds[kIq2sGridSize];
    load_lut_to_lds<uint64_t, kIq2sGridSize>(grid_lds, grid_global);

    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int tid = static_cast<int>(threadIdx.x) & 31;
    if (blk_in_tile >= blk_count) return;

    const int ib32 = tid >> 2;
    const int l = tid & 3;
    OutT* out8 = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                     + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib32 + 8 * l;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ2_S);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint8_t qlo = bp[2 + 4 * ib32 + l];
    const uint8_t s8  = bp[34 + 4 * ib32 + l];
    const uint8_t qh  = bp[66 + ib32];
    const uint8_t sc_byte = bp[74 + ib32];
    const uint32_t ls = (l < 2) ? (sc_byte & 0x0Fu) : (sc_byte >> 4);
    const float db = d * (0.5f + static_cast<float>(ls)) * 0.25f;

    const uint32_t idx = static_cast<uint32_t>(qlo) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
    const uint64_t g64 = grid_lds[idx];

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFu);
        const float val = ((s8 >> j) & 1u) ? (-db * mag) : (db * mag);
        out8[j] = store_cast<OutT>(val, scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq3_xxs(const uint8_t* __restrict__ src,
                       OutT* __restrict__ dst,
                       const uint32_t* __restrict__ ids,
                       const uint32_t* __restrict__ grid_global,
                       int total_rows, size_t row_stride_bytes,
                       int row_start, int row_count,
                       int blk_start, int blk_count,
                       float scale) {
    alignas(16) __shared__ uint32_t grid_lds[kIq3xxsGridSize];
    load_lut_to_lds<uint32_t, kIq3xxsGridSize>(grid_lds, grid_global);

    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int tid = static_cast<int>(threadIdx.x) & 31;
    if (blk_in_tile >= blk_count) return;

    const int ib32 = tid >> 2;
    const int l = tid & 3;
    OutT* out8 = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                     + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib32 + 8 * l;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ3_XXS);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint8_t idx1 = bp[2 + 8 * ib32 + 2 * l + 0];
    const uint8_t idx2 = bp[2 + 8 * ib32 + 2 * l + 1];
    const uint32_t aux32 = load_u32_unaligned(bp + 66 + 4 * ib32);
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    const uint32_t s8 = unpack_ksigns_7bit(aux32 >> (7 * l));

    const uint32_t g1 = grid_lds[idx1];
    const uint32_t g2 = grid_lds[idx2];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
        const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
        out8[j + 0] = store_cast<OutT>(((s8 >> (j + 0)) & 1u) ? (-db * m1) : (db * m1), scale);
        out8[j + 4] = store_cast<OutT>(((s8 >> (j + 4)) & 1u) ? (-db * m2) : (db * m2), scale);
    }
}

template <typename OutT, bool Indexed>
__global__ __launch_bounds__(256)
void k_dequant_iq3_s(const uint8_t* __restrict__ src,
                     OutT* __restrict__ dst,
                     const uint32_t* __restrict__ ids,
                     const uint32_t* __restrict__ grid_global,
                     int total_rows, size_t row_stride_bytes,
                     int row_start, int row_count,
                     int blk_start, int blk_count,
                     float scale) {
    alignas(16) __shared__ uint32_t grid_lds[kIq3sGridSize];
    load_lut_to_lds<uint32_t, kIq3sGridSize>(grid_lds, grid_global);

    const int out_row = static_cast<int>(blockIdx.y);
    if (out_row >= row_count) return;
    const int src_row = resolve_src_row<Indexed>(out_row, row_start, ids, total_rows);

    const int blk_in_tile = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int tid = static_cast<int>(threadIdx.x) & 31;
    if (blk_in_tile >= blk_count) return;

    const int ib32 = tid >> 2;
    const int l = tid & 3;
    OutT* out8 = dst + static_cast<size_t>(out_row) * (static_cast<size_t>(blk_count) * 256)
                     + static_cast<size_t>(blk_in_tile) * 256 + 32 * ib32 + 8 * l;
    if (src_row < 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = store_cast<OutT>(0.0f, 1.0f);
        return;
    }

    const uint8_t* bp = src + static_cast<size_t>(src_row) * row_stride_bytes
                            + static_cast<size_t>(blk_start + blk_in_tile) * sizeof(BlockIQ3_S);
    const float d = fp16_bits_to_f32(load_u16_unaligned(bp));
    const uint8_t q1 = bp[2 + 8 * ib32 + 2 * l + 0];
    const uint8_t q2 = bp[2 + 8 * ib32 + 2 * l + 1];
    const uint8_t qhb = bp[66 + ib32];
    const uint8_t s8  = bp[74 + 4 * ib32 + l];
    const uint8_t sc_byte = bp[106 + (ib32 >> 1)];
    const uint32_t ls = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
    const float db = d * static_cast<float>(1u + 2u * ls);

    const uint32_t idx1 = static_cast<uint32_t>(q1) | ((static_cast<uint32_t>(qhb) << (8 - 2 * l)) & 256u);
    const uint32_t idx2 = static_cast<uint32_t>(q2) | ((static_cast<uint32_t>(qhb) << (7 - 2 * l)) & 256u);
    const uint32_t g1 = grid_lds[idx1];
    const uint32_t g2 = grid_lds[idx2];

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
        const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
        out8[j + 0] = store_cast<OutT>(((s8 >> (j + 0)) & 1u) ? (-db * m1) : (db * m1), scale);
        out8[j + 4] = store_cast<OutT>(((s8 >> (j + 4)) & 1u) ? (-db * m2) : (db * m2), scale);
    }
}

// ============================================================================
// 5. Strided FP32 -> FP16 Activation Conversion for QuantBlas
// ============================================================================

__global__ __launch_bounds__(256)
void k_cast_fp32_to_fp16_strided(const float* __restrict__ src,
                                 __half* __restrict__ dst,
                                 int n_rows, int k_tile, int k_total, int k_offset) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (row >= n_rows || c >= k_tile) return;
    dst[static_cast<size_t>(row) * k_tile + c] =
        __float2half(src[static_cast<size_t>(row) * k_total + k_offset + c]);
}

__global__ __launch_bounds__(256)
void k_split_fp32_to_fp16_strided(const float* __restrict__ src,
                                  __half* __restrict__ dst_hi,
                                  __half* __restrict__ dst_lo,
                                  int n_rows, int k_tile, int k_total, int k_offset) {
    const int row = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (row >= n_rows || c >= k_tile) return;
    const float v = src[static_cast<size_t>(row) * k_total + k_offset + c];
    const __half h = __float2half(v);
    const float rem = (v - __half2float(h)) * 256.0f;
    const size_t idx = static_cast<size_t>(row) * k_tile + c;
    dst_hi[idx] = h;
    dst_lo[idx] = __float2half(rem);
}

// Unified launcher for both tiled dequant (-> __half) and indexed embedding lookup (-> float).
template <typename OutT, bool Indexed>
void dispatch_dequant(const TensorRef& w,
                      OutT* dst,
                      const uint32_t* ids,
                      int row_start, int row_count,
                      int col_start, int col_count,
                      float scale,
                      hipStream_t stream,
                      int expert_idx) {
    const uint8_t* src = w.expert_ptr(expert_idx);
    const size_t row_stride = w.row_stride_bytes();
    const int blk_elems = ggml_block_elements(w.dtype);
    const int blk_start = col_start / blk_elems;
    const int blk_count = col_count / blk_elems;

    auto launch_dense = [&](auto mode_tag) {
        constexpr int Mode = decltype(mode_tag)::value;
        const dim3 grid((col_count + 255) / 256, row_count);
        hipLaunchKernelGGL((k_dequant_dense<OutT, Indexed, Mode>), grid, dim3(256), 0, stream,
                           src, dst, ids, w.rows, w.cols, row_start, row_count, col_start, col_count, scale);
    };

    auto launch_blk32 = [&](auto kind_tag) {
        constexpr int Kind = decltype(kind_tag)::value;
        const dim3 grid((blk_count + 15) / 16, row_count);
        hipLaunchKernelGGL((k_dequant_blk32<OutT, Indexed, Kind>), grid, dim3(256), 0, stream,
                           src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
    };

    if (w.is_soa) {
        if (w.dtype == GgmlType::Q8_0) {
            const dim3 grid((blk_count + 31) / 32, row_count);
            if (soa_q8_0_is_row_local(w.cols)) {
                hipLaunchKernelGGL((k_dequant_q8_0_soa<OutT, Indexed, true>), grid, dim3(256), 0, stream,
                                   src, dst, ids, w.rows, w.cols, row_stride, row_start, row_count, blk_start, blk_count, scale);
            } else {
                hipLaunchKernelGGL((k_dequant_q8_0_soa<OutT, Indexed, false>), grid, dim3(256), 0, stream,
                                   src, dst, ids, w.rows, w.cols, row_stride, row_start, row_count, blk_start, blk_count, scale);
            }
            hip_check(hipGetLastError(), "g4::quant::dispatch_dequant(Q8_0 SoA)");
            return;
        }
        if (w.dtype == GgmlType::Q6_K) {
            const dim3 grid((blk_count + 3) / 4, row_count);
            if (soa_q6_K_is_row_local(w.cols)) {
                hipLaunchKernelGGL((k_dequant_q6_K_soa<OutT, Indexed, true>), grid, dim3(256), 0, stream,
                                   src, dst, ids, w.rows, w.cols, row_stride, row_start, row_count, blk_start, blk_count, scale);
            } else {
                hipLaunchKernelGGL((k_dequant_q6_K_soa<OutT, Indexed, false>), grid, dim3(256), 0, stream,
                                   src, dst, ids, w.rows, w.cols, row_stride, row_start, row_count, blk_start, blk_count, scale);
            }
            hip_check(hipGetLastError(), "g4::quant::dispatch_dequant(Q6_K SoA)");
            return;
        }
        throw std::invalid_argument("g4::quant::dequant: is_soa only supported for Q8_0 and Q6_K");
    }

    switch (w.dtype) {
        case GgmlType::F32:  launch_dense(std::integral_constant<int, 0>{}); break;
        case GgmlType::F16:  launch_dense(std::integral_constant<int, 1>{}); break;
        case GgmlType::BF16: launch_dense(std::integral_constant<int, 2>{}); break;

        case GgmlType::Q4_0:   launch_blk32(std::integral_constant<int, 0>{}); break;
        case GgmlType::Q4_1:   launch_blk32(std::integral_constant<int, 1>{}); break;
        case GgmlType::Q5_0:   launch_blk32(std::integral_constant<int, 2>{}); break;
        case GgmlType::Q5_1:   launch_blk32(std::integral_constant<int, 3>{}); break;
        case GgmlType::Q8_0:   launch_blk32(std::integral_constant<int, 4>{}); break;
        case GgmlType::IQ4_NL: launch_blk32(std::integral_constant<int, 5>{}); break;
        case GgmlType::MXFP4:  launch_blk32(std::integral_constant<int, 6>{}); break;

        case GgmlType::Q2_K: {
            const dim3 grid((blk_count + 3) / 4, row_count);
            hipLaunchKernelGGL((k_dequant_q2_K<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::Q3_K: {
            const dim3 grid((blk_count + 3) / 4, row_count);
            hipLaunchKernelGGL((k_dequant_q3_K<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::Q4_K: {
            const dim3 grid((blk_count + 1) / 2, row_count);
            hipLaunchKernelGGL((k_dequant_q4_K<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::Q5_K: {
            const dim3 grid((blk_count + 1) / 2, row_count);
            hipLaunchKernelGGL((k_dequant_q5_K<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::Q6_K: {
            const dim3 grid((blk_count + 3) / 4, row_count);
            hipLaunchKernelGGL((k_dequant_q6_K<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ4_XS: {
            const dim3 grid((blk_count + 1) / 2, row_count);
            hipLaunchKernelGGL((k_dequant_iq4_xs<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ2_XXS: {
            const auto& luts = get_device_luts();
            const dim3 grid((blk_count + 7) / 8, row_count);
            hipLaunchKernelGGL((k_dequant_iq2_xxs<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, luts.iq2xxs_grid, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ2_XS: {
            const auto& luts = get_device_luts();
            const dim3 grid((blk_count + 7) / 8, row_count);
            hipLaunchKernelGGL((k_dequant_iq2_xs<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, luts.iq2xs_grid, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ2_S: {
            const auto& luts = get_device_luts();
            const dim3 grid((blk_count + 7) / 8, row_count);
            hipLaunchKernelGGL((k_dequant_iq2_s<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, luts.iq2s_grid, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ3_XXS: {
            const auto& luts = get_device_luts();
            const dim3 grid((blk_count + 7) / 8, row_count);
            hipLaunchKernelGGL((k_dequant_iq3_xxs<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, luts.iq3xxs_grid, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        case GgmlType::IQ3_S: {
            const auto& luts = get_device_luts();
            const dim3 grid((blk_count + 7) / 8, row_count);
            hipLaunchKernelGGL((k_dequant_iq3_s<OutT, Indexed>), grid, dim3(256), 0, stream,
                               src, dst, ids, luts.iq3s_grid, w.rows, row_stride, row_start, row_count, blk_start, blk_count, scale);
            break;
        }
        default:
            throw std::invalid_argument("g4::quant::dequant: unsupported dtype");
    }
    hip_check(hipGetLastError(), "g4::quant::dispatch_dequant");
}

} // namespace

void dequant_to_fp16(const TensorRef& w, __half* dst, hipStream_t stream, int expert_idx) {
    dequant_tile_to_fp16(w, dst, 0, w.rows, 0, w.cols, stream, expert_idx);
}

void dequant_tile_to_fp16(const TensorRef& w,
                          __half* dst,
                          int row_start,
                          int row_count,
                          int col_start,
                          int col_count,
                          hipStream_t stream,
                          int expert_idx) {
    validate_tensor_ref(w, "dequant_tile_to_fp16");
    if (!dst) throw std::invalid_argument("dequant_tile_to_fp16: null dst");
    if (expert_idx < 0 || expert_idx >= w.experts) {
        throw std::invalid_argument("dequant_tile_to_fp16: expert_idx out of range");
    }
    if (row_start < 0 || row_count <= 0 || row_start + row_count > w.rows) {
        throw std::invalid_argument("dequant_tile_to_fp16: invalid row tile bounds");
    }
    const int blk = ggml_block_elements(w.dtype);
    if (col_start < 0 || col_count <= 0 || col_start + col_count > w.cols ||
        (col_start % blk) != 0 || (col_count % blk) != 0) {
        throw std::invalid_argument("dequant_tile_to_fp16: invalid col tile bounds or block alignment");
    }

    // Fast path for full contiguous F16 copy.
    if (w.dtype == GgmlType::F16 && col_start == 0 && col_count == w.cols) {
        const size_t bytes = static_cast<size_t>(row_count) * static_cast<size_t>(col_count) * sizeof(__half);
        hip_check(hipMemcpyAsync(dst, w.row_ptr(row_start, expert_idx), bytes,
                                 hipMemcpyDeviceToDevice, stream),
                  "dequant_tile_to_fp16 F16 memcpy");
        return;
    }

    dispatch_dequant<__half, false>(w, dst, nullptr, row_start, row_count, col_start, col_count,
                                    1.0f, stream, expert_idx);
}

void quant_embed_lookup(const TensorRef& embd,
                        const uint32_t* ids,
                        float* out,
                        int count,
                        float scale,
                        hipStream_t stream) {
    validate_tensor_ref(embd, "quant_embed_lookup");
    if (!ids || !out) throw std::invalid_argument("quant_embed_lookup: null pointer");
    if (count <= 0) return;

    dispatch_dequant<float, true>(embd, out, ids, 0, count, 0, embd.cols, scale, stream, 0);
}

void cast_fp32_to_fp16_strided(const float* src,
                               __half* dst,
                               int n_rows,
                               int k_tile,
                               int k_total,
                               int k_offset,
                               hipStream_t stream) {
    if (!src || !dst || n_rows <= 0 || k_tile <= 0) return;
    const dim3 grid((k_tile + 255) / 256, n_rows);
    hipLaunchKernelGGL(k_cast_fp32_to_fp16_strided, grid, dim3(256), 0, stream,
                       src, dst, n_rows, k_tile, k_total, k_offset);
    hip_check(hipGetLastError(), "cast_fp32_to_fp16_strided");
}

void split_fp32_to_fp16_strided(const float* src,
                                __half* dst_hi,
                                __half* dst_lo,
                                int n_rows,
                                int k_tile,
                                int k_total,
                                int k_offset,
                                hipStream_t stream) {
    if (!src || !dst_hi || !dst_lo || n_rows <= 0 || k_tile <= 0) return;
    const dim3 grid((k_tile + 255) / 256, n_rows);
    hipLaunchKernelGGL(k_split_fp32_to_fp16_strided, grid, dim3(256), 0, stream,
                       src, dst_hi, dst_lo, n_rows, k_tile, k_total, k_offset);
    hip_check(hipGetLastError(), "split_fp32_to_fp16_strided");
}

} // namespace g4::quant
