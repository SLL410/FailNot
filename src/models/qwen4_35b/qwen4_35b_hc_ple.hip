// Hyper-Connections (hc=4, d_model=2048, low_rank=256) and Layer-1 PLE
// (Engram N-gram Hash Embedding + Dilated Conv1D, dilation=3) for Qwen4-35B-A3B.
//
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32)
// with zero VGPR/SGPR spills and zero compiler warnings.
//
// Reference: vendor/llama.cpp/src/models/qwen4exp.cpp (commit 054a1babf3f5, MIT License).

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/quant/lut_tables.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g4::qwen4 {
namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(e));
    }
}

// ============================================================================
// Portable Host FP16 Conversions (for IQ4_NL CPU Dequantization)
// ============================================================================

inline float host_fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normal binary32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t host_f32_to_fp16_bits(float f) noexcept {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint16_t nan_mant = static_cast<uint16_t>((mant >> 13) | 1u);
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow -> inf
    }
    if (unbiased < -24) {
        return sign; // underflow -> 0
    }
    if (unbiased < -14) {
        // Subnormal binary16 (round to nearest even)
        const uint32_t sig = mant | 0x00800000u;
        const int shift = -unbiased - 1; // in [14..23]
        uint32_t hmant = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hmant & 1u))) {
            ++hmant;
        }
        return static_cast<uint16_t>(sign | hmant);
    }
    uint32_t hexp = static_cast<uint32_t>(unbiased + 15);
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            ++hexp;
            if (hexp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10) | hmant);
}

// ============================================================================
// Device Math & Wave32 Primitives (gfx1100 + gfx1201)
// ============================================================================

__device__ __forceinline__ int32_t dev_dp4a_s8(int32_t a, int32_t b, int32_t acc) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const auto* pa = reinterpret_cast<const int8_t*>(&a);
    const auto* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint4 dev_load_u4(const void* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float4 dev_load_f4(const void* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ void dev_store_f4(void* p, float4 v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

__device__ __forceinline__ uint16_t dev_load_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float dev_fp16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
}

__device__ __forceinline__ uint16_t dev_f32_to_fp16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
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

template <int Width>
__device__ __forceinline__ int32_t subwarp_reduce_sum_i32(int32_t v) {
    if constexpr (Width >= 32) v += __shfl_xor(v, 16, 32);
    if constexpr (Width >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (Width >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (Width >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (Width >= 2)  v += __shfl_xor(v, 1, 32);
    return v;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_max(float v) {
    if constexpr (Width >= 32) v = fmaxf(v, __shfl_xor(v, 16, 32));
    if constexpr (Width >= 16) v = fmaxf(v, __shfl_xor(v, 8, 32));
    if constexpr (Width >= 8)  v = fmaxf(v, __shfl_xor(v, 4, 32));
    if constexpr (Width >= 4)  v = fmaxf(v, __shfl_xor(v, 2, 32));
    if constexpr (Width >= 2)  v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

// Fast 8-lane subwarp quantizer for a 32-element block (4 floats/lane as float4).
__device__ __forceinline__ void quant_sub8_f4_to_q8_1(
    float4 v, int sub8, g4::quant::BlockQ8_1* dst) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v.x * id);
    const int32_t q1 = __float2int_rn(v.y * id);
    const int32_t q2 = __float2int_rn(v.z * id);
    const int32_t q3 = __float2int_rn(v.w * id);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    __builtin_memcpy(dst->qs + sub8 * 4, &packed, sizeof(uint32_t));

    int32_t sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub8 == 0) {
        dst->d = dev_f32_to_fp16_bits(d);
        dst->s = dev_f32_to_fp16_bits(d * static_cast<float>(sum_q));
    }
}

__device__ __forceinline__ void quant_sub8_f4_to_lds_q8_1(
    float4 v, int sub8, g4::quant::LdsQ8_1* dst) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));

    const float d  = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int32_t q0 = __float2int_rn(v.x * id);
    const int32_t q1 = __float2int_rn(v.y * id);
    const int32_t q2 = __float2int_rn(v.z * id);
    const int32_t q3 = __float2int_rn(v.w * id);

    const uint32_t packed =
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))      ) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) <<  8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    reinterpret_cast<uint32_t*>(dst->qs)[sub8] = packed;

    int32_t sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub8 == 0) {
        dst->d = d;
        dst->s = d * static_cast<float>(sum_q);
    }
}

// ============================================================================
// 1. Hyper-Connections Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void hc_init_from_embed_kernel(const float* __restrict__ embed,
                               float* __restrict__ res_hc,
                               int tokens,
                               int hc,
                               int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total_vec = tokens * d_model;
    if (tid >= total_vec) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const float val = embed[tid];
    float* base = res_hc + static_cast<size_t>(t) * hc * d_model + d;
    for (int c = 0; c < hc; ++c) {
        base[static_cast<size_t>(c) * d_model] = val;
    }
}

// Fast vectorized grouped RMSNorm for d_model == 2048 (two float4s/thread, 100% coalesced 128-bit R/W),
// optionally emitting pre-quantized BlockQ8_1 via 8-lane subwarp quantizer in the same launch.
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_2048_kernel(const float* __restrict__ res_hc,
                                    const float* __restrict__ w_norm,
                                    float* __restrict__ xn_out,
                                    g4::quant::BlockQ8_1* __restrict__ xn_q8_out,
                                    int hc,
                                    float eps) {
    const int c   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_wave = lane >> 3; // 0..3
    const int sub8 = lane & 7;         // 0..7

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * 2048u;
    float* y_ptr = xn_out + stream_off;

    const int b0 = wave * 8 + blk_in_wave;
    const int b1 = wave * 8 + 4 + blk_in_wave;
    const int o0 = b0 * 32 + sub8 * 4;
    const int o1 = b1 * 32 + sub8 * 4;

    const float4 x0 = dev_load_f4(x_ptr + o0);
    const float4 x1 = dev_load_f4(x_ptr + o1);

    float sq = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    sq = subwarp_reduce_sum<32>(sq);

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                  x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
    const float4 v1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                  x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);

    dev_store_f4(y_ptr + o0, v0);
    dev_store_f4(y_ptr + o1, v1);

    if (xn_q8_out != nullptr) {
        g4::quant::BlockQ8_1* q_ptr = xn_q8_out + (static_cast<size_t>(t) * hc + c) * 64u;
        quant_sub8_f4_to_q8_1(v0, sub8, q_ptr + b0);
        quant_sub8_f4_to_q8_1(v1, sub8, q_ptr + b1);
    }
}

// Fused HC combine + next block's grouped RMSNorm (+ optional Q8_1) for d_model == 2048.
// Eliminates 1 launch and 1 full global R+W pass over res_hc per layer block.
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
__global__ __launch_bounds__(256)
void hc_combine_and_norm_2048_kernel(float* __restrict__ res_hc,
                                     const float* __restrict__ block_out,
                                     const float* __restrict__ inject,
                                     const float* __restrict__ next_w_norm,
                                     float* __restrict__ next_xn_out,
                                     g4::quant::BlockQ8_1* __restrict__ next_xn_q8_out,
                                     int hc,
                                     float eps) {
    const int c   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_wave = lane >> 3;
    const int sub8 = lane & 7;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    float* r_ptr = res_hc + stream_off;
    const float* bo_ptr = block_out + static_cast<size_t>(t) * 2048u;
    const float* w_ptr  = next_w_norm + static_cast<size_t>(c) * 2048u;
    float* y_ptr = next_xn_out + stream_off;

    const float w_inj = 2.0f * dev_sigmoid(inject[static_cast<size_t>(t) * hc + c]);

    const int b0 = wave * 8 + blk_in_wave;
    const int b1 = wave * 8 + 4 + blk_in_wave;
    const int o0 = b0 * 32 + sub8 * 4;
    const int o1 = b1 * 32 + sub8 * 4;

    float4 x0 = dev_load_f4(r_ptr + o0);
    float4 x1 = dev_load_f4(r_ptr + o1);
    const float4 bo0 = dev_load_f4(bo_ptr + o0);
    const float4 bo1 = dev_load_f4(bo_ptr + o1);

    x0.x = __builtin_fmaf(bo0.x, w_inj, x0.x);
    x0.y = __builtin_fmaf(bo0.y, w_inj, x0.y);
    x0.z = __builtin_fmaf(bo0.z, w_inj, x0.z);
    x0.w = __builtin_fmaf(bo0.w, w_inj, x0.w);
    x1.x = __builtin_fmaf(bo1.x, w_inj, x1.x);
    x1.y = __builtin_fmaf(bo1.y, w_inj, x1.y);
    x1.z = __builtin_fmaf(bo1.z, w_inj, x1.z);
    x1.w = __builtin_fmaf(bo1.w, w_inj, x1.w);

    dev_store_f4(r_ptr + o0, x0);
    dev_store_f4(r_ptr + o1, x1);

    float sq = (x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w) +
               (x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w);
    sq = subwarp_reduce_sum<32>(sq);

    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = __shfl(subwarp_reduce_sum<8>(total_sq), 0, 32);
    const float inv_rms = rsqrtf(total_sq * (1.0f / 2048.0f) + eps);

    const float4 w0 = dev_load_f4(w_ptr + o0);
    const float4 w1 = dev_load_f4(w_ptr + o1);
    const float4 v0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                  x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
    const float4 v1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                  x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);

    dev_store_f4(y_ptr + o0, v0);
    dev_store_f4(y_ptr + o1, v1);

    if (next_xn_q8_out != nullptr) {
        g4::quant::BlockQ8_1* q_ptr = next_xn_q8_out + (static_cast<size_t>(t) * hc + c) * 64u;
        quant_sub8_f4_to_q8_1(v0, sub8, q_ptr + b0);
        quant_sub8_f4_to_q8_1(v1, sub8, q_ptr + b1);
    }
}

// Generic grouped RMSNorm for arbitrary d_model.
__global__ __launch_bounds__(256)
void hc_grouped_rmsnorm_generic_kernel(const float* __restrict__ res_hc,
                                       const float* __restrict__ w_norm,
                                       float* __restrict__ xn_out,
                                       int hc,
                                       int d_model,
                                       float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * static_cast<size_t>(d_model);
    const float* x_ptr = res_hc + stream_off;
    const float* w_ptr = w_norm + static_cast<size_t>(c) * static_cast<size_t>(d_model);
    float* y_ptr = xn_out + stream_off;

    float sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float v = x_ptr[d];
        sq += v * v;
    }
    sq = subwarp_reduce_sum<32>(sq);
    __shared__ float s_wave_sq[8];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave_sq[lane] : 0.0f;
    total_sq = subwarp_reduce_sum<8>(total_sq);
    total_sq = __shfl(total_sq, 0, 32);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(d_model) + eps);

    for (int d = tid; d < d_model; d += 256) {
        y_ptr[d] = x_ptr[d] * inv_rms * w_ptr[d];
    }
}

// High-BW coalesced 1-pass Q8_0 hc_down_inject + (1/hc) scale + SiLU(lo) + inject split.
// 1 CTA per row (260 CTAs x 8 waves = 2,080 waves saturating all 96 CUs), 2 lanes/block uint4 loads!
// Grid: (rows, tokens), Block: 256 (8 waves/row -> only 2 loop iterations for K=8192!). Zero extra scratch!
__global__ __launch_bounds__(256)
void hc_down_inject_silu_q8_0_1pass_kernel(const uint8_t* __restrict__ w_q8_0,
                                           const g4::quant::BlockQ8_1* __restrict__ xn_q8,
                                           float* __restrict__ lo_silu_out,
                                           float* __restrict__ inject_out,
                                           int rows,
                                           int num_blocks,
                                           int low_rank,
                                           int hc) {
    const int row  = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= rows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int blk_off = wave * 16 + (lane >> 1); // 0..127 (128 blocks/iteration across 8 waves!)
    const int sub2    = lane & 1;

    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* w_row = w_q8_0 + static_cast<size_t>(row) * row_bytes;
    const g4::quant::BlockQ8_1* x_row = xn_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks);

    float acc = 0.0f;
    for (int b = blk_off; b < num_blocks; b += 128) {
        const uint8_t* wb = w_row + static_cast<size_t>(b) * sizeof(g4::quant::BlockQ8_0);
        const float wd = dev_fp16_bits_to_f32(dev_load_u16(wb));
        const uint4 w4 = dev_load_u4(wb + 2 + sub2 * 16);

        const g4::quant::BlockQ8_1* xb = x_row + b;
        const float xd = dev_fp16_bits_to_f32(xb->d);
        const uint4 x4 = dev_load_u4(xb->qs + sub2 * 16);

        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        acc = __builtin_fmaf(wd * xd, static_cast<float>(idot), acc);
    }

    acc = subwarp_reduce_sum<32>(acc);
    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();

    if (wave == 0) {
        float sum = (lane < 8) ? s_wave[lane] : 0.0f;
        sum = subwarp_reduce_sum<8>(sum);
        if (lane == 0) {
            const float scaled = sum / static_cast<float>(hc);
            if (row < low_rank) {
                lo_silu_out[static_cast<size_t>(t) * low_rank + row] = dev_silu(scaled);
            } else if (inject_out != nullptr) {
                const int c = row - low_rank;
                if (c < hc) {
                    inject_out[static_cast<size_t>(t) * hc + c] = scaled;
                }
            }
        }
    }
}

// High-BW coalesced Q8_0 hc_up + sigmoid + stream mean (+ optional BlockQ8_1 epilogue emit!).
// For hc == 4, low_rank == 256 (8 Q8_0 blocks/row = 272 B), d_model divisible by 32 (2048).
// Each CTA owns 32 contiguous d-columns (= 1 BlockQ8_1 block).
// Each wave32 processes 2 consecutive d-columns across all 4 streams using 128-bit uint4 loads,
// with each lane's constant half-block of quantized lo_silu cached in 5 VGPRs (0 LDS in inner loop!).
// Grid: (d_model / 32, tokens), Block: 512 (16 waves = 32 d-cols/CTA -> 1,024 waves total!).
__global__ __launch_bounds__(512)
void hc_up_sigmoid_mix_q8_0_32d_kernel(const uint8_t* __restrict__ w_up_q8_0,
                                       const float* __restrict__ lo_silu,
                                       const float* __restrict__ xn,
                                       float* __restrict__ mixed_out,
                                       g4::quant::BlockQ8_1* __restrict__ mixed_q8_out,
                                       int d_model) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);
    const int d_base = static_cast<int>(blockIdx.x) * 32;

    // 1. First 64 threads quantize lo_silu[t, 0..255] into 8 LdsQ8_1 blocks (320 B LDS).
    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3; // 0..7
        const int sub8 = tid & 7;  // 0..7
        const float* lo_t = lo_silu + static_cast<size_t>(t) * 256u;
        const float4 lv = dev_load_f4(lo_t + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    // 2. Cache lane's constant (blk, sub2) half-block of lo_silu into 5 VGPRs once!
    const int row_in_wave = lane >> 4;       // 0 or 1
    const int blk         = (lane >> 1) & 7; // 0..7
    const int sub2        = lane & 1;        // 0 or 1
    const float xd        = s_lo[blk].d;
    const uint4 x4        = dev_load_u4(s_lo[blk].qs + sub2 * 16);

    const int d = d_base + wave * 2 + row_in_wave;
    constexpr size_t kRowBytes = 8u * sizeof(g4::quant::BlockQ8_0); // 272 bytes
    const size_t stream_stride_bytes = static_cast<size_t>(d_model) * kRowBytes;
    const uint8_t* w_base = w_up_q8_0 +
        static_cast<size_t>(d) * kRowBytes +
        static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
    const float* xn_base = xn + static_cast<size_t>(t) * 4u * static_cast<size_t>(d_model) + d;

    float mixed_acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint8_t* wb = w_base + static_cast<size_t>(c) * stream_stride_bytes;
        const float wd = dev_fp16_bits_to_f32(dev_load_u16(wb));
        const uint4 w4 = dev_load_u4(wb + 2 + sub2 * 16);

        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        const float partial = (wd * xd) * static_cast<float>(idot);
        const float gate = subwarp_reduce_sum<16>(partial);

        if ((lane & 15) == 0) {
            const float xn_val = xn_base[static_cast<size_t>(c) * static_cast<size_t>(d_model)];
            mixed_acc = __builtin_fmaf(xn_val, dev_sigmoid(gate), mixed_acc);
        }
    }

    __shared__ float s_mixed[32];
    if ((lane & 15) == 0) {
        const float out_val = 0.25f * mixed_acc;
        mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + d] = out_val;
        if (mixed_q8_out != nullptr) {
            s_mixed[wave * 2 + row_in_wave] = out_val;
        }
    }
    if (mixed_q8_out != nullptr) {
        __syncthreads();
        if (tid < 8) {
            const float4 mv = dev_load_f4(s_mixed + tid * 4);
            quant_sub8_f4_to_q8_1(
                mv, tid,
                mixed_q8_out + static_cast<size_t>(t) * static_cast<size_t>(d_model >> 5) + blockIdx.x);
        }
    }
}

// High-CU-count variant when mixed_q8_out == nullptr (or d_model not multiple of 32):
// Grid: ((d_model + 7) / 8, tokens) = 256 CTAs x 128T = 1,024 waves across ALL 96 CUs!
__global__ __launch_bounds__(128)
void hc_up_sigmoid_mix_q8_0_8d_kernel(const uint8_t* __restrict__ w_up_q8_0,
                                      const float* __restrict__ lo_silu,
                                      const float* __restrict__ xn,
                                      float* __restrict__ mixed_out,
                                      int d_model) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);

    __shared__ g4::quant::LdsQ8_1 s_lo[8];
    if (tid < 64) {
        const int b    = tid >> 3;
        const int sub8 = tid & 7;
        const float* lo_t = lo_silu + static_cast<size_t>(t) * 256u;
        const float4 lv = dev_load_f4(lo_t + b * 32 + sub8 * 4);
        quant_sub8_f4_to_lds_q8_1(lv, sub8, &s_lo[b]);
    }
    __syncthreads();

    const int row_in_wave = lane >> 4;
    const int d = static_cast<int>(blockIdx.x) * 8 + wave * 2 + row_in_wave;
    if (d >= d_model) return;

    const int blk  = (lane >> 1) & 7;
    const int sub2 = lane & 1;
    const float xd = s_lo[blk].d;
    const uint4 x4 = dev_load_u4(s_lo[blk].qs + sub2 * 16);

    constexpr size_t kRowBytes = 8u * sizeof(g4::quant::BlockQ8_0);
    const size_t stream_stride_bytes = static_cast<size_t>(d_model) * kRowBytes;
    const uint8_t* w_base = w_up_q8_0 +
        static_cast<size_t>(d) * kRowBytes +
        static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);
    const float* xn_base = xn + static_cast<size_t>(t) * 4u * static_cast<size_t>(d_model) + d;

    float mixed_acc = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint8_t* wb = w_base + static_cast<size_t>(c) * stream_stride_bytes;
        const float wd = dev_fp16_bits_to_f32(dev_load_u16(wb));
        const uint4 w4 = dev_load_u4(wb + 2 + sub2 * 16);

        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        const float partial = (wd * xd) * static_cast<float>(idot);
        const float gate = subwarp_reduce_sum<16>(partial);

        if ((lane & 15) == 0) {
            const float xn_val = xn_base[static_cast<size_t>(c) * static_cast<size_t>(d_model)];
            mixed_acc = __builtin_fmaf(xn_val, dev_sigmoid(gate), mixed_acc);
        }
    }

    if ((lane & 15) == 0) {
        mixed_out[static_cast<size_t>(t) * static_cast<size_t>(d_model) + d] = 0.25f * mixed_acc;
    }
}

__global__ __launch_bounds__(256)
void hc_scale_split_silu_kernel(const float* __restrict__ lo_inject,
                                float* __restrict__ lo_silu_out,
                                float* __restrict__ inject_out,
                                int tokens,
                                int low_rank,
                                int hc,
                                int src_stride) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * src_stride;
    if (tid >= total) return;
    const int t = tid / src_stride;
    const int r = tid - t * src_stride;
    const float scaled = lo_inject[tid] / static_cast<float>(hc);
    if (r < low_rank) {
        lo_silu_out[static_cast<size_t>(t) * low_rank + r] = dev_silu(scaled);
    } else if (inject_out != nullptr) {
        const int c = r - low_rank;
        if (c < hc) {
            inject_out[static_cast<size_t>(t) * hc + c] = scaled;
        }
    }
}

__global__ __launch_bounds__(256)
void hc_sigmoid_mix_kernel(const float* __restrict__ xn,
                           const float* __restrict__ gate,
                           float* __restrict__ mixed_out,
                           int tokens,
                           int hc,
                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const size_t base = static_cast<size_t>(t) * hc * d_model + d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t idx = base + static_cast<size_t>(c) * d_model;
        sum += xn[idx] * dev_sigmoid(gate[idx]);
    }
    mixed_out[tid] = sum / static_cast<float>(hc);
}

__global__ __launch_bounds__(256)
void hc_combine_inplace_vec4_kernel(float* __restrict__ res_hc,
                                    const float* __restrict__ block_out,
                                    const float* __restrict__ inject,
                                    int tokens,
                                    int hc,
                                    int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const int v = tid - t * d_vec4;

    const float4 b = reinterpret_cast<const float4*>(block_out)[tid];
    const float* inj_t = inject + static_cast<size_t>(t) * hc;
    float4* res_base = reinterpret_cast<float4*>(res_hc) +
                       static_cast<size_t>(t) * hc * d_vec4 + v;

    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * dev_sigmoid(inj_t[c]);
        float4 r = res_base[static_cast<size_t>(c) * d_vec4];
        r.x += b.x * w;
        r.y += b.y * w;
        r.z += b.z * w;
        r.w += b.w * w;
        res_base[static_cast<size_t>(c) * d_vec4] = r;
    }
}

__global__ __launch_bounds__(256)
void hc_combine_inplace_scalar_kernel(float* __restrict__ res_hc,
                                      const float* __restrict__ block_out,
                                      const float* __restrict__ inject,
                                      int tokens,
                                      int hc,
                                      int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;
    const float b = block_out[tid];
    const float* inj_t = inject + static_cast<size_t>(t) * hc;
    float* res_base = res_hc + static_cast<size_t>(t) * hc * d_model + d;
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f * dev_sigmoid(inj_t[c]);
        res_base[static_cast<size_t>(c) * d_model] += b * w;
    }
}

// ============================================================================
// 2. Layer-1 PLE GPU Kernels
// ============================================================================

// Fused PLE gate + conv RMSNorm for d_model == 2048 (8 floats/thread in scalar regs).
// Grid: (hc, tokens), Block: 256 (8 waves of 32).
__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_2048_kernel(const float* __restrict__ key_proj,
                                        const float* __restrict__ val_proj,
                                        const float* __restrict__ res_hc,
                                        const float* __restrict__ w_norm_key,
                                        const float* __restrict__ w_norm_query,
                                        const float* __restrict__ w_norm_conv,
                                        float* __restrict__ gated_out,
                                        float* __restrict__ normed_out,
                                        int hc,
                                        float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * 2048u;
    const size_t w_off = static_cast<size_t>(c) * 2048u;
    const float* k_ptr = key_proj + stream_off;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = val_proj + static_cast<size_t>(t) * 2048u;

    const int i0 = tid;
    const int i1 = tid + 256;
    const int i2 = tid + 512;
    const int i3 = tid + 768;
    const int i4 = tid + 1024;
    const int i5 = tid + 1280;
    const int i6 = tid + 1536;
    const int i7 = tid + 1792;

    const float k0 = k_ptr[i0], k1 = k_ptr[i1], k2 = k_ptr[i2], k3 = k_ptr[i3];
    const float k4 = k_ptr[i4], k5 = k_ptr[i5], k6 = k_ptr[i6], k7 = k_ptr[i7];
    const float q0 = q_ptr[i0], q1 = q_ptr[i1], q2 = q_ptr[i2], q3 = q_ptr[i3];
    const float q4 = q_ptr[i4], q5 = q_ptr[i5], q6 = q_ptr[i6], q7 = q_ptr[i7];

    float k_sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3 +
                 k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7;
    float q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 +
                 q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7;

    k_sq = subwarp_reduce_sum<32>(k_sq);
    q_sq = subwarp_reduce_sum<32>(q_sq);

    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_dot[8];
    __shared__ float s_g[8];
    if (lane == 0) {
        s_k[wave] = k_sq;
        s_q[wave] = q_sq;
    }
    __syncthreads();

    float tk = (lane < 8) ? s_k[lane] : 0.0f;
    float tq = (lane < 8) ? s_q[lane] : 0.0f;
    tk = __shfl(subwarp_reduce_sum<8>(tk), 0, 32);
    tq = __shfl(subwarp_reduce_sum<8>(tq), 0, 32);

    const float inv_k = rsqrtf(tk * (1.0f / 2048.0f) + eps);
    const float inv_q = rsqrtf(tq * (1.0f / 2048.0f) + eps);

    const float* wk = w_norm_key + w_off;
    const float* wq = w_norm_query + w_off;
    const float scale_kq = inv_k * inv_q;

    float dot = (k0 * wk[i0] * q0 * wq[i0] + k1 * wk[i1] * q1 * wq[i1] +
                 k2 * wk[i2] * q2 * wq[i2] + k3 * wk[i3] * q3 * wq[i3] +
                 k4 * wk[i4] * q4 * wq[i4] + k5 * wk[i5] * q5 * wq[i5] +
                 k6 * wk[i6] * q6 * wq[i6] + k7 * wk[i7] * q7 * wq[i7]) * scale_kq;

    dot = subwarp_reduce_sum<32>(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();

    float s_raw = (lane < 8) ? s_dot[lane] : 0.0f;
    s_raw = __shfl(subwarp_reduce_sum<8>(s_raw), 0, 32);
    const float s = s_raw * rsqrtf(2048.0f);
    // Exact match to ggml_sgn(s) * sqrt(clamp(|s|, 1e-6, inf)) (qwen4exp.cpp:1441-1442).
    const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float gate = dev_sigmoid(sgn_s * sqrtf(fmaxf(fabsf(s), 1e-6f)));

    const float g0 = v_ptr[i0] * gate;
    const float g1 = v_ptr[i1] * gate;
    const float g2 = v_ptr[i2] * gate;
    const float g3 = v_ptr[i3] * gate;
    const float g4 = v_ptr[i4] * gate;
    const float g5 = v_ptr[i5] * gate;
    const float g6 = v_ptr[i6] * gate;
    const float g7 = v_ptr[i7] * gate;

    float* g_ptr = gated_out + stream_off;
    g_ptr[i0] = g0; g_ptr[i1] = g1; g_ptr[i2] = g2; g_ptr[i3] = g3;
    g_ptr[i4] = g4; g_ptr[i5] = g5; g_ptr[i6] = g6; g_ptr[i7] = g7;

    float g_sq = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 +
                 g4 * g4 + g5 * g5 + g6 * g6 + g7 * g7;
    g_sq = subwarp_reduce_sum<32>(g_sq);
    if (lane == 0) s_g[wave] = g_sq;
    __syncthreads();

    float tg = (lane < 8) ? s_g[lane] : 0.0f;
    tg = __shfl(subwarp_reduce_sum<8>(tg), 0, 32);
    const float inv_g = rsqrtf(tg * (1.0f / 2048.0f) + eps);

    const float* wc = w_norm_conv + w_off;
    float* n_ptr = normed_out + stream_off;
    n_ptr[i0] = g0 * inv_g * wc[i0];
    n_ptr[i1] = g1 * inv_g * wc[i1];
    n_ptr[i2] = g2 * inv_g * wc[i2];
    n_ptr[i3] = g3 * inv_g * wc[i3];
    n_ptr[i4] = g4 * inv_g * wc[i4];
    n_ptr[i5] = g5 * inv_g * wc[i5];
    n_ptr[i6] = g6 * inv_g * wc[i6];
    n_ptr[i7] = g7 * inv_g * wc[i7];
}

__global__ __launch_bounds__(256)
void ple_gate_and_conv_norm_generic_kernel(const float* __restrict__ key_proj,
                                           const float* __restrict__ val_proj,
                                           const float* __restrict__ res_hc,
                                           const float* __restrict__ w_norm_key,
                                           const float* __restrict__ w_norm_query,
                                           const float* __restrict__ w_norm_conv,
                                           float* __restrict__ gated_out,
                                           float* __restrict__ normed_out,
                                           int hc,
                                           int d_model,
                                           float eps) {
    const int c = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const size_t stream_off = (static_cast<size_t>(t) * hc + c) * static_cast<size_t>(d_model);
    const size_t w_off = static_cast<size_t>(c) * static_cast<size_t>(d_model);
    const float* k_ptr = key_proj + stream_off;
    const float* q_ptr = res_hc + stream_off;
    const float* v_ptr = val_proj + static_cast<size_t>(t) * static_cast<size_t>(d_model);

    float k_sq = 0.0f;
    float q_sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float kv = k_ptr[d];
        const float qv = q_ptr[d];
        k_sq += kv * kv;
        q_sq += qv * qv;
    }
    k_sq = subwarp_reduce_sum<32>(k_sq);
    q_sq = subwarp_reduce_sum<32>(q_sq);
    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_dot[8];
    __shared__ float s_g[8];
    if (lane == 0) {
        s_k[wave] = k_sq;
        s_q[wave] = q_sq;
    }
    __syncthreads();

    const float tk = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_k[lane] : 0.0f), 0, 32);
    const float tq = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_q[lane] : 0.0f), 0, 32);
    const float inv_k = rsqrtf(tk / static_cast<float>(d_model) + eps);
    const float inv_q = rsqrtf(tq / static_cast<float>(d_model) + eps);

    const float* wk = w_norm_key + w_off;
    const float* wq = w_norm_query + w_off;
    float dot = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        dot += (k_ptr[d] * inv_k * wk[d]) * (q_ptr[d] * inv_q * wq[d]);
    }
    dot = subwarp_reduce_sum<32>(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();

    const float s_raw = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_dot[lane] : 0.0f), 0, 32);
    const float s = s_raw * rsqrtf(static_cast<float>(d_model));
    const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float gate = dev_sigmoid(sgn_s * sqrtf(fmaxf(fabsf(s), 1e-6f)));

    float* g_ptr = gated_out + stream_off;
    float g_sq = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        const float gv = v_ptr[d] * gate;
        g_ptr[d] = gv;
        g_sq += gv * gv;
    }
    g_sq = subwarp_reduce_sum<32>(g_sq);
    if (lane == 0) s_g[wave] = g_sq;
    __syncthreads();

    const float tg = __shfl(subwarp_reduce_sum<8>((lane < 8) ? s_g[lane] : 0.0f), 0, 32);
    const float inv_g = rsqrtf(tg / static_cast<float>(d_model) + eps);
    const float* wc = w_norm_conv + w_off;
    float* n_ptr = normed_out + stream_off;
    for (int d = tid; d < d_model; d += 256) {
        n_ptr[d] = g_ptr[d] * inv_g * wc[d];
    }
}

// Depthwise causal dilated 1D conv (kernel=4, dilation=3, history=9) + SiLU + res_hc add.
// Uses 9 static scalar registers (h0..h8) with compile-time shift for guaranteed 0 VGPR spills.
// Grid: ((channels + 255) / 256), Block: 256.
__global__ __launch_bounds__(256)
void ple_dilated_conv1d_silu_add_kernel(const float* __restrict__ normed,
                                        const float* __restrict__ gated,
                                        const uint16_t* __restrict__ ple_conv1d_f16,
                                        float* __restrict__ conv_state,
                                        float* __restrict__ res_hc_inplace,
                                        int tokens,
                                        int channels) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= channels) return;

    const size_t cs = static_cast<size_t>(channels);
    const uint16_t* w_ptr = ple_conv1d_f16 + static_cast<size_t>(ch) * 4u;
    const float w0 = dev_fp16_bits_to_f32(w_ptr[0]); // tap t-9
    const float w1 = dev_fp16_bits_to_f32(w_ptr[1]); // tap t-6
    const float w2 = dev_fp16_bits_to_f32(w_ptr[2]); // tap t-3
    const float w3 = dev_fp16_bits_to_f32(w_ptr[3]); // tap t

    // Load 9-token chronological history [slot 0 = t-9 .. slot 8 = t-1].
    float h0 = conv_state[0u * cs + ch];
    float h1 = conv_state[1u * cs + ch];
    float h2 = conv_state[2u * cs + ch];
    float h3 = conv_state[3u * cs + ch];
    float h4 = conv_state[4u * cs + ch];
    float h5 = conv_state[5u * cs + ch];
    float h6 = conv_state[6u * cs + ch];
    float h7 = conv_state[7u * cs + ch];
    float h8 = conv_state[8u * cs + ch];

    for (int t = 0; t < tokens; ++t) {
        const size_t idx = static_cast<size_t>(t) * cs + ch;
        const float x_cur = normed[idx];
        const float conv = w0 * h0 + w1 * h3 + w2 * h6 + w3 * x_cur;
        res_hc_inplace[idx] += gated[idx] + dev_silu(conv);

        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = h4;
        h4 = h5;
        h5 = h6;
        h6 = h7;
        h7 = h8;
        h8 = x_cur;
    }

    conv_state[0u * cs + ch] = h0;
    conv_state[1u * cs + ch] = h1;
    conv_state[2u * cs + ch] = h2;
    conv_state[3u * cs + ch] = h3;
    conv_state[4u * cs + ch] = h4;
    conv_state[5u * cs + ch] = h5;
    conv_state[6u * cs + ch] = h6;
    conv_state[7u * cs + ch] = h7;
    conv_state[8u * cs + ch] = h8;
}

} // namespace

// ============================================================================
// Public Hyper-Connections Launchers
// ============================================================================

void hc_init_from_embed(const float* embed,
                        float* res_hc,
                        int tokens,
                        int hc,
                        int d_model,
                        hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    const int total = tokens * d_model;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_init_from_embed_kernel, dim3(blocks), dim3(256), 0, stream,
                       embed, res_hc, tokens, hc, d_model);
    hip_check(hipGetLastError(), "hc_init_from_embed");
}

void hc_grouped_rmsnorm(const float* res_hc,
                        const float* w_norm,
                        float* xn_out,
                        g4::quant::BlockQ8_1* xn_q8_out,
                        int tokens,
                        int hc,
                        int d_model,
                        float eps,
                        hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_out, xn_q8_out, hc, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_2048");
    } else {
        hipLaunchKernelGGL(hc_grouped_rmsnorm_generic_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc, w_norm, xn_out, hc, d_model, eps);
        hip_check(hipGetLastError(), "hc_grouped_rmsnorm_generic");
        if (xn_q8_out != nullptr) {
            g4::quant::quant_q8_1_vec(xn_out, xn_q8_out, tokens, hc * d_model, stream);
        }
    }
}

void hc_scale_split_silu(const float* lo_inject,
                         float* lo_silu_out,
                         float* inject_out,
                         int tokens,
                         int low_rank,
                         int hc,
                         hipStream_t stream) {
    if (tokens <= 0 || low_rank <= 0 || hc <= 0) return;
    const int src_stride = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    const int total = tokens * src_stride;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_scale_split_silu_kernel, dim3(blocks), dim3(256), 0, stream,
                       lo_inject, lo_silu_out, inject_out, tokens, low_rank, hc, src_stride);
    hip_check(hipGetLastError(), "hc_scale_split_silu");
}

void hc_sigmoid_mix(const float* xn,
                    const float* gate,
                    float* mixed_out,
                    int tokens,
                    int hc,
                    int d_model,
                    hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    const int total = tokens * d_model;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(hc_sigmoid_mix_kernel, dim3(blocks), dim3(256), 0, stream,
                       xn, gate, mixed_out, tokens, hc, d_model);
    hip_check(hipGetLastError(), "hc_sigmoid_mix");
}

void hc_mix_from_norm_forward(const g4::quant::TensorRef& w_down_or_down_inject,
                              const g4::quant::TensorRef& w_up,
                              float* mixed_out,
                              float* inject_out,
                              const HcMixScratch& scratch,
                              int tokens,
                              int hc,
                              int d_model,
                              int low_rank,
                              hipStream_t stream,
                              g4::quant::QuantBlas* blas,
                              g4::quant::GemvActMode mode,
                              g4::quant::BlockQ8_1* mixed_q8_out) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    const int expected_down_rows = (inject_out != nullptr) ? (low_rank + hc) : low_rank;
    if (w_down_or_down_inject.rows != expected_down_rows || w_down_or_down_inject.cols != hc_dim) {
        throw std::invalid_argument("hc_mix_from_norm_forward: w_down shape mismatch");
    }
    if (w_up.rows != hc_dim || w_up.cols != low_rank) {
        throw std::invalid_argument("hc_mix_from_norm_forward: w_up shape mismatch");
    }

    const bool can_fuse_down_q8 =
        (tokens <= 4) &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (w_down_or_down_inject.dtype == g4::quant::GgmlType::Q8_0) &&
        (scratch.xn_q8 != nullptr) &&
        ((hc_dim % 32) == 0);

    const bool can_fuse_up_q8 =
        (tokens <= 4) &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (w_up.dtype == g4::quant::GgmlType::Q8_0) &&
        (hc == 4) &&
        (low_rank == 256);

    // Down (+ inject) projection + 1/hc scale + SiLU(lo) + inject split.
    if (can_fuse_down_q8) {
        const int num_blocks = hc_dim / 32;
        hipLaunchKernelGGL(hc_down_inject_silu_q8_0_1pass_kernel,
                           dim3(static_cast<unsigned>(w_down_or_down_inject.rows),
                                static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           w_down_or_down_inject.expert_ptr(0),
                           scratch.xn_q8,
                           scratch.lo_silu,
                           inject_out,
                           w_down_or_down_inject.rows,
                           num_blocks,
                           low_rank,
                           hc);
        hip_check(hipGetLastError(), "hc_down_inject_silu_q8_0_1pass");
    } else {
        if (blas != nullptr && tokens > 4) {
            blas->enqueue(w_down_or_down_inject, scratch.xn, scratch.lo_inject, tokens, stream);
        } else {
            g4::quant::quant_gemv_decode(w_down_or_down_inject, scratch.xn, scratch.lo_inject,
                                         tokens, stream, /*add_residual=*/false, mode);
        }
        hc_scale_split_silu(scratch.lo_inject, scratch.lo_silu, inject_out,
                            tokens, low_rank, hc, stream);
    }

    // Up projection + sigmoid + stream mean (+ optional BlockQ8_1 epilogue emit).
    if (can_fuse_up_q8) {
        if ((d_model % 32) == 0) {
            hipLaunchKernelGGL(hc_up_sigmoid_mix_q8_0_32d_kernel,
                               dim3(static_cast<unsigned>(d_model / 32), static_cast<unsigned>(tokens)),
                               dim3(512), 0, stream,
                               w_up.expert_ptr(0),
                               scratch.lo_silu,
                               scratch.xn,
                               mixed_out,
                               mixed_q8_out,
                               d_model);
            hip_check(hipGetLastError(), "hc_up_sigmoid_mix_q8_0_32d");
        } else {
            const int blocks_x = (d_model + 7) / 8;
            hipLaunchKernelGGL(hc_up_sigmoid_mix_q8_0_8d_kernel,
                               dim3(static_cast<unsigned>(blocks_x), static_cast<unsigned>(tokens)),
                               dim3(128), 0, stream,
                               w_up.expert_ptr(0),
                               scratch.lo_silu,
                               scratch.xn,
                               mixed_out,
                               d_model);
            hip_check(hipGetLastError(), "hc_up_sigmoid_mix_q8_0_8d");
            if (mixed_q8_out != nullptr) {
                g4::quant::quant_q8_1_vec(mixed_out, mixed_q8_out, tokens, d_model, stream);
            }
        }
    } else {
        if (blas != nullptr && tokens > 4) {
            blas->enqueue(w_up, scratch.lo_silu, scratch.gate, tokens, stream);
        } else {
            g4::quant::quant_gemv_decode(w_up, scratch.lo_silu, scratch.gate,
                                         tokens, stream, /*add_residual=*/false, mode);
        }
        hc_sigmoid_mix(scratch.xn, scratch.gate, mixed_out, tokens, hc, d_model, stream);
        if (mixed_q8_out != nullptr) {
            g4::quant::quant_q8_1_vec(mixed_out, mixed_q8_out, tokens, d_model, stream);
        }
    }
}

void hc_mix_forward(const float* res_hc,
                    const float* w_norm,
                    const g4::quant::TensorRef& w_down_or_down_inject,
                    const g4::quant::TensorRef& w_up,
                    float* mixed_out,
                    float* inject_out,
                    const HcMixScratch& scratch,
                    int tokens,
                    int hc,
                    int d_model,
                    int low_rank,
                    float eps,
                    hipStream_t stream,
                    g4::quant::QuantBlas* blas,
                    g4::quant::GemvActMode mode,
                    g4::quant::BlockQ8_1* mixed_q8_out) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    const bool can_fuse_down_q8 =
        (tokens <= 4) &&
        (mode == g4::quant::GemvActMode::q8_1_dp4a) &&
        (w_down_or_down_inject.dtype == g4::quant::GgmlType::Q8_0) &&
        (scratch.xn_q8 != nullptr) &&
        ((hc_dim % 32) == 0);

    hc_grouped_rmsnorm(res_hc, w_norm, scratch.xn,
                       can_fuse_down_q8 ? scratch.xn_q8 : nullptr,
                       tokens, hc, d_model, eps, stream);

    hc_mix_from_norm_forward(w_down_or_down_inject, w_up, mixed_out, inject_out,
                             scratch, tokens, hc, d_model, low_rank,
                             stream, blas, mode, mixed_q8_out);
}

void hc_combine_inplace(float* res_hc,
                        const float* block_out,
                        const float* inject,
                        int tokens,
                        int hc,
                        int d_model,
                        hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(block_out) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(hc_combine_inplace_vec4_kernel, dim3(blocks), dim3(256), 0, stream,
                           res_hc, block_out, inject, tokens, hc, d_vec4);
        hip_check(hipGetLastError(), "hc_combine_inplace_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(hc_combine_inplace_scalar_kernel, dim3(blocks), dim3(256), 0, stream,
                           res_hc, block_out, inject, tokens, hc, d_model);
        hip_check(hipGetLastError(), "hc_combine_inplace_scalar");
    }
}

void hc_combine_and_norm_q8_1(float* res_hc_inplace,
                              const float* block_out,
                              const float* inject,
                              const float* next_w_norm,
                              float* next_xn_out,
                              g4::quant::BlockQ8_1* next_xn_q8_out,
                              int tokens,
                              int hc,
                              int d_model,
                              float eps,
                              hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(hc_combine_and_norm_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           res_hc_inplace, block_out, inject, next_w_norm,
                           next_xn_out, next_xn_q8_out, hc, eps);
        hip_check(hipGetLastError(), "hc_combine_and_norm_2048");
    } else {
        hc_combine_inplace(res_hc_inplace, block_out, inject, tokens, hc, d_model, stream);
        hc_grouped_rmsnorm(res_hc_inplace, next_w_norm, next_xn_out, next_xn_q8_out,
                           tokens, hc, d_model, eps, stream);
    }
}

// ============================================================================
// Public Layer-1 PLE Host Helpers
// ============================================================================

void compute_ple_row_ids(const int32_t* tokens,
                         int num_tokens,
                         PleTokenHistory& history,
                         const PleHashConfig& cfg,
                         int32_t* out_row_ids) {
    if (num_tokens <= 0) return;
    if (cfg.ngram_size != 3 || cfg.heads_per_ngram != 8 || cfg.num_heads != 16) {
        throw std::invalid_argument("compute_ple_row_ids: unsupported PLE hash config");
    }

    const int32_t ple_eos = cfg.ple_eos_id;
    int32_t prev2 = history.prev2;
    int32_t prev1 = history.prev1;

    for (int i = 0; i < num_tokens; ++i) {
        const int32_t cur_tok = tokens[i];
        int64_t ctx[3];
        // Current token is NEVER cut even if cur_tok == ple_eos.
        ctx[0] = static_cast<int64_t>(cur_tok);

        // Predecessor 1 step back (p-1): cut on missing (<0) or ple_eos (248044).
        bool cut = (prev1 < 0) || (prev1 == ple_eos);
        ctx[1] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev1);

        // Predecessor 2 steps back (p-2): if already cut, stays ple_eos; else cut on <0 or ple_eos.
        cut = cut || (prev2 < 0) || (prev2 == ple_eos);
        ctx[2] = cut ? static_cast<int64_t>(ple_eos) : static_cast<int64_t>(prev2);

        const uint64_t m0 = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        const uint64_t mixed2 = m0 ^ (static_cast<uint64_t>(ctx[1]) * cfg.multipliers[1]);
        const uint64_t mixed3 = mixed2 ^ (static_cast<uint64_t>(ctx[2]) * cfg.multipliers[2]);

        int32_t* dst = out_row_ids + static_cast<size_t>(i) * 16u;
        for (int g = 0; g < 8; ++g) {
            dst[g] = static_cast<int32_t>(
                (mixed2 % cfg.head_vocab_sizes[static_cast<size_t>(g)]) +
                cfg.head_offsets[static_cast<size_t>(g)]);
        }
        for (int g = 0; g < 8; ++g) {
            const size_t h = static_cast<size_t>(8 + g);
            dst[h] = static_cast<int32_t>(
                (mixed3 % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]);
        }

        prev2 = prev1;
        prev1 = cur_tok;
    }

    history.prev2 = prev2;
    history.prev1 = prev1;
}

void dequant_iq4_nl_row_f32(const uint8_t* src72, float* dst128) noexcept {
    const int8_t* lut = g4::quant::host_kvalues_iq4nl();
    for (int b = 0; b < 4; ++b) {
        const uint8_t* blk = src72 + b * 18;
        uint16_t d_bits;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float d = host_fp16_bits_to_f32(d_bits);
        const uint8_t* qs = blk + 2;
        float* y = dst128 + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            y[j]      = d * static_cast<float>(lut[q & 0x0Fu]);
            y[j + 16] = d * static_cast<float>(lut[q >> 4]);
        }
    }
}

void dequant_iq4_nl_row_f16(const uint8_t* src72, uint16_t* dst128) noexcept {
    float tmp[kPleHeadDim];
    dequant_iq4_nl_row_f32(src72, tmp);
    for (int i = 0; i < kPleHeadDim; ++i) {
        dst128[i] = host_f32_to_fp16_bits(tmp[i]);
    }
}

PleRowCache::PleRowCache(size_t cache_mib) {
    if (cache_mib == 0) return;
    const size_t budget_bytes = cache_mib * (1024ull * 1024ull);
    const size_t set_bytes = kWays * sizeof(Slot) + sizeof(uint8_t);
    size_t max_sets = budget_bytes / set_bytes;
    if (max_sets < 1) max_sets = 1;
    // Round down to largest power-of-2 <= max_sets so total RAM stays strictly <= cache_mib.
    size_t pow2_sets = 1;
    while ((pow2_sets << 1) <= max_sets) {
        pow2_sets <<= 1;
    }
    num_sets_ = pow2_sets;
    set_mask_ = pow2_sets - 1;
    slots_.resize(num_sets_ * kWays);
    lru_.assign(num_sets_, 0u);
}

size_t PleRowCache::memory_bytes() const noexcept {
    return slots_.size() * sizeof(Slot) + lru_.size() * sizeof(uint8_t);
}

void PleRowCache::clear() noexcept {
    for (auto& s : slots_) s.row_id = -1;
    std::fill(lru_.begin(), lru_.end(), static_cast<uint8_t>(0u));
}

void PleRowCache::fetch_row(int32_t row_id, uint8_t* dst72, const PleRowReadFn& read_fn) {
    if (num_sets_ == 0) {
        ++misses_;
        read_fn(row_id, dst72);
        return;
    }
    // SplitMix-style 32-bit mix for uniform distribution across sets.
    uint32_t h = static_cast<uint32_t>(row_id);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;

    const size_t set_idx = static_cast<size_t>(h) & set_mask_;
    Slot* s0 = &slots_[set_idx * kWays];
    Slot* s1 = s0 + 1;

    if (s0->row_id == row_id) {
        ++hits_;
        lru_[set_idx] = 1u; // way 0 MRU -> evict way 1 next
        std::memcpy(dst72, s0->raw, kPleRowBytesIq4Nl);
        return;
    }
    if (s1->row_id == row_id) {
        ++hits_;
        lru_[set_idx] = 0u; // way 1 MRU -> evict way 0 next
        std::memcpy(dst72, s1->raw, kPleRowBytesIq4Nl);
        return;
    }

    ++misses_;
    read_fn(row_id, dst72);
    const size_t victim = (s0->row_id < 0) ? 0u : ((s1->row_id < 0) ? 1u : static_cast<size_t>(lru_[set_idx]));
    Slot* dst_slot = s0 + victim;
    dst_slot->row_id = row_id;
    std::memcpy(dst_slot->raw, dst72, kPleRowBytesIq4Nl);
    lru_[set_idx] = static_cast<uint8_t>(victim ^ 1u);
}

size_t gather_ple_embeddings_f32(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache,
                                 const PleRowReadFn& read_fn,
                                 float* out_emb) {
    if (num_tokens <= 0) return 0;
    const size_t total_slots = static_cast<size_t>(num_tokens) * kPleNumHeads;

    if (num_tokens == 1) {
        // Fast B=1 decode path: 16 rows are in disjoint head offset ranges so always unique.
        uint8_t raw[kPleRowBytesIq4Nl];
        for (int h = 0; h < kPleNumHeads; ++h) {
            const int32_t rid = row_ids[h];
            if (cache) cache->fetch_row(rid, raw, read_fn);
            else       read_fn(rid, raw);
            dequant_iq4_nl_row_f32(raw, out_emb + static_cast<size_t>(h) * kPleHeadDim);
        }
        return kPleNumHeads;
    }

    // Prefill chunk-wide deduplication: sort (row_id, slot_index) ascending for NVMe locality.
    std::vector<std::pair<int32_t, uint32_t>> order(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        order[i] = {row_ids[i], static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint8_t raw[kPleRowBytesIq4Nl];
    float deq[kPleHeadDim];
    size_t unique_count = 0;
    size_t i = 0;
    while (i < total_slots) {
        const int32_t rid = order[i].first;
        if (cache) cache->fetch_row(rid, raw, read_fn);
        else       read_fn(rid, raw);
        dequant_iq4_nl_row_f32(raw, deq);
        ++unique_count;

        do {
            const size_t slot = order[i].second;
            std::memcpy(out_emb + slot * kPleHeadDim, deq, sizeof(deq));
            ++i;
        } while (i < total_slots && order[i].first == rid);
    }
    return unique_count;
}

size_t gather_ple_embeddings_f16(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache,
                                 const PleRowReadFn& read_fn,
                                 uint16_t* out_emb) {
    if (num_tokens <= 0) return 0;
    const size_t total_slots = static_cast<size_t>(num_tokens) * kPleNumHeads;

    if (num_tokens == 1) {
        uint8_t raw[kPleRowBytesIq4Nl];
        for (int h = 0; h < kPleNumHeads; ++h) {
            const int32_t rid = row_ids[h];
            if (cache) cache->fetch_row(rid, raw, read_fn);
            else       read_fn(rid, raw);
            dequant_iq4_nl_row_f16(raw, out_emb + static_cast<size_t>(h) * kPleHeadDim);
        }
        return kPleNumHeads;
    }

    std::vector<std::pair<int32_t, uint32_t>> order(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        order[i] = {row_ids[i], static_cast<uint32_t>(i)};
    }
    std::sort(order.begin(), order.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    uint8_t raw[kPleRowBytesIq4Nl];
    uint16_t deq[kPleHeadDim];
    size_t unique_count = 0;
    size_t i = 0;
    while (i < total_slots) {
        const int32_t rid = order[i].first;
        if (cache) cache->fetch_row(rid, raw, read_fn);
        else       read_fn(rid, raw);
        dequant_iq4_nl_row_f16(raw, deq);
        ++unique_count;

        do {
            const size_t slot = order[i].second;
            std::memcpy(out_emb + slot * kPleHeadDim, deq, sizeof(deq));
            ++i;
        } while (i < total_slots && order[i].first == rid);
    }
    return unique_count;
}

// ============================================================================
// Public Layer-1 PLE GPU Launchers
// ============================================================================

void ple_gate_and_conv_norm(const float* key_proj,
                            const float* val_proj,
                            const float* res_hc,
                            const float* w_norm_key,
                            const float* w_norm_query,
                            const float* w_norm_conv,
                            float* gated_out,
                            float* normed_out,
                            int tokens,
                            int hc,
                            int d_model,
                            float eps,
                            hipStream_t stream) {
    if (tokens <= 0 || hc <= 0 || d_model <= 0) return;
    if (d_model == 2048) {
        hipLaunchKernelGGL(ple_gate_and_conv_norm_2048_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           key_proj, val_proj, res_hc,
                           w_norm_key, w_norm_query, w_norm_conv,
                           gated_out, normed_out, hc, eps);
        hip_check(hipGetLastError(), "ple_gate_and_conv_norm_2048");
    } else {
        hipLaunchKernelGGL(ple_gate_and_conv_norm_generic_kernel,
                           dim3(static_cast<unsigned>(hc), static_cast<unsigned>(tokens)),
                           dim3(256), 0, stream,
                           key_proj, val_proj, res_hc,
                           w_norm_key, w_norm_query, w_norm_conv,
                           gated_out, normed_out, hc, d_model, eps);
        hip_check(hipGetLastError(), "ple_gate_and_conv_norm_generic");
    }
}

void ple_dilated_conv1d_silu_add(const float* normed,
                                 const float* gated,
                                 const uint16_t* ple_conv1d_f16,
                                 float* conv_state,
                                 float* res_hc_inplace,
                                 int tokens,
                                 int channels,
                                 hipStream_t stream) {
    if (tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    hipLaunchKernelGGL(ple_dilated_conv1d_silu_add_kernel, dim3(blocks), dim3(256), 0, stream,
                       normed, gated, ple_conv1d_f16, conv_state, res_hc_inplace, tokens, channels);
    hip_check(hipGetLastError(), "ple_dilated_conv1d_silu_add");
}

void ple_forward(const float* emb,
                 const g4::quant::TensorRef& ple_key,
                 const g4::quant::TensorRef& ple_value,
                 const float* w_norm_key,
                 const float* w_norm_query,
                 const float* w_norm_conv,
                 const uint16_t* ple_conv1d_f16,
                 float* conv_state,
                 float* res_hc_inplace,
                 const PleForwardScratch& scratch,
                 int tokens,
                 int hc,
                 int d_model,
                 float eps,
                 hipStream_t stream,
                 g4::quant::QuantBlas* blas,
                 g4::quant::GemvActMode mode) {
    if (tokens <= 0) return;
    const int hc_dim = hc * d_model;
    if (ple_key.rows != hc_dim || ple_key.cols != kPleEmbDim) {
        throw std::invalid_argument("ple_forward: ple_key shape mismatch");
    }
    if (ple_value.rows != d_model || ple_value.cols != kPleEmbDim) {
        throw std::invalid_argument("ple_forward: ple_value shape mismatch");
    }

    if (blas != nullptr && tokens > 4) {
        blas->enqueue(ple_key, emb, scratch.key_proj, tokens, stream);
        blas->enqueue(ple_value, emb, scratch.val_proj, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(ple_key, emb, scratch.key_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
        g4::quant::quant_gemv_decode(ple_value, emb, scratch.val_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
    }

    ple_gate_and_conv_norm(scratch.key_proj, scratch.val_proj, res_hc_inplace,
                           w_norm_key, w_norm_query, w_norm_conv,
                           scratch.gated, scratch.normed,
                           tokens, hc, d_model, eps, stream);

    ple_dilated_conv1d_silu_add(scratch.normed, scratch.gated, ple_conv1d_f16,
                                conv_state, res_hc_inplace,
                                tokens, hc_dim, stream);
}

} // namespace g4::qwen4
