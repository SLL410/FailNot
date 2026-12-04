// MoE Router (256->top-8 softmax+renorm), Shared Expert, and Prefill Token-Expert
// Bucketing native HIP kernels for Qwen4-35B-A3B (qwen4exp).
//
// Semantics verified line-by-line against vendor/llama.cpp commit 054a1babf3f5 (MIT License):
//   - src/models/qwen4exp.cpp:1215-1263
//   - src/llama-graph.cpp:2284-2422 (softmax -> top-k -> renorm with clamp 2^-14)
//
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32) with
// zero VGPR/SGPR spills and zero compiler warnings.

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace g4::qwen4 {
namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(e));
    }
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int32_t dev_dp4a_s8(int32_t a, int32_t b, int32_t acc) {
#if G4_DEVICE_WMMA_GFX11 || G4_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#else
    const auto* pa = reinterpret_cast<const int8_t*>(&a);
    const auto* pb = reinterpret_cast<const int8_t*>(&b);
    return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ uint16_t dev_load_u16(const void* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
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

__device__ __forceinline__ float dev_fp16_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(static_cast<__half>(raw));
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
__device__ __forceinline__ float subwarp_reduce_max(float v) {
    if constexpr (Width >= 32) v = fmaxf(v, __shfl_xor(v, 16, 32));
    if constexpr (Width >= 16) v = fmaxf(v, __shfl_xor(v, 8, 32));
    if constexpr (Width >= 8)  v = fmaxf(v, __shfl_xor(v, 4, 32));
    if constexpr (Width >= 4)  v = fmaxf(v, __shfl_xor(v, 2, 32));
    if constexpr (Width >= 2)  v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ void wave32_argmax(float& val, int32_t& id) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov   = __shfl_xor(val, off, 32);
        const int32_t oi = __shfl_xor(id, off, 32);
        if (ov > val || (ov == val && oi < id)) {
            val = ov;
            id  = oi;
        }
    }
}

// ============================================================================
// Kernel 1a: Fast Zero-LDS Wave32 256-Expert Softmax + Top-8 + Renorm
// Grid: ((tokens + 3) / 4), Block: 128 (4 waves of 32; 1 wave per token).
// Each lane holds 8 experts in static scalar registers p0..p7 (0 VGPR spills).
// ============================================================================
__global__ __launch_bounds__(128)
void moe_router_softmax_topk_256_8_kernel(const float* __restrict__ logits,
                                          int32_t* __restrict__ top_ids,
                                          float* __restrict__ top_weights,
                                          int tokens) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int t    = static_cast<int>(blockIdx.x) * 4 + wave;
    if (t >= tokens) return;

    const float* row = logits + static_cast<size_t>(t) * 256u;

    const float v0 = row[lane + 0];
    const float v1 = row[lane + 32];
    const float v2 = row[lane + 64];
    const float v3 = row[lane + 96];
    const float v4 = row[lane + 128];
    const float v5 = row[lane + 160];
    const float v6 = row[lane + 192];
    const float v7 = row[lane + 224];

    float max_l = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                        fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    max_l = subwarp_reduce_max<32>(max_l);

    float p0 = __expf(v0 - max_l);
    float p1 = __expf(v1 - max_l);
    float p2 = __expf(v2 - max_l);
    float p3 = __expf(v3 - max_l);
    float p4 = __expf(v4 - max_l);
    float p5 = __expf(v5 - max_l);
    float p6 = __expf(v6 - max_l);
    float p7 = __expf(v7 - max_l);

    float sum_p = (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7);
    sum_p = subwarp_reduce_sum<32>(sum_p);
    const float inv_sum = 1.0f / sum_p;

    p0 *= inv_sum; p1 *= inv_sum; p2 *= inv_sum; p3 *= inv_sum;
    p4 *= inv_sum; p5 *= inv_sum; p6 *= inv_sum; p7 *= inv_sum;

    int32_t my_id = 0;
    float   my_p  = 0.0f;

    const float neg_inf = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        // Local argmax across lane's 8 experts (ascending IDs -> strict > preserves lower ID).
        float   best_p  = p0;
        int32_t best_id = lane + 0;
        if (p1 > best_p) { best_p = p1; best_id = lane + 32; }
        if (p2 > best_p) { best_p = p2; best_id = lane + 64; }
        if (p3 > best_p) { best_p = p3; best_id = lane + 96; }
        if (p4 > best_p) { best_p = p4; best_id = lane + 128; }
        if (p5 > best_p) { best_p = p5; best_id = lane + 160; }
        if (p6 > best_p) { best_p = p6; best_id = lane + 192; }
        if (p7 > best_p) { best_p = p7; best_id = lane + 224; }

        wave32_argmax(best_p, best_id);

        if (lane == k) {
            my_id = best_id;
            my_p  = best_p;
        }
        if (lane + 0   == best_id) p0 = neg_inf;
        if (lane + 32  == best_id) p1 = neg_inf;
        if (lane + 64  == best_id) p2 = neg_inf;
        if (lane + 96  == best_id) p3 = neg_inf;
        if (lane + 128 == best_id) p4 = neg_inf;
        if (lane + 160 == best_id) p5 = neg_inf;
        if (lane + 192 == best_id) p6 = neg_inf;
        if (lane + 224 == best_id) p7 = neg_inf;
    }

    const float w_sum = subwarp_reduce_sum<8>(my_p);
    const float denom = fmaxf(w_sum, kMoeNormMinSum);

    if (lane < 8) {
        const size_t out_idx = static_cast<size_t>(t) * 8u + static_cast<size_t>(lane);
        top_ids[out_idx]     = my_id;
        top_weights[out_idx] = my_p / denom;
    }
}

// ============================================================================
// Kernel 1b: Generic Softmax + Top-K + Renorm (num_experts <= 1024, top_k <= 32)
// Grid: (tokens), Block: 256 (8 waves of 32).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_softmax_topk_generic_kernel(const float* __restrict__ logits,
                                            int32_t* __restrict__ top_ids,
                                            float* __restrict__ top_weights,
                                            int num_experts,
                                            int top_k) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_probs[1024];
    __shared__ float   s_wave_val[8];
    __shared__ int32_t s_wave_id[8];
    __shared__ float   s_top_p[32];
    __shared__ int32_t s_top_id[32];

    const float* row = logits + static_cast<size_t>(t) * static_cast<size_t>(num_experts);

    float max_l = -INFINITY;
    for (int e = tid; e < num_experts; e += 256) {
        max_l = fmaxf(max_l, row[e]);
    }
    max_l = subwarp_reduce_max<32>(max_l);
    if (lane == 0) s_wave_val[wave] = max_l;
    __syncthreads();

    float global_max = (lane < 8) ? s_wave_val[lane] : -INFINITY;
    global_max = __shfl(subwarp_reduce_max<8>(global_max), 0, 32);

    float sum_p = 0.0f;
    for (int e = tid; e < num_experts; e += 256) {
        const float p = expf(row[e] - global_max);
        s_probs[e] = p;
        sum_p += p;
    }
    sum_p = subwarp_reduce_sum<32>(sum_p);
    if (lane == 0) s_wave_val[wave] = sum_p;
    __syncthreads();

    float global_sum = (lane < 8) ? s_wave_val[lane] : 0.0f;
    global_sum = __shfl(subwarp_reduce_sum<8>(global_sum), 0, 32);
    const float inv_sum = 1.0f / global_sum;

    for (int e = tid; e < num_experts; e += 256) {
        s_probs[e] *= inv_sum;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float   best_p  = -INFINITY;
        int32_t best_id = num_experts;
        for (int e = tid; e < num_experts; e += 256) {
            const float p = s_probs[e];
            if (p > best_p || (p == best_p && e < best_id)) {
                best_p  = p;
                best_id = e;
            }
        }
        wave32_argmax(best_p, best_id);
        if (lane == 0) {
            s_wave_val[wave] = best_p;
            s_wave_id[wave]  = best_id;
        }
        __syncthreads();

        if (tid == 0) {
            float   wp  = s_wave_val[0];
            int32_t wid = s_wave_id[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wave_val[w] > wp || (s_wave_val[w] == wp && s_wave_id[w] < wid)) {
                    wp  = s_wave_val[w];
                    wid = s_wave_id[w];
                }
            }
            s_top_p[k]   = wp;
            s_top_id[k]  = wid;
            s_probs[wid] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            w_sum += s_top_p[k];
        }
        const float denom = fmaxf(w_sum, kMoeNormMinSum);
        const size_t out_idx = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(tid);
        top_ids[out_idx]     = s_top_id[tid];
        top_weights[out_idx] = s_top_p[tid] / denom;
    }
}

// ============================================================================
// Kernel 1c: High-BW Fused F32 Router Projection + Softmax + Top-8 + Renorm
// Grid: (256 experts, tokens), Block: 128 (4 waves/expert -> 1,024 waves, 0 tail on 96 CUs!).
// Each lane loads 4 float4s (16 floats -> 128 * 16 = 2048 floats, 100% coalesced 128-bit loads).
// When done_counter != nullptr: last CTA runs zero-LDS wave32 softmax+top8+renorm in-kernel
// (1 launch total!) and self-resets done_counter[t] = 0 for hipGraph replay.
// ============================================================================
__device__ __forceinline__ void wave32_softmax_top8_renorm(const float* __restrict__ row,
                                                           int32_t* __restrict__ top_ids_row,
                                                           float* __restrict__ top_weights_row,
                                                           int lane) {
    const float v0 = row[lane + 0];
    const float v1 = row[lane + 32];
    const float v2 = row[lane + 64];
    const float v3 = row[lane + 96];
    const float v4 = row[lane + 128];
    const float v5 = row[lane + 160];
    const float v6 = row[lane + 192];
    const float v7 = row[lane + 224];

    float max_l = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                        fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
    max_l = subwarp_reduce_max<32>(max_l);

    float p0 = __expf(v0 - max_l);
    float p1 = __expf(v1 - max_l);
    float p2 = __expf(v2 - max_l);
    float p3 = __expf(v3 - max_l);
    float p4 = __expf(v4 - max_l);
    float p5 = __expf(v5 - max_l);
    float p6 = __expf(v6 - max_l);
    float p7 = __expf(v7 - max_l);

    float sum_p = (p0 + p1 + p2 + p3) + (p4 + p5 + p6 + p7);
    sum_p = subwarp_reduce_sum<32>(sum_p);
    const float inv_sum = 1.0f / sum_p;

    p0 *= inv_sum; p1 *= inv_sum; p2 *= inv_sum; p3 *= inv_sum;
    p4 *= inv_sum; p5 *= inv_sum; p6 *= inv_sum; p7 *= inv_sum;

    int32_t my_id = 0;
    float   my_p  = 0.0f;
    const float neg_inf = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float   best_p  = p0;
        int32_t best_id = lane + 0;
        if (p1 > best_p) { best_p = p1; best_id = lane + 32; }
        if (p2 > best_p) { best_p = p2; best_id = lane + 64; }
        if (p3 > best_p) { best_p = p3; best_id = lane + 96; }
        if (p4 > best_p) { best_p = p4; best_id = lane + 128; }
        if (p5 > best_p) { best_p = p5; best_id = lane + 160; }
        if (p6 > best_p) { best_p = p6; best_id = lane + 192; }
        if (p7 > best_p) { best_p = p7; best_id = lane + 224; }

        wave32_argmax(best_p, best_id);

        if (lane == k) {
            my_id = best_id;
            my_p  = best_p;
        }
        if (lane + 0   == best_id) p0 = neg_inf;
        if (lane + 32  == best_id) p1 = neg_inf;
        if (lane + 64  == best_id) p2 = neg_inf;
        if (lane + 96  == best_id) p3 = neg_inf;
        if (lane + 128 == best_id) p4 = neg_inf;
        if (lane + 160 == best_id) p5 = neg_inf;
        if (lane + 192 == best_id) p6 = neg_inf;
        if (lane + 224 == best_id) p7 = neg_inf;
    }

    const float w_sum = subwarp_reduce_sum<8>(my_p);
    const float denom = fmaxf(w_sum, kMoeNormMinSum);
    if (lane < 8) {
        top_ids_row[lane]     = my_id;
        top_weights_row[lane] = my_p / denom;
    }
}

// Grid: (64 CTAs = 4 experts/CTA, tokens), Block: 256 (8 waves = 2 waves/expert -> 512 waves).
// Loads x[2048] ONCE per 4 experts (4x X reuse) and reduces atomic completion to 64 CTAs!
__global__ __launch_bounds__(256)
void moe_router_f32_fused_256_kernel(const float* __restrict__ w_router_f32,
                                     const float* __restrict__ x,
                                     float* __restrict__ logits_scratch,
                                     int32_t* __restrict__ top_ids,
                                     float* __restrict__ top_weights,
                                     uint32_t* __restrict__ done_counter,
                                     int d_vec4) {
    const int e_base = static_cast<int>(blockIdx.x) * 4; // 0, 4, ..., 252
    const int t      = static_cast<int>(blockIdx.y);
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 5; // 0..7
    const int lane   = tid & 31;

    const float4* w4_0 = reinterpret_cast<const float4*>(w_router_f32) +
                         static_cast<size_t>(e_base + 0) * static_cast<size_t>(d_vec4);
    const float4* w4_1 = w4_0 + static_cast<size_t>(d_vec4);
    const float4* w4_2 = w4_1 + static_cast<size_t>(d_vec4);
    const float4* w4_3 = w4_2 + static_cast<size_t>(d_vec4);
    const float4* x4   = reinterpret_cast<const float4*>(x) +
                         static_cast<size_t>(t) * static_cast<size_t>(d_vec4);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = tid; i < d_vec4; i += 256) {
        const float4 xv = x4[i];
        const float4 v0 = w4_0[i];
        const float4 v1 = w4_1[i];
        const float4 v2 = w4_2[i];
        const float4 v3 = w4_3[i];
        a0 = __builtin_fmaf(v0.x, xv.x, __builtin_fmaf(v0.y, xv.y, __builtin_fmaf(v0.z, xv.z, __builtin_fmaf(v0.w, xv.w, a0))));
        a1 = __builtin_fmaf(v1.x, xv.x, __builtin_fmaf(v1.y, xv.y, __builtin_fmaf(v1.z, xv.z, __builtin_fmaf(v1.w, xv.w, a1))));
        a2 = __builtin_fmaf(v2.x, xv.x, __builtin_fmaf(v2.y, xv.y, __builtin_fmaf(v2.z, xv.z, __builtin_fmaf(v2.w, xv.w, a2))));
        a3 = __builtin_fmaf(v3.x, xv.x, __builtin_fmaf(v3.y, xv.y, __builtin_fmaf(v3.z, xv.z, __builtin_fmaf(v3.w, xv.w, a3))));
    }

    a0 = subwarp_reduce_sum<32>(a0);
    a1 = subwarp_reduce_sum<32>(a1);
    a2 = subwarp_reduce_sum<32>(a2);
    a3 = subwarp_reduce_sum<32>(a3);

    __shared__ float s_wave[4][8];
    if (lane == 0) {
        s_wave[0][wave] = a0;
        s_wave[1][wave] = a1;
        s_wave[2][wave] = a2;
        s_wave[3][wave] = a3;
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (wave == 0 && lane < 4) {
        const float sum = ((s_wave[lane][0] + s_wave[lane][1]) + (s_wave[lane][2] + s_wave[lane][3])) +
                          ((s_wave[lane][4] + s_wave[lane][5]) + (s_wave[lane][6] + s_wave[lane][7]));
        logits_scratch[static_cast<size_t>(t) * 256u + static_cast<size_t>(e_base + lane)] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        int last = 0;
        if (done_counter != nullptr) {
            __threadfence();
            const uint32_t prev = atomicAdd(&done_counter[t], 1u);
            if (prev == 63u) {
                done_counter[t] = 0u;
                last = 1;
            }
        }
        s_is_last = last;
    }
    __syncthreads();

    if (s_is_last != 0 && wave == 0) {
        wave32_softmax_top8_renorm(logits_scratch + static_cast<size_t>(t) * 256u,
                                   top_ids + static_cast<size_t>(t) * 8u,
                                   top_weights + static_cast<size_t>(t) * 8u,
                                   lane);
    }
}

// ============================================================================
// Kernel 2b & 2c: High-BW 2-Launch Fused Q8_0 Shared Expert Decode
//   Kernel 2b: Fused gate_shexp [512, 2048] + up_shexp [512, 2048] + SiLU*up
//              + CTA 0 simultaneously computes gate_scalar = sigmoid(dot(w_gate_inp, x))!
//              Grid: (d_ff / 2, tokens) = 256 CTAs x 128T = 1,024 waves (4x x_q8 reuse!).
//   Kernel 2c: Fused down_shexp [2048, 512] * gate_scalar + residual add into moe_out!
//              Grid: (d_model / 8, tokens) = 256 CTAs x 128T = 1,024 waves (2x s_hid reuse!).
// ============================================================================
template <bool HasPreQuantX>
__global__ __launch_bounds__(128)
void shexp_gate_up_silu_q8_0_kernel(const uint8_t* __restrict__ w_gate_q8_0,
                                    const uint8_t* __restrict__ w_up_q8_0,
                                    const float* __restrict__ w_gate_inp_shexp,
                                    const float* __restrict__ x_f32,
                                    const g4::quant::BlockQ8_1* __restrict__ x_q8,
                                    float* __restrict__ gate_scalar_out,
                                    float* __restrict__ hidden_out,
                                    int d_ff,
                                    int num_blocks) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);
    const int r0   = static_cast<int>(blockIdx.x) * 2;
    const int r1   = r0 + 1;

    // 1. Optional on-the-fly cooperative quantization of x[t, 0..2047] when x_q8 == nullptr.
    //    For d_model = 2048, num_blocks = 64 -> 64 * 40 B = 2,560 B LDS.
    __shared__ g4::quant::LdsQ8_1 s_x[64];
    const float* x_t = x_f32 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks * 32);

    if constexpr (!HasPreQuantX) {
        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        for (int b = grp; b < num_blocks; b += 16) {
            const float4 xv = dev_load_f4(x_t + b * 32 + sub8 * 4);
            quant_sub8_f4_to_lds_q8_1(xv, sub8, &s_x[b]);
        }
        __syncthreads();
    }

    // 2. CTA 0 piggybacks gate_scalar[t] = sigmoid(dot(w_gate_inp_shexp, x[t])) with 0 extra launches!
    __shared__ float s_wave[4][4]; // reused below for g0, u0, g1, u1 reductions
    if (blockIdx.x == 0) {
        const int d_vec4 = num_blocks * 8; // 512 for d_model=2048
        const float4* wg4 = reinterpret_cast<const float4*>(w_gate_inp_shexp);
        const float4* xt4 = reinterpret_cast<const float4*>(x_t);
        float s_acc = 0.0f;
        for (int i = tid; i < d_vec4; i += 128) {
            const float4 wv = wg4[i];
            const float4 xv = xt4[i];
            s_acc = __builtin_fmaf(wv.x, xv.x, s_acc);
            s_acc = __builtin_fmaf(wv.y, xv.y, s_acc);
            s_acc = __builtin_fmaf(wv.z, xv.z, s_acc);
            s_acc = __builtin_fmaf(wv.w, xv.w, s_acc);
        }
        s_acc = subwarp_reduce_sum<32>(s_acc);
        if (lane == 0) s_wave[0][wave] = s_acc;
        __syncthreads();
        if (tid == 0) {
            const float tot = (s_wave[0][0] + s_wave[0][1]) + (s_wave[0][2] + s_wave[0][3]);
            gate_scalar_out[t] = dev_sigmoid(tot);
        }
        __syncthreads();
    }

    // 3. Each lane owns block b = wave * 16 + (lane >> 1), sub2 = lane & 1 (for K=2048: 1 single iter!).
    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const uint8_t* wg_r0 = w_gate_q8_0 + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* wu_r0 = w_up_q8_0   + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* wg_r1 = (r1 < d_ff) ? (w_gate_q8_0 + static_cast<size_t>(r1) * row_bytes) : wg_r0;
    const uint8_t* wu_r1 = (r1 < d_ff) ? (w_up_q8_0   + static_cast<size_t>(r1) * row_bytes) : wu_r0;

    const g4::quant::BlockQ8_1* xq_row =
        HasPreQuantX ? (x_q8 + static_cast<size_t>(t) * static_cast<size_t>(num_blocks)) : nullptr;

    const int blk_off = wave * 16 + (lane >> 1);
    const int sub2    = lane & 1;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = blk_off; b < num_blocks; b += 64) {
        float xd;
        uint4 x4;
        if constexpr (HasPreQuantX) {
            const g4::quant::BlockQ8_1* xb = xq_row + b;
            xd = dev_fp16_bits_to_f32(xb->d);
            x4 = dev_load_u4(xb->qs + sub2 * 16);
        } else {
            xd = s_x[b].d;
            x4 = dev_load_u4(s_x[b].qs + sub2 * 16);
        }

        const size_t boff = static_cast<size_t>(b) * sizeof(g4::quant::BlockQ8_0);
        auto dot_row = [&](const uint8_t* w_row) -> float {
            const uint8_t* wb = w_row + boff;
            const float wd = dev_fp16_bits_to_f32(dev_load_u16(wb));
            const uint4 w4 = dev_load_u4(wb + 2 + sub2 * 16);
            int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
            idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
            return (wd * xd) * static_cast<float>(idot);
        };

        g0 += dot_row(wg_r0);
        u0 += dot_row(wu_r0);
        if (r1 < d_ff) {
            g1 += dot_row(wg_r1);
            u1 += dot_row(wu_r1);
        }
    }

    g0 = subwarp_reduce_sum<32>(g0);
    u0 = subwarp_reduce_sum<32>(u0);
    g1 = subwarp_reduce_sum<32>(g1);
    u1 = subwarp_reduce_sum<32>(u1);

    if (lane == 0) {
        s_wave[0][wave] = g0;
        s_wave[1][wave] = u0;
        s_wave[2][wave] = g1;
        s_wave[3][wave] = u1;
    }
    __syncthreads();

    if (tid == 0) {
        const float gv0 = (s_wave[0][0] + s_wave[0][1]) + (s_wave[0][2] + s_wave[0][3]);
        const float uv0 = (s_wave[1][0] + s_wave[1][1]) + (s_wave[1][2] + s_wave[1][3]);
        hidden_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + r0] = dev_silu(gv0) * uv0;
    } else if (tid == 1 && r1 < d_ff) {
        const float gv1 = (s_wave[2][0] + s_wave[2][1]) + (s_wave[2][2] + s_wave[2][3]);
        const float uv1 = (s_wave[3][0] + s_wave[3][1]) + (s_wave[3][2] + s_wave[3][3]);
        hidden_out[static_cast<size_t>(t) * static_cast<size_t>(d_ff) + r1] = dev_silu(gv1) * uv1;
    }
}

// Kernel 2c: Fused Q8_0 down_shexp [2048, 512] * gate_scalar + residual add into moe_out_inplace.
// Grid: ((d_model + 7) / 8, tokens), Block: 128 (4 waves; each wave owns 2 rows, 100% coalesced).
__global__ __launch_bounds__(128)
void shexp_down_add_q8_0_kernel(const uint8_t* __restrict__ w_down_q8_0,
                                const float* __restrict__ hidden,
                                const float* __restrict__ gate_scalar,
                                float* __restrict__ moe_out_inplace,
                                int d_model,
                                int num_blocks) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31;
    const int t    = static_cast<int>(blockIdx.y);

    // 1. Cooperatively quantize hidden[t, 0..511] (16 blocks) into 640 B LDS (1 float4/thread!).
    __shared__ g4::quant::LdsQ8_1 s_h[16];
    const float* h_t = hidden + static_cast<size_t>(t) * static_cast<size_t>(num_blocks * 32);
    {
        const int grp  = tid >> 3; // 0..15
        const int sub8 = tid & 7;  // 0..7
        if (grp < num_blocks) {
            const float4 hv = dev_load_f4(h_t + grp * 32 + sub8 * 4);
            quant_sub8_f4_to_lds_q8_1(hv, sub8, &s_h[grp]);
        }
    }
    __syncthreads();

    const int r0 = static_cast<int>(blockIdx.x) * 8 + wave * 2;
    const int r1 = r0 + 1;
    if (r0 >= d_model) return;

    const int blk  = lane >> 1; // 0..15
    const int sub2 = lane & 1;  // 0 or 1
    const float xd = s_h[blk].d;
    const uint4 x4 = dev_load_u4(s_h[blk].qs + sub2 * 16);

    const size_t row_bytes = static_cast<size_t>(num_blocks) * sizeof(g4::quant::BlockQ8_0);
    const size_t boff = static_cast<size_t>(blk) * sizeof(g4::quant::BlockQ8_0);

    auto dot_row = [&](int r) -> float {
        const uint8_t* wb = w_down_q8_0 + static_cast<size_t>(r) * row_bytes + boff;
        const float wd = dev_fp16_bits_to_f32(dev_load_u16(wb));
        const uint4 w4 = dev_load_u4(wb + 2 + sub2 * 16);
        int32_t idot = dev_dp4a_s8(static_cast<int32_t>(w4.x), static_cast<int32_t>(x4.x), 0);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.y), static_cast<int32_t>(x4.y), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.z), static_cast<int32_t>(x4.z), idot);
        idot = dev_dp4a_s8(static_cast<int32_t>(w4.w), static_cast<int32_t>(x4.w), idot);
        return (wd * xd) * static_cast<float>(idot);
    };

    const float p0 = subwarp_reduce_sum<32>(dot_row(r0));
    const float p1 = (r1 < d_model) ? subwarp_reduce_sum<32>(dot_row(r1)) : 0.0f;

    if (lane == 0) {
        const float g_sc = gate_scalar[t];
        float* out_t = moe_out_inplace + static_cast<size_t>(t) * static_cast<size_t>(d_model);
        out_t[r0] = __builtin_fmaf(g_sc, p0, out_t[r0]);
        if (r1 < d_model) {
            out_t[r1] = __builtin_fmaf(g_sc, p1, out_t[r1]);
        }
    }
}

// ============================================================================
// Kernel 2: Shared Expert Scalar Sigmoid Gate
// Grid: (tokens), Block: 256 (8 waves of 32).
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_gate_scalar_kernel(const float* __restrict__ w_gate_inp_shexp,
                                      const float* __restrict__ x,
                                      float* __restrict__ shared_gate_out,
                                      int d_model) {
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* x_t = x + static_cast<size_t>(t) * static_cast<size_t>(d_model);
    float acc = 0.0f;
    for (int d = tid; d < d_model; d += 256) {
        acc += w_gate_inp_shexp[d] * x_t[d];
    }
    acc = subwarp_reduce_sum<32>(acc);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = acc;
    __syncthreads();

    if (wave == 0) {
        float total = (lane < 8) ? s_wave[lane] : 0.0f;
        total = subwarp_reduce_sum<8>(total);
        if (lane == 0) {
            shared_gate_out[t] = dev_sigmoid(total);
        }
    }
}

// ============================================================================
// Kernel 3: Shared Expert SwiGLU & Gated Residual Add
// ============================================================================
__global__ __launch_bounds__(256)
void shared_expert_swiglu_kernel(const float* __restrict__ gate_proj,
                                 const float* __restrict__ up_proj,
                                 float* __restrict__ hidden_out,
                                 int total) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total) return;
    hidden_out[idx] = dev_silu(gate_proj[idx]) * up_proj[idx];
}

__global__ __launch_bounds__(256)
void shared_expert_gated_add_vec4_kernel(const float* __restrict__ moe_out,
                                         const float* __restrict__ shexp_down,
                                         const float* __restrict__ shared_gate,
                                         float* __restrict__ out,
                                         int tokens,
                                         int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const float g = shared_gate[t];
    const float4 m = reinterpret_cast<const float4*>(moe_out)[tid];
    const float4 s = reinterpret_cast<const float4*>(shexp_down)[tid];
    float4 r;
    r.x = m.x + g * s.x;
    r.y = m.y + g * s.y;
    r.z = m.z + g * s.z;
    r.w = m.w + g * s.w;
    reinterpret_cast<float4*>(out)[tid] = r;
}

__global__ __launch_bounds__(256)
void shared_expert_gated_add_scalar_kernel(const float* __restrict__ moe_out,
                                           const float* __restrict__ shexp_down,
                                           const float* __restrict__ shared_gate,
                                           float* __restrict__ out,
                                           int tokens,
                                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    out[tid] = moe_out[tid] + shared_gate[t] * shexp_down[tid];
}

// ============================================================================
// Kernel 4: Prefill Token-Expert Gather & Atomic-Free Weighted Reduction
// ============================================================================
__global__ __launch_bounds__(256)
void moe_gather_tokens_vec4_kernel(const float* __restrict__ x,
                                   const int32_t* __restrict__ sorted_token_ids,
                                   float* __restrict__ x_gathered,
                                   int total_assignments,
                                   int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = total_assignments * d_vec4;
    if (tid >= total) return;
    const int s = tid / d_vec4;
    const int v = tid - s * d_vec4;
    const int src_t = sorted_token_ids[s];
    reinterpret_cast<float4*>(x_gathered)[tid] =
        reinterpret_cast<const float4*>(x)[static_cast<size_t>(src_t) * d_vec4 + v];
}

__global__ __launch_bounds__(256)
void moe_gather_tokens_scalar_kernel(const float* __restrict__ x,
                                     const int32_t* __restrict__ sorted_token_ids,
                                     float* __restrict__ x_gathered,
                                     int total_assignments,
                                     int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = total_assignments * d_model;
    if (tid >= total) return;
    const int s = tid / d_model;
    const int d = tid - s * d_model;
    const int src_t = sorted_token_ids[s];
    x_gathered[tid] = x[static_cast<size_t>(src_t) * d_model + d];
}

__global__ __launch_bounds__(256)
void moe_gather_weighted_sum_vec4_kernel(const float* __restrict__ expert_outs,
                                         const int32_t* __restrict__ token_slot_to_sorted,
                                         const float* __restrict__ top_weights,
                                         float* __restrict__ out,
                                         int tokens,
                                         int top_k,
                                         int d_vec4) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_vec4;
    if (tid >= total) return;
    const int t = tid / d_vec4;
    const int v = tid - t * d_vec4;

    const float4* e4 = reinterpret_cast<const float4*>(expert_outs);
    const int32_t* slot_map = token_slot_to_sorted + static_cast<size_t>(t) * top_k;
    const float* w_t = top_weights + static_cast<size_t>(t) * top_k;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const float w = w_t[k];
        const int32_t s = slot_map[k];
        const float4 ev = e4[static_cast<size_t>(s) * d_vec4 + v];
        acc.x += w * ev.x;
        acc.y += w * ev.y;
        acc.z += w * ev.z;
        acc.w += w * ev.w;
    }
    reinterpret_cast<float4*>(out)[tid] = acc;
}

__global__ __launch_bounds__(256)
void moe_gather_weighted_sum_scalar_kernel(const float* __restrict__ expert_outs,
                                           const int32_t* __restrict__ token_slot_to_sorted,
                                           const float* __restrict__ top_weights,
                                           float* __restrict__ out,
                                           int tokens,
                                           int top_k,
                                           int d_model) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = tokens * d_model;
    if (tid >= total) return;
    const int t = tid / d_model;
    const int d = tid - t * d_model;

    const int32_t* slot_map = token_slot_to_sorted + static_cast<size_t>(t) * top_k;
    const float* w_t = top_weights + static_cast<size_t>(t) * top_k;

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc += w_t[k] * expert_outs[static_cast<size_t>(slot_map[k]) * d_model + d];
    }
    out[tid] = acc;
}

// ============================================================================
// Kernel 6: Zero-Sync Single-CTA GPU MoE Bucketing (num_experts == 256)
// Grid: 1 CTA, Block: 256 threads (8 wave32s; 1 thread per expert).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_build_buckets_gpu_256_kernel(const int32_t* __restrict__ top_ids,
                                      const float* __restrict__ top_weights,
                                      int32_t* __restrict__ expert_offsets,
                                      int32_t* __restrict__ sorted_token_ids,
                                      float* __restrict__ sorted_weights,
                                      int32_t* __restrict__ token_slot_to_sorted,
                                      int total_assignments,
                                      int top_k) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_wave_sums[8];
    __shared__ int32_t s_wave_prefix[8];

    s_counts[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_assignments; i += 256) {
        const int32_t e = top_ids[i];
        if (static_cast<uint32_t>(e) < 256u) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int32_t v = s_counts[tid];
    int32_t x = v;
    {
        int32_t t = __shfl_up(x, 1, 32);  if (lane >= 1)  x += t;
        t = __shfl_up(x, 2, 32);          if (lane >= 2)  x += t;
        t = __shfl_up(x, 4, 32);          if (lane >= 4)  x += t;
        t = __shfl_up(x, 8, 32);          if (lane >= 8)  x += t;
        t = __shfl_up(x, 16, 32);         if (lane >= 16) x += t;
    }
    if (lane == 31) s_wave_sums[wave] = x;
    __syncthreads();

    if (wave == 0) {
        const int32_t orig = (lane < 8) ? s_wave_sums[lane] : 0;
        int32_t w = orig;
        int32_t wt = __shfl_up(w, 1, 32); if (lane >= 1) w += wt;
        wt = __shfl_up(w, 2, 32);         if (lane >= 2) w += wt;
        wt = __shfl_up(w, 4, 32);         if (lane >= 4) w += wt;
        if (lane < 8) s_wave_prefix[lane] = w - orig;
    }
    __syncthreads();

    const int32_t excl = (x - v) + s_wave_prefix[wave];
    s_cursor[tid] = excl;
    expert_offsets[tid] = excl;
    if (tid == 0) expert_offsets[256] = total_assignments;
    __syncthreads();

    for (int i = tid; i < total_assignments; i += 256) {
        const int32_t e = top_ids[i];
        if (static_cast<uint32_t>(e) < 256u) {
            const int32_t dst = atomicAdd(&s_cursor[e], 1);
            sorted_token_ids[dst] = i / top_k;
            if (sorted_weights != nullptr && top_weights != nullptr) {
                sorted_weights[dst] = top_weights[i];
            }
            if (token_slot_to_sorted != nullptr) {
                token_slot_to_sorted[i] = dst;
            }
        }
    }
}

} // namespace

// ============================================================================
// Public MoE & Shared Expert Launchers
// ============================================================================

void moe_router_softmax_topk(const float* logits,
                             int32_t* top_ids,
                             float* top_weights,
                             int tokens,
                             int num_experts,
                             int top_k,
                             hipStream_t stream) {
    if (tokens <= 0) return;
    if (num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        throw std::invalid_argument("moe_router_softmax_topk: invalid num_experts or top_k");
    }
    if (num_experts == 256 && top_k == 8) {
        const int blocks = (tokens + 3) / 4;
        hipLaunchKernelGGL(moe_router_softmax_topk_256_8_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(128u), 0, stream,
                           logits, top_ids, top_weights, tokens);
        hip_check(hipGetLastError(), "moe_router_softmax_topk_256_8");
    } else {
        if (num_experts > 1024 || top_k > 32) {
            throw std::invalid_argument("moe_router_softmax_topk: generic path supports <= 1024 experts, <= 32 top_k");
        }
        hipLaunchKernelGGL(moe_router_softmax_topk_generic_kernel,
                           dim3(static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                           logits, top_ids, top_weights, num_experts, top_k);
        hip_check(hipGetLastError(), "moe_router_softmax_topk_generic");
    }
}

void moe_router_f32_fused_decode(const float* w_router_f32,
                                 const float* x,
                                 int32_t* top_ids,
                                 float* top_weights,
                                 float* logits_scratch,
                                 int tokens,
                                 int num_experts,
                                 int d_model,
                                 int top_k,
                                 hipStream_t stream,
                                 uint32_t* done_counter) {
    if (tokens <= 0) return;
    if (num_experts == 256 && top_k == 8 && (d_model & 3) == 0 && logits_scratch != nullptr) {
        hipLaunchKernelGGL(moe_router_f32_fused_256_kernel,
                           dim3(64u, static_cast<unsigned>(tokens)),
                           dim3(256u), 0, stream,
                           w_router_f32, x, logits_scratch, top_ids, top_weights,
                           done_counter, d_model >> 2);
        hip_check(hipGetLastError(), "moe_router_f32_fused_256");
        if (done_counter == nullptr) {
            moe_router_softmax_topk(logits_scratch, top_ids, top_weights, tokens,
                                    num_experts, top_k, stream);
        }
        return;
    }
    g4::quant::TensorRef w_ref{w_router_f32, g4::quant::GgmlType::F32, num_experts, d_model, 1};
    g4::quant::quant_gemv_decode(w_ref, x, logits_scratch, tokens, stream,
                                 /*add_residual=*/false, g4::quant::GemvActMode::fp32_ref);
    moe_router_softmax_topk(logits_scratch, top_ids, top_weights, tokens,
                            num_experts, top_k, stream);
}

void shared_expert_decode_fused_q8_0(const g4::quant::TensorRef& w_gate_shexp,
                                     const g4::quant::TensorRef& w_up_shexp,
                                     const g4::quant::TensorRef& w_down_shexp,
                                     const float* w_gate_inp_shexp,
                                     const float* x,
                                     const g4::quant::BlockQ8_1* x_q8,
                                     float* moe_out_inplace,
                                     float* scratch_gate_scalar,
                                     float* scratch_hidden,
                                     int tokens,
                                     hipStream_t stream) {
    if (tokens <= 0) return;
    const int d_model = w_gate_shexp.cols;
    const int d_ff    = w_gate_shexp.rows;
    if (w_gate_shexp.dtype != g4::quant::GgmlType::Q8_0 ||
        w_up_shexp.dtype != g4::quant::GgmlType::Q8_0 ||
        w_down_shexp.dtype != g4::quant::GgmlType::Q8_0 ||
        d_model != 2048 || d_ff != 512) {
        throw std::invalid_argument("shared_expert_decode_fused_q8_0: requires Q8_0 [512, 2048] / [2048, 512]");
    }
    const int blocks_k1 = (d_ff + 1) / 2;
    if (x_q8 != nullptr) {
        hipLaunchKernelGGL(shexp_gate_up_silu_q8_0_kernel<true>,
                           dim3(static_cast<unsigned>(blocks_k1), static_cast<unsigned>(tokens)),
                           dim3(128u), 0, stream,
                           w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0),
                           w_gate_inp_shexp, x, x_q8,
                           scratch_gate_scalar, scratch_hidden, d_ff, d_model / 32);
        hip_check(hipGetLastError(), "shexp_gate_up_silu_q8_0_preq");
    } else {
        hipLaunchKernelGGL(shexp_gate_up_silu_q8_0_kernel<false>,
                           dim3(static_cast<unsigned>(blocks_k1), static_cast<unsigned>(tokens)),
                           dim3(128u), 0, stream,
                           w_gate_shexp.expert_ptr(0), w_up_shexp.expert_ptr(0),
                           w_gate_inp_shexp, x, nullptr,
                           scratch_gate_scalar, scratch_hidden, d_ff, d_model / 32);
        hip_check(hipGetLastError(), "shexp_gate_up_silu_q8_0_otf");
    }

    const int blocks_k2 = (d_model + 7) / 8;
    hipLaunchKernelGGL(shexp_down_add_q8_0_kernel,
                       dim3(static_cast<unsigned>(blocks_k2), static_cast<unsigned>(tokens)),
                       dim3(128u), 0, stream,
                       w_down_shexp.expert_ptr(0), scratch_hidden, scratch_gate_scalar,
                       moe_out_inplace, d_model, d_ff / 32);
    hip_check(hipGetLastError(), "shexp_down_add_q8_0");
}

void shared_expert_gate_scalar(const float* w_gate_inp_shexp,
                               const float* x,
                               float* shared_gate_out,
                               int tokens,
                               int d_model,
                               hipStream_t stream) {
    if (tokens <= 0 || d_model <= 0) return;
    hipLaunchKernelGGL(shared_expert_gate_scalar_kernel,
                       dim3(static_cast<unsigned>(tokens)), dim3(256u), 0, stream,
                       w_gate_inp_shexp, x, shared_gate_out, d_model);
    hip_check(hipGetLastError(), "shared_expert_gate_scalar");
}

void shared_expert_swiglu(const float* gate_proj,
                          const float* up_proj,
                          float* hidden_out,
                          int tokens,
                          int d_ff,
                          hipStream_t stream) {
    if (tokens <= 0 || d_ff <= 0) return;
    const int total = tokens * d_ff;
    const int blocks = (total + 255) / 256;
    hipLaunchKernelGGL(shared_expert_swiglu_kernel,
                       dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                       gate_proj, up_proj, hidden_out, total);
    hip_check(hipGetLastError(), "shared_expert_swiglu");
}

void shared_expert_gated_add(const float* moe_out,
                             const float* shexp_down,
                             const float* shared_gate,
                             float* out,
                             int tokens,
                             int d_model,
                             hipStream_t stream) {
    if (tokens <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(moe_out) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(shexp_down) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(shared_expert_gated_add_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           moe_out, shexp_down, shared_gate, out, tokens, d_vec4);
        hip_check(hipGetLastError(), "shared_expert_gated_add_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(shared_expert_gated_add_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           moe_out, shexp_down, shared_gate, out, tokens, d_model);
        hip_check(hipGetLastError(), "shared_expert_gated_add_scalar");
    }
}

void shared_expert_gate_swiglu_add(const g4::quant::TensorRef& w_gate_shexp,
                                   const g4::quant::TensorRef& w_up_shexp,
                                   const g4::quant::TensorRef& w_down_shexp,
                                   const float* w_gate_inp_shexp,
                                   const float* x,
                                   float* moe_out_inplace,
                                   const SharedExpertScratch& scratch,
                                   int tokens,
                                   hipStream_t stream,
                                   g4::quant::QuantBlas* blas,
                                   g4::quant::GemvActMode mode) {
    if (tokens <= 0) return;
    const int d_model = w_gate_shexp.cols;
    const int d_ff    = w_gate_shexp.rows;
    if (w_up_shexp.rows != d_ff || w_up_shexp.cols != d_model ||
        w_down_shexp.rows != d_model || w_down_shexp.cols != d_ff) {
        throw std::invalid_argument("shared_expert_gate_swiglu_add: weight shape mismatch");
    }

    // 1. Ultra-fast 2-launch fused Q8_0 decode path (tokens <= 4, d_model=2048, d_ff=512).
    if (tokens <= 4 &&
        mode == g4::quant::GemvActMode::q8_1_dp4a &&
        w_gate_shexp.dtype == g4::quant::GgmlType::Q8_0 &&
        w_up_shexp.dtype == g4::quant::GgmlType::Q8_0 &&
        w_down_shexp.dtype == g4::quant::GgmlType::Q8_0 &&
        d_model == 2048 && d_ff == 512 &&
        scratch.gate_scalar != nullptr && scratch.hidden != nullptr) {
        shared_expert_decode_fused_q8_0(w_gate_shexp, w_up_shexp, w_down_shexp,
                                        w_gate_inp_shexp, x, nullptr,
                                        moe_out_inplace, scratch.gate_scalar, scratch.hidden,
                                        tokens, stream);
        return;
    }

    // 2. Scalar sigmoid gate: shared_gate[t] = sigmoid(w_gate_inp_shexp . x[t]).
    shared_expert_gate_scalar(w_gate_inp_shexp, x, scratch.gate_scalar, tokens, d_model, stream);

    // 3. Generic decode fast path (non-Q8_0 or fp32_ref, tokens <= 4, zero_ids != nullptr):
    //    Reuses g4_quant fused quant_moe_gate_up_silu + quant_moe_down_weighted_sum(add_residual=true)
    //    with top_k=1, expert_id=0, expert_weight=shared_gate -> zero intermediate [d_model] buffer!
    if (tokens <= 4 && scratch.zero_ids != nullptr) {
        g4::quant::quant_moe_gate_up_silu(w_gate_shexp, w_up_shexp, x,
                                          scratch.zero_ids, scratch.hidden,
                                          tokens, /*top_k=*/1, stream, mode);
        g4::quant::quant_moe_down_weighted_sum(w_down_shexp, scratch.hidden,
                                               scratch.zero_ids, scratch.gate_scalar,
                                               moe_out_inplace, tokens, /*top_k=*/1,
                                               stream, /*add_residual=*/true, mode);
        return;
    }

    // 3. Prefill / general path: QuantBlas (when tokens > 4) or quant_gemv_decode + SwiGLU + gated add.
    if (blas != nullptr && tokens > 4) {
        blas->enqueue(w_gate_shexp, x, scratch.gate_proj, tokens, stream);
        blas->enqueue(w_up_shexp, x, scratch.up_proj, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(w_gate_shexp, x, scratch.gate_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
        g4::quant::quant_gemv_decode(w_up_shexp, x, scratch.up_proj,
                                     tokens, stream, /*add_residual=*/false, mode);
    }
    shared_expert_swiglu(scratch.gate_proj, scratch.up_proj, scratch.hidden, tokens, d_ff, stream);

    if (blas != nullptr && tokens > 4) {
        blas->enqueue(w_down_shexp, scratch.hidden, scratch.down_out, tokens, stream);
    } else {
        g4::quant::quant_gemv_decode(w_down_shexp, scratch.hidden, scratch.down_out,
                                     tokens, stream, /*add_residual=*/false, mode);
    }
    shared_expert_gated_add(moe_out_inplace, scratch.down_out, scratch.gate_scalar,
                            moe_out_inplace, tokens, d_model, stream);
}

MoeBuckets build_moe_buckets(const int32_t* top_ids,
                             const float* top_weights,
                             int tokens,
                             int num_experts,
                             int top_k) {
    MoeBuckets b;
    b.tokens = tokens;
    b.num_experts = num_experts;
    b.top_k = top_k;
    b.expert_offsets.assign(static_cast<size_t>(num_experts) + 1u, 0);
    if (tokens <= 0 || num_experts <= 0 || top_k <= 0) {
        return b;
    }

    const size_t total = static_cast<size_t>(tokens) * static_cast<size_t>(top_k);
    std::vector<int32_t> counts(static_cast<size_t>(num_experts), 0);
    for (size_t i = 0; i < total; ++i) {
        const int32_t e = top_ids[i];
        if (e < 0 || e >= num_experts) {
            throw std::out_of_range("build_moe_buckets: expert_id out of range");
        }
        ++counts[static_cast<size_t>(e)];
    }

    b.active_experts.reserve(static_cast<size_t>(num_experts));
    int32_t running = 0;
    for (int e = 0; e < num_experts; ++e) {
        b.expert_offsets[static_cast<size_t>(e)] = running;
        const int32_t c = counts[static_cast<size_t>(e)];
        if (c > 0) {
            b.active_experts.push_back(e);
            running += c;
        }
    }
    b.expert_offsets[static_cast<size_t>(num_experts)] = running;

    b.sorted_token_ids.resize(total);
    b.sorted_weights.resize(total);
    b.token_slot_to_sorted.resize(total);

    std::vector<int32_t> write_pos(b.expert_offsets.begin(),
                                   b.expert_offsets.begin() + num_experts);
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const size_t flat = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int32_t e = top_ids[flat];
            const int32_t dst = write_pos[static_cast<size_t>(e)]++;
            b.sorted_token_ids[static_cast<size_t>(dst)] = t;
            b.sorted_weights[static_cast<size_t>(dst)]   = top_weights[flat];
            b.token_slot_to_sorted[flat]                 = dst;
        }
    }
    return b;
}

void moe_build_buckets_gpu(const int32_t* top_ids,
                           const float* top_weights,
                           int32_t* expert_offsets,
                           int32_t* sorted_token_ids,
                           float* sorted_weights,
                           int32_t* token_slot_to_sorted,
                           int tokens,
                           int num_experts,
                           int top_k,
                           hipStream_t stream) {
    if (tokens <= 0) return;
    if (num_experts != 256 || top_k <= 0) {
        throw std::invalid_argument("moe_build_buckets_gpu: requires num_experts == 256 and top_k > 0");
    }
    if (!top_ids || !expert_offsets || !sorted_token_ids) {
        throw std::invalid_argument("moe_build_buckets_gpu: null pointer");
    }
    const int total_assignments = tokens * top_k;
    hipLaunchKernelGGL(moe_build_buckets_gpu_256_kernel,
                       dim3(1u), dim3(256u), 0, stream,
                       top_ids, top_weights, expert_offsets,
                       sorted_token_ids, sorted_weights, token_slot_to_sorted,
                       total_assignments, top_k);
    hip_check(hipGetLastError(), "moe_build_buckets_gpu_256");
}

void moe_gather_tokens(const float* x,
                       const int32_t* sorted_token_ids,
                       float* x_gathered,
                       int total_assignments,
                       int d_model,
                       hipStream_t stream) {
    if (total_assignments <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(x_gathered) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = total_assignments * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_tokens_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           x, sorted_token_ids, x_gathered, total_assignments, d_vec4);
        hip_check(hipGetLastError(), "moe_gather_tokens_vec4");
    } else {
        const int total = total_assignments * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_tokens_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           x, sorted_token_ids, x_gathered, total_assignments, d_model);
        hip_check(hipGetLastError(), "moe_gather_tokens_scalar");
    }
}

void moe_gather_weighted_sum(const float* expert_outs,
                             const int32_t* token_slot_to_sorted,
                             const float* top_weights,
                             float* out,
                             int tokens,
                             int top_k,
                             int d_model,
                             hipStream_t stream) {
    if (tokens <= 0 || top_k <= 0 || d_model <= 0) return;
    if ((d_model & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(expert_outs) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
        const int d_vec4 = d_model >> 2;
        const int total = tokens * d_vec4;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_weighted_sum_vec4_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           expert_outs, token_slot_to_sorted, top_weights, out,
                           tokens, top_k, d_vec4);
        hip_check(hipGetLastError(), "moe_gather_weighted_sum_vec4");
    } else {
        const int total = tokens * d_model;
        const int blocks = (total + 255) / 256;
        hipLaunchKernelGGL(moe_gather_weighted_sum_scalar_kernel,
                           dim3(static_cast<unsigned>(blocks)), dim3(256u), 0, stream,
                           expert_outs, token_slot_to_sorted, top_weights, out,
                           tokens, top_k, d_model);
        hip_check(hipGetLastError(), "moe_gather_weighted_sum_scalar");
    }
}

} // namespace g4::qwen4
