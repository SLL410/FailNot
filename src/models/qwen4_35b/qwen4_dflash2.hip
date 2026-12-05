// Native DFlash 2 HIP kernels for Qwen4-35B-A3B.
// Engineered for AMD RDNA3 (gfx1100, wave32) and RDNA4 (gfx1201, wave32)
// with zero compiler warnings and zero VGPR/SGPR/scratch spills.
//
// Reference provenance:
//   vendor/llama.cpp commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License):
//     src/models/dflash.cpp, src/models/dflash2.cpp, common/speculative.cpp.

#include "g4/models/qwen4_dflash2.hpp"
#include "g4/gpu_arch.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/soa_repack.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace g4::dflash2_ops {
namespace {

inline void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("qwen4_dflash2 HIP ") + ctx + ": " + hipGetErrorString(e));
    }
}

inline void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::invalid_argument(std::string("qwen4_dflash2: ") + msg);
    }
}

// ============================================================================
// Wave32 Device Primitives (gfx1100 & gfx1201, Zero 64-bit Ballot Issues)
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

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ int32_t wave32_sum_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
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

__device__ __forceinline__ float dev_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Quantizes one 32-element block held across 32 lanes of a wave (lane l holds element l)
// into BlockQ8_1 (matching g4::quant::quant_q8_1_vec bit-for-bit).
__device__ __forceinline__ void wave32_store_q8_1_block(float val,
                                                        int lane,
                                                        quant::BlockQ8_1* dst_blk) {
    const float amax = wave32_max(fabsf(val));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = __float2int_rn(val * id);
    dst_blk->qs[lane] = static_cast<int8_t>(q);
    const int32_t sum_q = wave32_sum_i32(q);
    if (lane == 0) {
        const __half dh = __float2half(d);
        const __half sh = __float2half(d * static_cast<float>(sum_q));
        __builtin_memcpy(&dst_blk->d, &dh, sizeof(uint16_t));
        __builtin_memcpy(&dst_blk->s, &sh, sizeof(uint16_t));
    }
}

// Quantizes one 32-element block held across 8 consecutive lanes (4 floats/lane) into BlockQ8_1.
__device__ __forceinline__ void sub8_store_q8_1_block(float v0, float v1, float v2, float v3,
                                                      int sub8,
                                                      quant::BlockQ8_1* dst_blk) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q0 = __float2int_rn(v0 * id);
    const int32_t q1 = __float2int_rn(v1 * id);
    const int32_t q2 = __float2int_rn(v2 * id);
    const int32_t q3 = __float2int_rn(v3 * id);
    dst_blk->qs[sub8 * 4 + 0] = static_cast<int8_t>(q0);
    dst_blk->qs[sub8 * 4 + 1] = static_cast<int8_t>(q1);
    dst_blk->qs[sub8 * 4 + 2] = static_cast<int8_t>(q2);
    dst_blk->qs[sub8 * 4 + 3] = static_cast<int8_t>(q3);
    int32_t sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    if (sub8 == 0) {
        const __half dh = __float2half(d);
        const __half sh = __float2half(d * static_cast<float>(sum_q));
        __builtin_memcpy(&dst_blk->d, &dh, sizeof(uint16_t));
        __builtin_memcpy(&dst_blk->s, &sh, sizeof(uint16_t));
    }
}

__device__ __forceinline__ void load_half_blk32_q8_1(const quant::BlockQ8_1* __restrict__ b,
                                                     int sub2,
                                                     int32_t& u0, int32_t& u1,
                                                     int32_t& u2, int32_t& u3,
                                                     float& dx) {
    dx = __half2float(__ushort_as_half(dev_load_u16(&b->d)));
    const uint4 qv = dev_load_u4(b->qs + sub2 * 16);
    u0 = static_cast<int32_t>(qv.x);
    u1 = static_cast<int32_t>(qv.y);
    u2 = static_cast<int32_t>(qv.z);
    u3 = static_cast<int32_t>(qv.w);
}

using nt_u32x4 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));

__device__ __forceinline__ uint4 dev_load_u4_nt(const uint4* p) {
    const nt_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const nt_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <bool RowLocalSoA, bool NonTemporal = false>
__device__ __forceinline__ void load_half_blk32_q8_0(const uint8_t* __restrict__ row_ptr,
                                                     int cols,
                                                     int bi,
                                                     int sub2,
                                                     int32_t& w0, int32_t& w1,
                                                     int32_t& w2, int32_t& w3,
                                                     float& wd) {
    if constexpr (RowLocalSoA) {
        const uint4* wp = reinterpret_cast<const uint4*>(row_ptr) + bi * 2 + sub2;
        const uint4 wv = NonTemporal ? dev_load_u4_nt(wp) : *wp;
        const uint16_t* dp = reinterpret_cast<const uint16_t*>(row_ptr + cols) + bi;
        const uint16_t dbits = NonTemporal ? __builtin_nontemporal_load(dp) : *dp;
        wd = __half2float(__ushort_as_half(dbits));
        w0 = static_cast<int32_t>(wv.x);
        w1 = static_cast<int32_t>(wv.y);
        w2 = static_cast<int32_t>(wv.z);
        w3 = static_cast<int32_t>(wv.w);
    } else {
        const auto* wb = reinterpret_cast<const quant::BlockQ8_0*>(row_ptr) + bi;
        wd = __half2float(__ushort_as_half(dev_load_u16(&wb->d)));
        const uint4 wv = dev_load_u4(wb->qs + sub2 * 16);
        w0 = static_cast<int32_t>(wv.x);
        w1 = static_cast<int32_t>(wv.y);
        w2 = static_cast<int32_t>(wv.z);
        w3 = static_cast<int32_t>(wv.w);
    }
}

// ============================================================================
// 1. RMSNorm (+ Optional Fused BlockQ8_1 Quantization)
// ============================================================================

template <bool EmitQ8_1>
__global__ __launch_bounds__(256)
void k_dflash2_rmsnorm(const float* __restrict__ x,
                       const float* __restrict__ w,
                       float* __restrict__ out,
                       quant::BlockQ8_1* __restrict__ out_q8,
                       int cols,
                       float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const float* x_row = x + static_cast<size_t>(t) * cols;
    float* y_row = out + static_cast<size_t>(t) * cols;

    float sum_sq = 0.0f;
    for (int d = tid; d < cols; d += 256) {
        const float v = x_row[d];
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (wave == 0) {
        total_sq = (lane < 8) ? s_wave[lane] : 0.0f;
        total_sq = wave32_sum(total_sq);
        if (lane == 0) s_wave[0] = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    if constexpr (EmitQ8_1) {
        const int num_blk32 = cols >> 5;
        quant::BlockQ8_1* q_row = out_q8 + static_cast<size_t>(t) * num_blk32;
        for (int blk = wave; blk < num_blk32; blk += 8) {
            const int d = blk * 32 + lane;
            const float yv = x_row[d] * inv_rms * w[d];
            y_row[d] = yv;
            wave32_store_q8_1_block(yv, lane, q_row + blk);
        }
    } else {
        for (int d = tid; d < cols; d += 256) {
            y_row[d] = x_row[d] * inv_rms * w[d];
        }
    }
}

// ============================================================================
// 2. Exact 2-Tap Grouped Dynamic Causal Depthwise Conv (side=0/1)
// ============================================================================

template <bool HasResidual, bool EmitQ8_1>
__global__ __launch_bounds__(256)
void k_dflash2_conv_2tap(const float* __restrict__ hidden,
                         const float* __restrict__ dynamic,
                         const float* __restrict__ base,
                         float* __restrict__ out,
                         const float* __restrict__ residual,
                         quant::BlockQ8_1* __restrict__ out_q8,
                         int hidden_size,
                         int group_size,
                         int side,
                         int block_size) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x) * 256 + tid;
    if (d >= hidden_size) return;

    const int n_groups = hidden_size / group_size;
    const int g = d / group_size;
    const int base_off0 = (side * 2 + 0) * hidden_size + d;
    const int base_off1 = (side * 2 + 1) * hidden_size + d;
    const int dyn_base = t * (4 * n_groups);
    const int dyn_off0 = dyn_base + (side * 2 + 0) * n_groups + g;
    const int dyn_off1 = dyn_base + (side * 2 + 1) * n_groups + g;

    const float w0 = base[base_off0] + dynamic[dyn_off0];
    const float w1 = base[base_off1] + dynamic[dyn_off1];

    const int t_loc = (block_size > 0) ? (t % block_size) : t;
    const size_t idx = static_cast<size_t>(t) * hidden_size + d;
    const float x_cur = hidden[idx];
    const float x_prev = (t_loc > 0) ? hidden[idx - hidden_size] : 0.0f;
    const float y_val = __builtin_fmaf(w1, x_prev, w0 * x_cur);

    if constexpr (HasResidual) {
        out[idx] = residual[idx] + y_val;
    } else {
        out[idx] = y_val;
        if constexpr (EmitQ8_1) {
            const int num_blk32 = hidden_size >> 5;
            const int blk = d >> 5;
            wave32_store_q8_1_block(y_val, lane, out_q8 + static_cast<size_t>(t) * num_blk32 + blk);
        }
    }
}

// Fused side=1 conv_2tap + residual add + next RMSNorm (+ optional BlockQ8_1 + optional non-anchor compaction).
// Eliminates 10 kernel launches and 10 [B, 2048] FP32 DRAM round-trips per draft pass!
// Grid: (n_tokens), Block: 256 (8 waves of 32). Requires hidden_size == 2048 (64 blocks of 32 = 8 blocks/wave).
template <bool EmitQ8_1, bool HasCompact>
__global__ __launch_bounds__(256)
void k_dflash2_conv_2tap_res_rmsnorm(const float* __restrict__ hidden,
                                     const float* __restrict__ dynamic,
                                     const float* __restrict__ base,
                                     const float* __restrict__ residual,
                                     const float* __restrict__ norm_w,
                                     float* __restrict__ out_res,
                                     float* __restrict__ out_norm,
                                     quant::BlockQ8_1* __restrict__ out_q8,
                                     float* __restrict__ out_compact_f32,
                                     quant::BlockQ8_1* __restrict__ out_compact_q8,
                                     int block_size,
                                     int hidden_size,
                                     int group_size,
                                     int side,
                                     float eps) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int s_idx = (block_size > 0) ? (t / block_size) : 0;
    const int t_loc = (block_size > 0) ? (t % block_size) : t;
    const int n_groups = hidden_size / group_size;
    const int dyn_base = t * (4 * n_groups);
    const int num_blk32 = hidden_size >> 5; // 64 for H=2048
    const size_t row_off = static_cast<size_t>(t) * hidden_size;

    float h_vals[8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int blk = k * 8 + wave;
        const int d = blk * 32 + lane;
        const int g = d / group_size;
        const float w0 = base[(side * 2 + 0) * hidden_size + d] + dynamic[dyn_base + (side * 2 + 0) * n_groups + g];
        const float w1 = base[(side * 2 + 1) * hidden_size + d] + dynamic[dyn_base + (side * 2 + 1) * n_groups + g];
        const float x_cur = hidden[row_off + d];
        const float x_prev = (t_loc > 0) ? hidden[row_off - hidden_size + d] : 0.0f;
        const float h_new = residual[row_off + d] + __builtin_fmaf(w1, x_prev, w0 * x_cur);
        if (out_res != nullptr) {
            out_res[row_off + d] = h_new;
        }
        h_vals[k] = h_new;
        sum_sq = __builtin_fmaf(h_new, h_new, sum_sq);
    }
    sum_sq = wave32_sum(sum_sq);

    __shared__ float s_wave[8];
    if (lane == 0) s_wave[wave] = sum_sq;
    __syncthreads();

    if (wave == 0) {
        float total_sq = (lane < 8) ? s_wave[lane] : 0.0f;
        total_sq = wave32_sum(total_sq);
        if (lane == 0) s_wave[0] = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave[0];

    const bool write_compact = HasCompact && (t_loc > 0);
    const size_t compact_row = write_compact
        ? (static_cast<size_t>(s_idx) * static_cast<size_t>(block_size - 1) + static_cast<size_t>(t_loc - 1))
        : 0u;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int blk = k * 8 + wave;
        const int d = blk * 32 + lane;
        const float yv = h_vals[k] * inv_rms * norm_w[d];
        if (out_norm != nullptr) {
            out_norm[row_off + d] = yv;
        }
        if constexpr (EmitQ8_1) {
            if (out_q8 != nullptr) {
                wave32_store_q8_1_block(yv, lane, out_q8 + static_cast<size_t>(t) * num_blk32 + blk);
            }
        }
        if constexpr (HasCompact) {
            if (write_compact) {
                if (out_compact_f32 != nullptr) {
                    out_compact_f32[compact_row * hidden_size + d] = yv;
                }
                if (out_compact_q8 != nullptr) {
                    wave32_store_q8_1_block(yv, lane, out_compact_q8 + compact_row * num_blk32 + blk);
                }
            }
        }
    }
}

// ============================================================================
// 3. Headwise RMSNorm + NeoX-128 RoPE + Ring Injection (D=128)
// ============================================================================

__device__ __forceinline__ void apply_neox128_norm_rope_lane(
    float& v0, float& v1, float& v2, float& v3,
    const float* __restrict__ norm_w,
    int lane,
    int pos,
    float eps,
    float log2_theta_scale) {
    // Lane owns indices: lane, lane+32, lane+64, lane+96
    // Pair A: (lane, lane+64) -> (v0, v2)
    // Pair B: (lane+32, lane+96) -> (v1, v3)
    float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    sq = wave32_sum(sq);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    v0 *= inv_rms * norm_w[lane];
    v1 *= inv_rms * norm_w[lane + 32];
    v2 *= inv_rms * norm_w[lane + 64];
    v3 *= inv_rms * norm_w[lane + 96];

    const float theta0 = static_cast<float>(pos) * exp2f(static_cast<float>(lane) * log2_theta_scale);
    const float theta1 = static_cast<float>(pos) * exp2f(static_cast<float>(lane + 32) * log2_theta_scale);
    float s0, c0, s1, c1;
    sincosf(theta0, &s0, &c0);
    sincosf(theta1, &s1, &c1);

    const float r0 = v0 * c0 - v2 * s0;
    const float r2 = v0 * s0 + v2 * c0;
    const float r1 = v1 * c1 - v3 * s1;
    const float r3 = v1 * s1 + v3 * c1;
    v0 = r0;
    v1 = r1;
    v2 = r2;
    v3 = r3;
}

__global__ __launch_bounds__(64)
void k_dflash2_kv_inject_ring(const float* __restrict__ k_raw,
                              const float* __restrict__ v_raw,
                              const float* __restrict__ k_norm_w,
                              __half* __restrict__ k_ring,
                              __half* __restrict__ v_ring,
                              int pos_start,
                              int kv_heads,
                              int sliding_window,
                              float rms_eps,
                              float log2_theta_scale,
                              const DFlash2InjectDeviceParams* __restrict__ d_params) {
    // Grid: (n_tokens), Block: (kv_heads * 32) = 64 threads for kv_heads=2
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_h = tid >> 5;
    const int lane = tid & 31;
    if (kv_h >= kv_heads) return;

    const int eff_pos_start = (d_params != nullptr) ? d_params->pos_start : pos_start;
    const int pos = eff_pos_start + t;
    const int ring_slot = pos % sliding_window;

    const size_t src_off = (static_cast<size_t>(t) * kv_heads + kv_h) * 128u;
    const float* kp = k_raw + src_off;
    const float* vp = v_raw + src_off;

    float k0 = kp[lane];
    float k1 = kp[lane + 32];
    float k2 = kp[lane + 64];
    float k3 = kp[lane + 96];

    apply_neox128_norm_rope_lane(k0, k1, k2, k3, k_norm_w, lane, pos, rms_eps, log2_theta_scale);

    const size_t dst_off = (static_cast<size_t>(kv_h) * sliding_window + ring_slot) * 128u;
    __half* k_dst = k_ring + dst_off;
    __half* v_dst = v_ring + dst_off;

    k_dst[lane]      = __float2half(k0);
    k_dst[lane + 32] = __float2half(k1);
    k_dst[lane + 64] = __float2half(k2);
    k_dst[lane + 96] = __float2half(k3);

    v_dst[lane]      = __float2half(vp[lane]);
    v_dst[lane + 32] = __float2half(vp[lane + 32]);
    v_dst[lane + 64] = __float2half(vp[lane + 64]);
    v_dst[lane + 96] = __float2half(vp[lane + 96]);
}

__global__ __launch_bounds__(64)
void k_dflash2_qk_norm_rope(float* __restrict__ q_blk,
                            float* __restrict__ k_blk,
                            const float* __restrict__ q_norm_w,
                            const float* __restrict__ k_norm_w,
                            int pos_start,
                            int q_heads,
                            int kv_heads,
                            float rms_eps,
                            float log2_theta_scale,
                            const DFlash2DraftDeviceParams* __restrict__ d_params) {
    // Grid: ((q_heads + kv_heads + 1) / 2, n_tokens), Block: 64 (2 waves, 1 head per wave)
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_global = static_cast<int>(blockIdx.x) * 2 + (tid >> 5);
    const int lane = tid & 31;
    const int total_heads = q_heads + kv_heads;
    if (head_global >= total_heads) return;

    const int eff_pos_start = (d_params != nullptr) ? d_params->pos_start : pos_start;
    const int pos = eff_pos_start + t;
    const bool is_q = (head_global < q_heads);
    const int h = is_q ? head_global : (head_global - q_heads);
    float* ptr = is_q
        ? (q_blk + (static_cast<size_t>(t) * q_heads + h) * 128u)
        : (k_blk + (static_cast<size_t>(t) * kv_heads + h) * 128u);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float v0 = ptr[lane];
    float v1 = ptr[lane + 32];
    float v2 = ptr[lane + 64];
    float v3 = ptr[lane + 96];

    apply_neox128_norm_rope_lane(v0, v1, v2, v3, nw, lane, pos, rms_eps, log2_theta_scale);

    ptr[lane]      = v0;
    ptr[lane + 32] = v1;
    ptr[lane + 64] = v2;
    ptr[lane + 96] = v3;
}

__global__ __launch_bounds__(64)
void k_dflash2_kv_inject_ring_batch(const float* __restrict__ k_raw,
                                    const float* __restrict__ v_raw,
                                    const float* __restrict__ k_norm_w,
                                    __half* __restrict__ kv_arena,
                                    size_t sess_stride_halves,
                                    size_t layer_k_off_halves,
                                    size_t layer_v_off_halves,
                                    int kv_heads,
                                    int sliding_window,
                                    float rms_eps,
                                    float log2_theta_scale,
                                    const DFlash2BatchInjectDeviceParams* __restrict__ d_batch_params) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kv_h = tid >> 5;
    const int lane = tid & 31;
    if (kv_h >= kv_heads) return;

    const DFlash2BatchInjectTokenMeta meta = d_batch_params->tok[t];
    const int sess_id = meta.session_id;
    const int pos = meta.pos;
    const int ring_slot = pos % sliding_window;

    const size_t src_off = (static_cast<size_t>(t) * kv_heads + kv_h) * 128u;
    const float* kp = k_raw + src_off;
    const float* vp = v_raw + src_off;

    float k0 = kp[lane];
    float k1 = kp[lane + 32];
    float k2 = kp[lane + 64];
    float k3 = kp[lane + 96];

    apply_neox128_norm_rope_lane(k0, k1, k2, k3, k_norm_w, lane, pos, rms_eps, log2_theta_scale);

    const size_t sess_base = static_cast<size_t>(sess_id) * sess_stride_halves;
    const size_t slot_off = (static_cast<size_t>(kv_h) * sliding_window + ring_slot) * 128u;
    __half* k_dst = kv_arena + sess_base + layer_k_off_halves + slot_off;
    __half* v_dst = kv_arena + sess_base + layer_v_off_halves + slot_off;

    k_dst[lane]      = __float2half(k0);
    k_dst[lane + 32] = __float2half(k1);
    k_dst[lane + 64] = __float2half(k2);
    k_dst[lane + 96] = __float2half(k3);

    v_dst[lane]      = __float2half(vp[lane]);
    v_dst[lane + 32] = __float2half(vp[lane + 32]);
    v_dst[lane + 64] = __float2half(vp[lane + 64]);
    v_dst[lane + 96] = __float2half(vp[lane + 96]);
}

__global__ __launch_bounds__(64)
void k_dflash2_qk_norm_rope_batch(float* __restrict__ q_blk,
                                  float* __restrict__ k_blk,
                                  const float* __restrict__ q_norm_w,
                                  const float* __restrict__ k_norm_w,
                                  int block_size,
                                  int q_heads,
                                  int kv_heads,
                                  float rms_eps,
                                  float log2_theta_scale,
                                  const DFlash2BatchDraftDeviceParams* __restrict__ d_batch_params) {
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int head_global = static_cast<int>(blockIdx.x) * 2 + (tid >> 5);
    const int lane = tid & 31;
    const int total_heads = q_heads + kv_heads;
    if (head_global >= total_heads) return;

    const int s_idx = t / block_size;
    const int t_loc = t - s_idx * block_size;
    const int pos = d_batch_params->sess[s_idx].pos_start + t_loc;
    const bool is_q = (head_global < q_heads);
    const int h = is_q ? head_global : (head_global - q_heads);
    float* ptr = is_q
        ? (q_blk + (static_cast<size_t>(t) * q_heads + h) * 128u)
        : (k_blk + (static_cast<size_t>(t) * kv_heads + h) * 128u);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float v0 = ptr[lane];
    float v1 = ptr[lane + 32];
    float v2 = ptr[lane + 64];
    float v3 = ptr[lane + 96];

    apply_neox128_norm_rope_lane(v0, v1, v2, v3, nw, lane, pos, rms_eps, log2_theta_scale);

    ptr[lane]      = v0;
    ptr[lane + 32] = v1;
    ptr[lane + 64] = v2;
    ptr[lane + 96] = v3;
}

// ============================================================================
// 4. Causal Sliding-Window Attention (W=2048 Ring + Ephemeral Causal Block KV)
// ============================================================================

__global__ __launch_bounds__(128)
void k_dflash2_causal_swa_attn(const float* __restrict__ q_blk,
                               const float* __restrict__ k_blk,
                               const float* __restrict__ v_blk,
                               const __half* __restrict__ k_ring,
                               const __half* __restrict__ v_ring,
                               float* __restrict__ out,
                               int pos_start,
                               int ctx_pos_begin,
                               int q_heads,
                               int kv_heads,
                               int sliding_window) {
    // Grid: (q_heads, n_tokens), Block: 128 (4 waves of 32).
    // Each lane owns 4 contiguous head dims: [lane*4 .. lane*4+3].
    const int q_h = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int gqa_ratio = q_heads / kv_heads;
    const int kv_h = q_h / gqa_ratio;
    constexpr float kScale = 0.08838834764831844f; // 1.0 / sqrt(128.0)

    const float4 qv = reinterpret_cast<const float4*>(
        q_blk + (static_cast<size_t>(t) * q_heads + q_h) * 128u)[lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const int pos_q = pos_start + t;
    const int swa_min = pos_q - (sliding_window - 1);
    const int k_min = (swa_min > ctx_pos_begin) ? swa_min : ctx_pos_begin;

    const __half* k_ring_h = k_ring + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const __half* v_ring_h = v_ring + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const bool pow2_win = (sliding_window & (sliding_window - 1)) == 0;
    const int win_mask = sliding_window - 1;

    // 1. Attend over cached target context ring [k_min .. pos_start - 1]
    for (int p = k_min + wave; p < pos_start; p += 4) {
        const int slot = pow2_win ? (p & win_mask) : (p % sliding_window);
        const size_t off = static_cast<size_t>(slot) * 128u + lane * 4;
        const uint2 kh_raw = *reinterpret_cast<const uint2*>(k_ring_h + off);
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&kh_raw.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&kh_raw.y);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);

        float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        const float score = wave32_sum(dot) * kScale;

        const uint2 vh_raw = *reinterpret_cast<const uint2*>(v_ring_h + off);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&vh_raw.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&vh_raw.y);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_i = __builtin_fmaf(l_i, alpha, beta);
        a0 = __builtin_fmaf(a0, alpha, beta * vf0.x);
        a1 = __builtin_fmaf(a1, alpha, beta * vf0.y);
        a2 = __builtin_fmaf(a2, alpha, beta * vf1.x);
        a3 = __builtin_fmaf(a3, alpha, beta * vf1.y);
        m_i = m_new;
    }

    // 2. Attend strictly causally over ephemeral block KV [0 .. t]
    for (int j = wave; j <= t; j += 4) {
        const size_t blk_off = (static_cast<size_t>(j) * kv_heads + kv_h) * 128u;
        const float4 kv = reinterpret_cast<const float4*>(k_blk + blk_off)[lane];
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        const float score = wave32_sum(dot) * kScale;

        const float4 vv = reinterpret_cast<const float4*>(v_blk + blk_off)[lane];
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_i = __builtin_fmaf(l_i, alpha, beta);
        a0 = __builtin_fmaf(a0, alpha, beta * vv.x);
        a1 = __builtin_fmaf(a1, alpha, beta * vv.y);
        a2 = __builtin_fmaf(a2, alpha, beta * vv.z);
        a3 = __builtin_fmaf(a3, alpha, beta * vv.w);
        m_i = m_new;
    }

    // 3. Merge 4 waves in LDS
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    if (lane == 0) {
        s_m[wave] = m_i;
        s_l[wave] = l_i;
    }
    s_o[wave][lane * 4 + 0] = a0;
    s_o[wave][lane * 4 + 1] = a1;
    s_o[wave][lane * 4 + 2] = a2;
    s_o[wave][lane * 4 + 3] = a3;
    __syncthreads();

    if (wave == 0) {
        float m_all = s_m[0];
        m_all = fmaxf(m_all, s_m[1]);
        m_all = fmaxf(m_all, s_m[2]);
        m_all = fmaxf(m_all, s_m[3]);

        float w_f[4];
        float l_all = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            w_f[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * w_f[w];
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            o0 = __builtin_fmaf(s_o[w][lane * 4 + 0], w_f[w], o0);
            o1 = __builtin_fmaf(s_o[w][lane * 4 + 1], w_f[w], o1);
            o2 = __builtin_fmaf(s_o[w][lane * 4 + 2], w_f[w], o2);
            o3 = __builtin_fmaf(s_o[w][lane * 4 + 3], w_f[w], o3);
        }
        float4* out_ptr = reinterpret_cast<float4*>(
            out + (static_cast<size_t>(t) * q_heads + q_h) * 128u);
        out_ptr[lane] = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

// High-BW GQA-8 KV-shared Split-KV (S=8) Causal SWA Attention:
//   Grid: (kv_heads=2, n_tokens=B, kDFlash2AttnSplits=8), Block: 256 (8 waves = 8 Q heads per KV head!).
//   All 8 Q heads share 1 cooperative 8-token KV tile load into 4 KiB LDS (8x less KV DRAM traffic!).
//   Split 0 appends ephemeral FP32 block KV [0..t] directly with zero FP16 truncation.
__global__ __launch_bounds__(256)
void k_dflash2_causal_swa_attn_split_gqa8(const float* __restrict__ q_blk,
                                          const float* __restrict__ k_blk,
                                          const float* __restrict__ v_blk,
                                          const __half* __restrict__ k_ring,
                                          const __half* __restrict__ v_ring,
                                          float* __restrict__ split_m,
                                          float* __restrict__ split_l,
                                          float* __restrict__ split_o,
                                          int pos_start,
                                          int ctx_pos_begin,
                                          int q_heads,
                                          int kv_heads,
                                          int sliding_window,
                                          const DFlash2DraftDeviceParams* __restrict__ d_params) {
    const int kv_h  = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5; // 0..7 (8 Q heads per KV head)
    const int lane  = tid & 31; // 4 contiguous dims/lane
    const int q_h   = kv_h * 8 + wave;

    const int eff_pos_start = (d_params != nullptr) ? d_params->pos_start : pos_start;
    const int eff_ctx_begin = (d_params != nullptr) ? d_params->ctx_pos_begin : ctx_pos_begin;

    const int pos_q   = eff_pos_start + t;
    const int swa_min = pos_q - (sliding_window - 1);
    const int k_min   = (swa_min > eff_ctx_begin) ? swa_min : eff_ctx_begin;
    const int n_cached = (eff_pos_start > k_min) ? (eff_pos_start - k_min) : 0;

    const int chunk = (n_cached + kDFlash2AttnSplits - 1) / kDFlash2AttnSplits;
    const int c_beg = k_min + split * chunk;
    const int c_end = (c_beg + chunk < eff_pos_start) ? (c_beg + chunk) : eff_pos_start;

    const size_t split_idx = (static_cast<size_t>(t) * q_heads + q_h) * kDFlash2AttnSplits + split;

    if (c_beg >= c_end && split != 0) {
        if (lane == 0) {
            split_m[split_idx] = -INFINITY;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr float kScale = 0.08838834764831844f; // 1.0 / sqrt(128.0)
    const float4 qv = reinterpret_cast<const float4*>(
        q_blk + (static_cast<size_t>(t) * q_heads + q_h) * 128u)[lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ uint2 s_k[8][32]; // 2 KiB LDS (0 bank conflicts: lane reads col=lane)
    __shared__ uint2 s_v[8][32]; // 2 KiB LDS

    const __half* k_ring_h = k_ring + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const __half* v_ring_h = v_ring + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const bool pow2_win = (sliding_window & (sliding_window - 1)) == 0;
    const int win_mask = sliding_window - 1;

    for (int p_base = c_beg; p_base < c_end; p_base += 8) {
        const int tile_n = (p_base + 8 <= c_end) ? 8 : (c_end - p_base);
        if (wave < tile_n) {
            const int p = p_base + wave;
            const int slot = pow2_win ? (p & win_mask) : (p % sliding_window);
            const size_t off = static_cast<size_t>(slot) * 128u + lane * 4;
            s_k[wave][lane] = *reinterpret_cast<const uint2*>(k_ring_h + off);
            s_v[wave][lane] = *reinterpret_cast<const uint2*>(v_ring_h + off);
        }
        __syncthreads();

        for (int u = 0; u < tile_n; ++u) {
            const uint2 kh_raw = s_k[u][lane];
            const __half2 kh0 = *reinterpret_cast<const __half2*>(&kh_raw.x);
            const __half2 kh1 = *reinterpret_cast<const __half2*>(&kh_raw.y);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);

            const float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
            const float score = wave32_sum(dot) * kScale;

            const uint2 vh_raw = s_v[u][lane];
            const __half2 vh0 = *reinterpret_cast<const __half2*>(&vh_raw.x);
            const __half2 vh1 = *reinterpret_cast<const __half2*>(&vh_raw.y);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);

            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            l_i = __builtin_fmaf(l_i, alpha, beta);
            a0  = __builtin_fmaf(a0, alpha, beta * vf0.x);
            a1  = __builtin_fmaf(a1, alpha, beta * vf0.y);
            a2  = __builtin_fmaf(a2, alpha, beta * vf1.x);
            a3  = __builtin_fmaf(a3, alpha, beta * vf1.y);
            m_i = m_new;
        }
        if (p_base + 8 < c_end) __syncthreads();
    }

    if (split == 0) {
        for (int j = 0; j <= t; ++j) {
            const size_t blk_off = (static_cast<size_t>(j) * kv_heads + kv_h) * 128u;
            const float4 kv = reinterpret_cast<const float4*>(k_blk + blk_off)[lane];
            const float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            const float score = wave32_sum(dot) * kScale;

            const float4 vv = reinterpret_cast<const float4*>(v_blk + blk_off)[lane];
            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            l_i = __builtin_fmaf(l_i, alpha, beta);
            a0  = __builtin_fmaf(a0, alpha, beta * vv.x);
            a1  = __builtin_fmaf(a1, alpha, beta * vv.y);
            a2  = __builtin_fmaf(a2, alpha, beta * vv.z);
            a3  = __builtin_fmaf(a3, alpha, beta * vv.w);
            m_i = m_new;
        }
    }

    if (lane == 0) {
        split_m[split_idx] = m_i;
        split_l[split_idx] = l_i;
    }
    reinterpret_cast<float4*>(split_o + split_idx * 128u)[lane] = make_float4(a0, a1, a2, a3);
}

// Multi-session / flexible-K GQA-8 KV-shared Split-KV (S=8) Causal SWA Attention.
// Grid: (kv_heads=2, n_sessions * block_size, kDFlash2AttnSplits=8), Block: 256.
__global__ __launch_bounds__(256)
void k_dflash2_causal_swa_attn_split_gqa8_batch(const float* __restrict__ q_blk,
                                                const float* __restrict__ k_blk,
                                                const float* __restrict__ v_blk,
                                                const __half* __restrict__ kv_arena,
                                                size_t sess_stride_halves,
                                                size_t layer_k_off_halves,
                                                size_t layer_v_off_halves,
                                                float* __restrict__ split_m,
                                                float* __restrict__ split_l,
                                                float* __restrict__ split_o,
                                                int block_size,
                                                int q_heads,
                                                int kv_heads,
                                                int sliding_window,
                                                const DFlash2BatchDraftDeviceParams* __restrict__ d_batch_params) {
    const int kv_h     = static_cast<int>(blockIdx.x);
    const int t_global = static_cast<int>(blockIdx.y);
    const int split    = static_cast<int>(blockIdx.z);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int q_h      = kv_h * 8 + wave;

    const int s_idx = t_global / block_size;
    const int t_loc = t_global - s_idx * block_size;
    const DFlash2BatchSessionParams sp = d_batch_params->sess[s_idx];

    const int eff_pos_start = sp.pos_start;
    const int eff_ctx_begin = sp.ctx_pos_begin;
    const int pos_q         = eff_pos_start + t_loc;
    const int swa_min       = pos_q - (sliding_window - 1);
    const int k_min         = (swa_min > eff_ctx_begin) ? swa_min : eff_ctx_begin;
    const int n_cached      = (eff_pos_start > k_min) ? (eff_pos_start - k_min) : 0;

    const int chunk = (n_cached + kDFlash2AttnSplits - 1) / kDFlash2AttnSplits;
    const int c_beg = k_min + split * chunk;
    const int c_end = (c_beg + chunk < eff_pos_start) ? (c_beg + chunk) : eff_pos_start;

    const size_t split_idx = (static_cast<size_t>(t_global) * q_heads + q_h) * kDFlash2AttnSplits + split;

    if (c_beg >= c_end && split != 0) {
        if (lane == 0) {
            split_m[split_idx] = -INFINITY;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr float kScale = 0.08838834764831844f;
    const float4 qv = reinterpret_cast<const float4*>(
        q_blk + (static_cast<size_t>(t_global) * q_heads + q_h) * 128u)[lane];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ uint2 s_k[8][32];
    __shared__ uint2 s_v[8][32];

    const size_t sess_base = static_cast<size_t>(sp.session_id) * sess_stride_halves;
    const __half* k_ring_h = kv_arena + sess_base + layer_k_off_halves + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const __half* v_ring_h = kv_arena + sess_base + layer_v_off_halves + static_cast<size_t>(kv_h) * sliding_window * 128u;
    const bool pow2_win = (sliding_window & (sliding_window - 1)) == 0;
    const int win_mask = sliding_window - 1;

    for (int p_base = c_beg; p_base < c_end; p_base += 8) {
        const int tile_n = (p_base + 8 <= c_end) ? 8 : (c_end - p_base);
        if (wave < tile_n) {
            const int p = p_base + wave;
            const int slot = pow2_win ? (p & win_mask) : (p % sliding_window);
            const size_t off = static_cast<size_t>(slot) * 128u + lane * 4;
            s_k[wave][lane] = *reinterpret_cast<const uint2*>(k_ring_h + off);
            s_v[wave][lane] = *reinterpret_cast<const uint2*>(v_ring_h + off);
        }
        __syncthreads();

        for (int u = 0; u < tile_n; ++u) {
            const uint2 kh_raw = s_k[u][lane];
            const __half2 kh0 = *reinterpret_cast<const __half2*>(&kh_raw.x);
            const __half2 kh1 = *reinterpret_cast<const __half2*>(&kh_raw.y);
            const float2 kf0 = __half22float2(kh0);
            const float2 kf1 = __half22float2(kh1);

            const float dot = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
            const float score = wave32_sum(dot) * kScale;

            const uint2 vh_raw = s_v[u][lane];
            const __half2 vh0 = *reinterpret_cast<const __half2*>(&vh_raw.x);
            const __half2 vh1 = *reinterpret_cast<const __half2*>(&vh_raw.y);
            const float2 vf0 = __half22float2(vh0);
            const float2 vf1 = __half22float2(vh1);

            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            l_i = __builtin_fmaf(l_i, alpha, beta);
            a0  = __builtin_fmaf(a0, alpha, beta * vf0.x);
            a1  = __builtin_fmaf(a1, alpha, beta * vf0.y);
            a2  = __builtin_fmaf(a2, alpha, beta * vf1.x);
            a3  = __builtin_fmaf(a3, alpha, beta * vf1.y);
            m_i = m_new;
        }
        if (p_base + 8 < c_end) __syncthreads();
    }

    if (split == 0) {
        const int blk_base = s_idx * block_size;
        for (int j = 0; j <= t_loc; ++j) {
            const size_t blk_off = (static_cast<size_t>(blk_base + j) * kv_heads + kv_h) * 128u;
            const float4 kv = reinterpret_cast<const float4*>(k_blk + blk_off)[lane];
            const float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            const float score = wave32_sum(dot) * kScale;

            const float4 vv = reinterpret_cast<const float4*>(v_blk + blk_off)[lane];
            const float m_new = fmaxf(m_i, score);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float beta  = expf(score - m_new);
            l_i = __builtin_fmaf(l_i, alpha, beta);
            a0  = __builtin_fmaf(a0, alpha, beta * vv.x);
            a1  = __builtin_fmaf(a1, alpha, beta * vv.y);
            a2  = __builtin_fmaf(a2, alpha, beta * vv.z);
            a3  = __builtin_fmaf(a3, alpha, beta * vv.w);
            m_i = m_new;
        }
    }

    if (lane == 0) {
        split_m[split_idx] = m_i;
        split_l[split_idx] = l_i;
    }
    reinterpret_cast<float4*>(split_o + split_idx * 128u)[lane] = make_float4(a0, a1, a2, a3);
}

template <bool EmitQ8>
__global__ __launch_bounds__(32)
void k_dflash2_causal_swa_attn_reduce(const float* __restrict__ split_m,
                                      const float* __restrict__ split_l,
                                      const float* __restrict__ split_o,
                                      float* __restrict__ out,
                                      quant::BlockQ8_1* __restrict__ out_q8,
                                      int q_heads) {
    const int q_h  = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);

    const size_t base_idx = (static_cast<size_t>(t) * q_heads + q_h) * kDFlash2AttnSplits;
    float sm[kDFlash2AttnSplits];
    float sl[kDFlash2AttnSplits];
    float m_all = -INFINITY;
    #pragma unroll
    for (int s = 0; s < kDFlash2AttnSplits; ++s) {
        sm[s] = split_m[base_idx + s];
        sl[s] = split_l[base_idx + s];
        if (sl[s] > 0.0f) m_all = fmaxf(m_all, sm[s]);
    }

    float l_all = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDFlash2AttnSplits; ++s) {
        if (sl[s] > 0.0f) {
            const float w = expf(sm[s] - m_all);
            l_all = __builtin_fmaf(sl[s], w, l_all);
            const float4 ov = reinterpret_cast<const float4*>(split_o + (base_idx + s) * 128u)[lane];
            o0 = __builtin_fmaf(ov.x, w, o0);
            o1 = __builtin_fmaf(ov.y, w, o1);
            o2 = __builtin_fmaf(ov.z, w, o2);
            o3 = __builtin_fmaf(ov.w, w, o3);
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

    if (out != nullptr) {
        reinterpret_cast<float4*>(out + (static_cast<size_t>(t) * q_heads + q_h) * 128u)[lane] =
            make_float4(o0, o1, o2, o3);
    }
    if constexpr (EmitQ8) {
        const int sub8 = lane & 7;
        const int blk  = lane >> 3; // 0..3 (4 BlockQ8_1 per 128-dim head)
        const size_t q8_idx = (static_cast<size_t>(t) * q_heads + q_h) * 4u + static_cast<size_t>(blk);
        sub8_store_q8_1_block(o0, o1, o2, o3, sub8, out_q8 + q8_idx);
    }
}

// ============================================================================
// 5. High-BW B<=32 Single-Weight-Read LDS-Staged + NT GEMVs (Q8_0 Packed/SoA + BF16)
// ============================================================================

template <int TileB, int TileK>
struct DFlash2LdsQ8Tile {
    uint4 q0[TileB][TileK];
    uint4 q1[TileB][TileK];
    float d[TileB][TileK];
};

template <int TileB, int TileK, int BlockThreads>
__device__ __forceinline__ void stage_x_q8_tile(DFlash2LdsQ8Tile<TileB, TileK>& s_x,
                                                const quant::BlockQ8_1* __restrict__ x_q8,
                                                int num_blk32,
                                                int b_base,
                                                int cur_b,
                                                int k_base,
                                                int cur_k,
                                                int tid) {
    constexpr int kTotal = TileB * TileK;
    #pragma unroll
    for (int idx = tid; idx < kTotal; idx += BlockThreads) {
        const int b = idx / TileK;
        const int k = idx - b * TileK;
        if (b < cur_b && k < cur_k) {
            const quant::BlockQ8_1* src = x_q8 + static_cast<size_t>(b_base + b) * num_blk32 + (k_base + k);
            s_x.q0[b][k] = dev_load_u4(src->qs);
            s_x.q1[b][k] = dev_load_u4(src->qs + 16);
            s_x.d[b][k]  = __half2float(__ushort_as_half(dev_load_u16(&src->d)));
        }
    }
}

template <bool RowLocalSoA, bool NonTemporal, int RowsPerCta, int TileB, int TileK>
__global__ __launch_bounds__(RowsPerCta * 32)
void k_dflash2_gemv_q8_0_lds(const uint8_t* __restrict__ w,
                             const quant::BlockQ8_1* __restrict__ x_q8,
                             float* __restrict__ y,
                             int rows,
                             int cols,
                             int batch) {
    constexpr int kThreads = RowsPerCta * 32;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * RowsPerCta + wave;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
    const uint8_t* row_ptr = (row < rows) ? (w + static_cast<size_t>(row) * row_stride) : nullptr;

    const int sub2 = lane & 1;
    const int blk_off = lane >> 1; // 0..15

    __shared__ DFlash2LdsQ8Tile<TileB, TileK> s_x;

    float acc[TileB];
    #pragma unroll
    for (int b = 0; b < TileB; ++b) acc[b] = 0.0f;

    for (int k_base = 0; k_base < num_blk32; k_base += TileK) {
        const int cur_k = (k_base + TileK <= num_blk32) ? TileK : (num_blk32 - k_base);
        stage_x_q8_tile<TileB, TileK, kThreads>(s_x, x_q8, num_blk32, 0, batch, k_base, cur_k, tid);
        __syncthreads();

        if (row_ptr != nullptr) {
            for (int k_loc = blk_off; k_loc < cur_k; k_loc += 16) {
                int32_t w0, w1, w2, w3;
                float wd;
                load_half_blk32_q8_0<RowLocalSoA, NonTemporal>(row_ptr, cols, k_base + k_loc, sub2, w0, w1, w2, w3, wd);

                #pragma unroll
                for (int b = 0; b < TileB; ++b) {
                    if (b < batch) {
                        const uint4 xv = (sub2 == 0) ? s_x.q0[b][k_loc] : s_x.q1[b][k_loc];
                        const float dx = s_x.d[b][k_loc];
                        int32_t idot = 0;
                        idot = dev_dp4a_s8(w0, static_cast<int32_t>(xv.x), idot);
                        idot = dev_dp4a_s8(w1, static_cast<int32_t>(xv.y), idot);
                        idot = dev_dp4a_s8(w2, static_cast<int32_t>(xv.z), idot);
                        idot = dev_dp4a_s8(w3, static_cast<int32_t>(xv.w), idot);
                        acc[b] = __builtin_fmaf(wd * dx, static_cast<float>(idot), acc[b]);
                    }
                }
            }
        }
        if (k_base + TileK < num_blk32) __syncthreads();
    }

    if (row_ptr != nullptr) {
        #pragma unroll
        for (int b = 0; b < TileB; ++b) {
            if (b < batch) {
                const float sum = wave32_sum(acc[b]);
                if (lane == 0) {
                    y[static_cast<size_t>(b) * rows + row] = sum;
                }
            }
        }
    }
}

template <bool RowLocalSoA, int RowsPerCta, int StaticB>
__global__ __launch_bounds__(RowsPerCta * 32)
void k_dflash2_gemv_q8_0_b8(const uint8_t* __restrict__ w,
                            const quant::BlockQ8_1* __restrict__ x_q8,
                            float* __restrict__ y,
                            int rows,
                            int cols,
                            int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * RowsPerCta + wave;
    if (row >= rows) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
    const uint8_t* row_ptr = w + static_cast<size_t>(row) * row_stride;

    const int sub2 = lane & 1;
    const int blk_off = lane >> 1;

    float acc[kB];
    #pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        int32_t w0, w1, w2, w3;
        float wd;
        load_half_blk32_q8_0<RowLocalSoA, RowLocalSoA>(row_ptr, cols, bi, sub2, w0, w1, w2, w3, wd);

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                int32_t u0, u1, u2, u3;
                float dx;
                load_half_blk32_q8_1(x_q8 + static_cast<size_t>(b) * num_blk32 + bi,
                                     sub2, u0, u1, u2, u3, dx);
                int32_t idot = 0;
                idot = dev_dp4a_s8(w0, u0, idot);
                idot = dev_dp4a_s8(w1, u1, idot);
                idot = dev_dp4a_s8(w2, u2, idot);
                idot = dev_dp4a_s8(w3, u3, idot);
                acc[b] = __builtin_fmaf(wd * dx, static_cast<float>(idot), acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sum = wave32_sum(acc[b]);
            if (lane == 0) {
                y[static_cast<size_t>(b) * rows + row] = sum;
            }
        }
    }
}

template <int RowsPerCta, int StaticB>
__global__ __launch_bounds__(RowsPerCta * 32)
void k_dflash2_gemv_bf16_b8(const uint16_t* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int rows,
                            int cols,
                            int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * RowsPerCta + wave;
    if (row >= rows) return;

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
            if (StaticB > 0 || b < runtime_batch) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);
                const float4 x0 = xr[i * 2 + 0];
                const float4 x1 = xr[i * 2 + 1];
                float s = acc[b];
                s = __builtin_fmaf(w0, x0.x, s);
                s = __builtin_fmaf(w1, x0.y, s);
                s = __builtin_fmaf(w2, x0.z, s);
                s = __builtin_fmaf(w3, x0.w, s);
                s = __builtin_fmaf(w4, x1.x, s);
                s = __builtin_fmaf(w5, x1.y, s);
                s = __builtin_fmaf(w6, x1.z, s);
                s = __builtin_fmaf(w7, x1.w, s);
                acc[b] = s;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sum = wave32_sum(acc[b]);
            if (lane == 0) {
                y[static_cast<size_t>(b) * rows + row] = sum;
            }
        }
    }
}

// Fused QKV (B<=32) for Q8_0 with LDS-staged x_q8 + NT SoA loads (8 rows/CTA).
template <bool QIsSoA, bool NonTemporal, int TileB, int TileK>
__global__ __launch_bounds__(256)
void k_dflash2_gemv_qkv_q8_0_lds(const uint8_t* __restrict__ w_q,
                                 const uint8_t* __restrict__ w_k,
                                 const uint8_t* __restrict__ w_v,
                                 const quant::BlockQ8_1* __restrict__ x_q8,
                                 float* __restrict__ y_q,
                                 float* __restrict__ y_k,
                                 float* __restrict__ y_v,
                                 int rows_q,
                                 int rows_k,
                                 int rows_v,
                                 int cols,
                                 int batch) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int gr   = static_cast<int>(blockIdx.x) * 8 + wave;
    const int total = rows_q + rows_k + rows_v;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);

    const bool active  = (gr < total);
    const bool is_q    = active && (gr < rows_q);
    const bool is_k    = active && (!is_q && gr < rows_q + rows_k);
    const int local_r  = is_q ? gr : (is_k ? (gr - rows_q) : (gr - rows_q - rows_k));
    const uint8_t* row_ptr = active
        ? ((is_q ? w_q : (is_k ? w_k : w_v)) + static_cast<size_t>(local_r) * row_stride)
        : nullptr;
    float* out_base    = is_q ? y_q : (is_k ? y_k : y_v);
    const int out_stride = is_q ? rows_q : (is_k ? rows_k : rows_v);

    const int sub2    = lane & 1;
    const int blk_off = lane >> 1;

    __shared__ DFlash2LdsQ8Tile<TileB, TileK> s_x;

    float acc[TileB];
    #pragma unroll
    for (int b = 0; b < TileB; ++b) acc[b] = 0.0f;

    for (int k_base = 0; k_base < num_blk32; k_base += TileK) {
        const int cur_k = (k_base + TileK <= num_blk32) ? TileK : (num_blk32 - k_base);
        stage_x_q8_tile<TileB, TileK, 256>(s_x, x_q8, num_blk32, 0, batch, k_base, cur_k, tid);
        __syncthreads();

        if (active) {
            for (int k_loc = blk_off; k_loc < cur_k; k_loc += 16) {
                int32_t w0, w1, w2, w3;
                float wd;
                if (QIsSoA && is_q) {
                    load_half_blk32_q8_0<true, NonTemporal>(row_ptr, cols, k_base + k_loc, sub2, w0, w1, w2, w3, wd);
                } else {
                    load_half_blk32_q8_0<false, false>(row_ptr, cols, k_base + k_loc, sub2, w0, w1, w2, w3, wd);
                }

                #pragma unroll
                for (int b = 0; b < TileB; ++b) {
                    if (b < batch) {
                        const uint4 xv = (sub2 == 0) ? s_x.q0[b][k_loc] : s_x.q1[b][k_loc];
                        const float dx = s_x.d[b][k_loc];
                        int32_t idot = 0;
                        idot = dev_dp4a_s8(w0, static_cast<int32_t>(xv.x), idot);
                        idot = dev_dp4a_s8(w1, static_cast<int32_t>(xv.y), idot);
                        idot = dev_dp4a_s8(w2, static_cast<int32_t>(xv.z), idot);
                        idot = dev_dp4a_s8(w3, static_cast<int32_t>(xv.w), idot);
                        acc[b] = __builtin_fmaf(wd * dx, static_cast<float>(idot), acc[b]);
                    }
                }
            }
        }
        if (k_base + TileK < num_blk32) __syncthreads();
    }

    if (active) {
        #pragma unroll
        for (int b = 0; b < TileB; ++b) {
            if (b < batch) {
                const float sum = wave32_sum(acc[b]);
                if (lane == 0) {
                    out_base[static_cast<size_t>(b) * out_stride + local_r] = sum;
                }
            }
        }
    }
}

// Fused QKV (B<=8) for Q8_0 (w_q may be Row-Local SoA while w_k/w_v are packed)
template <bool QIsSoA, int StaticB>
__global__ __launch_bounds__(128)
void k_dflash2_gemv_qkv_q8_0_b8(const uint8_t* __restrict__ w_q,
                                const uint8_t* __restrict__ w_k,
                                const uint8_t* __restrict__ w_v,
                                const quant::BlockQ8_1* __restrict__ x_q8,
                                float* __restrict__ y_q,
                                float* __restrict__ y_k,
                                float* __restrict__ y_v,
                                int rows_q,
                                int rows_k,
                                int rows_v,
                                int cols,
                                int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int gr = static_cast<int>(blockIdx.x) * 4 + wave;
    const int total = rows_q + rows_k + rows_v;
    if (gr >= total) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);

    const bool is_q = (gr < rows_q);
    const bool is_k = (!is_q && gr < rows_q + rows_k);
    const int local_r = is_q ? gr : (is_k ? (gr - rows_q) : (gr - rows_q - rows_k));
    const uint8_t* row_ptr = (is_q ? w_q : (is_k ? w_k : w_v)) + static_cast<size_t>(local_r) * row_stride;
    float* out_base = is_q ? y_q : (is_k ? y_k : y_v);
    const int out_stride = is_q ? rows_q : (is_k ? rows_k : rows_v);

    const int sub2 = lane & 1;
    const int blk_off = lane >> 1;

    float acc[kB];
    #pragma unroll
    for (int b = 0; b < kB; ++b) acc[b] = 0.0f;

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        int32_t w0, w1, w2, w3;
        float wd;
        if (QIsSoA && is_q) {
            load_half_blk32_q8_0<true, true>(row_ptr, cols, bi, sub2, w0, w1, w2, w3, wd);
        } else {
            load_half_blk32_q8_0<false, false>(row_ptr, cols, bi, sub2, w0, w1, w2, w3, wd);
        }

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                int32_t u0, u1, u2, u3;
                float dx;
                load_half_blk32_q8_1(x_q8 + static_cast<size_t>(b) * num_blk32 + bi,
                                     sub2, u0, u1, u2, u3, dx);
                int32_t idot = 0;
                idot = dev_dp4a_s8(w0, u0, idot);
                idot = dev_dp4a_s8(w1, u1, idot);
                idot = dev_dp4a_s8(w2, u2, idot);
                idot = dev_dp4a_s8(w3, u3, idot);
                acc[b] = __builtin_fmaf(wd * dx, static_cast<float>(idot), acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sum = wave32_sum(acc[b]);
            if (lane == 0) {
                out_base[static_cast<size_t>(b) * out_stride + local_r] = sum;
            }
        }
    }
}

template <int StaticB>
__global__ __launch_bounds__(128)
void k_dflash2_gemv_qkv_bf16_b8(const uint16_t* __restrict__ w_q,
                                const uint16_t* __restrict__ w_k,
                                const uint16_t* __restrict__ w_v,
                                const float* __restrict__ x,
                                float* __restrict__ y_q,
                                float* __restrict__ y_k,
                                float* __restrict__ y_v,
                                int rows_q,
                                int rows_k,
                                int rows_v,
                                int cols,
                                int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int gr = static_cast<int>(blockIdx.x) * 4 + wave;
    const int total = rows_q + rows_k + rows_v;
    if (gr >= total) return;

    const bool is_q = (gr < rows_q);
    const bool is_k = (!is_q && gr < rows_q + rows_k);
    const int local_r = is_q ? gr : (is_k ? (gr - rows_q) : (gr - rows_q - rows_k));
    const uint4* w_row = reinterpret_cast<const uint4*>(
        (is_q ? w_q : (is_k ? w_k : w_v)) + static_cast<size_t>(local_r) * cols);
    float* out_base = is_q ? y_q : (is_k ? y_k : y_v);
    const int out_stride = is_q ? rows_q : (is_k ? rows_k : rows_v);

    const int n8 = cols >> 3;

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
            if (StaticB > 0 || b < runtime_batch) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);
                const float4 x0 = xr[i * 2 + 0];
                const float4 x1 = xr[i * 2 + 1];
                float s = acc[b];
                s = __builtin_fmaf(w0, x0.x, s);
                s = __builtin_fmaf(w1, x0.y, s);
                s = __builtin_fmaf(w2, x0.z, s);
                s = __builtin_fmaf(w3, x0.w, s);
                s = __builtin_fmaf(w4, x1.x, s);
                s = __builtin_fmaf(w5, x1.y, s);
                s = __builtin_fmaf(w6, x1.z, s);
                s = __builtin_fmaf(w7, x1.w, s);
                acc[b] = s;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sum = wave32_sum(acc[b]);
            if (lane == 0) {
                out_base[static_cast<size_t>(b) * out_stride + local_r] = sum;
            }
        }
    }
}

// Fused FFN gate + up + SiLU*mul (B<=8 tile) for Q6_K (wave32, 32 lanes = 1 BlockQ8_1 lane index).
// Zero LDS, zero cross-lane shuffles in K-loop, 100% coalesced ql/qh/x_q8 loads.
__global__ __launch_bounds__(128)
void k_dflash2_ffn_gate_up_q6_K_b8(const uint8_t* __restrict__ w_gate,
                                   const uint8_t* __restrict__ w_up,
                                   const quant::BlockQ8_1* __restrict__ x_q8,
                                   float* __restrict__ out,
                                   int rows,
                                   int cols,
                                   int runtime_batch) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const int num_sb = cols >> 8;
    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(quant::BlockQ6_K);
    const uint8_t* g_row = w_gate + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_row = w_up + static_cast<size_t>(row) * row_stride;
    const int is = lane >> 4;

    float acc_g[8];
    float acc_u[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        acc_g[b] = 0.0f;
        acc_u[b] = 0.0f;
    }

    for (int sb = 0; sb < num_sb; ++sb) {
        const uint8_t* gb = g_row + static_cast<size_t>(sb) * sizeof(quant::BlockQ6_K);
        const uint8_t* ub = u_row + static_cast<size_t>(sb) * sizeof(quant::BlockQ6_K);
        const float gd = __half2float(__ushort_as_half(dev_load_u16(gb + 208)));
        const float ud = __half2float(__ushort_as_half(dev_load_u16(ub + 208)));

        #pragma unroll
        for (int n_half = 0; n_half < 2; ++n_half) {
            const uint8_t* gql = gb + 64 * n_half;
            const uint8_t* gqh = gb + 128 + 32 * n_half;
            const int8_t*  gsc = reinterpret_cast<const int8_t*>(gb + 192 + 8 * n_half);
            const uint8_t gql0 = gql[lane];
            const uint8_t gql1 = gql[lane + 32];
            const uint8_t gqhv = gqh[lane];
            const float gw0 = gd * static_cast<float>(gsc[is + 0] * (static_cast<int>((gql0 & 0x0Fu) | (((gqhv >> 0) & 3u) << 4)) - 32));
            const float gw1 = gd * static_cast<float>(gsc[is + 2] * (static_cast<int>((gql1 & 0x0Fu) | (((gqhv >> 2) & 3u) << 4)) - 32));
            const float gw2 = gd * static_cast<float>(gsc[is + 4] * (static_cast<int>((gql0 >> 4)    | (((gqhv >> 4) & 3u) << 4)) - 32));
            const float gw3 = gd * static_cast<float>(gsc[is + 6] * (static_cast<int>((gql1 >> 4)    | (((gqhv >> 6) & 3u) << 4)) - 32));

            const uint8_t* uql = ub + 64 * n_half;
            const uint8_t* uqh = ub + 128 + 32 * n_half;
            const int8_t*  usc = reinterpret_cast<const int8_t*>(ub + 192 + 8 * n_half);
            const uint8_t uql0 = uql[lane];
            const uint8_t uql1 = uql[lane + 32];
            const uint8_t uqhv = uqh[lane];
            const float uw0 = ud * static_cast<float>(usc[is + 0] * (static_cast<int>((uql0 & 0x0Fu) | (((uqhv >> 0) & 3u) << 4)) - 32));
            const float uw1 = ud * static_cast<float>(usc[is + 2] * (static_cast<int>((uql1 & 0x0Fu) | (((uqhv >> 2) & 3u) << 4)) - 32));
            const float uw2 = ud * static_cast<float>(usc[is + 4] * (static_cast<int>((uql0 >> 4)    | (((uqhv >> 4) & 3u) << 4)) - 32));
            const float uw3 = ud * static_cast<float>(usc[is + 6] * (static_cast<int>((uql1 >> 4)    | (((uqhv >> 6) & 3u) << 4)) - 32));

            const int b32_base = sb * 8 + n_half * 4;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < runtime_batch) {
                    const quant::BlockQ8_1* xb = x_q8 + static_cast<size_t>(b) * num_blk32 + b32_base;
                    const float x0 = __half2float(__ushort_as_half(dev_load_u16(&xb[0].d))) * static_cast<float>(xb[0].qs[lane]);
                    const float x1 = __half2float(__ushort_as_half(dev_load_u16(&xb[1].d))) * static_cast<float>(xb[1].qs[lane]);
                    const float x2 = __half2float(__ushort_as_half(dev_load_u16(&xb[2].d))) * static_cast<float>(xb[2].qs[lane]);
                    const float x3 = __half2float(__ushort_as_half(dev_load_u16(&xb[3].d))) * static_cast<float>(xb[3].qs[lane]);
                    acc_g[b] = __builtin_fmaf(gw0, x0, acc_g[b]);
                    acc_g[b] = __builtin_fmaf(gw1, x1, acc_g[b]);
                    acc_g[b] = __builtin_fmaf(gw2, x2, acc_g[b]);
                    acc_g[b] = __builtin_fmaf(gw3, x3, acc_g[b]);
                    acc_u[b] = __builtin_fmaf(uw0, x0, acc_u[b]);
                    acc_u[b] = __builtin_fmaf(uw1, x1, acc_u[b]);
                    acc_u[b] = __builtin_fmaf(uw2, x2, acc_u[b]);
                    acc_u[b] = __builtin_fmaf(uw3, x3, acc_u[b]);
                }
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < runtime_batch) {
            const float sg = wave32_sum(acc_g[b]);
            const float su = wave32_sum(acc_u[b]);
            if (lane == 0) {
                out[static_cast<size_t>(b) * rows + row] = dev_silu(sg) * su;
            }
        }
    }
}

// Fused FFN gate + up + SiLU*mul (B<=8) for Q8_0 (Row-Local SoA or packed)
template <bool RowLocalSoA, int StaticB>
__global__ __launch_bounds__(128)
void k_dflash2_ffn_gate_up_q8_0_b8(const uint8_t* __restrict__ w_gate,
                                   const uint8_t* __restrict__ w_up,
                                   const quant::BlockQ8_1* __restrict__ x_q8,
                                   float* __restrict__ out,
                                   int rows,
                                   int cols,
                                   int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
    const uint8_t* g_ptr = w_gate + static_cast<size_t>(row) * row_stride;
    const uint8_t* u_ptr = w_up + static_cast<size_t>(row) * row_stride;

    const int sub2 = lane & 1;
    const int blk_off = lane >> 1;

    float acc_g[kB];
    float acc_u[kB];
    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        acc_g[b] = 0.0f;
        acc_u[b] = 0.0f;
    }

    for (int bi = blk_off; bi < num_blk32; bi += 16) {
        int32_t g0, g1, g2, g3;
        float gd;
        load_half_blk32_q8_0<RowLocalSoA>(g_ptr, cols, bi, sub2, g0, g1, g2, g3, gd);

        int32_t p0, p1, p2, p3;
        float pd;
        load_half_blk32_q8_0<RowLocalSoA>(u_ptr, cols, bi, sub2, p0, p1, p2, p3, pd);

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                int32_t x0, x1, x2, x3;
                float dx;
                load_half_blk32_q8_1(x_q8 + static_cast<size_t>(b) * num_blk32 + bi,
                                     sub2, x0, x1, x2, x3, dx);
                int32_t dg = 0;
                dg = dev_dp4a_s8(g0, x0, dg);
                dg = dev_dp4a_s8(g1, x1, dg);
                dg = dev_dp4a_s8(g2, x2, dg);
                dg = dev_dp4a_s8(g3, x3, dg);
                acc_g[b] = __builtin_fmaf(gd * dx, static_cast<float>(dg), acc_g[b]);

                int32_t du = 0;
                du = dev_dp4a_s8(p0, x0, du);
                du = dev_dp4a_s8(p1, x1, du);
                du = dev_dp4a_s8(p2, x2, du);
                du = dev_dp4a_s8(p3, x3, du);
                acc_u[b] = __builtin_fmaf(pd * dx, static_cast<float>(du), acc_u[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sg = wave32_sum(acc_g[b]);
            const float su = wave32_sum(acc_u[b]);
            if (lane == 0) {
                out[static_cast<size_t>(b) * rows + row] = dev_silu(sg) * su;
            }
        }
    }
}

// 32-row/CTA fused FFN gate + up + SiLU*mul + in-LDS BlockQ8_1 emission with LDS-staged x_q8 + NT loads!
// Supports arbitrary batch in 1..32 (zero FP32 [B, 6144] DRAM round-trip, zero quant_q8_1_vec launch!).
// For cols == 2048 & TileB == 8: stages ALL 64 blocks of x_q8 ONCE before all 4 row passes (18 KiB LDS)!
template <bool RowLocalSoA, bool NonTemporal, int TileB, int TileK>
__global__ __launch_bounds__(256)
void k_dflash2_ffn_gate_up_q8_0_emit_q8_lds(const uint8_t* __restrict__ w_gate,
                                            const uint8_t* __restrict__ w_up,
                                            const quant::BlockQ8_1* __restrict__ x_q8,
                                            float* __restrict__ out_f32_opt,
                                            quant::BlockQ8_1* __restrict__ out_q8,
                                            int rows,
                                            int cols,
                                            int batch) {
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int base_row = static_cast<int>(blockIdx.x) * 32;
    const int blk_idx  = static_cast<int>(blockIdx.x);
    const int num_out_blk = rows >> 5;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
    const int sub2    = lane & 1;
    const int blk_off = lane >> 1;

    __shared__ DFlash2LdsQ8Tile<TileB, TileK> s_x;
    __shared__ float s_inter[TileB][32];

    for (int b_base = 0; b_base < batch; b_base += TileB) {
        const int cur_b = (b_base + TileB <= batch) ? TileB : (batch - b_base);

        if (num_blk32 <= TileK) {
            // Fast 1-stage path (e.g. cols=2048, TileK=64, TileB=8): stage x_q8 ONCE across all 32 rows!
            stage_x_q8_tile<TileB, TileK, 256>(s_x, x_q8, num_blk32, b_base, cur_b, 0, num_blk32, tid);
            __syncthreads();

            for (int rp = 0; rp < 4; ++rp) {
                const int r_local = rp * 8 + wave;
                const int row = base_row + r_local;
                const uint8_t* g_ptr = w_gate + static_cast<size_t>(row) * row_stride;
                const uint8_t* u_ptr = w_up   + static_cast<size_t>(row) * row_stride;

                float acc_g[TileB];
                float acc_u[TileB];
                #pragma unroll
                for (int b = 0; b < TileB; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

                for (int bi = blk_off; bi < num_blk32; bi += 16) {
                    int32_t g0, g1, g2, g3; float gd;
                    load_half_blk32_q8_0<RowLocalSoA, NonTemporal>(g_ptr, cols, bi, sub2, g0, g1, g2, g3, gd);
                    int32_t p0, p1, p2, p3; float pd;
                    load_half_blk32_q8_0<RowLocalSoA, NonTemporal>(u_ptr, cols, bi, sub2, p0, p1, p2, p3, pd);

                    #pragma unroll
                    for (int b = 0; b < TileB; ++b) {
                        if (b < cur_b) {
                            const uint4 xv = (sub2 == 0) ? s_x.q0[b][bi] : s_x.q1[b][bi];
                            const float dx = s_x.d[b][bi];
                            int32_t dg = 0;
                            dg = dev_dp4a_s8(g0, static_cast<int32_t>(xv.x), dg);
                            dg = dev_dp4a_s8(g1, static_cast<int32_t>(xv.y), dg);
                            dg = dev_dp4a_s8(g2, static_cast<int32_t>(xv.z), dg);
                            dg = dev_dp4a_s8(g3, static_cast<int32_t>(xv.w), dg);
                            acc_g[b] = __builtin_fmaf(gd * dx, static_cast<float>(dg), acc_g[b]);

                            int32_t du = 0;
                            du = dev_dp4a_s8(p0, static_cast<int32_t>(xv.x), du);
                            du = dev_dp4a_s8(p1, static_cast<int32_t>(xv.y), du);
                            du = dev_dp4a_s8(p2, static_cast<int32_t>(xv.z), du);
                            du = dev_dp4a_s8(p3, static_cast<int32_t>(xv.w), du);
                            acc_u[b] = __builtin_fmaf(pd * dx, static_cast<float>(du), acc_u[b]);
                        }
                    }
                }

                #pragma unroll
                for (int b = 0; b < TileB; ++b) {
                    if (b < cur_b) {
                        const float sg = wave32_sum(acc_g[b]);
                        const float su = wave32_sum(acc_u[b]);
                        if (lane == 0) {
                            const float val = dev_silu(sg) * su;
                            s_inter[b][r_local] = val;
                            if (out_f32_opt != nullptr) {
                                out_f32_opt[static_cast<size_t>(b_base + b) * rows + row] = val;
                            }
                        }
                    }
                }
            }
        } else {
            // Tiled-K path (e.g. TileB=16, TileK=32, 18 KiB LDS)
            for (int rp = 0; rp < 4; ++rp) {
                const int r_local = rp * 8 + wave;
                const int row = base_row + r_local;
                const uint8_t* g_ptr = w_gate + static_cast<size_t>(row) * row_stride;
                const uint8_t* u_ptr = w_up   + static_cast<size_t>(row) * row_stride;

                float acc_g[TileB];
                float acc_u[TileB];
                #pragma unroll
                for (int b = 0; b < TileB; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

                for (int k_base = 0; k_base < num_blk32; k_base += TileK) {
                    const int cur_k = (k_base + TileK <= num_blk32) ? TileK : (num_blk32 - k_base);
                    stage_x_q8_tile<TileB, TileK, 256>(s_x, x_q8, num_blk32, b_base, cur_b, k_base, cur_k, tid);
                    __syncthreads();

                    for (int k_loc = blk_off; k_loc < cur_k; k_loc += 16) {
                        int32_t g0, g1, g2, g3; float gd;
                        load_half_blk32_q8_0<RowLocalSoA, NonTemporal>(g_ptr, cols, k_base + k_loc, sub2, g0, g1, g2, g3, gd);
                        int32_t p0, p1, p2, p3; float pd;
                        load_half_blk32_q8_0<RowLocalSoA, NonTemporal>(u_ptr, cols, k_base + k_loc, sub2, p0, p1, p2, p3, pd);

                        #pragma unroll
                        for (int b = 0; b < TileB; ++b) {
                            if (b < cur_b) {
                                const uint4 xv = (sub2 == 0) ? s_x.q0[b][k_loc] : s_x.q1[b][k_loc];
                                const float dx = s_x.d[b][k_loc];
                                int32_t dg = 0;
                                dg = dev_dp4a_s8(g0, static_cast<int32_t>(xv.x), dg);
                                dg = dev_dp4a_s8(g1, static_cast<int32_t>(xv.y), dg);
                                dg = dev_dp4a_s8(g2, static_cast<int32_t>(xv.z), dg);
                                dg = dev_dp4a_s8(g3, static_cast<int32_t>(xv.w), dg);
                                acc_g[b] = __builtin_fmaf(gd * dx, static_cast<float>(dg), acc_g[b]);

                                int32_t du = 0;
                                du = dev_dp4a_s8(p0, static_cast<int32_t>(xv.x), du);
                                du = dev_dp4a_s8(p1, static_cast<int32_t>(xv.y), du);
                                du = dev_dp4a_s8(p2, static_cast<int32_t>(xv.z), du);
                                du = dev_dp4a_s8(p3, static_cast<int32_t>(xv.w), du);
                                acc_u[b] = __builtin_fmaf(pd * dx, static_cast<float>(du), acc_u[b]);
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (int b = 0; b < TileB; ++b) {
                    if (b < cur_b) {
                        const float sg = wave32_sum(acc_g[b]);
                        const float su = wave32_sum(acc_u[b]);
                        if (lane == 0) {
                            const float val = dev_silu(sg) * su;
                            s_inter[b][r_local] = val;
                            if (out_f32_opt != nullptr) {
                                out_f32_opt[static_cast<size_t>(b_base + b) * rows + row] = val;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (out_q8 != nullptr) {
            for (int b = wave; b < cur_b; b += 8) {
                wave32_store_q8_1_block(s_inter[b][lane], lane,
                                        out_q8 + static_cast<size_t>(b_base + b) * num_out_blk + blk_idx);
            }
        }
        if (b_base + TileB < batch) __syncthreads();
    }
}

// 32-row/CTA fused FFN gate + up + SiLU*mul + in-LDS BlockQ8_1 emission (B<=8, Q8_0).
// Grid: (rows / 32 = 192 CTAs = exact 2x96 CUs!), Block: 256 (8 waves x 4 row passes = 32 rows).
// Eliminates FP32 [B, 6144] DRAM round-trip and all 5 quant_q8_1_vec launches per draft round!
template <bool RowLocalSoA, int StaticB>
__global__ __launch_bounds__(256)
void k_dflash2_ffn_gate_up_q8_0_b8_emit_q8(const uint8_t* __restrict__ w_gate,
                                           const uint8_t* __restrict__ w_up,
                                           const quant::BlockQ8_1* __restrict__ x_q8,
                                           float* __restrict__ out_f32_opt,
                                           quant::BlockQ8_1* __restrict__ out_q8,
                                           int rows,
                                           int cols,
                                           int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int eff_b = (StaticB > 0) ? StaticB : runtime_batch;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int base_row = static_cast<int>(blockIdx.x) * 32;

    const int num_blk32 = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
    const int sub2 = lane & 1;
    const int blk_off = lane >> 1;

    __shared__ float s_inter[kB][32]; // <= 1 KiB LDS

    for (int rp = 0; rp < 4; ++rp) {
        const int r_local = rp * 8 + wave;
        const int row = base_row + r_local;
        const uint8_t* g_ptr = w_gate + static_cast<size_t>(row) * row_stride;
        const uint8_t* u_ptr = w_up   + static_cast<size_t>(row) * row_stride;

        float acc_g[kB];
        float acc_u[kB];
        #pragma unroll
        for (int b = 0; b < kB; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

        for (int bi = blk_off; bi < num_blk32; bi += 16) {
            int32_t g0, g1, g2, g3; float gd;
            load_half_blk32_q8_0<RowLocalSoA, RowLocalSoA>(g_ptr, cols, bi, sub2, g0, g1, g2, g3, gd);
            int32_t p0, p1, p2, p3; float pd;
            load_half_blk32_q8_0<RowLocalSoA, RowLocalSoA>(u_ptr, cols, bi, sub2, p0, p1, p2, p3, pd);

            #pragma unroll
            for (int b = 0; b < kB; ++b) {
                if (StaticB > 0 || b < runtime_batch) {
                    int32_t x0, x1, x2, x3; float dx;
                    load_half_blk32_q8_1(x_q8 + static_cast<size_t>(b) * num_blk32 + bi,
                                         sub2, x0, x1, x2, x3, dx);
                    int32_t dg = 0;
                    dg = dev_dp4a_s8(g0, x0, dg); dg = dev_dp4a_s8(g1, x1, dg);
                    dg = dev_dp4a_s8(g2, x2, dg); dg = dev_dp4a_s8(g3, x3, dg);
                    acc_g[b] = __builtin_fmaf(gd * dx, static_cast<float>(dg), acc_g[b]);

                    int32_t du = 0;
                    du = dev_dp4a_s8(p0, x0, du); du = dev_dp4a_s8(p1, x1, du);
                    du = dev_dp4a_s8(p2, x2, du); du = dev_dp4a_s8(p3, x3, du);
                    acc_u[b] = __builtin_fmaf(pd * dx, static_cast<float>(du), acc_u[b]);
                }
            }
        }

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                const float sg = wave32_sum(acc_g[b]);
                const float su = wave32_sum(acc_u[b]);
                if (lane == 0) {
                    const float val = dev_silu(sg) * su;
                    s_inter[b][r_local] = val;
                    if (out_f32_opt != nullptr) {
                        out_f32_opt[static_cast<size_t>(b) * rows + row] = val;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Active waves b = wave quantize their respective batch row (32 elements -> 1 BlockQ8_1)!
    if (wave < eff_b) {
        const int blk_idx = static_cast<int>(blockIdx.x);
        const int num_out_blk = rows >> 5;
        wave32_store_q8_1_block(s_inter[wave][lane], lane,
                                out_q8 + static_cast<size_t>(wave) * num_out_blk + blk_idx);
    }
}

// Fused FFN gate + up + SiLU*mul (B<=8) for BF16
template <int StaticB>
__global__ __launch_bounds__(128)
void k_dflash2_ffn_gate_up_bf16_b8(const uint16_t* __restrict__ w_gate,
                                   const uint16_t* __restrict__ w_up,
                                   const float* __restrict__ x,
                                   float* __restrict__ out,
                                   int rows,
                                   int cols,
                                   int runtime_batch) {
    constexpr int kB = (StaticB > 0) ? StaticB : 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const int n8 = cols >> 3;
    const uint4* g_row = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * cols);
    const uint4* u_row = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row) * cols);

    float acc_g[kB];
    float acc_u[kB];
    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        acc_g[b] = 0.0f;
        acc_u[b] = 0.0f;
    }

    for (int i = lane; i < n8; i += 32) {
        const uint4 gv = g_row[i];
        const uint4 uv = u_row[i];

        #pragma unroll
        for (int b = 0; b < kB; ++b) {
            if (StaticB > 0 || b < runtime_batch) {
                const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * cols);
                const float4 x0 = xr[i * 2 + 0];
                const float4 x1 = xr[i * 2 + 1];

                float sg = acc_g[b];
                sg = __builtin_fmaf(__uint_as_float(gv.x << 16),         x0.x, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.x & 0xFFFF0000u), x0.y, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.y << 16),         x0.z, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.y & 0xFFFF0000u), x0.w, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.z << 16),         x1.x, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.z & 0xFFFF0000u), x1.y, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.w << 16),         x1.z, sg);
                sg = __builtin_fmaf(__uint_as_float(gv.w & 0xFFFF0000u), x1.w, sg);
                acc_g[b] = sg;

                float su = acc_u[b];
                su = __builtin_fmaf(__uint_as_float(uv.x << 16),         x0.x, su);
                su = __builtin_fmaf(__uint_as_float(uv.x & 0xFFFF0000u), x0.y, su);
                su = __builtin_fmaf(__uint_as_float(uv.y << 16),         x0.z, su);
                su = __builtin_fmaf(__uint_as_float(uv.y & 0xFFFF0000u), x0.w, su);
                su = __builtin_fmaf(__uint_as_float(uv.z << 16),         x1.x, su);
                su = __builtin_fmaf(__uint_as_float(uv.z & 0xFFFF0000u), x1.y, su);
                su = __builtin_fmaf(__uint_as_float(uv.w << 16),         x1.z, su);
                su = __builtin_fmaf(__uint_as_float(uv.w & 0xFFFF0000u), x1.w, su);
                acc_u[b] = su;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < kB; ++b) {
        if (StaticB > 0 || b < runtime_batch) {
            const float sg = wave32_sum(acc_g[b]);
            const float su = wave32_sum(acc_u[b]);
            if (lane == 0) {
                out[static_cast<size_t>(b) * rows + row] = dev_silu(sg) * su;
            }
        }
    }
}

// ============================================================================
// 6. Exact 2-Stage Per-Row Top-16 Extraction (Zero Global Re-Reads, 0 Spills)
// ============================================================================

__device__ __forceinline__ bool is_better_cand(float val_a, int32_t id_a,
                                               float val_b, int32_t id_b) {
    if (val_a != val_b) return val_a > val_b;
    return id_a < id_b;
}

__device__ __forceinline__ void wave32_argmax(float& val, int32_t& id) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor(val, offset, 32);
        const int32_t oi = __shfl_xor(id, offset, 32);
        if (is_better_cand(ov, oi, val, id)) {
            val = ov;
            id = oi;
        }
    }
}

__global__ __launch_bounds__(256)
void k_dflash2_topk16_stage1(const float* __restrict__ logits,
                             int vocab_size,
                             float logit_scale,
                             float* __restrict__ partial_vals,
                             int32_t* __restrict__ partial_ids) {
    // Grid: (128, n_rows), Block: 256 (8 waves)
    // Each CTA handles up to 256 * 8 = 2048 elements (128 * 2048 = 262144 >= 248320).
    constexpr int kItems = 8;
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const int chunk_size = (vocab_size + kTopK16Stage1Chunks - 1) / kTopK16Stage1Chunks;
    const int chunk_beg = chunk * chunk_size;
    const int chunk_end = (chunk_beg + chunk_size < vocab_size) ? (chunk_beg + chunk_size) : vocab_size;

    const float* row_ptr = logits + static_cast<size_t>(row) * vocab_size;

    float v[kItems];
    #pragma unroll
    for (int i = 0; i < kItems; ++i) {
        const int idx = chunk_beg + i * 256 + tid;
        v[i] = (idx < chunk_end) ? (row_ptr[idx] * logit_scale) : -INFINITY;
    }

    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_best_id;

    const size_t out_off = (static_cast<size_t>(row) * kTopK16Stage1Chunks + chunk) * 16u;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_id = std::numeric_limits<int32_t>::max();
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int32_t cand_id = chunk_beg + i * 256 + tid;
            if (is_better_cand(v[i], cand_id, best_v, best_id)) {
                best_v = v[i];
                best_id = cand_id;
            }
        }

        wave32_argmax(best_v, best_id);
        if (lane == 0) {
            s_wval[wave] = best_v;
            s_wid[wave] = best_id;
        }
        __syncthreads();

        if (wave == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? s_wid[lane] : std::numeric_limits<int32_t>::max();
            wave32_argmax(wv, wi);
            if (lane == 0) {
                s_best_id = wi;
                partial_vals[out_off + k] = wv;
                partial_ids[out_off + k] = wi;
            }
        }
        __syncthreads();

        const int32_t win_id = s_best_id;
        if (win_id >= chunk_beg && win_id < chunk_end) {
            const int rel = win_id - chunk_beg;
            if ((rel & 255) == tid) {
                const int slot = rel >> 8;
                #pragma unroll
                for (int i = 0; i < kItems; ++i) {
                    if (i == slot) v[i] = -INFINITY;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_dflash2_topk16_stage2(const float* __restrict__ partial_vals,
                             const int32_t* __restrict__ partial_ids,
                             int32_t* __restrict__ out_cand_ids,
                             float* __restrict__ out_unary_vals) {
    // Grid: (n_rows), Block: 256. Reads 128 * 16 = 2048 pairs into LDS.
    constexpr int kTotal = kTopK16Stage1Chunks * 16; // 2048
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    __shared__ float s_val[kTotal];
    __shared__ int32_t s_id[kTotal];
    __shared__ float s_wval[8];
    __shared__ int32_t s_wid[8];
    __shared__ int32_t s_win_pos;

    const size_t in_off = static_cast<size_t>(row) * kTotal;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = i * 256 + tid;
        s_val[idx] = partial_vals[in_off + idx];
        s_id[idx] = partial_ids[in_off + idx];
    }
    __syncthreads();

    const size_t out_off = static_cast<size_t>(row) * 16u;

    for (int k = 0; k < 16; ++k) {
        float best_v = -INFINITY;
        int32_t best_id = std::numeric_limits<int32_t>::max();
        int32_t best_pos = -1;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = i * 256 + tid;
            const float cv = s_val[idx];
            const int32_t ci = s_id[idx];
            if (is_better_cand(cv, ci, best_v, best_id)) {
                best_v = cv;
                best_id = ci;
                best_pos = idx;
            }
        }

        // Wave argmax tracking winning LDS index
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_xor(best_v, offset, 32);
            const int32_t oi = __shfl_xor(best_id, offset, 32);
            const int32_t op = __shfl_xor(best_pos, offset, 32);
            if (is_better_cand(ov, oi, best_v, best_id)) {
                best_v = ov;
                best_id = oi;
                best_pos = op;
            }
        }

        if (lane == 0) {
            s_wval[wave] = best_v;
            s_wid[wave] = best_id;
        }
        __syncthreads();

        __shared__ int32_t s_wpos[8];
        if (lane == 0) s_wpos[wave] = best_pos;
        __syncthreads();

        if (wave == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int32_t wi = (lane < 8) ? s_wid[lane] : std::numeric_limits<int32_t>::max();
            int32_t wp = (lane < 8) ? s_wpos[lane] : -1;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                const float ov = __shfl_xor(wv, offset, 32);
                const int32_t oi = __shfl_xor(wi, offset, 32);
                const int32_t op = __shfl_xor(wp, offset, 32);
                if (is_better_cand(ov, oi, wv, wi)) {
                    wv = ov;
                    wi = oi;
                    wp = op;
                }
            }
            if (lane == 0) {
                out_cand_ids[out_off + k] = wi;
                out_unary_vals[out_off + k] = wv;
                s_win_pos = wp;
            }
        }
        __syncthreads();

        if (tid == 0 && s_win_pos >= 0) {
            s_val[s_win_pos] = -INFINITY;
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. 1-CTA Sequential Candidate Path Selector Walk (Greedy + Probabilistic)
// ============================================================================

__device__ __forceinline__ double splitmix64_uniform01(uint64_t seed, int step) {
    uint64_t z = seed ^ 0x85ebca6bull;
    z += 0x9e3779b97f4a7c15ull * static_cast<uint64_t>(step + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

enum class CodebookKind : int { BF16 = 0, Q8_0 = 1, Q6_K = 2 };

template <CodebookKind Kind>
__device__ __forceinline__ float load_codebook_elem(const uint8_t* __restrict__ table,
                                                    int row_id,
                                                    int col_r,
                                                    int rank) {
    if constexpr (Kind == CodebookKind::Q8_0) {
        const int num_blk32 = rank >> 5;
        const size_t row_stride = static_cast<size_t>(num_blk32) * sizeof(quant::BlockQ8_0);
        const auto* blk = reinterpret_cast<const quant::BlockQ8_0*>(
            table + static_cast<size_t>(row_id) * row_stride) + (col_r >> 5);
        const float d = __half2float(__ushort_as_half(dev_load_u16(&blk->d)));
        return d * static_cast<float>(blk->qs[col_r & 31]);
    } else if constexpr (Kind == CodebookKind::Q6_K) {
        const int num_sb = rank >> 8;
        const size_t row_stride = static_cast<size_t>(num_sb) * sizeof(quant::BlockQ6_K);
        const uint8_t* bp = table + static_cast<size_t>(row_id) * row_stride +
                            static_cast<size_t>(col_r >> 8) * sizeof(quant::BlockQ6_K);
        const int local = col_r & 255;
        const int n_half = local >> 7;
        const int in_half = local & 127;
        const int q_grp = in_half >> 5;
        const int l = in_half & 31;
        const uint8_t* ql = bp + 64 * n_half;
        const uint8_t* qh = bp + 128 + 32 * n_half;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192 + 8 * n_half);
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp + 208)));
        const uint8_t ql_byte = ql[l + ((q_grp & 1) << 5)];
        const uint8_t lo4 = (q_grp < 2) ? (ql_byte & 0x0Fu) : (ql_byte >> 4);
        const uint8_t hi2 = (qh[l] >> (q_grp * 2)) & 3u;
        const int q = static_cast<int>(lo4 | (hi2 << 4)) - 32;
        const int sc_val = static_cast<int>(sc[(l >> 4) + q_grp * 2]);
        return d * static_cast<float>(sc_val * q);
    } else {
        const auto* row = reinterpret_cast<const uint16_t*>(table) + static_cast<size_t>(row_id) * rank;
        return dev_bf16_to_f32(row[col_r]);
    }
}

template <CodebookKind Kind>
__global__ __launch_bounds__(256)
void k_dflash2_selector_tree(const int32_t* __restrict__ cand_ids,
                            const float* __restrict__ unary_vals,
                            const float* __restrict__ gate,
                            const uint8_t* __restrict__ pred_table,
                            const uint8_t* __restrict__ succ_table,
                            int vocab, int n_draft,
                            const DFlash2BatchDraftDeviceParams* __restrict__ params,
                            DFlash2SelectorOutput selection) {
    constexpr int TopK = kDFlash2SelectorTopK;
    constexpr int Rank = kDFlash2SelectorRank;
    constexpr int MaxNodes = kDFlash2TreeMaxNodes;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid / 32;
    const int lane = tid % 32;
    const int seq = static_cast<int>(blockIdx.x);
    const int anchor = params->sess[seq].anchor_token_id;

    __shared__ float cond[Rank];
    __shared__ float score[TopK];
    __shared__ float frontier[MaxNodes * TopK];
    __shared__ unsigned long long wave_best[8];
    __shared__ int token[MaxNodes], parent[MaxNodes], depth[MaxNodes];
    __shared__ int first_child[MaxNodes], last_child[MaxNodes], next_sibling[MaxNodes];
    __shared__ int dfs_index[MaxNodes], dfs_last_child[MaxNodes], node_slot[MaxNodes];
    __shared__ float probability[MaxNodes];
    __shared__ int count;

    if (tid < MaxNodes) {
        first_child[tid] = last_child[tid] = next_sibling[tid] = -1;
        dfs_last_child[tid] = node_slot[tid] = -1;
    }
    if (tid == 0) {
        token[0] = anchor;
        parent[0] = -1;
        depth[0] = 0;
        probability[0] = 1.0f;
        count = 1;
    }
    __syncthreads();

    for (int node = 0; node + 1 < selection.max_nodes; ++node) {
        const int d = depth[node];
        const int row = seq * n_draft + d;
        if (d < n_draft) {
            cond[tid] = load_codebook_elem<Kind>(pred_table, token[node], tid, Rank) *
                        gate[row * Rank + tid];
            __syncthreads();
            for (int k = wave; k < TopK; k += 8) {
                const int cid = cand_ids[row * TopK + k];
                float dot = 0.0f;
                if (cid >= 0 && cid < vocab) {
                    for (int r = lane; r < Rank; r += 32) {
                        dot = __builtin_fmaf(load_codebook_elem<Kind>(succ_table, cid, r, Rank), cond[r], dot);
                    }
                }
                dot = wave32_sum(dot);
                if (lane == 0) {
                    const float logit = unary_vals[row * TopK + k] + dot;
                    score[k] = (cid >= 0 && cid < vocab && isfinite(logit)) ? logit : -INFINITY;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int best = 0;
            float sum = 0.0f;
            if (d < n_draft) {
                for (int k = 1; k < TopK; ++k) {
                    if (score[k] > score[best]) best = k;
                }
                if (isfinite(score[best])) {
                    const float max_score = score[best];
                    for (int k = 0; k < TopK; ++k) {
                        score[k] = isfinite(score[k]) ? expf(score[k] - max_score) : -1.0f;
                        if (score[k] >= 0.0f) sum += score[k];
                    }
                }
            }
            const float scale = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int k = 0; k < TopK; ++k) {
                const float p = sum > 0.0f ? score[k] * scale : -1.0f;
                if (selection.tree) {
                    const int cid = d < n_draft ? cand_ids[row * TopK + k] : -1;
                    frontier[node * TopK + k] = (cid >= 0 && cid < vocab && p >= 0.0f)
                        ? probability[node] * p : -1.0f;
                } else if (k == best && p >= selection.p_min) {
                    token[count] = cand_ids[row * TopK + k];
                    parent[count] = node;
                    depth[count] = d + 1;
                    probability[count] = p;
                    first_child[node] = count++;
                }
            }
        }
        __syncthreads();

        if (selection.tree) {
            // Higher probability wins, then shallower depth, lower candidate index,
            // and earlier parent insertion. Nonnegative FP32 bits sort as integers.
            unsigned long long key = 0;
            if (tid < (node + 1) * TopK && frontier[tid] >= selection.p_min) {
                const unsigned p = tid / TopK;
                const unsigned k = tid % TopK;
                const unsigned tie = ((MaxNodes - depth[p]) << 8) |
                                     ((TopK - 1 - k) << 4) | (MaxNodes - 1 - p);
                key = (static_cast<unsigned long long>(__float_as_uint(frontier[tid])) << 16) | tie;
            }
            for (int offset = 16; offset > 0; offset /= 2) {
                const auto other = __shfl_down(key, offset, 32);
                if (other > key) key = other;
            }
            if (lane == 0) wave_best[wave] = key;
            __syncthreads();
            if (tid == 0) {
                for (int w = 0; w < 8; ++w) {
                    if (wave_best[w] > key) key = wave_best[w];
                }
                if (key != 0) {
                    const int p = MaxNodes - 1 - static_cast<int>(key & 15u);
                    const int k = TopK - 1 - static_cast<int>((key >> 4) & 15u);
                    token[count] = cand_ids[(seq * n_draft + depth[p]) * TopK + k];
                    parent[count] = p;
                    depth[count] = depth[p] + 1;
                    probability[count] = frontier[p * TopK + k];
                    frontier[p * TopK + k] = -1.0f;
                    if (first_child[p] < 0) first_child[p] = count;
                    else next_sibling[last_child[p]] = count;
                    last_child[p] = count++;
                }
            }
            __syncthreads();
        }
        if (count == node + 1) break;
    }

    if (tid == 0) {
        DFlash2Proposal& out = selection.proposals[seq];
        out.count = count;
        int node = 0;
        for (int i = 0; i < count; ++i) {
            dfs_index[node] = i;
            const int p = parent[node] < 0 ? -1 : dfs_index[parent[node]];
            out.token[i] = static_cast<uint32_t>(token[node]);
            out.parent[i] = p;
            out.depth[i] = depth[node];
            out.ancestors[i] = (1u << i) | (p < 0 ? 0u : out.ancestors[p]);
            out.probability[i] = probability[node];
            if (p >= 0) dfs_last_child[p] = i;

            if (first_child[node] >= 0) {
                node = first_child[node];
            } else {
                while (node >= 0 && next_sibling[node] < 0) node = parent[node];
                if (node >= 0) node = next_sibling[node];
            }
        }

        uint32_t free_slots = ~0u;
        for (int i = 0; i < count; ++i) {
            const int p = out.parent[i];
            const int slot = p >= 0 ? node_slot[p] : -1;
            out.load_slot[i] = p != i - 1 ? slot : -1;
            if (slot >= 0 && dfs_last_child[p] == i) free_slots |= 1u << slot;
            if (dfs_last_child[i] > i + 1) {
                node_slot[i] = __builtin_ctz(free_slots);
                free_slots &= ~(1u << node_slot[i]);
            }
            out.save_slot[i] = node_slot[i];
        }
    }
}

__global__ void k_dflash2_gather_accepted_aux(const float* __restrict__ aux,
                                              float* __restrict__ compact,
                                              const int32_t* __restrict__ accept_nodes,
                                              const int32_t* __restrict__ n_accept,
                                              int nodes_per_seq) {
    const int rank = static_cast<int>(blockIdx.x);
    const int seq = static_cast<int>(blockIdx.y);
    if (rank >= n_accept[seq]) return;
    const int node = accept_nodes[seq * kDFlash2BlockSize + rank];
    int out_row = rank;
    for (int s = 0; s < seq; ++s) out_row += n_accept[s];
    const float* src = aux + size_t(seq * nodes_per_seq + node) * kDFlash2AuxInputDim;
    float* dst = compact + size_t(out_row) * kDFlash2AuxInputDim;
    for (unsigned c = threadIdx.x; c < kDFlash2AuxInputDim; c += blockDim.x) {
        dst[c] = src[c];
    }
}

template <CodebookKind Kind>
__global__ __launch_bounds__(256)
void k_dflash2_selector_walk(int anchor_token_id,
                             const int32_t* __restrict__ cand_ids,
                             const float* __restrict__ unary_vals,
                             const float* __restrict__ gate,
                             const uint8_t* __restrict__ pred_table,
                             const uint8_t* __restrict__ succ_table,
                             int* __restrict__ draft_tokens_out,
                             float* __restrict__ draft_probs_opt,
                             int n_draft,
                             int top_k,
                             int rank,
                             int greedy,
                             float temperature,
                             uint64_t rng_seed,
                             const DFlash2DraftDeviceParams* __restrict__ d_params) {
    // 1 CTA of 256 threads (8 waves of 32). Supports rank <= 256, top_k <= 16.
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int eff_anchor = (d_params != nullptr) ? d_params->anchor_token_id : anchor_token_id;
    const int eff_greedy = (d_params != nullptr) ? d_params->greedy : greedy;
    const float eff_in_temp = (d_params != nullptr) ? d_params->temperature : temperature;
    const uint64_t eff_seed = (d_params != nullptr) ? d_params->rng_seed : rng_seed;

    __shared__ float s_cond[256];
    __shared__ float s_score[16];
    __shared__ float s_probs[16];
    __shared__ int32_t s_cand[16];
    __shared__ int32_t s_sorted_idx[16];
    __shared__ int32_t s_prev_id;

    if (tid == 0) {
        s_prev_id = eff_anchor;
    }
    __syncthreads();

    const bool do_sample = (!eff_greedy) && (eff_in_temp > 0.0f);
    const float eff_temp = do_sample ? eff_in_temp : 1.0f;

    for (int s = 0; s < n_draft; ++s) {
        const int prev_id = s_prev_id;

        if (tid < rank) {
            const float p_val = load_codebook_elem<Kind>(pred_table, prev_id, tid, rank);
            s_cond[tid] = p_val * gate[static_cast<size_t>(s) * rank + tid];
        }
        if (tid < top_k) {
            s_cand[tid] = cand_ids[static_cast<size_t>(s) * top_k + tid];
        }
        __syncthreads();

        // 8 waves score up to 16 candidates (2 candidates per wave: k = wave, k = wave + 8)
        for (int k = wave; k < top_k; k += 8) {
            const int32_t cid = s_cand[k];
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                const float s_val = load_codebook_elem<Kind>(succ_table, cid, r, rank);
                dot = __builtin_fmaf(s_val, s_cond[r], dot);
            }
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_score[k] = unary_vals[static_cast<size_t>(s) * top_k + k] + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_k = 0;
            float max_s = s_score[0];
            for (int k = 1; k < top_k; ++k) {
                if (s_score[k] > max_s) {
                    max_s = s_score[k];
                    best_k = k;
                }
            }

            int chosen_k = best_k;
            if (do_sample || draft_probs_opt != nullptr) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    s_probs[k] = expf((s_score[k] - max_s) / eff_temp);
                    sum += s_probs[k];
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    s_probs[k] *= inv_sum;
                    if (draft_probs_opt != nullptr) {
                        draft_probs_opt[static_cast<size_t>(s) * top_k + k] = s_probs[k];
                    }
                }

                if (do_sample) {
                    // Sort candidate indices ascending by token ID (matches speculative.cpp:1625-1639)
                    for (int k = 0; k < top_k; ++k) s_sorted_idx[k] = k;
                    for (int i = 1; i < top_k; ++i) {
                        const int32_t key_k = s_sorted_idx[i];
                        const int32_t key_id = s_cand[key_k];
                        int j = i - 1;
                        while (j >= 0 && s_cand[s_sorted_idx[j]] > key_id) {
                            s_sorted_idx[j + 1] = s_sorted_idx[j];
                            --j;
                        }
                        s_sorted_idx[j + 1] = key_k;
                    }

                    double u = splitmix64_uniform01(eff_seed, s);
                    for (int i = 0; i < top_k; ++i) {
                        const int32_t k = s_sorted_idx[i];
                        u -= static_cast<double>(s_probs[k]);
                        if (u < 0.0) {
                            chosen_k = k;
                            break;
                        }
                    }
                }
            }

            const int32_t next_tok = s_cand[chosen_k];
            draft_tokens_out[s] = next_tok;
            s_prev_id = next_tok;
        }
        __syncthreads();
    }
}

// Parallel multi-session selector walk: Grid = (n_sessions), Block = 256 (1 CTA per session).
template <CodebookKind Kind>
__global__ __launch_bounds__(256)
void k_dflash2_selector_walk_batch(const int32_t* __restrict__ cand_ids,
                                   const float* __restrict__ unary_vals,
                                   const float* __restrict__ gate,
                                   const uint8_t* __restrict__ pred_table,
                                   const uint8_t* __restrict__ succ_table,
                                   int* __restrict__ draft_tokens_out,
                                   float* __restrict__ draft_probs_opt,
                                   int n_draft,
                                   int top_k,
                                   int rank,
                                   const DFlash2BatchDraftDeviceParams* __restrict__ d_batch_params) {
    const int s_idx = static_cast<int>(blockIdx.x);
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    const DFlash2BatchSessionParams sp = d_batch_params->sess[s_idx];
    const int eff_anchor    = sp.anchor_token_id;
    const int eff_greedy    = sp.greedy;
    const float eff_in_temp = sp.temperature;
    const uint64_t eff_seed = sp.rng_seed;

    const size_t row_base = static_cast<size_t>(s_idx) * static_cast<size_t>(n_draft);
    const int32_t* s_cand_base  = cand_ids + row_base * static_cast<size_t>(top_k);
    const float*   s_unary_base = unary_vals + row_base * static_cast<size_t>(top_k);
    const float*   s_gate_base  = gate + row_base * static_cast<size_t>(rank);
    int*           s_tok_out    = draft_tokens_out + row_base;
    float*         s_prob_out   = (draft_probs_opt != nullptr)
        ? (draft_probs_opt + row_base * static_cast<size_t>(top_k))
        : nullptr;

    __shared__ float s_cond[256];
    __shared__ float s_score[16];
    __shared__ float s_probs[16];
    __shared__ int32_t s_cand[16];
    __shared__ int32_t s_sorted_idx[16];
    __shared__ int32_t s_prev_id;

    if (tid == 0) {
        s_prev_id = eff_anchor;
    }
    __syncthreads();

    const bool do_sample = (!eff_greedy) && (eff_in_temp > 0.0f);
    const float eff_temp = do_sample ? eff_in_temp : 1.0f;

    for (int s = 0; s < n_draft; ++s) {
        const int prev_id = s_prev_id;

        if (tid < rank) {
            const float p_val = load_codebook_elem<Kind>(pred_table, prev_id, tid, rank);
            s_cond[tid] = p_val * s_gate_base[static_cast<size_t>(s) * rank + tid];
        }
        if (tid < top_k) {
            s_cand[tid] = s_cand_base[static_cast<size_t>(s) * top_k + tid];
        }
        __syncthreads();

        for (int k = wave; k < top_k; k += 8) {
            const int32_t cid = s_cand[k];
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                const float s_val = load_codebook_elem<Kind>(succ_table, cid, r, rank);
                dot = __builtin_fmaf(s_val, s_cond[r], dot);
            }
            dot = wave32_sum(dot);
            if (lane == 0) {
                s_score[k] = s_unary_base[static_cast<size_t>(s) * top_k + k] + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_k = 0;
            float max_s = s_score[0];
            for (int k = 1; k < top_k; ++k) {
                if (s_score[k] > max_s) {
                    max_s = s_score[k];
                    best_k = k;
                }
            }

            int chosen_k = best_k;
            if (do_sample || s_prob_out != nullptr) {
                float sum = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    s_probs[k] = expf((s_score[k] - max_s) / eff_temp);
                    sum += s_probs[k];
                }
                const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    s_probs[k] *= inv_sum;
                    if (s_prob_out != nullptr) {
                        s_prob_out[static_cast<size_t>(s) * top_k + k] = s_probs[k];
                    }
                }

                if (do_sample) {
                    for (int k = 0; k < top_k; ++k) s_sorted_idx[k] = k;
                    for (int i = 1; i < top_k; ++i) {
                        const int32_t key_k = s_sorted_idx[i];
                        const int32_t key_id = s_cand[key_k];
                        int j = i - 1;
                        while (j >= 0 && s_cand[s_sorted_idx[j]] > key_id) {
                            s_sorted_idx[j + 1] = s_sorted_idx[j];
                            --j;
                        }
                        s_sorted_idx[j + 1] = key_k;
                    }
                    double u = splitmix64_uniform01(eff_seed, s);
                    for (int i = 0; i < top_k; ++i) {
                        const int32_t k = s_sorted_idx[i];
                        u -= static_cast<double>(s_probs[k]);
                        if (u < 0.0) {
                            chosen_k = k;
                            break;
                        }
                    }
                }
            }

            const int32_t next_tok = s_cand[chosen_k];
            s_tok_out[s] = next_tok;
            s_prev_id = next_tok;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(32)
void k_dflash2_fill_block_tokens(uint32_t* __restrict__ d_tokens,
                                 uint32_t anchor_token_id,
                                 uint32_t mask_token_id,
                                 int block_size,
                                 const DFlash2DraftDeviceParams* __restrict__ d_params) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        const uint32_t eff_anchor = (d_params != nullptr)
            ? static_cast<uint32_t>(d_params->anchor_token_id)
            : anchor_token_id;
        d_tokens[tid] = (tid == 0) ? eff_anchor : mask_token_id;
    }
}

__global__ __launch_bounds__(32)
void k_dflash2_fill_block_tokens_batch(uint32_t* __restrict__ d_tokens,
                                       uint32_t mask_token_id,
                                       int n_sessions,
                                       int block_size,
                                       const DFlash2BatchDraftDeviceParams* __restrict__ d_batch_params) {
    const int tid = static_cast<int>(threadIdx.x);
    const int total = n_sessions * block_size;
    if (tid < total) {
        const int s_idx = tid / block_size;
        const int t_loc = tid - s_idx * block_size;
        d_tokens[tid] = (t_loc == 0)
            ? static_cast<uint32_t>(d_batch_params->sess[s_idx].anchor_token_id)
            : mask_token_id;
    }
}

// ============================================================================
// Launch Dispatch Helpers
// ============================================================================

template <bool RowLocalSoA, int RowsPerCta>
void launch_gemv_q8_0_lds_impl(const uint8_t* wp,
                               const quant::BlockQ8_1* x_q8,
                               float* y,
                               int rows, int cols, int batch,
                               hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + RowsPerCta - 1) / RowsPerCta));
    const dim3 block(RowsPerCta * 32);
    if (batch <= 8) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_lds<RowLocalSoA, true, RowsPerCta, 8, 32>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, batch);
    } else if (batch <= 16) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_lds<RowLocalSoA, true, RowsPerCta, 16, 32>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, batch);
    } else {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_lds<RowLocalSoA, true, RowsPerCta, 32, 16>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, batch);
    }
}

template <bool RowLocalSoA, int RowsPerCta>
void launch_gemv_q8_0_b8_impl(const uint8_t* wp,
                              const quant::BlockQ8_1* x_q8,
                              float* y,
                              int rows, int cols, int batch,
                              hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + RowsPerCta - 1) / RowsPerCta));
    const dim3 block(RowsPerCta * 32);
    if (batch == 8) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 8>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, 8);
    } else if (batch == 7) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 7>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, 7);
    } else if (batch == 6) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 6>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, 6);
    } else if (batch == 4) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 4>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, 4);
    } else if (batch == 1) {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 1>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, 1);
    } else {
        hipLaunchKernelGGL((k_dflash2_gemv_q8_0_b8<RowLocalSoA, RowsPerCta, 0>),
                           grid, block, 0, stream, wp, x_q8, y, rows, cols, batch);
    }
}

template <int RowsPerCta>
void launch_gemv_bf16_b8_impl(const uint16_t* wp,
                              const float* x,
                              float* y,
                              int rows, int cols, int batch,
                              hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((rows + RowsPerCta - 1) / RowsPerCta));
    const dim3 block(RowsPerCta * 32);
    for (int b_off = 0; b_off < batch; b_off += 8) {
        const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
        const float* x_sub = x + static_cast<size_t>(b_off) * cols;
        float* y_sub = y + static_cast<size_t>(b_off) * rows;
        if (cur == 8) {
            hipLaunchKernelGGL((k_dflash2_gemv_bf16_b8<RowsPerCta, 8>),
                               grid, block, 0, stream, wp, x_sub, y_sub, rows, cols, 8);
        } else if (cur == 7) {
            hipLaunchKernelGGL((k_dflash2_gemv_bf16_b8<RowsPerCta, 7>),
                               grid, block, 0, stream, wp, x_sub, y_sub, rows, cols, 7);
        } else if (cur == 1) {
            hipLaunchKernelGGL((k_dflash2_gemv_bf16_b8<RowsPerCta, 1>),
                               grid, block, 0, stream, wp, x_sub, y_sub, rows, cols, 1);
        } else {
            hipLaunchKernelGGL((k_dflash2_gemv_bf16_b8<RowsPerCta, 0>),
                               grid, block, 0, stream, wp, x_sub, y_sub, rows, cols, cur);
        }
    }
}

} // namespace

// ============================================================================
// Public Launcher Implementations
// ============================================================================

void rmsnorm(const float* x,
             const float* w,
             float* out,
             quant::BlockQ8_1* out_q8_opt,
             int n_tokens,
             int cols,
             float eps,
             hipStream_t stream) {
    require(x && w && out, "rmsnorm: null pointer");
    require(n_tokens > 0 && cols > 0, "rmsnorm: invalid dimensions");
    if (out_q8_opt) {
        require((cols % 32) == 0, "rmsnorm: cols must be multiple of 32 when emitting BlockQ8_1");
        hipLaunchKernelGGL((k_dflash2_rmsnorm<true>), dim3(static_cast<unsigned>(n_tokens)),
                           dim3(256), 0, stream, x, w, out, out_q8_opt, cols, eps);
    } else {
        hipLaunchKernelGGL((k_dflash2_rmsnorm<false>), dim3(static_cast<unsigned>(n_tokens)),
                           dim3(256), 0, stream, x, w, out, nullptr, cols, eps);
    }
    hip_check(hipGetLastError(), "rmsnorm");
}

void conv_2tap(const float* hidden,
               const float* dynamic,
               const float* base,
               float* out,
               const float* residual_opt,
               quant::BlockQ8_1* out_q8_opt,
               int n_tokens,
               int hidden_size,
               int group_size,
               int side,
               hipStream_t stream,
               int block_size) {
    require(hidden && dynamic && base && out, "conv_2tap: null pointer");
    require(n_tokens > 0 && hidden_size > 0 && group_size > 0 && (hidden_size % group_size) == 0,
            "conv_2tap: invalid dimensions");
    require(side == 0 || side == 1, "conv_2tap: side must be 0 or 1");
    require(block_size >= 0, "conv_2tap: negative block_size");
    const dim3 grid(static_cast<unsigned>((hidden_size + 255) / 256),
                    static_cast<unsigned>(n_tokens));
    if (residual_opt) {
        require(out_q8_opt == nullptr, "conv_2tap: out_q8_opt not supported with residual_opt");
        hipLaunchKernelGGL((k_dflash2_conv_2tap<true, false>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, out, residual_opt, nullptr,
                           hidden_size, group_size, side, block_size);
    } else if (out_q8_opt) {
        require((hidden_size % 32) == 0, "conv_2tap: hidden_size must be multiple of 32 for Q8_1");
        hipLaunchKernelGGL((k_dflash2_conv_2tap<false, true>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, out, nullptr, out_q8_opt,
                           hidden_size, group_size, side, block_size);
    } else {
        hipLaunchKernelGGL((k_dflash2_conv_2tap<false, false>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, out, nullptr, nullptr,
                           hidden_size, group_size, side, block_size);
    }
    hip_check(hipGetLastError(), "conv_2tap");
}

void conv_2tap_res_rmsnorm(const float* hidden,
                           const float* dynamic,
                           const float* base,
                           const float* residual,
                           const float* norm_w,
                           float* out_res_opt,
                           float* out_norm_opt,
                           quant::BlockQ8_1* out_q8_opt,
                           float* out_compact_f32_opt,
                           quant::BlockQ8_1* out_compact_q8_opt,
                           int n_tokens,
                           int block_size,
                           int hidden_size,
                           int group_size,
                           int side,
                           float eps,
                           hipStream_t stream) {
    require(hidden && dynamic && base && residual && norm_w, "conv_2tap_res_rmsnorm: null pointer");
    require(n_tokens > 0 && hidden_size == 2048 && group_size > 0 && (hidden_size % group_size) == 0,
            "conv_2tap_res_rmsnorm: invalid dimensions");
    require(side == 0 || side == 1, "conv_2tap_res_rmsnorm: side must be 0 or 1");
    const bool has_compact = (out_compact_f32_opt != nullptr || out_compact_q8_opt != nullptr);
    const bool emit_q8 = (out_q8_opt != nullptr);
    if (has_compact) {
        require(block_size >= 2 && (n_tokens % block_size) == 0,
                "conv_2tap_res_rmsnorm: compact requires block_size >= 2 dividing n_tokens");
    }
    const dim3 grid(static_cast<unsigned>(n_tokens));
    if (emit_q8 && has_compact) {
        hipLaunchKernelGGL((k_dflash2_conv_2tap_res_rmsnorm<true, true>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, residual, norm_w,
                           out_res_opt, out_norm_opt, out_q8_opt,
                           out_compact_f32_opt, out_compact_q8_opt,
                           block_size, hidden_size, group_size, side, eps);
    } else if (emit_q8) {
        hipLaunchKernelGGL((k_dflash2_conv_2tap_res_rmsnorm<true, false>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, residual, norm_w,
                           out_res_opt, out_norm_opt, out_q8_opt,
                           nullptr, nullptr,
                           block_size, hidden_size, group_size, side, eps);
    } else if (has_compact) {
        hipLaunchKernelGGL((k_dflash2_conv_2tap_res_rmsnorm<false, true>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, residual, norm_w,
                           out_res_opt, out_norm_opt, nullptr,
                           out_compact_f32_opt, out_compact_q8_opt,
                           block_size, hidden_size, group_size, side, eps);
    } else {
        hipLaunchKernelGGL((k_dflash2_conv_2tap_res_rmsnorm<false, false>), grid, dim3(256), 0, stream,
                           hidden, dynamic, base, residual, norm_w,
                           out_res_opt, out_norm_opt, nullptr,
                           nullptr, nullptr,
                           block_size, hidden_size, group_size, side, eps);
    }
    hip_check(hipGetLastError(), "conv_2tap_res_rmsnorm");
}

void kv_inject_ring(const float* k_raw,
                    const float* v_raw,
                    const float* k_norm_w,
                    __half* k_ring,
                    __half* v_ring,
                    int n_tokens,
                    int pos_start,
                    int kv_heads,
                    int head_dim,
                    int sliding_window,
                    float rms_eps,
                    double rope_freq_base,
                    hipStream_t stream,
                    const DFlash2InjectDeviceParams* d_params_opt) {
    require(k_raw && v_raw && k_norm_w && k_ring && v_ring, "kv_inject_ring: null pointer");
    require(n_tokens > 0 && (d_params_opt != nullptr || pos_start >= 0) && kv_heads > 0 && kv_heads <= 2 &&
            head_dim == 128 && sliding_window > 0, "kv_inject_ring: invalid arguments");
    const float log2_theta_scale = static_cast<float>((-2.0 / 128.0) * std::log2(rope_freq_base));
    hipLaunchKernelGGL(k_dflash2_kv_inject_ring,
                       dim3(static_cast<unsigned>(n_tokens)), dim3(64), 0, stream,
                       k_raw, v_raw, k_norm_w, k_ring, v_ring,
                       pos_start, kv_heads, sliding_window, rms_eps, log2_theta_scale, d_params_opt);
    hip_check(hipGetLastError(), "kv_inject_ring");
}

void qk_norm_rope(float* q_blk,
                  float* k_blk,
                  const float* q_norm_w,
                  const float* k_norm_w,
                  int n_tokens,
                  int pos_start,
                  int q_heads,
                  int kv_heads,
                  int head_dim,
                  float rms_eps,
                  double rope_freq_base,
                  hipStream_t stream,
                  const DFlash2DraftDeviceParams* d_params_opt) {
    require(q_blk && k_blk && q_norm_w && k_norm_w, "qk_norm_rope: null pointer");
    require(n_tokens > 0 && (d_params_opt != nullptr || pos_start >= 0) && q_heads > 0 && kv_heads > 0 && head_dim == 128,
            "qk_norm_rope: invalid arguments");
    const float log2_theta_scale = static_cast<float>((-2.0 / 128.0) * std::log2(rope_freq_base));
    const dim3 grid(static_cast<unsigned>((q_heads + kv_heads + 1) / 2),
                    static_cast<unsigned>(n_tokens));
    hipLaunchKernelGGL(k_dflash2_qk_norm_rope, grid, dim3(64), 0, stream,
                       q_blk, k_blk, q_norm_w, k_norm_w,
                       pos_start, q_heads, kv_heads, rms_eps, log2_theta_scale, d_params_opt);
    hip_check(hipGetLastError(), "qk_norm_rope");
}

void kv_inject_ring_batch(const float* k_raw,
                          const float* v_raw,
                          const float* k_norm_w,
                          __half* kv_arena,
                          size_t sess_stride_halves,
                          size_t layer_k_off_halves,
                          size_t layer_v_off_halves,
                          int n_tokens,
                          int kv_heads,
                          int head_dim,
                          int sliding_window,
                          float rms_eps,
                          double rope_freq_base,
                          const DFlash2BatchInjectDeviceParams* d_batch_params,
                          hipStream_t stream) {
    require(k_raw && v_raw && k_norm_w && kv_arena && d_batch_params, "kv_inject_ring_batch: null pointer");
    require(n_tokens > 0 && n_tokens <= static_cast<int>(kDFlash2MaxBatchTokens) &&
            kv_heads > 0 && kv_heads <= 2 && head_dim == 128 && sliding_window > 0,
            "kv_inject_ring_batch: invalid arguments");
    const float log2_theta_scale = static_cast<float>((-2.0 / 128.0) * std::log2(rope_freq_base));
    hipLaunchKernelGGL(k_dflash2_kv_inject_ring_batch,
                       dim3(static_cast<unsigned>(n_tokens)), dim3(64), 0, stream,
                       k_raw, v_raw, k_norm_w, kv_arena,
                       sess_stride_halves, layer_k_off_halves, layer_v_off_halves,
                       kv_heads, sliding_window, rms_eps, log2_theta_scale, d_batch_params);
    hip_check(hipGetLastError(), "kv_inject_ring_batch");
}

void qk_norm_rope_batch(float* q_blk,
                        float* k_blk,
                        const float* q_norm_w,
                        const float* k_norm_w,
                        int n_sessions,
                        int block_size,
                        int q_heads,
                        int kv_heads,
                        int head_dim,
                        float rms_eps,
                        double rope_freq_base,
                        const DFlash2BatchDraftDeviceParams* d_batch_params,
                        hipStream_t stream) {
    require(q_blk && k_blk && q_norm_w && k_norm_w && d_batch_params, "qk_norm_rope_batch: null pointer");
    const int n_tokens = n_sessions * block_size;
    require(n_sessions >= 1 && n_sessions <= static_cast<int>(kDFlash2MaxSessions) &&
            block_size >= 2 && n_tokens <= static_cast<int>(kDFlash2MaxBatchTokens) &&
            q_heads > 0 && kv_heads > 0 && head_dim == 128,
            "qk_norm_rope_batch: invalid arguments");
    const float log2_theta_scale = static_cast<float>((-2.0 / 128.0) * std::log2(rope_freq_base));
    const dim3 grid(static_cast<unsigned>((q_heads + kv_heads + 1) / 2),
                    static_cast<unsigned>(n_tokens));
    hipLaunchKernelGGL(k_dflash2_qk_norm_rope_batch, grid, dim3(64), 0, stream,
                       q_blk, k_blk, q_norm_w, k_norm_w,
                       block_size, q_heads, kv_heads, rms_eps, log2_theta_scale, d_batch_params);
    hip_check(hipGetLastError(), "qk_norm_rope_batch");
}

void causal_swa_attn(const float* q_blk,
                     const float* k_blk,
                     const float* v_blk,
                     const __half* k_ring,
                     const __half* v_ring,
                     float* out,
                     int n_tokens,
                     int pos_start,
                     int ctx_pos_begin,
                     int q_heads,
                     int kv_heads,
                     int head_dim,
                     int sliding_window,
                     hipStream_t stream) {
    require(q_blk && k_blk && v_blk && k_ring && v_ring && out, "causal_swa_attn: null pointer");
    require(n_tokens > 0 && pos_start >= 0 && ctx_pos_begin >= 0 &&
            q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
            head_dim == 128 && sliding_window > 0, "causal_swa_attn: invalid arguments");
    const dim3 grid(static_cast<unsigned>(q_heads), static_cast<unsigned>(n_tokens));
    hipLaunchKernelGGL(k_dflash2_causal_swa_attn, grid, dim3(128), 0, stream,
                       q_blk, k_blk, v_blk, k_ring, v_ring, out,
                       pos_start, ctx_pos_begin, q_heads, kv_heads, sliding_window);
    hip_check(hipGetLastError(), "causal_swa_attn");
}

void causal_swa_attn_split_gqa8(const float* q_blk,
                                const float* k_blk,
                                const float* v_blk,
                                const __half* k_ring,
                                const __half* v_ring,
                                float* split_m,
                                float* split_l,
                                float* split_o,
                                float* out,
                                quant::BlockQ8_1* out_q8_opt,
                                int n_tokens,
                                int pos_start,
                                int ctx_pos_begin,
                                int q_heads,
                                int kv_heads,
                                int head_dim,
                                int sliding_window,
                                hipStream_t stream,
                                const DFlash2DraftDeviceParams* d_params_opt) {
    require(q_blk && k_blk && v_blk && k_ring && v_ring && split_m && split_l && split_o && (out || out_q8_opt),
            "causal_swa_attn_split_gqa8: null pointer");
    require(n_tokens > 0 && (d_params_opt != nullptr || (pos_start >= 0 && ctx_pos_begin >= 0)) &&
            q_heads == kv_heads * 8 && kv_heads > 0 && head_dim == 128 && sliding_window > 0,
            "causal_swa_attn_split_gqa8: invalid arguments");
    const dim3 grid_split(static_cast<unsigned>(kv_heads),
                          static_cast<unsigned>(n_tokens),
                          static_cast<unsigned>(kDFlash2AttnSplits));
    hipLaunchKernelGGL(k_dflash2_causal_swa_attn_split_gqa8, grid_split, dim3(256), 0, stream,
                       q_blk, k_blk, v_blk, k_ring, v_ring,
                       split_m, split_l, split_o,
                       pos_start, ctx_pos_begin, q_heads, kv_heads, sliding_window, d_params_opt);
    hip_check(hipGetLastError(), "causal_swa_attn_split_gqa8");

    const dim3 grid_red(static_cast<unsigned>(q_heads), static_cast<unsigned>(n_tokens));
    if (out_q8_opt != nullptr) {
        hipLaunchKernelGGL((k_dflash2_causal_swa_attn_reduce<true>), grid_red, dim3(32), 0, stream,
                           split_m, split_l, split_o, out, out_q8_opt, q_heads);
    } else {
        hipLaunchKernelGGL((k_dflash2_causal_swa_attn_reduce<false>), grid_red, dim3(32), 0, stream,
                           split_m, split_l, split_o, out, nullptr, q_heads);
    }
    hip_check(hipGetLastError(), "causal_swa_attn_reduce");
}

void causal_swa_attn_split_gqa8_batch(const float* q_blk,
                                      const float* k_blk,
                                      const float* v_blk,
                                      const __half* kv_arena,
                                      size_t sess_stride_halves,
                                      size_t layer_k_off_halves,
                                      size_t layer_v_off_halves,
                                      float* split_m,
                                      float* split_l,
                                      float* split_o,
                                      float* out,
                                      quant::BlockQ8_1* out_q8_opt,
                                      int n_sessions,
                                      int block_size,
                                      int q_heads,
                                      int kv_heads,
                                      int head_dim,
                                      int sliding_window,
                                      const DFlash2BatchDraftDeviceParams* d_batch_params,
                                      hipStream_t stream) {
    require(q_blk && k_blk && v_blk && kv_arena && split_m && split_l && split_o &&
            (out || out_q8_opt) && d_batch_params,
            "causal_swa_attn_split_gqa8_batch: null pointer");
    const int n_tokens = n_sessions * block_size;
    require(n_sessions >= 1 && n_sessions <= static_cast<int>(kDFlash2MaxSessions) &&
            block_size >= 2 && n_tokens <= static_cast<int>(kDFlash2MaxBatchTokens) &&
            q_heads == kv_heads * 8 && kv_heads > 0 && head_dim == 128 && sliding_window > 0,
            "causal_swa_attn_split_gqa8_batch: invalid arguments");

    const dim3 grid_split(static_cast<unsigned>(kv_heads),
                          static_cast<unsigned>(n_tokens),
                          static_cast<unsigned>(kDFlash2AttnSplits));
    hipLaunchKernelGGL(k_dflash2_causal_swa_attn_split_gqa8_batch, grid_split, dim3(256), 0, stream,
                       q_blk, k_blk, v_blk, kv_arena,
                       sess_stride_halves, layer_k_off_halves, layer_v_off_halves,
                       split_m, split_l, split_o,
                       block_size, q_heads, kv_heads, sliding_window, d_batch_params);
    hip_check(hipGetLastError(), "causal_swa_attn_split_gqa8_batch");

    const dim3 grid_red(static_cast<unsigned>(q_heads), static_cast<unsigned>(n_tokens));
    if (out_q8_opt != nullptr) {
        hipLaunchKernelGGL((k_dflash2_causal_swa_attn_reduce<true>), grid_red, dim3(32), 0, stream,
                           split_m, split_l, split_o, out, out_q8_opt, q_heads);
    } else {
        hipLaunchKernelGGL((k_dflash2_causal_swa_attn_reduce<false>), grid_red, dim3(32), 0, stream,
                           split_m, split_l, split_o, out, nullptr, q_heads);
    }
    hip_check(hipGetLastError(), "causal_swa_attn_reduce_batch");
}

void gemv_b8(const quant::TensorRef& w,
             bool is_row_local_soa,
             const float* x_f32,
             const quant::BlockQ8_1* x_q8,
             float* y,
             int batch,
             hipStream_t stream) {
    quant::validate_tensor_ref(w, "dflash2::gemv_b8");
    require(y != nullptr && batch >= 1 && batch <= static_cast<int>(kDFlash2MaxBatchTokens),
            "gemv_b8: invalid batch or null output");
    if (w.dtype == quant::GgmlType::Q8_0) {
        require(x_q8 != nullptr, "gemv_b8(Q8_0): null x_q8");
        const auto* wp = static_cast<const uint8_t*>(w.ptr);
        if (is_row_local_soa) {
            require(quant::soa_q8_0_is_row_local(w.cols), "gemv_b8: cols not row-local SoA aligned");
            if (batch <= 8) {
                if (w.rows <= 512) launch_gemv_q8_0_b8_impl<true, 2>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else               launch_gemv_q8_0_b8_impl<true, 4>(wp, x_q8, y, w.rows, w.cols, batch, stream);
            } else {
                if (w.rows <= 256)      launch_gemv_q8_0_lds_impl<true, 2>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else if (w.rows <= 512) launch_gemv_q8_0_lds_impl<true, 4>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else                    launch_gemv_q8_0_lds_impl<true, 8>(wp, x_q8, y, w.rows, w.cols, batch, stream);
            }
        } else {
            if (batch <= 8) {
                if (w.rows <= 512) launch_gemv_q8_0_b8_impl<false, 2>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else               launch_gemv_q8_0_b8_impl<false, 4>(wp, x_q8, y, w.rows, w.cols, batch, stream);
            } else {
                if (w.rows <= 256)      launch_gemv_q8_0_lds_impl<false, 2>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else if (w.rows <= 512) launch_gemv_q8_0_lds_impl<false, 4>(wp, x_q8, y, w.rows, w.cols, batch, stream);
                else                    launch_gemv_q8_0_lds_impl<false, 8>(wp, x_q8, y, w.rows, w.cols, batch, stream);
            }
        }
    } else if (w.dtype == quant::GgmlType::BF16) {
        require(x_f32 != nullptr && (w.cols % 8) == 0, "gemv_b8(BF16): null x_f32 or cols % 8 != 0");
        const auto* wp = static_cast<const uint16_t*>(w.ptr);
        if (w.rows <= 512) launch_gemv_bf16_b8_impl<2>(wp, x_f32, y, w.rows, w.cols, batch, stream);
        else               launch_gemv_bf16_b8_impl<4>(wp, x_f32, y, w.rows, w.cols, batch, stream);
    } else if (w.dtype == quant::GgmlType::Q6_K) {
        require(x_q8 != nullptr, "gemv_b8(Q6_K): null x_q8");
        quant::quant_gemv_decode_q8_1(w, x_q8, y, batch, stream, false, 0, false, nullptr);
    } else {
        throw std::invalid_argument("dflash2::gemv_b8: only Q8_0, Q6_K and BF16 supported");
    }
    hip_check(hipGetLastError(), "gemv_b8");
}

void gemv_qkv_b8(const quant::TensorRef& w_q,
                 bool q_is_soa,
                 const quant::TensorRef& w_k,
                 const quant::TensorRef& w_v,
                 const float* x_f32,
                 const quant::BlockQ8_1* x_q8,
                 float* y_q,
                 float* y_k,
                 float* y_v,
                 int batch,
                 hipStream_t stream) {
    quant::validate_tensor_ref(w_q, "dflash2::gemv_qkv_b8(q)");
    quant::validate_tensor_ref(w_k, "dflash2::gemv_qkv_b8(k)");
    quant::validate_tensor_ref(w_v, "dflash2::gemv_qkv_b8(v)");
    require(w_q.cols == w_k.cols && w_q.cols == w_v.cols, "gemv_qkv_b8: cols mismatch");
    require(y_q && y_k && y_v && batch >= 1 && batch <= static_cast<int>(kDFlash2MaxBatchTokens),
            "gemv_qkv_b8: invalid args");

    const int total = w_q.rows + w_k.rows + w_v.rows;
    if (w_q.dtype == quant::GgmlType::Q8_0 &&
        w_k.dtype == quant::GgmlType::Q8_0 &&
        w_v.dtype == quant::GgmlType::Q8_0) {
        require(x_q8 != nullptr, "gemv_qkv_b8(Q8_0): null x_q8");
        const auto* pq = static_cast<const uint8_t*>(w_q.ptr);
        const auto* pk = static_cast<const uint8_t*>(w_k.ptr);
        const auto* pv = static_cast<const uint8_t*>(w_v.ptr);
        if (batch <= 8) {
            const dim3 grid4(static_cast<unsigned>((total + 3) / 4));
            if (q_is_soa) {
                if (batch == 8) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<true, 8>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 8);
                } else if (batch == 6) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<true, 6>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 6);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<true, 4>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 4);
                } else if (batch == 1) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<true, 1>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 1);
                } else {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<true, 0>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                }
            } else {
                if (batch == 8) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 8>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 8);
                } else if (batch == 6) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 6>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 6);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 4>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 4);
                } else if (batch == 1) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 1>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 1);
                } else {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 0>), grid4, dim3(128), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                }
            }
        } else {
            const dim3 grid8(static_cast<unsigned>((total + 7) / 8));
            if (q_is_soa) {
                if (batch <= 16) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<true, true, 16, 32>), grid8, dim3(256), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                } else {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<true, true, 32, 16>), grid8, dim3(256), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                }
            } else {
                if (batch <= 16) {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<false, true, 16, 32>), grid8, dim3(256), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                } else {
                    hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<false, true, 32, 16>), grid8, dim3(256), 0, stream,
                                       pq, pk, pv, x_q8, y_q, y_k, y_v, w_q.rows, w_k.rows, w_v.rows, w_q.cols, batch);
                }
            }
        }
    } else if (w_q.dtype == quant::GgmlType::BF16 &&
               w_k.dtype == quant::GgmlType::BF16 &&
               w_v.dtype == quant::GgmlType::BF16) {
        require(x_f32 != nullptr && (w_q.cols % 8) == 0, "gemv_qkv_b8(BF16): invalid x_f32/cols");
        const auto* pq = static_cast<const uint16_t*>(w_q.ptr);
        const auto* pk = static_cast<const uint16_t*>(w_k.ptr);
        const auto* pv = static_cast<const uint16_t*>(w_v.ptr);
        const dim3 grid4(static_cast<unsigned>((total + 3) / 4));
        for (int b_off = 0; b_off < batch; b_off += 8) {
            const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
            const float* x_sub = x_f32 + static_cast<size_t>(b_off) * w_q.cols;
            float* yq_sub = y_q + static_cast<size_t>(b_off) * w_q.rows;
            float* yk_sub = y_k + static_cast<size_t>(b_off) * w_k.rows;
            float* yv_sub = y_v + static_cast<size_t>(b_off) * w_v.rows;
            if (cur == 8) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_bf16_b8<8>), grid4, dim3(128), 0, stream,
                                   pq, pk, pv, x_sub, yq_sub, yk_sub, yv_sub, w_q.rows, w_k.rows, w_v.rows, w_q.cols, 8);
            } else {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_bf16_b8<0>), grid4, dim3(128), 0, stream,
                                   pq, pk, pv, x_sub, yq_sub, yk_sub, yv_sub, w_q.rows, w_k.rows, w_v.rows, w_q.cols, cur);
            }
        }
    } else {
        gemv_b8(w_q, q_is_soa, x_f32, x_q8, y_q, batch, stream);
        gemv_b8(w_k, false, x_f32, x_q8, y_k, batch, stream);
        gemv_b8(w_v, false, x_f32, x_q8, y_v, batch, stream);
        return;
    }
    hip_check(hipGetLastError(), "gemv_qkv_b8");
}

void gemv_kv_b8(const quant::TensorRef& w_k,
                const quant::TensorRef& w_v,
                const float* x_f32,
                const quant::BlockQ8_1* x_q8,
                float* y_k,
                float* y_v,
                int batch,
                hipStream_t stream) {
    quant::validate_tensor_ref(w_k, "dflash2::gemv_kv_b8(k)");
    quant::validate_tensor_ref(w_v, "dflash2::gemv_kv_b8(v)");
    require(w_k.cols == w_v.cols, "gemv_kv_b8: weight cols mismatch");
    require(y_k && y_v && batch >= 1 && batch <= static_cast<int>(kDFlash2MaxBatchTokens),
            "gemv_kv_b8: invalid args");

    const int total = w_k.rows + w_v.rows;
    if (w_k.dtype == quant::GgmlType::Q8_0 && w_v.dtype == quant::GgmlType::Q8_0) {
        require(x_q8 != nullptr, "gemv_kv_b8(Q8_0): null x_q8");
        const auto* pk = static_cast<const uint8_t*>(w_k.ptr);
        const auto* pv = static_cast<const uint8_t*>(w_v.ptr);
        if (batch <= 8) {
            const dim3 grid4(static_cast<unsigned>((total + 3) / 4));
            if (batch == 8) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 8>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_q8, y_k, y_k, y_v, 0, w_k.rows, w_v.rows, w_k.cols, 8);
            } else if (batch == 1) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 1>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_q8, y_k, y_k, y_v, 0, w_k.rows, w_v.rows, w_k.cols, 1);
            } else {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_b8<false, 0>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_q8, y_k, y_k, y_v, 0, w_k.rows, w_v.rows, w_k.cols, batch);
            }
        } else {
            const dim3 grid8(static_cast<unsigned>((total + 7) / 8));
            if (batch <= 16) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<false, true, 16, 32>), grid8, dim3(256), 0, stream,
                                   pk, pk, pv, x_q8, y_k, y_k, y_v, 0, w_k.rows, w_v.rows, w_k.cols, batch);
            } else {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_q8_0_lds<false, true, 32, 16>), grid8, dim3(256), 0, stream,
                                   pk, pk, pv, x_q8, y_k, y_k, y_v, 0, w_k.rows, w_v.rows, w_k.cols, batch);
            }
        }
    } else if (w_k.dtype == quant::GgmlType::BF16 && w_v.dtype == quant::GgmlType::BF16) {
        require(x_f32 != nullptr && (w_k.cols % 8) == 0, "gemv_kv_b8(BF16): invalid x_f32/cols");
        const auto* pk = static_cast<const uint16_t*>(w_k.ptr);
        const auto* pv = static_cast<const uint16_t*>(w_v.ptr);
        const dim3 grid4(static_cast<unsigned>((total + 3) / 4));
        for (int b_off = 0; b_off < batch; b_off += 8) {
            const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
            const float* x_sub = x_f32 + static_cast<size_t>(b_off) * w_k.cols;
            float* yk_sub = y_k + static_cast<size_t>(b_off) * w_k.rows;
            float* yv_sub = y_v + static_cast<size_t>(b_off) * w_v.rows;
            if (cur == 8) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_bf16_b8<8>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_sub, yk_sub, yk_sub, yv_sub, 0, w_k.rows, w_v.rows, w_k.cols, 8);
            } else if (cur == 1) {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_bf16_b8<1>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_sub, yk_sub, yk_sub, yv_sub, 0, w_k.rows, w_v.rows, w_k.cols, 1);
            } else {
                hipLaunchKernelGGL((k_dflash2_gemv_qkv_bf16_b8<0>), grid4, dim3(128), 0, stream,
                                   pk, pk, pv, x_sub, yk_sub, yk_sub, yv_sub, 0, w_k.rows, w_v.rows, w_k.cols, cur);
            }
        }
    } else {
        gemv_b8(w_k, false, x_f32, x_q8, y_k, batch, stream);
        gemv_b8(w_v, false, x_f32, x_q8, y_v, batch, stream);
        return;
    }
    hip_check(hipGetLastError(), "gemv_kv_b8");
}

void gemv_ffn_gate_up_silu_b8(const quant::TensorRef& w_gate,
                              const quant::TensorRef& w_up,
                              bool is_row_local_soa,
                              const float* x_f32,
                              const quant::BlockQ8_1* x_q8,
                              float* out,
                              int batch,
                              hipStream_t stream,
                              quant::BlockQ8_1* out_q8_opt) {
    quant::validate_tensor_ref(w_gate, "dflash2::gemv_ffn_gate_up_silu_b8(gate)");
    quant::validate_tensor_ref(w_up, "dflash2::gemv_ffn_gate_up_silu_b8(up)");
    require(w_gate.dtype == w_up.dtype && w_gate.rows == w_up.rows && w_gate.cols == w_up.cols,
            "gemv_ffn_gate_up_silu_b8: weight shape/dtype mismatch");
    require((out != nullptr || out_q8_opt != nullptr) &&
            batch >= 1 && batch <= static_cast<int>(kDFlash2MaxBatchTokens),
            "gemv_ffn_gate_up_silu_b8: invalid args");

    if (w_gate.dtype == quant::GgmlType::Q8_0) {
        require(x_q8 != nullptr, "gemv_ffn_gate_up_silu_b8(Q8_0): null x_q8");
        const auto* pg = static_cast<const uint8_t*>(w_gate.ptr);
        const auto* pu = static_cast<const uint8_t*>(w_up.ptr);
        if (out_q8_opt != nullptr && batch <= 8 && (w_gate.rows % 32) == 0) {
            // Fast <= 1 KiB LDS / zero K-loop barrier path for all B <= 8 (K=4, 6, 8)!
            const dim3 grid32(static_cast<unsigned>(w_gate.rows / 32));
            auto launch_emit = [&]<bool RL>() {
                if (batch == 8) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8_emit_q8<RL, 8>), grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, 8);
                } else if (batch == 6) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8_emit_q8<RL, 6>), grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, 6);
                } else if (batch == 4) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8_emit_q8<RL, 4>), grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, 4);
                } else {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8_emit_q8<RL, 0>), grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, batch);
                }
            };
            if (is_row_local_soa) launch_emit.template operator()<true>();
            else                  launch_emit.template operator()<false>();
            hip_check(hipGetLastError(), "gemv_ffn_gate_up_silu_b8_emit_q8");
            return;
        }
        if ((w_gate.rows % 32) == 0 && (out_q8_opt != nullptr || batch > 8)) {
            const dim3 grid32(static_cast<unsigned>(w_gate.rows / 32));
            if (batch <= 8) {
                if (is_row_local_soa) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_emit_q8_lds<true, true, 8, 64>),
                                       grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, batch);
                } else {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_emit_q8_lds<false, true, 8, 64>),
                                       grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, batch);
                }
            } else {
                if (is_row_local_soa) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_emit_q8_lds<true, true, 16, 32>),
                                       grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, batch);
                } else {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_emit_q8_lds<false, true, 16, 32>),
                                       grid32, dim3(256), 0, stream,
                                       pg, pu, x_q8, out, out_q8_opt, w_gate.rows, w_gate.cols, batch);
                }
            }
            hip_check(hipGetLastError(), "gemv_ffn_gate_up_silu_b8_emit_q8_lds");
            return;
        }
        require(out != nullptr, "gemv_ffn_gate_up_silu_b8: rows%32!=0 requires non-null out");
        const dim3 grid(static_cast<unsigned>((w_gate.rows + 3) / 4));
        const int num_blk32 = w_gate.cols >> 5;
        for (int b_off = 0; b_off < batch; b_off += 8) {
            const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
            const quant::BlockQ8_1* x_sub = x_q8 + static_cast<size_t>(b_off) * num_blk32;
            float* out_sub = out + static_cast<size_t>(b_off) * w_gate.rows;
            if (is_row_local_soa) {
                if (cur == 8) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8<true, 8>), grid, dim3(128), 0, stream,
                                       pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, 8);
                } else {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8<true, 0>), grid, dim3(128), 0, stream,
                                       pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, cur);
                }
            } else {
                if (cur == 8) {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8<false, 8>), grid, dim3(128), 0, stream,
                                       pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, 8);
                } else {
                    hipLaunchKernelGGL((k_dflash2_ffn_gate_up_q8_0_b8<false, 0>), grid, dim3(128), 0, stream,
                                       pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, cur);
                }
            }
        }
    } else if (w_gate.dtype == quant::GgmlType::BF16) {
        const dim3 grid(static_cast<unsigned>((w_gate.rows + 3) / 4));
        require(x_f32 != nullptr && out != nullptr && (w_gate.cols % 8) == 0,
                "gemv_ffn_gate_up_silu_b8(BF16): invalid args");
        const auto* pg = static_cast<const uint16_t*>(w_gate.ptr);
        const auto* pu = static_cast<const uint16_t*>(w_up.ptr);
        for (int b_off = 0; b_off < batch; b_off += 8) {
            const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
            const float* x_sub = x_f32 + static_cast<size_t>(b_off) * w_gate.cols;
            float* out_sub = out + static_cast<size_t>(b_off) * w_gate.rows;
            if (cur == 8) {
                hipLaunchKernelGGL((k_dflash2_ffn_gate_up_bf16_b8<8>), grid, dim3(128), 0, stream,
                                   pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, 8);
            } else {
                hipLaunchKernelGGL((k_dflash2_ffn_gate_up_bf16_b8<0>), grid, dim3(128), 0, stream,
                                   pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, cur);
            }
        }
    } else if (w_gate.dtype == quant::GgmlType::Q6_K) {
        require(x_q8 != nullptr && out != nullptr && (w_gate.cols % 256) == 0,
                "gemv_ffn_gate_up_silu_b8(Q6_K): invalid args");
        const auto* pg = static_cast<const uint8_t*>(w_gate.ptr);
        const auto* pu = static_cast<const uint8_t*>(w_up.ptr);
        const dim3 grid(static_cast<unsigned>((w_gate.rows + 3) / 4));
        const int num_blk32 = w_gate.cols >> 5;
        for (int b_off = 0; b_off < batch; b_off += 8) {
            const int cur = (b_off + 8 <= batch) ? 8 : (batch - b_off);
            const quant::BlockQ8_1* x_sub = x_q8 + static_cast<size_t>(b_off) * num_blk32;
            float* out_sub = out + static_cast<size_t>(b_off) * w_gate.rows;
            hipLaunchKernelGGL(k_dflash2_ffn_gate_up_q6_K_b8, grid, dim3(128), 0, stream,
                               pg, pu, x_sub, out_sub, w_gate.rows, w_gate.cols, cur);
        }
    } else {
        throw std::invalid_argument("dflash2::gemv_ffn_gate_up_silu_b8: only Q8_0, Q6_K and BF16 supported");
    }
    hip_check(hipGetLastError(), "gemv_ffn_gate_up_silu_b8");
}

void topk16(const float* logits,
            int n_rows,
            int vocab_size,
            float logit_scale,
            float* scratch_vals,
            int32_t* scratch_ids,
            int32_t* out_cand_ids,
            float* out_unary_vals,
            hipStream_t stream) {
    require(logits && scratch_vals && scratch_ids && out_cand_ids && out_unary_vals,
            "topk16: null pointer");
    require(n_rows > 0 && vocab_size >= 16 && vocab_size <= kTopK16Stage1Chunks * 256 * 8,
            "topk16: vocab_size must be in [16, 262144]");
    hipLaunchKernelGGL(k_dflash2_topk16_stage1,
                       dim3(static_cast<unsigned>(kTopK16Stage1Chunks), static_cast<unsigned>(n_rows)),
                       dim3(256), 0, stream,
                       logits, vocab_size, logit_scale, scratch_vals, scratch_ids);
    hip_check(hipGetLastError(), "topk16_stage1");
    hipLaunchKernelGGL(k_dflash2_topk16_stage2,
                       dim3(static_cast<unsigned>(n_rows)), dim3(256), 0, stream,
                       scratch_vals, scratch_ids, out_cand_ids, out_unary_vals);
    hip_check(hipGetLastError(), "topk16_stage2");
}

void selector_walk(int anchor_token_id,
                   const int32_t* cand_ids,
                   const float* unary_vals,
                   const float* gate,
                   const quant::TensorRef& selector_predecessor,
                   const quant::TensorRef& selector_successor,
                   int* draft_tokens_out,
                   float* draft_probs_opt,
                   int n_draft,
                   int top_k,
                   int rank,
                   bool greedy,
                   float temperature,
                   uint64_t rng_seed,
                   hipStream_t stream,
                   const DFlash2DraftDeviceParams* d_params_opt) {
    quant::validate_tensor_ref(selector_predecessor, "dflash2::selector_walk(pred)");
    quant::validate_tensor_ref(selector_successor, "dflash2::selector_walk(succ)");
    require(cand_ids && unary_vals && gate && draft_tokens_out, "selector_walk: null pointer");
    require(selector_predecessor.dtype == selector_successor.dtype &&
            selector_predecessor.rows == selector_successor.rows &&
            selector_predecessor.cols == rank && selector_successor.cols == rank,
            "selector_walk: codebook mismatch");
    require(n_draft > 0 && top_k >= 1 && top_k <= 16 && rank >= 32 && rank <= 256,
            "selector_walk: invalid n_draft/top_k/rank");
    require(d_params_opt != nullptr || (anchor_token_id >= 0 && anchor_token_id < selector_predecessor.rows),
            "selector_walk: anchor_token_id out of range");

    const auto* pred_p = static_cast<const uint8_t*>(selector_predecessor.ptr);
    const auto* succ_p = static_cast<const uint8_t*>(selector_successor.ptr);
    if (selector_predecessor.dtype == quant::GgmlType::Q8_0) {
        hipLaunchKernelGGL((k_dflash2_selector_walk<CodebookKind::Q8_0>), dim3(1), dim3(256), 0, stream,
                           anchor_token_id, cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, greedy ? 1 : 0, temperature, rng_seed, d_params_opt);
    } else if (selector_predecessor.dtype == quant::GgmlType::Q6_K) {
        require((rank % 256) == 0, "selector_walk(Q6_K): rank must be a multiple of 256");
        hipLaunchKernelGGL((k_dflash2_selector_walk<CodebookKind::Q6_K>), dim3(1), dim3(256), 0, stream,
                           anchor_token_id, cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, greedy ? 1 : 0, temperature, rng_seed, d_params_opt);
    } else if (selector_predecessor.dtype == quant::GgmlType::BF16) {
        hipLaunchKernelGGL((k_dflash2_selector_walk<CodebookKind::BF16>), dim3(1), dim3(256), 0, stream,
                           anchor_token_id, cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, greedy ? 1 : 0, temperature, rng_seed, d_params_opt);
    } else {
        throw std::invalid_argument("dflash2::selector_walk: only Q8_0, Q6_K and BF16 codebooks supported");
    }
    hip_check(hipGetLastError(), "selector_walk");
}

void selector_tree(const int32_t* cand_ids, const float* unary_vals, const float* gate,
                   const quant::TensorRef& predecessor, const quant::TensorRef& successor,
                   int n_sessions, int n_draft, const DFlash2BatchDraftDeviceParams* params,
                   DFlash2SelectorOutput selection, hipStream_t stream) {
    require(cand_ids && unary_vals && gate && params && selection.proposals, "selector_tree: null pointer");
    require(n_sessions >= 1 && n_sessions <= int(kDFlash2MaxSessions) &&
                n_draft >= 1 && n_draft <= int(kDFlash2DraftTokens) &&
                selection.max_nodes >= 2 && selection.max_nodes <= kDFlash2TreeMaxNodes &&
                selection.p_min >= 0.0f && selection.p_min <= 1.0f,
            "selector_tree: invalid shape or cutoff");
    quant::validate_tensor_ref(predecessor, "selector_tree(predecessor)");
    quant::validate_tensor_ref(successor, "selector_tree(successor)");
    require(predecessor.dtype == successor.dtype && predecessor.rows == successor.rows &&
                predecessor.cols == int(kDFlash2SelectorRank) && successor.cols == predecessor.cols,
            "selector_tree: codebook mismatch");
    auto launch = [&]<CodebookKind Kind>() {
        hipLaunchKernelGGL((k_dflash2_selector_tree<Kind>), dim3(n_sessions), dim3(256), 0, stream,
                           cand_ids, unary_vals, gate, static_cast<const uint8_t*>(predecessor.ptr),
                           static_cast<const uint8_t*>(successor.ptr), predecessor.rows,
                           n_draft, params, selection);
    };
    switch (predecessor.dtype) {
        case quant::GgmlType::BF16: launch.template operator()<CodebookKind::BF16>(); break;
        case quant::GgmlType::Q8_0: launch.template operator()<CodebookKind::Q8_0>(); break;
        case quant::GgmlType::Q6_K: launch.template operator()<CodebookKind::Q6_K>(); break;
        default: throw std::invalid_argument("selector_tree: unsupported codebook type");
    }
    hip_check(hipGetLastError(), "selector_tree");
}

void gather_accepted_aux(const float* aux, float* compact, const int32_t* accept_nodes,
                         const int32_t* n_accept, int n_sessions, int nodes_per_seq,
                         hipStream_t stream) {
    require(aux && compact && accept_nodes && n_accept &&
                n_sessions >= 1 && n_sessions <= int(kDFlash2MaxSessions) &&
                nodes_per_seq >= 1 && nodes_per_seq <= kDFlash2TreeMaxNodes,
            "gather_accepted_aux: invalid inputs");
    hipLaunchKernelGGL(k_dflash2_gather_accepted_aux, dim3(kDFlash2BlockSize, n_sessions),
                       dim3(256), 0, stream, aux, compact, accept_nodes, n_accept, nodes_per_seq);
    hip_check(hipGetLastError(), "gather_accepted_aux");
}

void selector_walk_batch(const int32_t* cand_ids,
                         const float* unary_vals,
                         const float* gate,
                         const quant::TensorRef& selector_predecessor,
                         const quant::TensorRef& selector_successor,
                         int* draft_tokens_out,
                         float* draft_probs_opt,
                         int n_sessions,
                         int n_draft,
                         int top_k,
                         int rank,
                         const DFlash2BatchDraftDeviceParams* d_batch_params,
                         hipStream_t stream) {
    quant::validate_tensor_ref(selector_predecessor, "dflash2::selector_walk_batch(pred)");
    quant::validate_tensor_ref(selector_successor, "dflash2::selector_walk_batch(succ)");
    require(cand_ids && unary_vals && gate && draft_tokens_out && d_batch_params,
            "selector_walk_batch: null pointer");
    require(selector_predecessor.dtype == selector_successor.dtype &&
            selector_predecessor.rows == selector_successor.rows &&
            selector_predecessor.cols == rank && selector_successor.cols == rank,
            "selector_walk_batch: codebook mismatch");
    require(n_sessions >= 1 && n_sessions <= static_cast<int>(kDFlash2MaxSessions) &&
            n_draft > 0 && top_k >= 1 && top_k <= 16 && rank >= 32 && rank <= 256,
            "selector_walk_batch: invalid n_sessions/n_draft/top_k/rank");

    const auto* pred_p = static_cast<const uint8_t*>(selector_predecessor.ptr);
    const auto* succ_p = static_cast<const uint8_t*>(selector_successor.ptr);
    if (selector_predecessor.dtype == quant::GgmlType::Q8_0) {
        hipLaunchKernelGGL((k_dflash2_selector_walk_batch<CodebookKind::Q8_0>),
                           dim3(static_cast<unsigned>(n_sessions)), dim3(256), 0, stream,
                           cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, d_batch_params);
    } else if (selector_predecessor.dtype == quant::GgmlType::Q6_K) {
        require((rank % 256) == 0, "selector_walk_batch(Q6_K): rank must be a multiple of 256");
        hipLaunchKernelGGL((k_dflash2_selector_walk_batch<CodebookKind::Q6_K>),
                           dim3(static_cast<unsigned>(n_sessions)), dim3(256), 0, stream,
                           cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, d_batch_params);
    } else if (selector_predecessor.dtype == quant::GgmlType::BF16) {
        hipLaunchKernelGGL((k_dflash2_selector_walk_batch<CodebookKind::BF16>),
                           dim3(static_cast<unsigned>(n_sessions)), dim3(256), 0, stream,
                           cand_ids, unary_vals, gate, pred_p, succ_p,
                           draft_tokens_out, draft_probs_opt,
                           n_draft, top_k, rank, d_batch_params);
    } else {
        throw std::invalid_argument("dflash2::selector_walk_batch: only Q8_0, Q6_K and BF16 codebooks supported");
    }
    hip_check(hipGetLastError(), "selector_walk_batch");
}

void fill_block_tokens(uint32_t* d_tokens,
                       uint32_t anchor_token_id,
                       uint32_t mask_token_id,
                       int block_size,
                       hipStream_t stream,
                       const DFlash2DraftDeviceParams* d_params_opt) {
    require(d_tokens != nullptr && block_size > 0 && block_size <= 32,
            "fill_block_tokens: invalid args");
    hipLaunchKernelGGL(k_dflash2_fill_block_tokens, dim3(1), dim3(32), 0, stream,
                       d_tokens, anchor_token_id, mask_token_id, block_size, d_params_opt);
    hip_check(hipGetLastError(), "fill_block_tokens");
}

void fill_block_tokens_batch(uint32_t* d_tokens,
                             uint32_t mask_token_id,
                             int n_sessions,
                             int block_size,
                             const DFlash2BatchDraftDeviceParams* d_batch_params,
                             hipStream_t stream) {
    const int total = n_sessions * block_size;
    require(d_tokens != nullptr && d_batch_params != nullptr &&
            n_sessions >= 1 && n_sessions <= static_cast<int>(kDFlash2MaxSessions) &&
            block_size >= 2 && total <= static_cast<int>(kDFlash2MaxBatchTokens),
            "fill_block_tokens_batch: invalid args");
    hipLaunchKernelGGL(k_dflash2_fill_block_tokens_batch, dim3(1), dim3(32), 0, stream,
                       d_tokens, mask_token_id, n_sessions, block_size, d_batch_params);
    hip_check(hipGetLastError(), "fill_block_tokens_batch");
}

} // namespace g4::dflash2_ops
