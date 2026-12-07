#include "g4/vision.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx12/vision_wmma_gfx12.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
extern "C" __device__ float __ocml_native_exp2_f32(float);
#endif

// Original native HIP kernels for Gemma 4 ViT vision encoding on gfx1100 (wave32).
// Semantic math verified against Google Gemma 4 ViT specification (#186):
//   - Direct-weight RMSNorm (no +1) and scale-free RMSNorm (with_scale=False)
//   - Axial 2D NeoX split-half RoPE (theta=100.0, x on [0..D/2), y on [D/2..D))
//   - Full bidirectional tiled online self-attention (scale=1.0, O(S) VRAM, FP32 softmax/V accum)
//   - gelu_pytorch_tanh GeGLU
//   - k x k spatial average pool -> * sqrt(hidden_size) -> (h - std_bias) * std_scale
namespace g4::vision_gpu {
namespace {

constexpr int kThreads = 256;

void require(bool cond, const char* msg) {
    if (!cond) throw std::invalid_argument(std::string("g4::vision_gpu: ") + msg);
}

void checked() {
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        throw std::runtime_error(std::string("g4::vision_gpu: ") + hipGetErrorString(err));
    }
}

__device__ __forceinline__ uint16_t float_to_bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

__device__ __forceinline__ float bf16_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Logical wave32 reduction (safe on both wave32 and wave64 hardware).
__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        v += __shfl_down(v, delta, 32);
    }
    return v;
}

__device__ __forceinline__ float block256_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    v = wave32_sum(v);
    if (lane == 0) smem[wave] = v;
    __syncthreads();
    if (wave == 0) {
        float w = (lane < 8) ? smem[lane] : 0.0f;
        w = wave32_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

__global__ __launch_bounds__(kThreads)
void add_pos_embed_2d_kernel(float* __restrict__ x,
                             const float* __restrict__ tbl_x,
                             const float* __restrict__ tbl_y,
                             const int32_t* __restrict__ pos_x,
                             const int32_t* __restrict__ pos_y,
                             uint32_t hidden_size,
                             uint32_t pos_size) {
    const uint32_t patch = blockIdx.y;
    const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
    if (d >= hidden_size) return;
    const int32_t px = pos_x[patch];
    const int32_t py = pos_y[patch];
    if (px < 0 || py < 0 || uint32_t(px) >= pos_size || uint32_t(py) >= pos_size) {
        x[size_t(patch) * hidden_size + d] = NAN;
        return;
    }
    x[size_t(patch) * hidden_size + d] +=
        tbl_x[size_t(px) * hidden_size + d] + tbl_y[size_t(py) * hidden_size + d];
}

__global__ __launch_bounds__(kThreads)
void add_bias_rows_kernel(float* __restrict__ x,
                          const float* __restrict__ bias,
                          uint32_t cols) {
    const uint32_t row = blockIdx.y;
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c < cols) {
        x[size_t(row) * cols + c] += bias[c];
    }
}

template <bool OutBf16>
__global__ __launch_bounds__(kThreads)
void rms_norm_kernel(const float* __restrict__ x,
                     const float* __restrict__ weight,
                     void* __restrict__ out,
                     uint32_t cols,
                     float eps) {
    __shared__ float smem[8];
    const size_t row_off = size_t(blockIdx.x) * cols;
    const float* __restrict__ xr = x + row_off;

    const bool aligned_ptrs =
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        (!weight || (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & (OutBf16 ? 7u : 15u)) == 0u);

    // Fast vectorized path when cols is a multiple of 4, <= 2048, and pointers are vector-aligned.
    if ((cols & 3u) == 0u && cols <= 2048u && aligned_ptrs) {
        const uint32_t cols4 = cols >> 2;
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float ss = 0.0f;
        const uint32_t c0 = threadIdx.x;
        const uint32_t c1 = threadIdx.x + kThreads;
        if (c0 < cols4) {
            v0 = xr4[c0];
            ss = fmaf(v0.x, v0.x, ss);
            ss = fmaf(v0.y, v0.y, ss);
            ss = fmaf(v0.z, v0.z, ss);
            ss = fmaf(v0.w, v0.w, ss);
        }
        if (c1 < cols4) {
            v1 = xr4[c1];
            ss = fmaf(v1.x, v1.x, ss);
            ss = fmaf(v1.y, v1.y, ss);
            ss = fmaf(v1.z, v1.z, ss);
            ss = fmaf(v1.w, v1.w, ss);
        }
        const float total_ss = block256_sum(ss, smem);
        const float inv = rsqrtf(total_ss / static_cast<float>(cols) + eps);
        auto emit4 = [&](uint32_t idx, float4 v) {
            const float4 w = w4 ? w4[idx] : make_float4(1.f, 1.f, 1.f, 1.f);
            const float r0 = v.x * inv * w.x;
            const float r1 = v.y * inv * w.y;
            const float r2 = v.z * inv * w.z;
            const float r3 = v.w * inv * w.w;
            if constexpr (OutBf16) {
                uint2* __restrict__ dst2 = reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + row_off);
                const uint32_t lo = static_cast<uint32_t>(float_to_bf16_rn(r0)) |
                                    (static_cast<uint32_t>(float_to_bf16_rn(r1)) << 16);
                const uint32_t hi = static_cast<uint32_t>(float_to_bf16_rn(r2)) |
                                    (static_cast<uint32_t>(float_to_bf16_rn(r3)) << 16);
                dst2[idx] = make_uint2(lo, hi);
            } else {
                float4* __restrict__ dst4 = reinterpret_cast<float4*>(static_cast<float*>(out) + row_off);
                dst4[idx] = make_float4(r0, r1, r2, r3);
            }
        };
        if (c0 < cols4) emit4(c0, v0);
        if (c1 < cols4) emit4(c1, v1);
        return;
    }

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        const float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block256_sum(ss, smem);
    const float inv = rsqrtf(total_ss / static_cast<float>(cols) + eps);
    if constexpr (OutBf16) {
        uint16_t* __restrict__ dst = static_cast<uint16_t*>(out) + row_off;
        for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
            const float w = weight ? weight[c] : 1.0f;
            dst[c] = float_to_bf16_rn(xr[c] * inv * w);
        }
    } else {
        float* __restrict__ dst = static_cast<float*>(out) + row_off;
        for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
            const float w = weight ? weight[c] : 1.0f;
            dst[c] = xr[c] * inv * w;
        }
    }
}

struct RopeFreqTable {
    float inv_freq[64]; // Supports head_dim up to 256 (quarter_d <= 64).
};

__global__ __launch_bounds__(128)
void qk_norm_rope2d_to_bf16_kernel(const float* __restrict__ src,
                                   const float* __restrict__ norm_w,
                                   const int32_t* __restrict__ pos_x,
                                   const int32_t* __restrict__ pos_y,
                                   uint16_t* __restrict__ dst,
                                   uint32_t num_patches,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   float eps,
                                   RopeFreqTable freqs) {
    // 4 logical wave32s per CTA, each owning one (patch, head) vector up to D=256.
    __shared__ float s_buf[4][256];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint64_t pair_id = uint64_t(blockIdx.x) * 4 + wave;
    const bool active = (pair_id < total_pairs);
    float* s_row = s_buf[wave];

    float ss = 0.0f;
    const float* row_src = active ? (src + size_t(pair_id) * head_dim) : nullptr;
    if (active) {
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float v = row_src[d];
            s_row[d] = v;
            ss = fmaf(v, v, ss);
        }
    }
    ss = wave32_sum(ss);
    const float inv = active ? rsqrtf(__shfl(ss, 0, 32) / static_cast<float>(head_dim) + eps) : 0.0f;
    if (active) {
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float w = norm_w ? norm_w[d] : 1.0f;
            s_row[d] = s_row[d] * inv * w;
        }
    }
    // Unconditional barrier ensures all lanes see normalized s_row before RoPE pair reads.
    __syncthreads();

    if (active) {
        const uint32_t patch = static_cast<uint32_t>(pair_id / num_heads);
        const float px = static_cast<float>(pos_x[patch]);
        const float py = static_cast<float>(pos_y[patch]);
        const uint32_t half_d = head_dim >> 1;
        const uint32_t quarter_d = head_dim >> 2;
        uint16_t* row_dst = dst + size_t(pair_id) * head_dim;

        for (uint32_t j = lane; j < quarter_d; j += 32) {
            const float inv_freq = freqs.inv_freq[j];
            // X-axis rotation on [0, half_d) with NeoX split-half pairs (j, j + quarter_d).
            float sx = 0.0f, cx = 1.0f;
            sincosf(px * inv_freq, &sx, &cx);
            const float ax = s_row[j];
            const float bx = s_row[j + quarter_d];
            row_dst[j] = float_to_bf16_rn(ax * cx - bx * sx);
            row_dst[j + quarter_d] = float_to_bf16_rn(bx * cx + ax * sx);

            // Y-axis rotation on [half_d, head_dim) with NeoX split-half pairs (half_d + j, half_d + j + quarter_d).
            float sy = 0.0f, cy = 1.0f;
            sincosf(py * inv_freq, &sy, &cy);
            const float ay = s_row[half_d + j];
            const float by = s_row[half_d + j + quarter_d];
            row_dst[half_d + j] = float_to_bf16_rn(ay * cy - by * sy);
            row_dst[half_d + j + quarter_d] = float_to_bf16_rn(by * cy + ay * sy);
        }
    }
}

__global__ __launch_bounds__(128)
void v_norm_noscale_to_bf16_kernel(const float* __restrict__ src,
                                   uint16_t* __restrict__ dst,
                                   uint64_t total_pairs,
                                   uint32_t head_dim,
                                   float eps) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint64_t pair_id = uint64_t(blockIdx.x) * 4 + wave;
    if (pair_id >= total_pairs) return;
    const float* __restrict__ row_src = src + size_t(pair_id) * head_dim;
    uint16_t* __restrict__ row_dst = dst + size_t(pair_id) * head_dim;

    float ss = 0.0f;
    for (uint32_t d = lane; d < head_dim; d += 32) {
        const float v = row_src[d];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    const float inv = rsqrtf(__shfl(ss, 0, 32) / static_cast<float>(head_dim) + eps);
    for (uint32_t d = lane; d < head_dim; d += 32) {
        row_dst[d] = float_to_bf16_rn(row_src[d] * inv);
    }
}

// Fused interleaved QKV per-head norm + 2D Axial NeoX RoPE (Q/K) + scale-free V norm -> RNE BF16.
// blockIdx.y == 0: Q, blockIdx.y == 1: K, blockIdx.y == 2: V.
// Input qkv has row-major layout [num_patches, 3 * hidden_size] FP32.
__global__ __launch_bounds__(128)
void qkv_norm_rope2d_to_bf16_kernel(const float* __restrict__ qkv,
                                    const float* __restrict__ q_norm_w,
                                    const float* __restrict__ k_norm_w,
                                    const int32_t* __restrict__ pos_x,
                                    const int32_t* __restrict__ pos_y,
                                    uint16_t* __restrict__ dst_q,
                                    uint16_t* __restrict__ dst_k,
                                    uint16_t* __restrict__ dst_v,
                                    uint32_t num_patches,
                                    uint32_t num_heads,
                                    uint32_t head_dim,
                                    float eps,
                                    RopeFreqTable freqs) {
    __shared__ float s_buf[4][256];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t kind = blockIdx.y; // 0=Q, 1=K, 2=V
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint64_t pair_id = uint64_t(blockIdx.x) * 4 + wave;
    const bool active = (pair_id < total_pairs);
    const uint32_t hidden_size = num_heads * head_dim;
    const uint32_t patch = active ? static_cast<uint32_t>(pair_id / num_heads) : 0u;
    const uint32_t head = active ? static_cast<uint32_t>(pair_id - uint64_t(patch) * num_heads) : 0u;
    const float* __restrict__ row_src = active
        ? (qkv + (size_t(patch) * 3u + kind) * hidden_size + size_t(head) * head_dim)
        : nullptr;

    if (kind == 2u) {
        if (!active) return;
        uint16_t* __restrict__ row_dst = dst_v + size_t(pair_id) * head_dim;
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float v = row_src[d];
            ss = fmaf(v, v, ss);
        }
        ss = wave32_sum(ss);
        const float inv = rsqrtf(__shfl(ss, 0, 32) / static_cast<float>(head_dim) + eps);
        for (uint32_t d = lane; d < head_dim; d += 32) {
            row_dst[d] = float_to_bf16_rn(row_src[d] * inv);
        }
        return;
    }

    float* s_row = s_buf[wave];
    const float* __restrict__ norm_w = (kind == 0u) ? q_norm_w : k_norm_w;
    float ss = 0.0f;
    if (active) {
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float v = row_src[d];
            s_row[d] = v;
            ss = fmaf(v, v, ss);
        }
    }
    ss = wave32_sum(ss);
    const float inv = active ? rsqrtf(__shfl(ss, 0, 32) / static_cast<float>(head_dim) + eps) : 0.0f;
    if (active) {
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float w = norm_w ? norm_w[d] : 1.0f;
            s_row[d] = s_row[d] * inv * w;
        }
    }
    __syncthreads();

    if (active) {
        const float px = static_cast<float>(pos_x[patch]);
        const float py = static_cast<float>(pos_y[patch]);
        const uint32_t half_d = head_dim >> 1;
        const uint32_t quarter_d = head_dim >> 2;
        uint16_t* __restrict__ row_dst = ((kind == 0u) ? dst_q : dst_k) + size_t(pair_id) * head_dim;

        for (uint32_t j = lane; j < quarter_d; j += 32) {
            const float inv_freq = freqs.inv_freq[j];
            float sx = 0.0f, cx = 1.0f;
            sincosf(px * inv_freq, &sx, &cx);
            const float ax = s_row[j];
            const float bx = s_row[j + quarter_d];
            row_dst[j] = float_to_bf16_rn(ax * cx - bx * sx);
            row_dst[j + quarter_d] = float_to_bf16_rn(bx * cx + ax * sx);

            float sy = 0.0f, cy = 1.0f;
            sincosf(py * inv_freq, &sy, &cy);
            const float ay = s_row[half_d + j];
            const float by = s_row[half_d + j + quarter_d];
            row_dst[half_d + j] = float_to_bf16_rn(ay * cy - by * sy);
            row_dst[half_d + j + quarter_d] = float_to_bf16_rn(by * cy + ay * sy);
        }
    }
}

// Exact scalar FP32 tiled online ViT bidirectional self-attention for head_dim=72.
// Kept as fallback for non-RDNA3 targets and as exact FP32 reference oracle in tests.
// 128 threads = 16 query rows (BQ=16) x 8 lanes/row (9 dims/lane -> 18 VGPRs for Q+O).
// Tiles K and V in BK=32 blocks in LDS (9.5 KiB total, stride 74 avoids bank conflicts).
// ZERO O(S^2) VRAM materialization; exact FP32 online softmax & V accumulation.
__global__ __launch_bounds__(128)
void vit_tiled_attention_bf16_d72_scalar_kernel(const uint16_t* __restrict__ q,
                                                const uint16_t* __restrict__ k,
                                                const uint16_t* __restrict__ v,
                                                uint16_t* __restrict__ out_bf16,
                                                float* __restrict__ out_fp32,
                                                uint32_t num_patches,
                                                uint32_t num_heads,
                                                float scale) {
    constexpr int BQ = 16;
    constexpr int BK = 32;
    constexpr int D = 72;
    constexpr int D_STRIDE = 74;

    __shared__ uint16_t s_K[BK][D_STRIDE];
    __shared__ uint16_t s_V[BK][D_STRIDE];

    const int tid = threadIdx.x;
    const int q_local = tid >> 3;
    const int lane8 = tid & 7;
    const uint32_t q_idx = blockIdx.x * BQ + static_cast<uint32_t>(q_local);
    const uint32_t head = blockIdx.y;
    const bool q_valid = (q_idx < num_patches);
    const size_t stride_s = size_t(num_heads) * D;
    const size_t head_off = size_t(head) * D;
    const int d0 = lane8 * 9;

    float q_reg[9];
    float o_reg[9];
    if (q_valid) {
        const uint16_t* __restrict__ q_ptr = q + size_t(q_idx) * stride_s + head_off + d0;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            q_reg[j] = bf16_to_float(q_ptr[j]) * scale;
            o_reg[j] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            q_reg[j] = 0.0f;
            o_reg[j] = 0.0f;
        }
    }

    float m = -INFINITY;
    float l = 0.0f;

    // 128 threads = 32 rows (rk = tid >> 2) x 4 threads/row (grp = tid & 3), 18 elems/thread.
    const uint32_t load_rk = static_cast<uint32_t>(tid >> 2);
    const uint32_t load_grp = static_cast<uint32_t>(tid & 3);

    for (uint32_t k0 = 0; k0 < num_patches; k0 += BK) {
        const uint32_t tile_len = min(static_cast<uint32_t>(BK), num_patches - k0);
        if (load_rk < tile_len) {
            const size_t row_off = size_t(k0 + load_rk) * stride_s + head_off;
            const uint16_t* __restrict__ k_row = k + row_off;
            const uint16_t* __restrict__ v_row = v + row_off;
            #pragma unroll
            for (int j = 0; j < 18; ++j) {
                const uint32_t d = load_grp + static_cast<uint32_t>(j * 4);
                s_K[load_rk][d] = k_row[d];
                s_V[load_rk][d] = v_row[d];
            }
        }
        __syncthreads();

        float sc[BK];
        float m_tile = -INFINITY;
        for (uint32_t tk = 0; tk < tile_len; ++tk) {
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                dot = fmaf(q_reg[j], bf16_to_float(s_K[tk][d0 + j]), dot);
            }
            // All 8 lanes of q_local lie in the same wave32; XOR 4/2/1 sums within the 8-lane group.
            dot += __shfl_xor(dot, 4, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 1, 32);
            sc[tk] = dot;
            m_tile = fmaxf(m_tile, dot);
        }

        if (q_valid && tile_len > 0) {
            const float new_m = fmaxf(m, m_tile);
            const float alpha = (m == new_m) ? 1.0f : expf(m - new_m);
            l *= alpha;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                o_reg[j] *= alpha;
            }
            m = new_m;

            const bool m_fin = isfinite(m);
            for (uint32_t tk = 0; tk < tile_len; ++tk) {
                const float p = m_fin ? expf(sc[tk] - m) : 0.0f;
                l += p;
                #pragma unroll
                for (int j = 0; j < 9; ++j) {
                    o_reg[j] = fmaf(p, bf16_to_float(s_V[tk][d0 + j]), o_reg[j]);
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t out_off = size_t(q_idx) * stride_s + head_off + d0;
        if (out_bf16) {
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                out_bf16[out_off + j] = float_to_bf16_rn(o_reg[j] * inv_l);
            }
        }
        if (out_fp32) {
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                out_fp32[out_off + j] = o_reg[j] * inv_l;
            }
        }
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
using Bf16x16 = short __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));

// Branchless RNE split of two finite FP32 values (e0, e1) into BF16 high pair and BF16 residual pair.
// For finite inputs (softmax weights in [0, 1] and their BF16 residuals), matches float_to_bf16_rn bit-for-bit.
__device__ __forceinline__ void split_bf16x2_rn(float e0, float e1, uint32_t& m_hi, uint32_t& m_lo) {
    const uint32_t u0 = __float_as_uint(e0);
    const uint32_t r0 = u0 + 0x7fffu + ((u0 >> 16) & 1u);
    const uint32_t u1 = __float_as_uint(e1);
    const uint32_t r1 = u1 + 0x7fffu + ((u1 >> 16) & 1u);
    m_hi = __builtin_amdgcn_perm(r1, r0, 0x07060302u);

    const float rem0 = e0 - __uint_as_float(r0 & 0xffff0000u);
    const float rem1 = e1 - __uint_as_float(r1 & 0xffff0000u);
    const uint32_t ru0 = __float_as_uint(rem0);
    const uint32_t rr0 = ru0 + 0x7fffu + ((ru0 >> 16) & 1u);
    const uint32_t ru1 = __float_as_uint(rem1);
    const uint32_t rr1 = ru1 + 0x7fffu + ((ru1 >> 16) & 1u);
    m_lo = __builtin_amdgcn_perm(rr1, rr0, 0x07060302u);
}

// VALU cross-half-wave lane swap (lane <-> lane ^ 16) on gfx1100 using v_permlanex16_b32,
// avoiding LDS pipe traffic (ds_bpermute_b32) and lgkmcnt stalls.
__device__ __forceinline__ uint32_t xor16_u32(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v),
                                     0x76543210, static_cast<int>(0xfedcba98u),
                                     false, false));
}

__device__ __forceinline__ float xor16_f32(float v) {
    return __uint_as_float(xor16_u32(__float_as_uint(v)));
}

// Single-instruction hardware base-2 exponential on gfx1100 (v_exp_f32).
// Handles -INFINITY -> 0.0f and x < -126 -> 0.0f natively without branches or ldexp subnormal fixup.
__device__ __forceinline__ float hw_exp2f(float x) {
    return __ocml_native_exp2_f32(x);
}

__device__ __forceinline__ bool bf16x2_has_high_exp(uint32_t w) {
    // BF16 |val| > 2^50 (0x5880 = sign 0, exp 177 = 127+50, mant 0).
    return ((w & 0x7fffu) > 0x5880u) || (((w >> 16) & 0x7fffu) > 0x5880u);
}
#endif

// RDNA3 BF16 WMMA FlashAttention kernel for ViT (head_dim=72).
// Pads D=72 -> 80 (5 x 16) in registers/LDS with +0 B VRAM overhead.
//   - Q * K^T uses BF16 WMMA (exact FP32 accumulation on BF16 Q/K, full dynamic range).
//   - P * V keeps V in BF16 and splits P into two BF16 terms for accuracy.
// Computes S^T = K * Q^T and O^T = V^T * P^T so each lane owns 1 query row (shared across
// half-waves l & l^16): online softmax needs 1 xor-16 shuffle and P assembly needs 4 xor-16 shuffles
// with zero LDS round-trip for P.
// ApplyScale=false preserves the bit-exact Gemma 4 fast path (scale == 1.0f).
template <int NW, int BK, bool ApplyScale = false>
__global__ __launch_bounds__(NW * 32)
#if defined(__GFX11__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void vit_wmma_attention_bf16_d72_kernel(const uint16_t* __restrict__ q,
                                        const uint16_t* __restrict__ k,
                                        const uint16_t* __restrict__ v,
                                        uint16_t* __restrict__ out_bf16,
                                        float* __restrict__ out_fp32,
                                        uint32_t num_patches,
                                        uint32_t num_heads,
                                        float scale = 1.0f,
                                        float q_pow2_scale = 1.0f,
                                        float post_scale_if_prescaled = 1.0f) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || (__AMDGCN_WAVEFRONT_SIZE == 32))
    if (warpSize != 32) {
        __builtin_trap();
        return;
    }
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    constexpr int kThreadsBlock = NW * 32;
    constexpr int BQ = NW * 16;
    constexpr int BK_TILES = BK / 16;
    constexpr int D = 72;
    constexpr int D_PAD = 80;
    constexpr int D_TILES = 5;
    // Bank-conflict-free 16-byte-aligned LDS strides for ds_load_b128 on RDNA3.
    constexpr int K_STRIDE = 88;
    // s_V_T uses 16-byte XOR-swizzled [D_PAD][BK] layout: conflict-free on both
    // transposed scalar writes (varying ch=d>>3) and ds_load_b128 reads (varying l16=d&7).
    constexpr int V_MASK = (BK / 8) - 1;

    __shared__ alignas(16) uint16_t s_K[BK][K_STRIDE];
    __shared__ alignas(16) uint16_t s_V_T[D_PAD][BK];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const uint32_t perm_sel0 = (half == 0) ? 0x05040100u : 0x01000504u;
    const uint32_t perm_sel1 = (half == 0) ? 0x07060302u : 0x03020706u;

    const uint32_t q_base = blockIdx.x * static_cast<uint32_t>(BQ) + static_cast<uint32_t>(wave * 16);
    const uint32_t q_idx = q_base + static_cast<uint32_t>(l16);
    const uint32_t head = blockIdx.y;
    const bool q_valid = (q_idx < num_patches);

    const size_t stride_s = size_t(num_heads) * D;
    const size_t head_off = size_t(head) * D;

    // Zero D=72..79 padding in s_K and s_V_T once per CTA.
    for (int i = tid; i < BK * 8; i += kThreadsBlock) {
        const int r = i >> 3;
        const int c = i & 7;
        s_K[r][D + c] = 0;
        s_V_T[D + c][r] = 0;
    }

    Bf16x16 q_frag[D_TILES];
    #pragma unroll
    for (int db = 0; db < D_TILES; ++db) {
        q_frag[db] = Bf16x16{};
    }
    bool q_high_exp = false;
    if (q_valid) {
        const uint16_t* __restrict__ q_row = q + size_t(q_idx) * stride_s + head_off;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            uint4 v0, v1;
            __builtin_memcpy(&v0, q_row + db * 16, 16);
            __builtin_memcpy(&v1, q_row + db * 16 + 8, 16);
            if constexpr (ApplyScale) {
                q_high_exp = q_high_exp ||
                             bf16x2_has_high_exp(v0.x) || bf16x2_has_high_exp(v0.y) ||
                             bf16x2_has_high_exp(v0.z) || bf16x2_has_high_exp(v0.w) ||
                             bf16x2_has_high_exp(v1.x) || bf16x2_has_high_exp(v1.y) ||
                             bf16x2_has_high_exp(v1.z) || bf16x2_has_high_exp(v1.w);
            }
            uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            __builtin_memcpy(&q_frag[db], raw, 32);
        }
        {
            uint4 v0;
            __builtin_memcpy(&v0, q_row + 64, 16);
            if constexpr (ApplyScale) {
                q_high_exp = q_high_exp ||
                             bf16x2_has_high_exp(v0.x) || bf16x2_has_high_exp(v0.y) ||
                             bf16x2_has_high_exp(v0.z) || bf16x2_has_high_exp(v0.w);
            }
            uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, 0u, 0u, 0u, 0u};
            __builtin_memcpy(&q_frag[4], raw, 32);
        }
    }

    float eff_scale = 1.0f;
    if constexpr (ApplyScale) {
        const bool prescale_q = q_high_exp && (q_pow2_scale < 1.0f);
        if (prescale_q && q_valid) {
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                uint16_t tmp[16];
                __builtin_memcpy(tmp, &q_frag[db], 32);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    tmp[i] = float_to_bf16_rn(bf16_to_float(tmp[i]) * q_pow2_scale);
                }
                __builtin_memcpy(&q_frag[db], tmp, 32);
            }
        }
        eff_scale = prescale_q ? post_scale_if_prescaled : scale;
    } else {
        (void)q_high_exp;
        (void)eff_scale;
        (void)scale;
        (void)q_pow2_scale;
        (void)post_scale_if_prescaled;
    }

    Float8 o_acc[D_TILES];
    #pragma unroll
    for (int db = 0; db < D_TILES; ++db) {
        o_acc[db] = Float8{};
    }
    float m = -INFINITY;
    float l_sum = 0.0f;

    constexpr int kChunksPerRow = 9; // 72 BF16 = 9 * 16 bytes
    constexpr int kTotalChunks = BK * kChunksPerRow;
    constexpr float kLog2e = 1.4426950408889634f;

    for (uint32_t k0 = 0; k0 < num_patches; k0 += BK) {
        const uint32_t tile_len = min(static_cast<uint32_t>(BK), num_patches - k0);

        if (tile_len == static_cast<uint32_t>(BK)) {
            #pragma unroll
            for (int idx = tid; idx < kTotalChunks; idx += kThreadsBlock) {
                const uint32_t rk = static_cast<uint32_t>(idx / kChunksPerRow);
                const uint32_t ch = static_cast<uint32_t>(idx - rk * kChunksPerRow);
                const uint32_t d0 = ch * 8;
                const size_t row_off = size_t(k0 + rk) * stride_s + head_off + d0;
                uint4 kv, vv;
                __builtin_memcpy(&kv, k + row_off, 16);
                __builtin_memcpy(&vv, v + row_off, 16);
                *reinterpret_cast<uint4*>(&s_K[rk][d0]) = kv;
                const uint32_t rk_hi = rk >> 3;
                const uint32_t rk_lo = rk & 7u;
                const uint32_t base_xor = rk_hi ^ ch;
                s_V_T[d0 + 0][(((base_xor ^ 0u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x);
                s_V_T[d0 + 1][(((base_xor ^ 1u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x >> 16);
                s_V_T[d0 + 2][(((base_xor ^ 2u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y);
                s_V_T[d0 + 3][(((base_xor ^ 3u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y >> 16);
                s_V_T[d0 + 4][(((base_xor ^ 4u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z);
                s_V_T[d0 + 5][(((base_xor ^ 5u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z >> 16);
                s_V_T[d0 + 6][(((base_xor ^ 6u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w);
                s_V_T[d0 + 7][(((base_xor ^ 7u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w >> 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < kTotalChunks; idx += kThreadsBlock) {
                const uint32_t rk = static_cast<uint32_t>(idx / kChunksPerRow);
                const uint32_t ch = static_cast<uint32_t>(idx - rk * kChunksPerRow);
                const uint32_t d0 = ch * 8;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv = make_uint4(0u, 0u, 0u, 0u);
                if (rk < tile_len) {
                    const size_t row_off = size_t(k0 + rk) * stride_s + head_off + d0;
                    __builtin_memcpy(&kv, k + row_off, 16);
                    __builtin_memcpy(&vv, v + row_off, 16);
                }
                *reinterpret_cast<uint4*>(&s_K[rk][d0]) = kv;
                const uint32_t rk_hi = rk >> 3;
                const uint32_t rk_lo = rk & 7u;
                const uint32_t base_xor = rk_hi ^ ch;
                s_V_T[d0 + 0][(((base_xor ^ 0u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x);
                s_V_T[d0 + 1][(((base_xor ^ 1u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.x >> 16);
                s_V_T[d0 + 2][(((base_xor ^ 2u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y);
                s_V_T[d0 + 3][(((base_xor ^ 3u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.y >> 16);
                s_V_T[d0 + 4][(((base_xor ^ 4u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z);
                s_V_T[d0 + 5][(((base_xor ^ 5u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.z >> 16);
                s_V_T[d0 + 6][(((base_xor ^ 6u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w);
                s_V_T[d0 + 7][(((base_xor ^ 7u) & V_MASK) << 3) | rk_lo] = static_cast<uint16_t>(vv.w >> 16);
            }
        }
        __syncthreads();

        // Step A: S^T = K * Q^T ([BK, 16_q]) via BF16 WMMA -> FP32
        Float8 s_acc[BK_TILES];
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            s_acc[kb] = Float8{};
            const uint16_t* __restrict__ sk_row = &s_K[kb * 16 + l16][0];
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                Bf16x16 k_frag;
                const uint4 a0 = *reinterpret_cast<const uint4*>(sk_row + db * 16);
                const uint4 a1 = *reinterpret_cast<const uint4*>(sk_row + db * 16 + 8);
                uint32_t raw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                __builtin_memcpy(&k_frag, raw, 32);
                s_acc[kb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_frag, q_frag[db], s_acc[kb]);
            }
        }

        if constexpr (ApplyScale) {
            #pragma unroll
            for (int kb = 0; kb < BK_TILES; ++kb) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    s_acc[kb][g] *= eff_scale;
                }
            }
        }

        if (tile_len < static_cast<uint32_t>(BK)) {
            #pragma unroll
            for (int kb = 0; kb < BK_TILES; ++kb) {
                const uint32_t k_base = k0 + static_cast<uint32_t>(kb * 16 + half);
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (k_base + static_cast<uint32_t>(2 * g) >= num_patches) {
                        s_acc[kb][g] = -INFINITY;
                    }
                }
            }
        }
        float m_tile = -INFINITY;
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                m_tile = fmaxf(m_tile, s_acc[kb][g]);
            }
        }
        m_tile = fmaxf(m_tile, xor16_f32(m_tile));

        // Split each softmax weight into its rounded BF16 value and a BF16 residual.
        const float new_m = fmaxf(m, m_tile);
        // Wave-uniform fast path: skip 40 rescaling FMAs when no lane's running max increased.
        if (!__all(new_m == m)) {
            // Avoid (-INF)-(-INF) and (+INF)-(+INF) NaNs when another lane in the wave updates new_m.
            const float alpha = (m == new_m) ? 1.0f : hw_exp2f((m - new_m) * kLog2e);
            l_sum *= alpha;
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                #pragma unroll
                for (int g = 0; g < 8; ++g) {
                    o_acc[db][g] *= alpha;
                }
            }
            m = new_m;
        }
        const bool m_fin = isfinite(m);
        float l_part = 0.0f;
        #pragma unroll
        for (int kb = 0; kb < BK_TILES; ++kb) {
            uint32_t p_hi_words[8], p_lo_words[8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float s0 = s_acc[kb][2 * p + 0];
                const float s1 = s_acc[kb][2 * p + 1];
                // Shift before converting bases so a finite maximum always contributes 1;
                // guard non-finite m (e.g. -INF tile) so (-INF)-(-INF) emits 0.0f instead of NaN.
                const float e0 = m_fin ? hw_exp2f((s0 - m) * kLog2e) : 0.0f;
                const float e1 = m_fin ? hw_exp2f((s1 - m) * kLog2e) : 0.0f;
                l_part += e0 + e1;

                uint32_t m_hi = 0u, m_lo = 0u;
                split_bf16x2_rn(e0, e1, m_hi, m_lo);

                const uint32_t o_hi = xor16_u32(m_hi);
                p_hi_words[2 * p + 0] = __builtin_amdgcn_perm(o_hi, m_hi, perm_sel0);
                p_hi_words[2 * p + 1] = __builtin_amdgcn_perm(o_hi, m_hi, perm_sel1);

                const uint32_t o_lo = xor16_u32(m_lo);
                p_lo_words[2 * p + 0] = __builtin_amdgcn_perm(o_lo, m_lo, perm_sel0);
                p_lo_words[2 * p + 1] = __builtin_amdgcn_perm(o_lo, m_lo, perm_sel1);
            }
            Bf16x16 p_hi_frag, p_lo_frag;
            __builtin_memcpy(&p_hi_frag, p_hi_words, 32);
            __builtin_memcpy(&p_lo_frag, p_lo_words, 32);

            const int l16_swiz = (l16 & 7) ^ (l16 >> 3);
            #pragma unroll
            for (int db = 0; db < D_TILES; ++db) {
                const int d_row = db * 16 + l16;
                const int c0 = (((kb * 2) ^ (db * 2) ^ l16_swiz) & V_MASK) << 3;
                const int c1 = c0 ^ 8;
                Bf16x16 vt_frag;
                const uint4 a0 = *reinterpret_cast<const uint4*>(&s_V_T[d_row][c0]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&s_V_T[d_row][c1]);
                uint32_t raw[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                __builtin_memcpy(&vt_frag, raw, 32);
                o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vt_frag, p_hi_frag, o_acc[db]);
                o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vt_frag, p_lo_frag, o_acc[db]);
            }
        }
        l_sum += l_part + xor16_f32(l_part);
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const size_t out_off = size_t(q_idx) * stride_s + head_off;
        #pragma unroll
        for (int db = 0; db < D_TILES; ++db) {
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int d = db * 16 + 2 * g + half;
                if (d < D) {
                    const float val = o_acc[db][g] * inv_l;
                    if (out_bf16) out_bf16[out_off + d] = float_to_bf16_rn(val);
                    if (out_fp32) out_fp32[out_off + d] = val;
                }
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)out_bf16; (void)out_fp32;
    (void)num_patches; (void)num_heads; (void)scale; (void)q_pow2_scale; (void)post_scale_if_prescaled;
    __builtin_trap();
#endif
}

bool device_is_gfx1100() {
    static thread_local int cached_dev = -1;
    static thread_local bool cached_val = false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (dev != cached_dev) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            const std::string_view arch(prop.gcnArchName);
            cached_val = (arch.substr(0, arch.find(':')) == "gfx1100") && (prop.warpSize == 32);
            cached_dev = dev;
        } else {
            return false;
        }
    }
    return cached_val;
}

// Generic tiled online bidirectional attention fallback for non-72 head_dim (e.g., synthetic tests).
// 1 wave32 per (q_idx, head), supports head_dim <= 256.
__global__ __launch_bounds__(128)
void vit_tiled_attention_bf16_generic_kernel(const uint16_t* __restrict__ q,
                                             const uint16_t* __restrict__ k,
                                             const uint16_t* __restrict__ v,
                                             uint16_t* __restrict__ out_bf16,
                                             float* __restrict__ out_fp32,
                                             uint32_t num_patches,
                                             uint32_t num_heads,
                                             uint32_t head_dim,
                                             float scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t q_idx = blockIdx.x * 4 + static_cast<uint32_t>(wave);
    const uint32_t head = blockIdx.y;
    if (q_idx >= num_patches) return;

    const size_t stride_s = size_t(num_heads) * head_dim;
    const size_t head_off = size_t(head) * head_dim;
    const uint16_t* __restrict__ q_row = q + size_t(q_idx) * stride_s + head_off;

    float q_reg[8];
    float o_reg[8];
    const int chunks = static_cast<int>((head_dim + 31) / 32);
    for (int c = 0; c < chunks; ++c) {
        const uint32_t d = static_cast<uint32_t>(c * 32 + lane);
        q_reg[c] = (d < head_dim) ? (bf16_to_float(q_row[d]) * scale) : 0.0f;
        o_reg[c] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (uint32_t ki = 0; ki < num_patches; ++ki) {
        const size_t kv_off = size_t(ki) * stride_s + head_off;
        const uint16_t* __restrict__ k_row = k + kv_off;
        const uint16_t* __restrict__ v_row = v + kv_off;
        float dot = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t d = static_cast<uint32_t>(c * 32 + lane);
            if (d < head_dim) {
                dot = fmaf(q_reg[c], bf16_to_float(k_row[d]), dot);
            }
        }
        dot = __shfl(wave32_sum(dot), 0, 32);
        const float new_m = fmaxf(m, dot);
        const float alpha = (m == new_m) ? 1.0f : expf(m - new_m);
        const float p = isfinite(new_m) ? expf(dot - new_m) : 0.0f;
        l = l * alpha + p;
        m = new_m;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t d = static_cast<uint32_t>(c * 32 + lane);
            if (d < head_dim) {
                o_reg[c] = fmaf(p, bf16_to_float(v_row[d]), o_reg[c] * alpha);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const size_t out_off = size_t(q_idx) * stride_s + head_off;
    for (int c = 0; c < chunks; ++c) {
        const uint32_t d = static_cast<uint32_t>(c * 32 + lane);
        if (d < head_dim) {
            const float val = o_reg[c] * inv_l;
            if (out_bf16) out_bf16[out_off + d] = float_to_bf16_rn(val);
            if (out_fp32) out_fp32[out_off + d] = val;
        }
    }
}

__global__ __launch_bounds__(kThreads)
void post_rmsnorm_residual_add_kernel(const float* __restrict__ x_proj,
                                      const float* __restrict__ norm_w,
                                      float* __restrict__ residual,
                                      uint32_t cols,
                                      float eps) {
    __shared__ float smem[8];
    const size_t row_off = size_t(blockIdx.x) * cols;
    const float* __restrict__ xr = x_proj + row_off;
    float* __restrict__ rr = residual + row_off;

    const bool aligned_ptrs =
        ((reinterpret_cast<uintptr_t>(x_proj) & 15u) == 0u) &&
        (!norm_w || (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u);

    if ((cols & 3u) == 0u && cols <= 2048u && aligned_ptrs) {
        const uint32_t cols4 = cols >> 2;
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(norm_w);
        float4* __restrict__ rr4 = reinterpret_cast<float4*>(rr);
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float ss = 0.0f;
        const uint32_t c0 = threadIdx.x;
        const uint32_t c1 = threadIdx.x + kThreads;
        if (c0 < cols4) {
            v0 = xr4[c0];
            ss = fmaf(v0.x, v0.x, ss);
            ss = fmaf(v0.y, v0.y, ss);
            ss = fmaf(v0.z, v0.z, ss);
            ss = fmaf(v0.w, v0.w, ss);
        }
        if (c1 < cols4) {
            v1 = xr4[c1];
            ss = fmaf(v1.x, v1.x, ss);
            ss = fmaf(v1.y, v1.y, ss);
            ss = fmaf(v1.z, v1.z, ss);
            ss = fmaf(v1.w, v1.w, ss);
        }
        const float total_ss = block256_sum(ss, smem);
        const float inv = rsqrtf(total_ss / static_cast<float>(cols) + eps);
        auto accum4 = [&](uint32_t idx, float4 v) {
            const float4 w = w4 ? w4[idx] : make_float4(1.f, 1.f, 1.f, 1.f);
            float4 r = rr4[idx];
            r.x += v.x * inv * w.x;
            r.y += v.y * inv * w.y;
            r.z += v.z * inv * w.z;
            r.w += v.w * inv * w.w;
            rr4[idx] = r;
        };
        if (c0 < cols4) accum4(c0, v0);
        if (c1 < cols4) accum4(c1, v1);
        return;
    }

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        const float v = xr[c];
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block256_sum(ss, smem);
    const float inv = rsqrtf(total_ss / static_cast<float>(cols) + eps);
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        const float w = norm_w ? norm_w[c] : 1.0f;
        rr[c] += xr[c] * inv * w;
    }
}

__device__ __forceinline__ float gelu_pytorch_tanh_val(float u) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (u + kCoeff * u * u * u);
    return 0.5f * u * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_exact_erf_val(float u) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * u * (1.0f + erff(u * kInvSqrt2));
}

template <GeluMode Mode>
__device__ __forceinline__ float apply_gelu_val(float u) {
    if constexpr (Mode == GeluMode::tanh_approx) {
        return gelu_pytorch_tanh_val(u);
    } else {
        return gelu_exact_erf_val(u);
    }
}

// Qwen4-VL fused patch bias + 2D bilinear (align_corners=true) positional embedding.
__global__ __launch_bounds__(kThreads)
void add_bias_and_bilinear_pos_embed_2d_kernel(float* __restrict__ x,
                                               const float* __restrict__ patch_bias,
                                               const float* __restrict__ pos_tbl,
                                               const int32_t* __restrict__ pos_x,
                                               const int32_t* __restrict__ pos_y,
                                               uint32_t grid_w,
                                               uint32_t grid_h,
                                               uint32_t hidden_size,
                                               uint32_t tbl_side) {
    const uint32_t patch = blockIdx.y;
    const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
    if (d >= hidden_size) return;

    const int32_t px = pos_x[patch];
    const int32_t py = pos_y[patch];
    if (px < 0 || py < 0 || uint32_t(px) >= grid_w || uint32_t(py) >= grid_h) {
        x[size_t(patch) * hidden_size + d] = NAN;
        return;
    }

    const float b_val = patch_bias ? patch_bias[d] : 0.0f;
    float pe = 0.0f;
    if (grid_w == tbl_side && grid_h == tbl_side) {
        const size_t idx = (size_t(uint32_t(py)) * tbl_side + uint32_t(px)) * hidden_size + d;
        pe = pos_tbl[idx];
    } else {
        const float fy = (grid_h <= 1u)
            ? 0.0f
            : (static_cast<float>(py) * static_cast<float>(tbl_side - 1u) / static_cast<float>(grid_h - 1u));
        const float fx = (grid_w <= 1u)
            ? 0.0f
            : (static_cast<float>(px) * static_cast<float>(tbl_side - 1u) / static_cast<float>(grid_w - 1u));
        const uint32_t y0 = min(static_cast<uint32_t>(floorf(fy)), tbl_side - 1u);
        const uint32_t x0 = min(static_cast<uint32_t>(floorf(fx)), tbl_side - 1u);
        const uint32_t y1 = min(y0 + 1u, tbl_side - 1u);
        const uint32_t x1 = min(x0 + 1u, tbl_side - 1u);
        const float wy = fy - static_cast<float>(y0);
        const float wx = fx - static_cast<float>(x0);
        const float t00 = pos_tbl[(size_t(y0) * tbl_side + x0) * hidden_size + d];
        const float t01 = pos_tbl[(size_t(y0) * tbl_side + x1) * hidden_size + d];
        const float t10 = pos_tbl[(size_t(y1) * tbl_side + x0) * hidden_size + d];
        const float t11 = pos_tbl[(size_t(y1) * tbl_side + x1) * hidden_size + d];
        pe = (1.0f - wy) * ((1.0f - wx) * t00 + wx * t01) +
             wy * ((1.0f - wx) * t10 + wx * t11);
    }
    x[size_t(patch) * hidden_size + d] += b_val + pe;
}

// Standard two-pass FP32 LayerNorm -> FP32 or RNE BF16.
template <bool OutBf16>
__global__ __launch_bounds__(kThreads)
void layer_norm_kernel(const float* __restrict__ x,
                       const float* __restrict__ weight,
                       const float* __restrict__ bias,
                       void* __restrict__ out,
                       uint32_t cols,
                       float eps) {
    // Separate reduction slots for mean and variance prevent a WAR race on smem[0]
    // between wave 0 entering pass 2 and other waves still reading pass 1's return value.
    __shared__ float smem_mean[8];
    __shared__ float smem_var[8];
    const size_t row_off = size_t(blockIdx.x) * cols;
    const float* __restrict__ xr = x + row_off;

    const bool aligned_ptrs =
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        (!weight || (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
        (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & (OutBf16 ? 7u : 15u)) == 0u);

    if ((cols & 3u) == 0u && cols <= 2048u && aligned_ptrs) {
        const uint32_t cols4 = cols >> 2;
        const float4* __restrict__ xr4 = reinterpret_cast<const float4*>(xr);
        const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
        const float4* __restrict__ b4 = reinterpret_cast<const float4*>(bias);
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float s = 0.0f;
        const uint32_t c0 = threadIdx.x;
        const uint32_t c1 = threadIdx.x + kThreads;
        if (c0 < cols4) {
            v0 = xr4[c0];
            s += (v0.x + v0.y) + (v0.z + v0.w);
        }
        if (c1 < cols4) {
            v1 = xr4[c1];
            s += (v1.x + v1.y) + (v1.z + v1.w);
        }
        const float inv_cols = 1.0f / static_cast<float>(cols);
        const float mean = block256_sum(s, smem_mean) * inv_cols;

        float var_sum = 0.0f;
        if (c0 < cols4) {
            const float d0 = v0.x - mean;
            const float d1 = v0.y - mean;
            const float d2 = v0.z - mean;
            const float d3 = v0.w - mean;
            var_sum = fmaf(d0, d0, var_sum);
            var_sum = fmaf(d1, d1, var_sum);
            var_sum = fmaf(d2, d2, var_sum);
            var_sum = fmaf(d3, d3, var_sum);
        }
        if (c1 < cols4) {
            const float d0 = v1.x - mean;
            const float d1 = v1.y - mean;
            const float d2 = v1.z - mean;
            const float d3 = v1.w - mean;
            var_sum = fmaf(d0, d0, var_sum);
            var_sum = fmaf(d1, d1, var_sum);
            var_sum = fmaf(d2, d2, var_sum);
            var_sum = fmaf(d3, d3, var_sum);
        }
        const float inv = rsqrtf(block256_sum(var_sum, smem_var) * inv_cols + eps);

        auto emit4 = [&](uint32_t idx, float4 v) {
            const float4 w = w4 ? w4[idx] : make_float4(1.f, 1.f, 1.f, 1.f);
            const float4 b = b4 ? b4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float r0 = fmaf((v.x - mean) * inv, w.x, b.x);
            const float r1 = fmaf((v.y - mean) * inv, w.y, b.y);
            const float r2 = fmaf((v.z - mean) * inv, w.z, b.z);
            const float r3 = fmaf((v.w - mean) * inv, w.w, b.w);
            if constexpr (OutBf16) {
                uint2* __restrict__ dst2 = reinterpret_cast<uint2*>(static_cast<uint16_t*>(out) + row_off);
                const uint32_t lo = static_cast<uint32_t>(float_to_bf16_rn(r0)) |
                                    (static_cast<uint32_t>(float_to_bf16_rn(r1)) << 16);
                const uint32_t hi = static_cast<uint32_t>(float_to_bf16_rn(r2)) |
                                    (static_cast<uint32_t>(float_to_bf16_rn(r3)) << 16);
                dst2[idx] = make_uint2(lo, hi);
            } else {
                float4* __restrict__ dst4 = reinterpret_cast<float4*>(static_cast<float*>(out) + row_off);
                dst4[idx] = make_float4(r0, r1, r2, r3);
            }
        };
        if (c0 < cols4) emit4(c0, v0);
        if (c1 < cols4) emit4(c1, v1);
        return;
    }

    float s = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        s += xr[c];
    }
    const float inv_cols = 1.0f / static_cast<float>(cols);
    const float mean = block256_sum(s, smem_mean) * inv_cols;

    float var_sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
        const float d = xr[c] - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    const float inv = rsqrtf(block256_sum(var_sum, smem_var) * inv_cols + eps);

    if constexpr (OutBf16) {
        uint16_t* __restrict__ dst = static_cast<uint16_t*>(out) + row_off;
        for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
            const float w = weight ? weight[c] : 1.0f;
            const float b = bias ? bias[c] : 0.0f;
            dst[c] = float_to_bf16_rn(fmaf((xr[c] - mean) * inv, w, b));
        }
    } else {
        float* __restrict__ dst = static_cast<float*>(out) + row_off;
        for (uint32_t c = threadIdx.x; c < cols; c += kThreads) {
            const float w = weight ? weight[c] : 1.0f;
            const float b = bias ? bias[c] : 0.0f;
            dst[c] = fmaf((xr[c] - mean) * inv, w, b);
        }
    }
}

// Fused QKV bias + GGML_ROPE_TYPE_VISION 2D RoPE -> disjoint RNE BF16 Q, K, V.
// blockIdx.y == 0: Q, blockIdx.y == 1: K, blockIdx.y == 2: V.
// Q/K: y on [0, D/4) rotated with [D/2, D/2 + D/4); x on [D/4, D/2) rotated with [D/2 + D/4, D).
// V: bias only, no norm, no RoPE.
__global__ __launch_bounds__(128)
void qkv_bias_rope_vision2d_to_bf16_kernel(const float* __restrict__ qkv,
                                           const float* __restrict__ qkv_bias,
                                           const int32_t* __restrict__ pos_x,
                                           const int32_t* __restrict__ pos_y,
                                           uint16_t* __restrict__ dst_q,
                                           uint16_t* __restrict__ dst_k,
                                           uint16_t* __restrict__ dst_v,
                                           uint32_t num_patches,
                                           uint32_t num_heads,
                                           uint32_t head_dim,
                                           RopeFreqTable freqs) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t kind = blockIdx.y; // 0=Q, 1=K, 2=V
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint64_t pair_id = uint64_t(blockIdx.x) * 4 + wave;
    if (pair_id >= total_pairs) return;

    const uint32_t hidden_size = num_heads * head_dim;
    const uint32_t patch = static_cast<uint32_t>(pair_id / num_heads);
    const uint32_t head = static_cast<uint32_t>(pair_id - uint64_t(patch) * num_heads);
    const size_t bias_off = size_t(kind) * hidden_size + size_t(head) * head_dim;
    const float* __restrict__ row_src = qkv + (size_t(patch) * 3u + kind) * hidden_size + size_t(head) * head_dim;
    const float* __restrict__ bias_h = qkv_bias ? (qkv_bias + bias_off) : nullptr;

    if (kind == 2u) {
        uint16_t* __restrict__ row_dst = dst_v + size_t(pair_id) * head_dim;
        for (uint32_t d = lane; d < head_dim; d += 32) {
            const float v = row_src[d] + (bias_h ? bias_h[d] : 0.0f);
            row_dst[d] = float_to_bf16_rn(v);
        }
        return;
    }

    const float px = static_cast<float>(pos_x[patch]);
    const float py = static_cast<float>(pos_y[patch]);
    const uint32_t half_d = head_dim >> 1;
    const uint32_t quarter_d = head_dim >> 2;
    uint16_t* __restrict__ row_dst = ((kind == 0u) ? dst_q : dst_k) + size_t(pair_id) * head_dim;

    for (uint32_t j = lane; j < quarter_d; j += 32) {
        const float inv_freq = freqs.inv_freq[j];
        // Height (pos_y) FIRST on channels (j, j + half_d).
        float sy = 0.0f, cy = 1.0f;
        sincosf(py * inv_freq, &sy, &cy);
        const float ay = row_src[j] + (bias_h ? bias_h[j] : 0.0f);
        const float by = row_src[j + half_d] + (bias_h ? bias_h[j + half_d] : 0.0f);
        row_dst[j] = float_to_bf16_rn(ay * cy - by * sy);
        row_dst[j + half_d] = float_to_bf16_rn(ay * sy + by * cy);

        // Width (pos_x) SECOND on channels (quarter_d + j, half_d + quarter_d + j).
        float sx = 0.0f, cx = 1.0f;
        sincosf(px * inv_freq, &sx, &cx);
        const uint32_t xj0 = quarter_d + j;
        const uint32_t xj1 = half_d + quarter_d + j;
        const float ax = row_src[xj0] + (bias_h ? bias_h[xj0] : 0.0f);
        const float bx = row_src[xj1] + (bias_h ? bias_h[xj1] : 0.0f);
        row_dst[xj0] = float_to_bf16_rn(ax * cx - bx * sx);
        row_dst[xj1] = float_to_bf16_rn(ax * sx + bx * cx);
    }
}

template <GeluMode Mode, bool OutBf16>
__global__ __launch_bounds__(kThreads)
void bias_gelu_vec4_kernel(const float4* __restrict__ x4,
                           const float4* __restrict__ bias4,
                           void* __restrict__ out,
                           uint32_t cols4) {
    const uint32_t row = blockIdx.y;
    const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
    if (c4 >= cols4) return;
    const size_t idx = size_t(row) * cols4 + c4;
    const float4 v = x4[idx];
    const float4 b = bias4 ? bias4[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float r0 = apply_gelu_val<Mode>(v.x + b.x);
    const float r1 = apply_gelu_val<Mode>(v.y + b.y);
    const float r2 = apply_gelu_val<Mode>(v.z + b.z);
    const float r3 = apply_gelu_val<Mode>(v.w + b.w);
    if constexpr (OutBf16) {
        uint2* __restrict__ out2 = static_cast<uint2*>(out);
        const uint32_t lo = static_cast<uint32_t>(float_to_bf16_rn(r0)) |
                            (static_cast<uint32_t>(float_to_bf16_rn(r1)) << 16);
        const uint32_t hi = static_cast<uint32_t>(float_to_bf16_rn(r2)) |
                            (static_cast<uint32_t>(float_to_bf16_rn(r3)) << 16);
        out2[idx] = make_uint2(lo, hi);
    } else {
        float4* __restrict__ out4 = static_cast<float4*>(out);
        out4[idx] = make_float4(r0, r1, r2, r3);
    }
}

template <GeluMode Mode, bool OutBf16>
__global__ __launch_bounds__(kThreads)
void bias_gelu_scalar_kernel(const float* __restrict__ x,
                             const float* __restrict__ bias,
                             void* __restrict__ out,
                             uint32_t cols) {
    const uint32_t row = blockIdx.y;
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= cols) return;
    const size_t idx = size_t(row) * cols + c;
    const float v = x[idx] + (bias ? bias[c] : 0.0f);
    const float r = apply_gelu_val<Mode>(v);
    if constexpr (OutBf16) {
        static_cast<uint16_t*>(out)[idx] = float_to_bf16_rn(r);
    } else {
        static_cast<float*>(out)[idx] = r;
    }
}

__global__ __launch_bounds__(kThreads)
void bias_residual_add_fp32_vec4_kernel(const float4* __restrict__ x4,
                                        const float4* __restrict__ bias4,
                                        float4* __restrict__ res4,
                                        uint32_t cols4) {
    const uint32_t row = blockIdx.y;
    const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
    if (c4 >= cols4) return;
    const size_t idx = size_t(row) * cols4 + c4;
    const float4 v = x4[idx];
    const float4 b = bias4 ? bias4[c4] : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 r = res4[idx];
    r.x += v.x + b.x;
    r.y += v.y + b.y;
    r.z += v.z + b.z;
    r.w += v.w + b.w;
    res4[idx] = r;
}

__global__ __launch_bounds__(kThreads)
void bias_residual_add_fp32_scalar_kernel(const float* __restrict__ x,
                                          const float* __restrict__ bias,
                                          float* __restrict__ residual,
                                          uint32_t cols) {
    const uint32_t row = blockIdx.y;
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= cols) return;
    const size_t idx = size_t(row) * cols + c;
    residual[idx] += x[idx] + (bias ? bias[c] : 0.0f);
}

__global__ __launch_bounds__(kThreads)
void geglu_inplace_fp32_kernel(float* __restrict__ gate,
                               const float* __restrict__ up,
                               size_t n) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        gate[i] = gelu_pytorch_tanh_val(gate[i]) * up[i];
    }
}

__global__ __launch_bounds__(kThreads)
void geglu_fp32_to_bf16_vec4_kernel(const float4* __restrict__ gate4,
                                    const float4* __restrict__ up4,
                                    uint2* __restrict__ out2,
                                    size_t n4) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n4) {
        const float4 g = gate4[i];
        const float4 u = up4[i];
        const uint16_t b0 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.x) * u.x);
        const uint16_t b1 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.y) * u.y);
        const uint16_t b2 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.z) * u.z);
        const uint16_t b3 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.w) * u.w);
        out2[i] = make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                             static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

__global__ __launch_bounds__(kThreads)
void geglu_fp32_to_bf16_scalar_kernel(const float* __restrict__ gate,
                                      const float* __restrict__ up,
                                      uint16_t* __restrict__ out_bf16,
                                      size_t n) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        out_bf16[i] = float_to_bf16_rn(gelu_pytorch_tanh_val(gate[i]) * up[i]);
    }
}

__global__ __launch_bounds__(kThreads)
void geglu_interleaved_fp32_to_bf16_vec4_kernel(const float4* __restrict__ gate_up4,
                                                uint2* __restrict__ out2,
                                                uint32_t i4) {
    const uint32_t row = blockIdx.y;
    const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
    if (c4 < i4) {
        const size_t base = size_t(row) * (2u * i4) + c4;
        const float4 g = gate_up4[base];
        const float4 u = gate_up4[base + i4];
        const uint16_t b0 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.x) * u.x);
        const uint16_t b1 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.y) * u.y);
        const uint16_t b2 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.z) * u.z);
        const uint16_t b3 = float_to_bf16_rn(gelu_pytorch_tanh_val(g.w) * u.w);
        out2[size_t(row) * i4 + c4] =
            make_uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
                       static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

__global__ __launch_bounds__(kThreads)
void geglu_interleaved_fp32_to_bf16_scalar_kernel(const float* __restrict__ gate_up,
                                                  uint16_t* __restrict__ out_bf16,
                                                  uint32_t intermediate_size) {
    const uint32_t row = blockIdx.y;
    const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
    if (c < intermediate_size) {
        const size_t base = size_t(row) * (2u * intermediate_size) + c;
        out_bf16[size_t(row) * intermediate_size + c] =
            float_to_bf16_rn(gelu_pytorch_tanh_val(gate_up[base]) * gate_up[base + intermediate_size]);
    }
}

__global__ __launch_bounds__(kThreads)
void spatial_pool_and_std_kernel(const float* __restrict__ x,
                                 const float* __restrict__ std_bias,
                                 const float* __restrict__ std_scale,
                                 float* __restrict__ out_fp32,
                                 uint32_t grid_w,
                                 uint32_t out_w,
                                 uint32_t hidden_size,
                                 uint32_t pool_k,
                                 float pool_scale) {
    const uint32_t token = blockIdx.y;
    const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
    if (d >= hidden_size) return;

    const uint32_t out_r = token / out_w;
    const uint32_t out_c = token % out_w;
    const uint32_t r0 = out_r * pool_k;
    const uint32_t c0 = out_c * pool_k;

    float sum = 0.0f;
    for (uint32_t dr = 0; dr < pool_k; ++dr) {
        const size_t row_base = size_t(r0 + dr) * grid_w + c0;
        for (uint32_t dc = 0; dc < pool_k; ++dc) {
            sum += x[(row_base + dc) * hidden_size + d];
        }
    }
    float val = sum * pool_scale; // (sum / (pool_k * pool_k)) * sqrt(hidden_size)
    if (std_bias && std_scale) {
        val = (val - std_bias[d]) * std_scale[d];
    }
    out_fp32[size_t(token) * hidden_size + d] = val;
}

__global__ __launch_bounds__(kThreads)
void dequant_q8_0_to_fp32_kernel(const unsigned char* __restrict__ src,
                                 float* __restrict__ dst,
                                 size_t num_elements) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= num_elements) return;
    const size_t blk = i >> 5;
    const unsigned lane = static_cast<unsigned>(i & 31u);
    const unsigned char* b = src + blk * 34;
    const uint16_t d_bits = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
    const float scale = __half2float(__ushort_as_half(d_bits));
    const int8_t q = static_cast<int8_t>(b[2 + lane]);
    dst[i] = scale * static_cast<float>(q);
}

__global__ __launch_bounds__(kThreads)
void cast_f16_to_fp32_kernel(const uint16_t* __restrict__ src,
                             float* __restrict__ dst,
                             size_t n) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(__ushort_as_half(src[i]));
    }
}

__global__ __launch_bounds__(kThreads)
void cast_bf16_to_fp32_kernel(const uint16_t* __restrict__ src,
                              float* __restrict__ dst,
                              size_t n) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        dst[i] = bf16_to_float(src[i]);
    }
}

__global__ __launch_bounds__(kThreads)
void cast_fp32_to_bf16_kernel(const float* __restrict__ src,
                              uint16_t* __restrict__ dst,
                              size_t n) {
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        dst[i] = float_to_bf16_rn(src[i]);
    }
}

std::atomic<bool> g_force_scalar_attention{false};
std::atomic<uint64_t> g_wmma_attention_launches{0};

} // namespace

void set_force_scalar_attention(bool force) noexcept {
    g_force_scalar_attention.store(force, std::memory_order_relaxed);
}

bool get_force_scalar_attention() noexcept {
    return g_force_scalar_attention.load(std::memory_order_relaxed);
}

uint64_t get_wmma_attention_launch_count() noexcept {
    return g_wmma_attention_launches.load(std::memory_order_relaxed);
}

void reset_wmma_attention_launch_count() noexcept {
    g_wmma_attention_launches.store(0, std::memory_order_relaxed);
}

void add_pos_embed_2d(float* x,
                      const float* tbl_x,
                      const float* tbl_y,
                      const int32_t* pos_x,
                      const int32_t* pos_y,
                      uint32_t num_patches,
                      uint32_t hidden_size,
                      uint32_t pos_size,
                      hipStream_t stream) {
    require(x && tbl_x && tbl_y && pos_x && pos_y, "null pointer in add_pos_embed_2d");
    require(num_patches > 0 && hidden_size > 0 && pos_size > 0, "invalid dims in add_pos_embed_2d");
    const dim3 grid((hidden_size + kThreads - 1) / kThreads, num_patches);
    hipLaunchKernelGGL(add_pos_embed_2d_kernel, grid, dim3(kThreads), 0, stream,
                       x, tbl_x, tbl_y, pos_x, pos_y, hidden_size, pos_size);
    checked();
}

void add_bias_rows(float* x,
                   const float* bias,
                   uint32_t rows,
                   uint32_t cols,
                   hipStream_t stream) {
    require(x && bias && rows > 0 && cols > 0, "invalid args in add_bias_rows");
    const dim3 grid((cols + kThreads - 1) / kThreads, rows);
    hipLaunchKernelGGL(add_bias_rows_kernel, grid, dim3(kThreads), 0, stream, x, bias, cols);
    checked();
}

void rms_norm_fp32(const float* x,
                   const float* weight,
                   float* out,
                   uint32_t rows,
                   uint32_t cols,
                   float eps,
                   hipStream_t stream) {
    require(x && out && rows > 0 && cols > 0 && eps > 0.0f, "invalid args in rms_norm_fp32");
    hipLaunchKernelGGL((rms_norm_kernel<false>), dim3(rows), dim3(kThreads), 0, stream,
                       x, weight, out, cols, eps);
    checked();
}

void rms_norm_fp32_to_bf16(const float* x,
                           const float* weight,
                           uint16_t* out,
                           uint32_t rows,
                           uint32_t cols,
                           float eps,
                           hipStream_t stream) {
    require(x && out && rows > 0 && cols > 0 && eps > 0.0f, "invalid args in rms_norm_fp32_to_bf16");
    hipLaunchKernelGGL((rms_norm_kernel<true>), dim3(rows), dim3(kThreads), 0, stream,
                       x, weight, out, cols, eps);
    checked();
}

void qk_norm_rope2d_to_bf16(const float* src,
                            const float* norm_w,
                            const int32_t* pos_x,
                            const int32_t* pos_y,
                            uint16_t* dst,
                            uint32_t num_patches,
                            uint32_t num_heads,
                            uint32_t head_dim,
                            float eps,
                            float rope_theta,
                            hipStream_t stream) {
    require(src && pos_x && pos_y && dst, "null pointer in qk_norm_rope2d_to_bf16");
    require(num_patches > 0 && num_heads > 0 && head_dim > 0 && head_dim <= 256 && (head_dim % 4) == 0,
            "invalid shape in qk_norm_rope2d_to_bf16");
    require(eps > 0.0f && rope_theta > 0.0f, "invalid eps/theta in qk_norm_rope2d_to_bf16");
    RopeFreqTable freqs{};
    const uint32_t half_d = head_dim >> 1;
    const uint32_t quarter_d = head_dim >> 2;
    const double theta_d = static_cast<double>(rope_theta);
    const double inv_half = -2.0 / static_cast<double>(half_d);
    for (uint32_t j = 0; j < quarter_d; ++j) {
        freqs.inv_freq[j] = static_cast<float>(std::pow(theta_d, static_cast<double>(j) * inv_half));
    }
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 3) / 4);
    hipLaunchKernelGGL(qk_norm_rope2d_to_bf16_kernel, dim3(blocks), dim3(128), 0, stream,
                       src, norm_w, pos_x, pos_y, dst,
                       num_patches, num_heads, head_dim, eps, freqs);
    checked();
}

void v_norm_noscale_to_bf16(const float* src,
                            uint16_t* dst,
                            uint32_t num_patches,
                            uint32_t num_heads,
                            uint32_t head_dim,
                            float eps,
                            hipStream_t stream) {
    require(src && dst && num_patches > 0 && num_heads > 0 && head_dim > 0 && eps > 0.0f,
            "invalid args in v_norm_noscale_to_bf16");
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 3) / 4);
    hipLaunchKernelGGL(v_norm_noscale_to_bf16_kernel, dim3(blocks), dim3(128), 0, stream,
                       src, dst, total_pairs, head_dim, eps);
    checked();
}

void qkv_norm_rope2d_to_bf16(const float* qkv,
                             const float* q_norm_w,
                             const float* k_norm_w,
                             const int32_t* pos_x,
                             const int32_t* pos_y,
                             uint16_t* dst_q,
                             uint16_t* dst_k,
                             uint16_t* dst_v,
                             uint32_t num_patches,
                             uint32_t num_heads,
                             uint32_t head_dim,
                             float eps,
                             float rope_theta,
                             hipStream_t stream) {
    require(qkv && pos_x && pos_y && dst_q && dst_k && dst_v, "null pointer in qkv_norm_rope2d_to_bf16");
    require(num_patches > 0 && num_heads > 0 && head_dim > 0 && head_dim <= 256 && (head_dim % 4) == 0,
            "invalid shape in qkv_norm_rope2d_to_bf16");
    require(eps > 0.0f && rope_theta > 0.0f, "invalid eps/theta in qkv_norm_rope2d_to_bf16");
    RopeFreqTable freqs{};
    const uint32_t half_d = head_dim >> 1;
    const uint32_t quarter_d = head_dim >> 2;
    const double theta_d = static_cast<double>(rope_theta);
    const double inv_half = -2.0 / static_cast<double>(half_d);
    for (uint32_t j = 0; j < quarter_d; ++j) {
        freqs.inv_freq[j] = static_cast<float>(std::pow(theta_d, static_cast<double>(j) * inv_half));
    }
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 3) / 4);
    hipLaunchKernelGGL(qkv_norm_rope2d_to_bf16_kernel, dim3(blocks, 3), dim3(128), 0, stream,
                       qkv, q_norm_w, k_norm_w, pos_x, pos_y, dst_q, dst_k, dst_v,
                       num_patches, num_heads, head_dim, eps, freqs);
    checked();
}

void vit_tiled_attention_bf16(const uint16_t* q,
                              const uint16_t* k,
                              const uint16_t* v,
                              uint16_t* out_bf16,
                              float* out_fp32,
                              uint32_t num_patches,
                              uint32_t num_heads,
                              uint32_t head_dim,
                              float scale,
                              hipStream_t stream) {
    require(q && k && v && (out_bf16 || out_fp32), "null pointer in vit_tiled_attention_bf16");
    require(num_patches > 0 && num_heads > 0 && head_dim > 0 && head_dim <= 256,
            "invalid dims in vit_tiled_attention_bf16");
    const auto wmma_arch = g4::gpu_arch::current_device_wmma_arch();
    const bool use_wmma_eligible =
        (head_dim == 72) && std::isfinite(scale) && !get_force_scalar_attention();
    auto compute_scale_split = [](float s, float& q_pow2_scale, float& post_scale_if_prescaled) {
        q_pow2_scale = 1.0f;
        post_scale_if_prescaled = s;
        if (s > 0.0f && s < 1.0f) {
            int exp_s = 0;
            (void)std::frexpf(s, &exp_s);
            const float p2 = std::ldexp(1.0f, exp_s - 1);
            if (p2 > 0.0f) {
                q_pow2_scale = p2;
                post_scale_if_prescaled = s / p2;
            }
        }
    };
    if (use_wmma_eligible && wmma_arch == g4::gpu_arch::WmmaArch::rdna4) {
        constexpr int NW = 8;
        constexpr int BK = 64;
        constexpr int BQ = NW * 16;
        const dim3 grid((num_patches + BQ - 1) / BQ, num_heads);
        if (scale == 1.0f) {
            hipLaunchKernelGGL((arch_gfx12::vit_wmma_attention_bf16_d72_gfx12_kernel<NW, BK, false>),
                               grid, dim3(NW * 32), 0, stream,
                               q, k, v, out_bf16, out_fp32, num_patches, num_heads,
                               1.0f, 1.0f, 1.0f);
        } else {
            float q_pow2_scale = 1.0f;
            float post_scale_if_prescaled = scale;
            compute_scale_split(scale, q_pow2_scale, post_scale_if_prescaled);
            hipLaunchKernelGGL((arch_gfx12::vit_wmma_attention_bf16_d72_gfx12_kernel<NW, BK, true>),
                               grid, dim3(NW * 32), 0, stream,
                               q, k, v, out_bf16, out_fp32, num_patches, num_heads,
                               scale, q_pow2_scale, post_scale_if_prescaled);
        }
        g_wmma_attention_launches.fetch_add(1, std::memory_order_relaxed);
    } else if (use_wmma_eligible && device_is_gfx1100()) {
        constexpr int NW = 8;
        constexpr int BK = 64;
        constexpr int BQ = NW * 16;
        const dim3 grid((num_patches + BQ - 1) / BQ, num_heads);
        if (scale == 1.0f) {
            hipLaunchKernelGGL((vit_wmma_attention_bf16_d72_kernel<NW, BK, false>),
                               grid, dim3(NW * 32), 0, stream,
                               q, k, v, out_bf16, out_fp32, num_patches, num_heads,
                               1.0f, 1.0f, 1.0f);
        } else {
            float q_pow2_scale = 1.0f;
            float post_scale_if_prescaled = scale;
            compute_scale_split(scale, q_pow2_scale, post_scale_if_prescaled);
            hipLaunchKernelGGL((vit_wmma_attention_bf16_d72_kernel<NW, BK, true>),
                               grid, dim3(NW * 32), 0, stream,
                               q, k, v, out_bf16, out_fp32, num_patches, num_heads,
                               scale, q_pow2_scale, post_scale_if_prescaled);
        }
        g_wmma_attention_launches.fetch_add(1, std::memory_order_relaxed);
    } else if (head_dim == 72) {
        const dim3 grid((num_patches + 15) / 16, num_heads);
        hipLaunchKernelGGL(vit_tiled_attention_bf16_d72_scalar_kernel, grid, dim3(128), 0, stream,
                           q, k, v, out_bf16, out_fp32, num_patches, num_heads, scale);
    } else {
        const dim3 grid((num_patches + 3) / 4, num_heads);
        hipLaunchKernelGGL(vit_tiled_attention_bf16_generic_kernel, grid, dim3(128), 0, stream,
                           q, k, v, out_bf16, out_fp32, num_patches, num_heads, head_dim, scale);
    }
    checked();
}

void vit_tiled_attention_bf16_scalar(const uint16_t* q,
                                     const uint16_t* k,
                                     const uint16_t* v,
                                     uint16_t* out_bf16,
                                     float* out_fp32,
                                     uint32_t num_patches,
                                     uint32_t num_heads,
                                     uint32_t head_dim,
                                     float scale,
                                     hipStream_t stream) {
    require(q && k && v && (out_bf16 || out_fp32), "null pointer in vit_tiled_attention_bf16_scalar");
    require(num_patches > 0 && num_heads > 0 && head_dim > 0 && head_dim <= 256,
            "invalid dims in vit_tiled_attention_bf16_scalar");
    if (head_dim == 72) {
        const dim3 grid((num_patches + 15) / 16, num_heads);
        hipLaunchKernelGGL(vit_tiled_attention_bf16_d72_scalar_kernel, grid, dim3(128), 0, stream,
                           q, k, v, out_bf16, out_fp32, num_patches, num_heads, scale);
    } else {
        const dim3 grid((num_patches + 3) / 4, num_heads);
        hipLaunchKernelGGL(vit_tiled_attention_bf16_generic_kernel, grid, dim3(128), 0, stream,
                           q, k, v, out_bf16, out_fp32, num_patches, num_heads, head_dim, scale);
    }
    checked();
}

void post_rmsnorm_residual_add(const float* x_proj,
                               const float* norm_w,
                               float* residual,
                               uint32_t rows,
                               uint32_t cols,
                               float eps,
                               hipStream_t stream) {
    require(x_proj && residual && rows > 0 && cols > 0 && eps > 0.0f,
            "invalid args in post_rmsnorm_residual_add");
    hipLaunchKernelGGL(post_rmsnorm_residual_add_kernel, dim3(rows), dim3(kThreads), 0, stream,
                       x_proj, norm_w, residual, cols, eps);
    checked();
}

void geglu_inplace_fp32(float* gate, const float* up, size_t n, hipStream_t stream) {
    require(gate && up && n > 0, "invalid args in geglu_inplace_fp32");
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(geglu_inplace_fp32_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       gate, up, n);
    checked();
}

void geglu_fp32_to_bf16(const float* gate,
                        const float* up,
                        uint16_t* out_bf16,
                        size_t n,
                        hipStream_t stream) {
    require(gate && up && out_bf16 && n > 0, "invalid args in geglu_fp32_to_bf16");
    const bool aligned = ((n & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);
    if (aligned) {
        const size_t n4 = n >> 2;
        const uint32_t blocks = static_cast<uint32_t>((n4 + kThreads - 1) / kThreads);
        hipLaunchKernelGGL(geglu_fp32_to_bf16_vec4_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                           reinterpret_cast<const float4*>(gate),
                           reinterpret_cast<const float4*>(up),
                           reinterpret_cast<uint2*>(out_bf16), n4);
    } else {
        const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
        hipLaunchKernelGGL(geglu_fp32_to_bf16_scalar_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                           gate, up, out_bf16, n);
    }
    checked();
}

void geglu_interleaved_fp32_to_bf16(const float* gate_up,
                                    uint16_t* out_bf16,
                                    uint32_t rows,
                                    uint32_t intermediate_size,
                                    hipStream_t stream) {
    require(gate_up && out_bf16 && rows > 0 && intermediate_size > 0,
            "invalid args in geglu_interleaved_fp32_to_bf16");
    const bool aligned = ((intermediate_size & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);
    if (aligned) {
        const uint32_t i4 = intermediate_size >> 2;
        const dim3 grid((i4 + kThreads - 1) / kThreads, rows);
        hipLaunchKernelGGL(geglu_interleaved_fp32_to_bf16_vec4_kernel, grid, dim3(kThreads), 0, stream,
                           reinterpret_cast<const float4*>(gate_up),
                           reinterpret_cast<uint2*>(out_bf16), i4);
    } else {
        const dim3 grid((intermediate_size + kThreads - 1) / kThreads, rows);
        hipLaunchKernelGGL(geglu_interleaved_fp32_to_bf16_scalar_kernel, grid, dim3(kThreads), 0, stream,
                           gate_up, out_bf16, intermediate_size);
    }
    checked();
}

void spatial_pool_and_std(const float* x,
                          const float* std_bias,
                          const float* std_scale,
                          float* out_fp32,
                          uint32_t grid_h,
                          uint32_t grid_w,
                          uint32_t hidden_size,
                          uint32_t pool_k,
                          hipStream_t stream) {
    require(x && out_fp32, "null pointer in spatial_pool_and_std");
    require(grid_h > 0 && grid_w > 0 && hidden_size > 0 && pool_k > 0,
            "invalid dims in spatial_pool_and_std");
    require((grid_h % pool_k) == 0 && (grid_w % pool_k) == 0,
            "grid dims must be divisible by pool_k");
    require((std_bias == nullptr) == (std_scale == nullptr),
            "std_bias and std_scale must both be present or both null");
    const uint32_t out_h = grid_h / pool_k;
    const uint32_t out_w = grid_w / pool_k;
    const uint32_t n_soft = out_h * out_w;
    const float pool_scale = std::sqrt(static_cast<float>(hidden_size)) /
                             static_cast<float>(pool_k * pool_k);
    const dim3 grid((hidden_size + kThreads - 1) / kThreads, n_soft);
    hipLaunchKernelGGL(spatial_pool_and_std_kernel, grid, dim3(kThreads), 0, stream,
                       x, std_bias, std_scale, out_fp32,
                       grid_w, out_w, hidden_size, pool_k, pool_scale);
    checked();
}

void dequant_q8_0_to_fp32(const void* src, float* dst, size_t num_elements, hipStream_t stream) {
    require(src && dst && num_elements > 0 && (num_elements % 32) == 0,
            "invalid args in dequant_q8_0_to_fp32");
    const uint32_t blocks = static_cast<uint32_t>((num_elements + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(dequant_q8_0_to_fp32_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       static_cast<const unsigned char*>(src), dst, num_elements);
    checked();
}

void cast_f16_to_fp32(const uint16_t* src, float* dst, size_t n, hipStream_t stream) {
    require(src && dst && n > 0, "invalid args in cast_f16_to_fp32");
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(cast_f16_to_fp32_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       src, dst, n);
    checked();
}

void cast_bf16_to_fp32(const uint16_t* src, float* dst, size_t n, hipStream_t stream) {
    require(src && dst && n > 0, "invalid args in cast_bf16_to_fp32");
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(cast_bf16_to_fp32_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       src, dst, n);
    checked();
}

void cast_fp32_to_bf16(const float* src, uint16_t* dst, size_t n, hipStream_t stream) {
    require(src && dst && n > 0, "invalid args in cast_fp32_to_bf16");
    const uint32_t blocks = static_cast<uint32_t>((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(cast_fp32_to_bf16_kernel, dim3(blocks), dim3(kThreads), 0, stream,
                       src, dst, n);
    checked();
}

void add_bias_and_bilinear_pos_embed_2d(float* x,
                                        const float* patch_bias,
                                        const float* pos_tbl,
                                        const int32_t* pos_x,
                                        const int32_t* pos_y,
                                        uint32_t num_patches,
                                        uint32_t grid_w,
                                        uint32_t grid_h,
                                        uint32_t hidden_size,
                                        uint32_t tbl_side,
                                        hipStream_t stream) {
    require(x && pos_tbl && pos_x && pos_y, "null pointer in add_bias_and_bilinear_pos_embed_2d");
    require(num_patches > 0 && grid_w > 0 && grid_h > 0 && hidden_size > 0 && tbl_side > 0,
            "invalid dims in add_bias_and_bilinear_pos_embed_2d");
    const dim3 grid((hidden_size + kThreads - 1) / kThreads, num_patches);
    hipLaunchKernelGGL(add_bias_and_bilinear_pos_embed_2d_kernel, grid, dim3(kThreads), 0, stream,
                       x, patch_bias, pos_tbl, pos_x, pos_y, grid_w, grid_h, hidden_size, tbl_side);
    checked();
}

void layer_norm_fp32(const float* x,
                     const float* weight,
                     const float* bias,
                     float* out,
                     uint32_t rows,
                     uint32_t cols,
                     float eps,
                     hipStream_t stream) {
    require(x && out && rows > 0 && cols > 0 && eps > 0.0f, "invalid args in layer_norm_fp32");
    hipLaunchKernelGGL((layer_norm_kernel<false>), dim3(rows), dim3(kThreads), 0, stream,
                       x, weight, bias, out, cols, eps);
    checked();
}

void layer_norm_fp32_to_bf16(const float* x,
                             const float* weight,
                             const float* bias,
                             uint16_t* out_bf16,
                             uint32_t rows,
                             uint32_t cols,
                             float eps,
                             hipStream_t stream) {
    require(x && out_bf16 && rows > 0 && cols > 0 && eps > 0.0f,
            "invalid args in layer_norm_fp32_to_bf16");
    hipLaunchKernelGGL((layer_norm_kernel<true>), dim3(rows), dim3(kThreads), 0, stream,
                       x, weight, bias, out_bf16, cols, eps);
    checked();
}

void qkv_bias_rope_vision2d_to_bf16(const float* qkv,
                                    const float* qkv_bias,
                                    const int32_t* pos_x,
                                    const int32_t* pos_y,
                                    uint16_t* dst_q,
                                    uint16_t* dst_k,
                                    uint16_t* dst_v,
                                    uint32_t num_patches,
                                    uint32_t num_heads,
                                    uint32_t head_dim,
                                    float rope_theta,
                                    hipStream_t stream) {
    require(qkv && pos_x && pos_y && dst_q && dst_k && dst_v,
            "null pointer in qkv_bias_rope_vision2d_to_bf16");
    require(num_patches > 0 && num_heads > 0 && head_dim > 0 && head_dim <= 256 && (head_dim % 4) == 0,
            "invalid shape in qkv_bias_rope_vision2d_to_bf16");
    require(rope_theta > 0.0f, "invalid rope_theta in qkv_bias_rope_vision2d_to_bf16");
    RopeFreqTable freqs{};
    const uint32_t half_d = head_dim >> 1;
    const uint32_t quarter_d = head_dim >> 2;
    const double theta_d = static_cast<double>(rope_theta);
    const double inv_half = -2.0 / static_cast<double>(half_d);
    for (uint32_t j = 0; j < quarter_d; ++j) {
        freqs.inv_freq[j] = static_cast<float>(std::pow(theta_d, static_cast<double>(j) * inv_half));
    }
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 3) / 4);
    hipLaunchKernelGGL(qkv_bias_rope_vision2d_to_bf16_kernel, dim3(blocks, 3), dim3(128), 0, stream,
                       qkv, qkv_bias, pos_x, pos_y, dst_q, dst_k, dst_v,
                       num_patches, num_heads, head_dim, freqs);
    checked();
}

void bias_gelu_fp32(const float* x,
                    const float* bias,
                    float* out_fp32,
                    uint32_t rows,
                    uint32_t cols,
                    GeluMode mode,
                    hipStream_t stream) {
    require(x && out_fp32 && rows > 0 && cols > 0, "invalid args in bias_gelu_fp32");
    const bool aligned = ((cols & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                         (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_fp32) & 15u) == 0u);
    if (aligned) {
        const uint32_t cols4 = cols >> 2;
        const dim3 grid((cols4 + kThreads - 1) / kThreads, rows);
        if (mode == GeluMode::tanh_approx) {
            hipLaunchKernelGGL((bias_gelu_vec4_kernel<GeluMode::tanh_approx, false>),
                               grid, dim3(kThreads), 0, stream,
                               reinterpret_cast<const float4*>(x),
                               reinterpret_cast<const float4*>(bias), out_fp32, cols4);
        } else {
            hipLaunchKernelGGL((bias_gelu_vec4_kernel<GeluMode::exact_erf, false>),
                               grid, dim3(kThreads), 0, stream,
                               reinterpret_cast<const float4*>(x),
                               reinterpret_cast<const float4*>(bias), out_fp32, cols4);
        }
    } else {
        const dim3 grid((cols + kThreads - 1) / kThreads, rows);
        if (mode == GeluMode::tanh_approx) {
            hipLaunchKernelGGL((bias_gelu_scalar_kernel<GeluMode::tanh_approx, false>),
                               grid, dim3(kThreads), 0, stream, x, bias, out_fp32, cols);
        } else {
            hipLaunchKernelGGL((bias_gelu_scalar_kernel<GeluMode::exact_erf, false>),
                               grid, dim3(kThreads), 0, stream, x, bias, out_fp32, cols);
        }
    }
    checked();
}

void bias_gelu_fp32_to_bf16(const float* x,
                            const float* bias,
                            uint16_t* out_bf16,
                            uint32_t rows,
                            uint32_t cols,
                            GeluMode mode,
                            hipStream_t stream) {
    require(x && out_bf16 && rows > 0 && cols > 0, "invalid args in bias_gelu_fp32_to_bf16");
    const bool aligned = ((cols & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                         (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);
    if (aligned) {
        const uint32_t cols4 = cols >> 2;
        const dim3 grid((cols4 + kThreads - 1) / kThreads, rows);
        if (mode == GeluMode::tanh_approx) {
            hipLaunchKernelGGL((bias_gelu_vec4_kernel<GeluMode::tanh_approx, true>),
                               grid, dim3(kThreads), 0, stream,
                               reinterpret_cast<const float4*>(x),
                               reinterpret_cast<const float4*>(bias), out_bf16, cols4);
        } else {
            hipLaunchKernelGGL((bias_gelu_vec4_kernel<GeluMode::exact_erf, true>),
                               grid, dim3(kThreads), 0, stream,
                               reinterpret_cast<const float4*>(x),
                               reinterpret_cast<const float4*>(bias), out_bf16, cols4);
        }
    } else {
        const dim3 grid((cols + kThreads - 1) / kThreads, rows);
        if (mode == GeluMode::tanh_approx) {
            hipLaunchKernelGGL((bias_gelu_scalar_kernel<GeluMode::tanh_approx, true>),
                               grid, dim3(kThreads), 0, stream, x, bias, out_bf16, cols);
        } else {
            hipLaunchKernelGGL((bias_gelu_scalar_kernel<GeluMode::exact_erf, true>),
                               grid, dim3(kThreads), 0, stream, x, bias, out_bf16, cols);
        }
    }
    checked();
}

void bias_gelu_tanh_fp32_to_bf16(const float* x,
                                 const float* bias,
                                 uint16_t* out_bf16,
                                 uint32_t rows,
                                 uint32_t cols,
                                 hipStream_t stream) {
    bias_gelu_fp32_to_bf16(x, bias, out_bf16, rows, cols, GeluMode::tanh_approx, stream);
}

void bias_gelu_erf_fp32_to_bf16(const float* x,
                                const float* bias,
                                uint16_t* out_bf16,
                                uint32_t rows,
                                uint32_t cols,
                                hipStream_t stream) {
    bias_gelu_fp32_to_bf16(x, bias, out_bf16, rows, cols, GeluMode::exact_erf, stream);
}

void bias_residual_add_fp32(const float* x,
                            const float* bias,
                            float* residual,
                            uint32_t rows,
                            uint32_t cols,
                            hipStream_t stream) {
    require(x && residual && rows > 0 && cols > 0, "invalid args in bias_residual_add_fp32");
    const bool aligned = ((cols & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                         (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u);
    if (aligned) {
        const uint32_t cols4 = cols >> 2;
        const dim3 grid((cols4 + kThreads - 1) / kThreads, rows);
        hipLaunchKernelGGL(bias_residual_add_fp32_vec4_kernel, grid, dim3(kThreads), 0, stream,
                           reinterpret_cast<const float4*>(x),
                           reinterpret_cast<const float4*>(bias),
                           reinterpret_cast<float4*>(residual), cols4);
    } else {
        const dim3 grid((cols + kThreads - 1) / kThreads, rows);
        hipLaunchKernelGGL(bias_residual_add_fp32_scalar_kernel, grid, dim3(kThreads), 0, stream,
                           x, bias, residual, cols);
    }
    checked();
}

} // namespace g4::vision_gpu
