#include "g4/vision.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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
                                   float rope_theta) {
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
        const double theta_d = static_cast<double>(rope_theta);
        const double inv_half = -2.0 / static_cast<double>(half_d);

        for (uint32_t j = lane; j < quarter_d; j += 32) {
            const float inv_freq = static_cast<float>(pow(theta_d, static_cast<double>(j) * inv_half));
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

// Specialized tiled online ViT bidirectional self-attention for Gemma 4 head_dim=72.
// 128 threads = 16 query rows (BQ=16) x 8 lanes/row (9 dims/lane -> 18 VGPRs for Q+O).
// Tiles K and V in BK=32 blocks in LDS (9.5 KiB total, stride 74 avoids bank conflicts).
// ZERO O(S^2) VRAM materialization; exact FP32 online softmax & V accumulation.
__global__ __launch_bounds__(128)
void vit_tiled_attention_bf16_d72_kernel(const uint16_t* __restrict__ q,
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
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            l *= alpha;
            #pragma unroll
            for (int j = 0; j < 9; ++j) {
                o_reg[j] *= alpha;
            }
            m = new_m;

            for (uint32_t tk = 0; tk < tile_len; ++tk) {
                const float p = expf(sc[tk] - m);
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
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = expf(dot - new_m);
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

__global__ __launch_bounds__(kThreads)
void geglu_inplace_fp32_kernel(float* __restrict__ gate,
                               const float* __restrict__ up,
                               size_t n) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) {
        const float u = gate[i];
        const float inner = kSqrt2OverPi * (u + kCoeff * u * u * u);
        const float g = 0.5f * u * (1.0f + tanhf(inner));
        gate[i] = g * up[i];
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

} // namespace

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
    const uint64_t total_pairs = uint64_t(num_patches) * num_heads;
    const uint32_t blocks = static_cast<uint32_t>((total_pairs + 3) / 4);
    hipLaunchKernelGGL(qk_norm_rope2d_to_bf16_kernel, dim3(blocks), dim3(128), 0, stream,
                       src, norm_w, pos_x, pos_y, dst,
                       num_patches, num_heads, head_dim, eps, rope_theta);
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
    if (head_dim == 72) {
        const dim3 grid((num_patches + 15) / 16, num_heads);
        hipLaunchKernelGGL(vit_tiled_attention_bf16_d72_kernel, grid, dim3(128), 0, stream,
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

} // namespace g4::vision_gpu
