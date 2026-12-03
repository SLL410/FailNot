#include "g4/models/gemma4_31b_kernels.hpp"
#include "g4/models/gemma4_31b_blas.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace g4::gpu {
namespace {

void check_hip(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("gemma4_31b_kernels HIP: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("gemma4_31b_kernels: ") + msg);
}

__device__ __forceinline__ float wave_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float s_wave[8];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    v = wave_sum_32(v);
    if (lane == 0) s_wave[wave] = v;
    __syncthreads();
    float total = 0.0f;
    if (wave == 0) {
        total = (lane < 8) ? s_wave[lane] : 0.0f;
        total = wave_sum_32(total);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    const float result = s_wave[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ uint32_t load_u32_unaligned2(const unsigned char* p) {
    uint32_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
    return v;
}

__device__ __forceinline__ uint16_t load_u16_aligned2(const unsigned char* p) {
    uint16_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
    return v;
}

__device__ __forceinline__ float load_q4_scale(const unsigned char* p) {
    __half_raw raw;
    raw.x = load_u16_aligned2(p);
    return __half2float(__half(raw));
}

__device__ __forceinline__ float4 load_f4(const float* p) {
    float4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Bitwise-exact Q4_0 nibble dequantization (unsigned 0..15 XOR 0x88888888 -> signed -8..+7).
// Produces a[0..3] for low nibbles (cols 0..3) and a[4..7] for high nibbles (cols 16..19).
__device__ __forceinline__ void dequant8_q4(float d, uint32_t q, float a[8]) {
    const uint32_t qs = q ^ 0x88888888u;
    a[0] = d * float(int32_t(qs << 28) >> 28);
    a[1] = d * float(int32_t(qs << 20) >> 28);
    a[2] = d * float(int32_t(qs << 12) >> 28);
    a[3] = d * float(int32_t(qs << 4) >> 28);
    a[4] = d * float(int32_t(qs << 24) >> 28);
    a[5] = d * float(int32_t(qs << 16) >> 28);
    a[6] = d * float(int32_t(qs << 8) >> 28);
    a[7] = d * float(int32_t(qs) >> 28);
}

__device__ __forceinline__ float gelu_tanh_exact(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// ============================================================================
// 1. Norms & Dense Residual Fusions
// ============================================================================

template<int Cols, bool WriteFp16>
__global__ __launch_bounds__(256)
void rms_norm_fixed_kernel(const float* __restrict__ x, const float* __restrict__ w,
                           float* __restrict__ out, _Float16* __restrict__ out_fp16,
                           float eps) {
    constexpr int kElems = Cols / 256;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(row) * Cols;
    float* yr = out + size_t(row) * Cols;
    _Float16* yh = WriteFp16 ? (out_fp16 + size_t(row) * Cols) : nullptr;

    float v[kElems];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float val = xr[i * 256 + tid];
        v[i] = val;
        sum_sq = __builtin_fmaf(val, val, sum_sq);
    }
    const float total = block_sum_256(sum_sq);
    const float inv = rsqrtf(total / float(Cols) + eps);
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const int col = i * 256 + tid;
        const float norm = v[i] * inv;
        const float res = w ? (norm * w[col]) : norm;
        yr[col] = res;
        if constexpr (WriteFp16) yh[col] = static_cast<_Float16>(res);
    }
}

__global__ __launch_bounds__(256)
void rms_norm_generic_kernel(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ out, _Float16* __restrict__ out_fp16,
                             int cols, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(row) * cols;
    float* yr = out + size_t(row) * cols;
    _Float16* yh = out_fp16 ? (out_fp16 + size_t(row) * cols) : nullptr;

    float sum_sq = 0.0f;
    for (int col = tid; col < cols; col += 256) {
        const float val = xr[col];
        sum_sq = __builtin_fmaf(val, val, sum_sq);
    }
    const float total = block_sum_256(sum_sq);
    const float inv = rsqrtf(total / float(cols) + eps);
    for (int col = tid; col < cols; col += 256) {
        const float norm = xr[col] * inv;
        const float res = w ? (norm * w[col]) : norm;
        yr[col] = res;
        if (yh) yh[col] = static_cast<_Float16>(res);
    }
}

template<int Cols, bool WriteFp32, bool WriteFp16>
__global__ __launch_bounds__(256)
void post_attn_norm_dense_fixed_kernel(const float* __restrict__ att_raw,
                                       const float* __restrict__ post_w,
                                       const float* __restrict__ res_in,
                                       const float* __restrict__ ffn_w,
                                       float* __restrict__ res_out,
                                       float* __restrict__ ffn_in,
                                       _Float16* __restrict__ out_fp16,
                                       float eps) {
    constexpr int kElems = Cols / 256;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = size_t(row) * Cols;

    float a[kElems];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float val = att_raw[base + i * 256 + tid];
        a[i] = val;
        sum_sq1 = __builtin_fmaf(val, val, sum_sq1);
    }
    const float inv1 = rsqrtf(block_sum_256(sum_sq1) / float(Cols) + eps);

    float sum_sq2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const int col = i * 256 + tid;
        const float normed = (a[i] * inv1) * post_w[col];
        const float res = res_in[base + col] + normed;
        a[i] = res;
        res_out[base + col] = res;
        sum_sq2 = __builtin_fmaf(res, res, sum_sq2);
    }
    const float inv2 = rsqrtf(block_sum_256(sum_sq2) / float(Cols) + eps);

    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const int col = i * 256 + tid;
        const float fin = (a[i] * inv2) * ffn_w[col];
        if constexpr (WriteFp32) ffn_in[base + col] = fin;
        if constexpr (WriteFp16) out_fp16[base + col] = static_cast<_Float16>(fin);
    }
}

__global__ __launch_bounds__(256)
void post_attn_norm_dense_generic_kernel(const float* __restrict__ att_raw,
                                         const float* __restrict__ post_w,
                                         const float* __restrict__ res_in,
                                         const float* __restrict__ ffn_w,
                                         float* __restrict__ res_out,
                                         float* __restrict__ ffn_in,
                                         _Float16* __restrict__ out_fp16,
                                         int cols, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = size_t(row) * cols;

    float sum_sq1 = 0.0f;
    for (int col = tid; col < cols; col += 256) {
        const float val = att_raw[base + col];
        sum_sq1 = __builtin_fmaf(val, val, sum_sq1);
    }
    const float inv1 = rsqrtf(block_sum_256(sum_sq1) / float(cols) + eps);

    float sum_sq2 = 0.0f;
    for (int col = tid; col < cols; col += 256) {
        const float res = res_in[base + col] + (att_raw[base + col] * inv1) * post_w[col];
        res_out[base + col] = res;
        sum_sq2 = __builtin_fmaf(res, res, sum_sq2);
    }
    const float inv2 = rsqrtf(block_sum_256(sum_sq2) / float(cols) + eps);

    for (int col = tid; col < cols; col += 256) {
        const float fin = (res_out[base + col] * inv2) * ffn_w[col];
        if (ffn_in) ffn_in[base + col] = fin;
        if (out_fp16) out_fp16[base + col] = static_cast<_Float16>(fin);
    }
}

template<int Cols, bool WriteFp32, bool WriteFp16>
__global__ __launch_bounds__(256)
void ffn_finish_dense_fixed_kernel(const float* __restrict__ ffn_raw,
                                   const float* __restrict__ post_w,
                                   const float* __restrict__ res_in,
                                   const float* __restrict__ layer_scale,
                                   const float* __restrict__ next_norm_w,
                                   float* __restrict__ out,
                                   float* __restrict__ next_norm_out,
                                   _Float16* __restrict__ out_fp16,
                                   float eps) {
    constexpr int kElems = Cols / 256;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = size_t(row) * Cols;
    const float sc = layer_scale ? layer_scale[0] : 1.0f;

    float f[kElems];
    float sum_sq1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        const float val = ffn_raw[base + i * 256 + tid];
        f[i] = val;
        sum_sq1 = __builtin_fmaf(val, val, sum_sq1);
    }
    const float inv1 = rsqrtf(block_sum_256(sum_sq1) / float(Cols) + eps);

    if (next_norm_w != nullptr) {
        float sum_sq2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const int col = i * 256 + tid;
            const float val = (res_in[base + col] + (f[i] * inv1) * post_w[col]) * sc;
            f[i] = val;
            out[base + col] = val;
            sum_sq2 = __builtin_fmaf(val, val, sum_sq2);
        }
        const float inv2 = rsqrtf(block_sum_256(sum_sq2) / float(Cols) + eps);
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const int col = i * 256 + tid;
            const float nn = (f[i] * inv2) * next_norm_w[col];
            if constexpr (WriteFp32) next_norm_out[base + col] = nn;
            if constexpr (WriteFp16) out_fp16[base + col] = static_cast<_Float16>(nn);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < kElems; ++i) {
            const int col = i * 256 + tid;
            const float val = (res_in[base + col] + (f[i] * inv1) * post_w[col]) * sc;
            out[base + col] = val;
            if constexpr (WriteFp16) out_fp16[base + col] = static_cast<_Float16>(val);
        }
    }
}

__global__ __launch_bounds__(256)
void ffn_finish_dense_generic_kernel(const float* __restrict__ ffn_raw,
                                     const float* __restrict__ post_w,
                                     const float* __restrict__ res_in,
                                     const float* __restrict__ layer_scale,
                                     const float* __restrict__ next_norm_w,
                                     float* __restrict__ out,
                                     float* __restrict__ next_norm_out,
                                     _Float16* __restrict__ out_fp16,
                                     int cols, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = size_t(row) * cols;
    const float sc = layer_scale ? layer_scale[0] : 1.0f;

    float sum_sq1 = 0.0f;
    for (int col = tid; col < cols; col += 256) {
        const float val = ffn_raw[base + col];
        sum_sq1 = __builtin_fmaf(val, val, sum_sq1);
    }
    const float inv1 = rsqrtf(block_sum_256(sum_sq1) / float(cols) + eps);

    float sum_sq2 = 0.0f;
    const bool do_next = (next_norm_w != nullptr) && (next_norm_out != nullptr || out_fp16 != nullptr);
    for (int col = tid; col < cols; col += 256) {
        const float val = (res_in[base + col] + (ffn_raw[base + col] * inv1) * post_w[col]) * sc;
        out[base + col] = val;
        if (do_next) {
            sum_sq2 = __builtin_fmaf(val, val, sum_sq2);
        } else if (out_fp16) {
            out_fp16[base + col] = static_cast<_Float16>(val);
        }
    }
    if (do_next) {
        const float inv2 = rsqrtf(block_sum_256(sum_sq2) / float(cols) + eps);
        for (int col = tid; col < cols; col += 256) {
            const float nn = (out[base + col] * inv2) * next_norm_w[col];
            if (next_norm_out) next_norm_out[base + col] = nn;
            if (out_fp16) out_fp16[base + col] = static_cast<_Float16>(nn);
        }
    }
}

// ============================================================================
// 2. Single-Weight-Read Q4_0 Matvec (Batch = 1..8)
// ============================================================================

// 2-row-per-wave Q4_0 matvec: reads 2 weight rows simultaneously (2x memory-level parallelism)
// while reusing every loaded float4 of x across BOTH rows (2x fewer x loads)!
template<int B>
__device__ __forceinline__ void q4_row2_dot_batch(const unsigned char* __restrict__ row0_ptr,
                                                  const unsigned char* __restrict__ row1_ptr,
                                                  bool has_row1,
                                                  const float* __restrict__ x,
                                                  int cols,
                                                  float out0[B], float out1[B]) {
    const int lane = threadIdx.x & 31;
    const int word = lane & 3;       // 0..3 -> 4 bytes = 4 lo + 4 hi nibbles
    const int blk_lane = lane >> 2;  // 0..7 -> 8 consecutive Q4_0 blocks per wave iter
    const int blocks = cols >> 5;

    if constexpr (B == 1) {
        float a0_0 = 0, a0_1 = 0, a0_2 = 0, a0_3 = 0;
        float a1_0 = 0, a1_1 = 0, a1_2 = 0, a1_3 = 0;
        for (int qb = blk_lane; qb < blocks; qb += 8) {
            const unsigned char* bp0 = row0_ptr + size_t(qb) * 18;
            const float d0 = load_q4_scale(bp0);
            const uint32_t q0 = load_u32_unaligned2(bp0 + 2 + word * 4);
            float w0[8];
            dequant8_q4(d0, q0, w0);

            float w1[8];
            if (has_row1) {
                const unsigned char* bp1 = row1_ptr + size_t(qb) * 18;
                const float d1 = load_q4_scale(bp1);
                const uint32_t q1 = load_u32_unaligned2(bp1 + 2 + word * 4);
                dequant8_q4(d1, q1, w1);
            }

            const int c_lo = (qb << 5) + (word << 2);
            const float4 lo = load_f4(x + c_lo);
            const float4 hi = load_f4(x + c_lo + 16);

            a0_0 = __builtin_fmaf(w0[0], lo.x, a0_0);
            a0_1 = __builtin_fmaf(w0[1], lo.y, a0_1);
            a0_2 = __builtin_fmaf(w0[2], lo.z, a0_2);
            a0_3 = __builtin_fmaf(w0[3], lo.w, a0_3);
            a0_0 = __builtin_fmaf(w0[4], hi.x, a0_0);
            a0_1 = __builtin_fmaf(w0[5], hi.y, a0_1);
            a0_2 = __builtin_fmaf(w0[6], hi.z, a0_2);
            a0_3 = __builtin_fmaf(w0[7], hi.w, a0_3);

            if (has_row1) {
                a1_0 = __builtin_fmaf(w1[0], lo.x, a1_0);
                a1_1 = __builtin_fmaf(w1[1], lo.y, a1_1);
                a1_2 = __builtin_fmaf(w1[2], lo.z, a1_2);
                a1_3 = __builtin_fmaf(w1[3], lo.w, a1_3);
                a1_0 = __builtin_fmaf(w1[4], hi.x, a1_0);
                a1_1 = __builtin_fmaf(w1[5], hi.y, a1_1);
                a1_2 = __builtin_fmaf(w1[6], hi.z, a1_2);
                a1_3 = __builtin_fmaf(w1[7], hi.w, a1_3);
            }
        }
        out0[0] = wave_sum_32((a0_0 + a0_1) + (a0_2 + a0_3));
        out1[0] = has_row1 ? wave_sum_32((a1_0 + a1_1) + (a1_2 + a1_3)) : 0.0f;
    } else {
        float acc0[B]{};
        float acc1[B]{};
        for (int qb = blk_lane; qb < blocks; qb += 8) {
            const unsigned char* bp0 = row0_ptr + size_t(qb) * 18;
            const float d0 = load_q4_scale(bp0);
            const uint32_t q0 = load_u32_unaligned2(bp0 + 2 + word * 4);
            float w0[8];
            dequant8_q4(d0, q0, w0);

            float w1[8];
            if (has_row1) {
                const unsigned char* bp1 = row1_ptr + size_t(qb) * 18;
                const float d1 = load_q4_scale(bp1);
                const uint32_t q1 = load_u32_unaligned2(bp1 + 2 + word * 4);
                dequant8_q4(d1, q1, w1);
            }

            const int c_lo = (qb << 5) + (word << 2);
            #pragma unroll
            for (int b = 0; b < B; ++b) {
                const float* xb = x + size_t(b) * cols;
                const float4 lo = load_f4(xb + c_lo);
                const float4 hi = load_f4(xb + c_lo + 16);

                float t0 = acc0[b];
                t0 = __builtin_fmaf(w0[0], lo.x, t0);
                t0 = __builtin_fmaf(w0[1], lo.y, t0);
                t0 = __builtin_fmaf(w0[2], lo.z, t0);
                t0 = __builtin_fmaf(w0[3], lo.w, t0);
                t0 = __builtin_fmaf(w0[4], hi.x, t0);
                t0 = __builtin_fmaf(w0[5], hi.y, t0);
                t0 = __builtin_fmaf(w0[6], hi.z, t0);
                t0 = __builtin_fmaf(w0[7], hi.w, t0);
                acc0[b] = t0;

                if (has_row1) {
                    float t1 = acc1[b];
                    t1 = __builtin_fmaf(w1[0], lo.x, t1);
                    t1 = __builtin_fmaf(w1[1], lo.y, t1);
                    t1 = __builtin_fmaf(w1[2], lo.z, t1);
                    t1 = __builtin_fmaf(w1[3], lo.w, t1);
                    t1 = __builtin_fmaf(w1[4], hi.x, t1);
                    t1 = __builtin_fmaf(w1[5], hi.y, t1);
                    t1 = __builtin_fmaf(w1[6], hi.z, t1);
                    t1 = __builtin_fmaf(w1[7], hi.w, t1);
                    acc1[b] = t1;
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            out0[b] = wave_sum_32(acc0[b]);
            out1[b] = has_row1 ? wave_sum_32(acc1[b]) : 0.0f;
        }
    }
}

template<int B>
__global__ __launch_bounds__(128)
void q4_matvec_batch_kernel(const unsigned char* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int rows, int cols) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = int(blockIdx.x) * 8 + wave * 2;
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = (row1 < rows);

    const size_t row_bytes = size_t(cols >> 5) * 18;
    float res0[B], res1[B];
    q4_row2_dot_batch<B>(w + size_t(row0) * row_bytes,
                         has_row1 ? (w + size_t(row1) * row_bytes) : nullptr,
                         has_row1, x, cols, res0, res1);

    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            y[size_t(b) * rows + row0] = res0[b];
            if (has_row1) y[size_t(b) * rows + row1] = res1[b];
        }
    }
}

struct MultiProjDesc31B {
    const unsigned char* weights[3]{};
    float* output[3]{};
    int rows[3]{};
    uint32_t tile_ends[3]{};
    int count = 0;
};

template<int B>
__global__ __launch_bounds__(128)
void q4_multi_proj_kernel(MultiProjDesc31B desc, const float* __restrict__ x, int cols) {
    const uint32_t tile = blockIdx.x;
    int p = 0;
    uint32_t local_tile = tile;
    if (tile >= desc.tile_ends[0]) {
        if (desc.count > 2 && tile >= desc.tile_ends[1]) {
            p = 2;
            local_tile = tile - desc.tile_ends[1];
        } else {
            p = 1;
            local_tile = tile - desc.tile_ends[0];
        }
    }
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = int(local_tile) * 8 + wave * 2;
    const int rows = desc.rows[p];
    if (row0 >= rows) return;
    const int row1 = row0 + 1;
    const bool has_row1 = (row1 < rows);

    const size_t row_bytes = size_t(cols >> 5) * 18;
    float res0[B], res1[B];
    q4_row2_dot_batch<B>(desc.weights[p] + size_t(row0) * row_bytes,
                         has_row1 ? (desc.weights[p] + size_t(row1) * row_bytes) : nullptr,
                         has_row1, x, cols, res0, res1);

    if (lane == 0) {
        float* y = desc.output[p];
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            y[size_t(b) * rows + row0] = res0[b];
            if (has_row1) y[size_t(b) * rows + row1] = res1[b];
        }
    }
}

// Single weight & input read for fused gate + up + exact tanh-GeGLU.
template<int B>
__global__ __launch_bounds__(128)
void q4_gate_up_gelu_kernel(const unsigned char* __restrict__ w_gate,
                            const unsigned char* __restrict__ w_up,
                            const float* __restrict__ x,
                            float* __restrict__ out,
                            int rows, int cols) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 4 + wave;
    if (row >= rows) return;

    const int word = lane & 3;
    const int blk_lane = lane >> 2;
    const int blocks = cols >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* gp = w_gate + size_t(row) * row_bytes;
    const unsigned char* up = w_up + size_t(row) * row_bytes;

    float acc_g[B]{};
    float acc_u[B]{};

    for (int qb = blk_lane; qb < blocks; qb += 8) {
        const unsigned char* bg = gp + size_t(qb) * 18;
        const unsigned char* bu = up + size_t(qb) * 18;
        const float dg = load_q4_scale(bg);
        const float du = load_q4_scale(bu);
        const uint32_t qg = load_u32_unaligned2(bg + 2 + word * 4);
        const uint32_t qu = load_u32_unaligned2(bu + 2 + word * 4);
        float ag[8], au[8];
        dequant8_q4(dg, qg, ag);
        dequant8_q4(du, qu, au);
        const int c_lo = (qb << 5) + (word << 2);
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const float* xb = x + size_t(b) * cols;
            const float4 lo = load_f4(xb + c_lo);
            const float4 hi = load_f4(xb + c_lo + 16);

            float g = acc_g[b];
            g = __builtin_fmaf(ag[0], lo.x, g);
            g = __builtin_fmaf(ag[1], lo.y, g);
            g = __builtin_fmaf(ag[2], lo.z, g);
            g = __builtin_fmaf(ag[3], lo.w, g);
            g = __builtin_fmaf(ag[4], hi.x, g);
            g = __builtin_fmaf(ag[5], hi.y, g);
            g = __builtin_fmaf(ag[6], hi.z, g);
            g = __builtin_fmaf(ag[7], hi.w, g);
            acc_g[b] = g;

            float u = acc_u[b];
            u = __builtin_fmaf(au[0], lo.x, u);
            u = __builtin_fmaf(au[1], lo.y, u);
            u = __builtin_fmaf(au[2], lo.z, u);
            u = __builtin_fmaf(au[3], lo.w, u);
            u = __builtin_fmaf(au[4], hi.x, u);
            u = __builtin_fmaf(au[5], hi.y, u);
            u = __builtin_fmaf(au[6], hi.z, u);
            u = __builtin_fmaf(au[7], hi.w, u);
            acc_u[b] = u;
        }
    }

    #pragma unroll
    for (int b = 0; b < B; ++b) {
        const float gv = wave_sum_32(acc_g[b]);
        const float uv = wave_sum_32(acc_u[b]);
        if (lane == 0) {
            out[size_t(b) * rows + row] = gelu_tanh_exact(gv) * uv;
        }
    }
}

// ============================================================================
// 3. Fused Register-Dequant Q4_0 WMMA Small-N GEMM (Batch = 2..16)
//    Native RDNA3 (gfx11 16-elem w32) AND RDNA4 (gfx12 8-elem w32_gfx12)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define G4_31B_WMMA_GFX12 1
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define G4_31B_WMMA_GFX11 1
#endif

using Half2_31B = _Float16 __attribute__((ext_vector_type(2)));

// Bit-exact packed FP16 Q4_0 nibble unpacker: 0x6400 | nib = 1024 + nib in FP16;
// subtracting 1032 gives exact [-8..+7] in FP16, then packed-FP16 mul by scale.
template<int Shift>
__device__ __forceinline__ Half2_31B q4_unpack_half2(uint32_t q, Half2_31B d2) {
    const uint32_t bits = 0x64006400u | ((q >> Shift) & 15u) | (((q >> (Shift + 8)) & 15u) << 16);
    const Half2_31B ints = __builtin_bit_cast(Half2_31B, bits) - Half2_31B{_Float16(1032.0f), _Float16(1032.0f)};
    return ints * d2;
}

// 4 waves (128 threads) per CTA -> 64 output rows x <=16 batch columns.
// Direct Q4_0 load with packed-FP16 nibble unpack + 2-block (64-K) cooperative X_hi/X_lo LDS
// (4.2 KiB LDS -> high occupancy, half the barriers).
// Native RDNA3 (gfx11 16-elem w32) AND RDNA4 (gfx12 8-elem w32_gfx12) WMMA with dual-half FP32 precision.
__global__ __launch_bounds__(128)
void q4_wmma_small_n_kernel(const unsigned char* __restrict__ w,
                            const float* __restrict__ x,
                            float* __restrict__ y,
                            int rows, int cols, int batch) {
#if defined(G4_31B_WMMA_GFX12) || defined(G4_31B_WMMA_GFX11)
    using Float8 = float __attribute__((ext_vector_type(8)));
#if defined(G4_31B_WMMA_GFX12)
    using HalfFrag = _Float16 __attribute__((ext_vector_type(8)));
#else
    using HalfFrag = _Float16 __attribute__((ext_vector_type(16)));
#endif

    // 2 Q4_0 blocks (64 K) staged in LDS: 2 * 16 * 66 * 2 = 4,224 B (~4.1 KiB)
    __shared__ _Float16 s_x_hi[16][66];
    __shared__ _Float16 s_x_lo[16][66];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_wave = lane >> 4; // 0 or 1

    const int m0 = int(blockIdx.x) * 64 + wave * 16;
    const int row_a = m0 + lane16;
    const int blocks = cols >> 5;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* w_row = (row_a < rows) ? (w + size_t(row_a) * row_bytes) : nullptr;

    Float8 accum{};
    Float8 partial{};
    Float8 corr{};

    for (int qb0 = 0; qb0 < blocks; qb0 += 2) {
        const int nb = min(2, blocks - qb0);
        const int k0 = qb0 << 5;
        const int k_span = nb << 5;

        // 128 threads load 16*64 = 1024 floats (8 floats/thread) into LDS.
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int idx = tid + step * 128; // 0..1023
            const int bn = idx >> 6;          // 0..15
            const int kk = idx & 63;          // 0..63
            if (bn < batch && kk < k_span) {
                const float xv = x[size_t(bn) * cols + k0 + kk];
                const _Float16 hi = _Float16(xv);
                const _Float16 lo = _Float16((xv - float(hi)) * 256.0f);
                s_x_hi[bn][kk] = hi;
                s_x_lo[bn][kk] = lo;
            } else {
                s_x_hi[bn][kk] = _Float16(0.0f);
                s_x_lo[bn][kk] = _Float16(0.0f);
            }
        }
        __syncthreads();

        for (int ib = 0; ib < nb; ++ib) {
            const int qb = qb0 + ib;
            const int kk_base = ib << 5;
            HalfFrag a0{}, a1{};
            HalfFrag b0_hi{}, b1_hi{}, b0_lo{}, b1_lo{};

#if defined(G4_31B_WMMA_GFX12)
            const int k_sub = half_wave * 8;
            if (w_row) {
                const unsigned char* bp = w_row + size_t(qb) * 18;
                const uint16_t sc = load_u16_aligned2(bp);
                const Half2_31B d2 = __builtin_bit_cast(Half2_31B, uint32_t(sc) | (uint32_t(sc) << 16));
                const uint32_t q0 = load_u32_unaligned2(bp + 2 + k_sub);
                const uint32_t q1 = load_u32_unaligned2(bp + 2 + k_sub + 4);
                const Half2_31B lo0 = q4_unpack_half2<0>(q0, d2);
                const Half2_31B lo1 = q4_unpack_half2<16>(q0, d2);
                const Half2_31B lo2 = q4_unpack_half2<0>(q1, d2);
                const Half2_31B lo3 = q4_unpack_half2<16>(q1, d2);
                const Half2_31B hi0 = q4_unpack_half2<4>(q0, d2);
                const Half2_31B hi1 = q4_unpack_half2<20>(q0, d2);
                const Half2_31B hi2 = q4_unpack_half2<4>(q1, d2);
                const Half2_31B hi3 = q4_unpack_half2<20>(q1, d2);
                a0 = {lo0[0], lo0[1], lo1[0], lo1[1], lo2[0], lo2[1], lo3[0], lo3[1]};
                a1 = {hi0[0], hi0[1], hi1[0], hi1[1], hi2[0], hi2[1], hi3[0], hi3[1]};
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0_hi[i] = s_x_hi[lane16][kk_base + k_sub + i];
                b1_hi[i] = s_x_hi[lane16][kk_base + 16 + k_sub + i];
                b0_lo[i] = s_x_lo[lane16][kk_base + k_sub + i];
                b1_lo[i] = s_x_lo[lane16][kk_base + 16 + k_sub + i];
            }
            partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0_hi, partial);
            partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1_hi, partial);
            corr    = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0_lo, corr);
            corr    = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1_lo, corr);
#else
            if (w_row) {
                const unsigned char* bp = w_row + size_t(qb) * 18;
                const uint16_t sc = load_u16_aligned2(bp);
                const Half2_31B d2 = __builtin_bit_cast(Half2_31B, uint32_t(sc) | (uint32_t(sc) << 16));
                #pragma unroll
                for (int widx = 0; widx < 4; ++widx) {
                    const uint32_t q = load_u32_unaligned2(bp + 2 + widx * 4);
                    const Half2_31B lo0 = q4_unpack_half2<0>(q, d2);
                    const Half2_31B lo1 = q4_unpack_half2<16>(q, d2);
                    const Half2_31B hi0 = q4_unpack_half2<4>(q, d2);
                    const Half2_31B hi1 = q4_unpack_half2<20>(q, d2);
                    a0[widx * 4 + 0] = lo0[0]; a0[widx * 4 + 1] = lo0[1];
                    a0[widx * 4 + 2] = lo1[0]; a0[widx * 4 + 3] = lo1[1];
                    a1[widx * 4 + 0] = hi0[0]; a1[widx * 4 + 1] = hi0[1];
                    a1[widx * 4 + 2] = hi1[0]; a1[widx * 4 + 3] = hi1[1];
                }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                b0_hi[i] = s_x_hi[lane16][kk_base + i];
                b1_hi[i] = s_x_hi[lane16][kk_base + 16 + i];
                b0_lo[i] = s_x_lo[lane16][kk_base + i];
                b1_lo[i] = s_x_lo[lane16][kk_base + 16 + i];
            }
            partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0_hi, partial);
            partial = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1_hi, partial);
            corr    = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0_lo, corr);
            corr    = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1_lo, corr);
#endif
        }

        // Flush into FP32 accum every 16 blocks (512 K elems) to prevent RTZ drift.
        if (((qb0 + nb) & 15) == 0 || qb0 + nb >= blocks) {
            accum += partial + corr * (1.0f / 256.0f);
            partial = Float8{};
            corr = Float8{};
        }
        __syncthreads();
    }

    if (lane16 < batch) {
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
#if defined(G4_31B_WMMA_GFX12)
            const int r = m0 + half_wave * 8 + g;
#else
            const int r = m0 + 2 * g + half_wave;
#endif
            if (r < rows) {
                y[size_t(lane16) * rows + r] = accum[g];
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols; (void)batch;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#endif
#endif
}

// ============================================================================
// 4. Strided K-Slice Q4_0 -> FP16 Dequant, Embedding, Softcap, Argmax, Casts
// ============================================================================

__global__ __launch_bounds__(256)
void dequant_q4_half_strided_kernel(const unsigned char* __restrict__ w,
                                    __half* __restrict__ dst,
                                    int m_rows, int k_tile_blocks,
                                    int k_total_blocks, int k_off_blocks,
                                    uint32_t* __restrict__ status,
                                    bool allow_fp16_round) {
    const size_t total_blocks = size_t(m_rows) * size_t(k_tile_blocks);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int row = int(idx / size_t(k_tile_blocks));
    const int kb = int(idx % size_t(k_tile_blocks));

    const size_t src_blk = size_t(row) * size_t(k_total_blocks) + size_t(k_off_blocks + kb);
    const unsigned char* bp = w + src_blk * 18;
    const float d = load_q4_scale(bp);

    __half* out = dst + idx * 32;
    bool inexact = false;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t packed = bp[2 + i];
        const float v0 = d * float(int(packed & 0xFu) - 8);
        const float v1 = d * float(int(packed >> 4) - 8);
        const __half h0 = __float2half_rn(v0);
        const __half h1 = __float2half_rn(v1);
        out[i] = h0;
        out[i + 16] = h1;
        if (!allow_fp16_round && status) {
            if (__half2float(h0) != v0 || __half2float(h1) != v1) inexact = true;
        }
    }
    if (inexact && status) {
        atomicOr(status, 8u);
    }
}

__global__ __launch_bounds__(256)
void embed_lookup_scaled_kernel(const unsigned char* __restrict__ embd_q4,
                                const uint32_t* __restrict__ d_tokens,
                                float* __restrict__ out,
                                int vocab, int cols, float scale) {
    const int idx = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t tok = d_tokens[idx];
    float* dst = out + size_t(idx) * cols;

    if (tok >= uint32_t(vocab)) {
        for (int c = tid; c < cols; c += 256) dst[c] = NAN;
        return;
    }

    const int blocks = cols >> 5;
    const unsigned char* row_ptr = embd_q4 + size_t(tok) * size_t(blocks) * 18;
    for (int c = tid; c < cols; c += 256) {
        const int qb = c >> 5;
        const int rem = c & 31;
        const unsigned char* bp = row_ptr + size_t(qb) * 18;
        const float d = load_q4_scale(bp);
        const uint8_t packed = bp[2 + (rem & 15)];
        const int q = ((rem < 16) ? int(packed & 0xFu) : int(packed >> 4)) - 8;
        dst[c] = (d * float(q)) * scale;
    }
}

__global__ __launch_bounds__(256)
void embed_concat_31b_kernel(const unsigned char* __restrict__ embd_q4,
                             const uint32_t* __restrict__ d_tok,
                             const float* __restrict__ d_h,
                             float* __restrict__ out_xh,
                             int vocab, int cols, float scale) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t tok = d_tok[b];
    const bool valid = (tok < uint32_t(vocab));
    const int blocks = cols >> 5;
    const unsigned char* row_ptr = valid ? (embd_q4 + size_t(tok) * size_t(blocks) * 18) : nullptr;
    const float* h_row = d_h + size_t(b) * size_t(cols);
    float* xh_row = out_xh + size_t(b) * size_t(cols) * 2;

    for (int c = tid; c < cols; c += 256) {
        if (valid) {
            const int qb = c >> 5;
            const int rem = c & 31;
            const unsigned char* bp = row_ptr + size_t(qb) * 18;
            const float d = load_q4_scale(bp);
            const uint8_t packed = bp[2 + (rem & 15)];
            const int q = ((rem < 16) ? int(packed & 0xFu) : int(packed >> 4)) - 8;
            xh_row[c] = (d * float(q)) * scale;
        } else {
            xh_row[c] = NAN;
        }
        xh_row[cols + c] = h_row[c];
    }
}

__global__ __launch_bounds__(1)
void mtp_chain_draft_token_kernel(const int32_t* __restrict__ d_argmax_id,
                                  uint32_t* __restrict__ d_tok,
                                  int32_t* __restrict__ d_draft_chain,
                                  uint32_t* __restrict__ d_bad,
                                  int step_idx, int vocab) {
    const int32_t id = d_argmax_id[0];
    if (id < 0 || id >= vocab) {
        d_draft_chain[step_idx] = -1;
        *d_bad = 1u;
        d_tok[0] = 0u;
    } else {
        d_draft_chain[step_idx] = id;
        d_tok[0] = static_cast<uint32_t>(id);
    }
}

struct Top2Partial31B {
    float v0;
    int32_t i0;
    float v1;
    int32_t i1;
    float sum_exp;
    uint32_t bad;
};

__device__ __forceinline__ bool top2_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void top2_insert(float& v0, int32_t& i0,
                                            float& v1, int32_t& i1,
                                            float v, int32_t id) {
    if (id < 0) return;
    if (id == i0 || id == i1) return;
    if (top2_better(v, id, v0, i0)) {
        v1 = v0;
        i1 = i0;
        v0 = v;
        i0 = id;
    } else if (top2_better(v, id, v1, i1)) {
        v1 = v;
        i1 = id;
    }
}

__device__ __forceinline__ void top2_merge(float& v0, int32_t& i0,
                                           float& v1, int32_t& i1,
                                           float& se, uint32_t& bad,
                                           float ov0, int32_t oi0,
                                           float ov1, int32_t oi1,
                                           float ose, uint32_t obad) {
    bad |= obad;
    if (oi0 < 0) return;
    if (i0 < 0) {
        v0 = ov0;
        i0 = oi0;
        v1 = ov1;
        i1 = oi1;
        se = ose;
        return;
    }
    const bool other_wins = top2_better(ov0, oi0, v0, i0);
    if (other_wins) {
        const float diff = v0 - ov0;
        se = (diff > -24.0f ? se * __expf(diff) : 0.0f) + ose;
    } else {
        const float diff = ov0 - v0;
        if (diff > -24.0f) {
            se += ose * __expf(diff);
        }
    }
    top2_insert(v0, i0, v1, i1, ov0, oi0);
    top2_insert(v0, i0, v1, i1, ov1, oi1);
}

__global__ __launch_bounds__(256)
void top2_softmax_stage1_kernel(const float* __restrict__ logits, int vocab,
                                Top2Partial31B* __restrict__ partials) {
    const int chunk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(b) * vocab;

    float v0 = -INFINITY;
    int32_t i0 = -1;
    float v1 = -INFINITY;
    int32_t i1 = -1;
    float se = 0.0f;
    uint32_t bad = 0u;

    const int stride = gridDim.x * 256;
    for (int i = chunk * 256 + tid; i < vocab; i += stride) {
        const float val = row[i];
        if (!__builtin_isfinite(val)) {
            bad = 1u;
            continue;
        }
        if (i0 < 0) {
            v0 = val;
            i0 = i;
            se = 1.0f;
        } else if (top2_better(val, i, v0, i0)) {
            const float diff = v0 - val;
            se = (diff > -24.0f ? se * __expf(diff) : 0.0f) + 1.0f;
            v1 = v0;
            i1 = i0;
            v0 = val;
            i0 = i;
        } else {
            const float diff = val - v0;
            if (diff > -24.0f) {
                se += __expf(diff);
            }
            if (top2_better(val, i, v1, i1)) {
                v1 = val;
                i1 = i;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov0 = __shfl_xor(v0, off, 32);
        const int32_t oi0 = __shfl_xor(i0, off, 32);
        const float ov1 = __shfl_xor(v1, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32);
        const float ose = __shfl_xor(se, off, 32);
        const uint32_t obad = __shfl_xor(bad, off, 32);
        top2_merge(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
    }

    __shared__ Top2Partial31B s_w[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        s_w[wave] = Top2Partial31B{v0, i0, v1, i1, se, bad};
    }
    __syncthreads();

    if (wave == 0) {
        if (lane < 8) {
            const Top2Partial31B p = s_w[lane];
            v0 = p.v0; i0 = p.i0; v1 = p.v1; i1 = p.i1; se = p.sum_exp; bad = p.bad;
        } else {
            v0 = -INFINITY; i0 = -1; v1 = -INFINITY; i1 = -1; se = 0.0f; bad = 0u;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor(v0, off, 32);
            const int32_t oi0 = __shfl_xor(i0, off, 32);
            const float ov1 = __shfl_xor(v1, off, 32);
            const int32_t oi1 = __shfl_xor(i1, off, 32);
            const float ose = __shfl_xor(se, off, 32);
            const uint32_t obad = __shfl_xor(bad, off, 32);
            top2_merge(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
        }
        if (lane == 0) {
            partials[size_t(b) * gridDim.x + chunk] = Top2Partial31B{v0, i0, v1, i1, se, bad};
        }
    }
}

__global__ __launch_bounds__(256)
void top2_softmax_stage2_kernel(const Top2Partial31B* __restrict__ partials, int chunks,
                                Top2Prob31B* __restrict__ out) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    float v0 = -INFINITY;
    int32_t i0 = -1;
    float v1 = -INFINITY;
    int32_t i1 = -1;
    float se = 0.0f;
    uint32_t bad = 0u;

    if (tid < chunks) {
        const Top2Partial31B p = partials[size_t(b) * chunks + tid];
        v0 = p.v0; i0 = p.i0; v1 = p.v1; i1 = p.i1; se = p.sum_exp; bad = p.bad;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov0 = __shfl_xor(v0, off, 32);
        const int32_t oi0 = __shfl_xor(i0, off, 32);
        const float ov1 = __shfl_xor(v1, off, 32);
        const int32_t oi1 = __shfl_xor(i1, off, 32);
        const float ose = __shfl_xor(se, off, 32);
        const uint32_t obad = __shfl_xor(bad, off, 32);
        top2_merge(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
    }

    __shared__ Top2Partial31B s_w[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        s_w[wave] = Top2Partial31B{v0, i0, v1, i1, se, bad};
    }
    __syncthreads();

    if (wave == 0) {
        if (lane < 8) {
            const Top2Partial31B p = s_w[lane];
            v0 = p.v0; i0 = p.i0; v1 = p.v1; i1 = p.i1; se = p.sum_exp; bad = p.bad;
        } else {
            v0 = -INFINITY; i0 = -1; v1 = -INFINITY; i1 = -1; se = 0.0f; bad = 0u;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov0 = __shfl_xor(v0, off, 32);
            const int32_t oi0 = __shfl_xor(i0, off, 32);
            const float ov1 = __shfl_xor(v1, off, 32);
            const int32_t oi1 = __shfl_xor(i1, off, 32);
            const float ose = __shfl_xor(se, off, 32);
            const uint32_t obad = __shfl_xor(bad, off, 32);
            top2_merge(v0, i0, v1, i1, se, bad, ov0, oi0, ov1, oi1, ose, obad);
        }
        if (lane == 0) {
            Top2Prob31B res{};
            if (bad || i0 < 0) {
                res.id0 = -1;
                res.prob0 = NAN;
                res.id1 = -1;
                res.prob1 = NAN;
                res.bad = 1u;
            } else {
                const bool ok_se = (se > 0.0f && __builtin_isfinite(se));
                res.id0 = i0;
                res.prob0 = ok_se ? (1.0f / se) : 0.0f;
                res.id1 = i1;
                if (i1 >= 0 && ok_se) {
                    const float diff = v1 - v0;
                    res.prob1 = (diff > -24.0f) ? (__expf(diff) / se) : 0.0f;
                } else {
                    res.prob1 = 0.0f;
                }
                res.bad = 0u;
            }
            out[b] = res;
        }
    }
}

struct KvCompactMoves15 {
    int count;
    KvCompactMove31B m[15];
};

__global__ __launch_bounds__(256)
void compact_kv_slots_31b_kernel(void* const* __restrict__ d_buf_ptrs,
                                 size_t token_bytes,
                                 KvCompactMoves15 moves) {
    unsigned char* buf = static_cast<unsigned char*>(d_buf_ptrs[blockIdx.x]);
    if (!buf) return;
    const int tid = threadIdx.x;
    for (int i = 0; i < moves.count; ++i) {
        const unsigned char* src = buf + size_t(moves.m[i].src_slot) * token_bytes;
        unsigned char* dst = buf + size_t(moves.m[i].dst_slot) * token_bytes;
        if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | token_bytes) & 15u) == 0u) {
            const size_t n16 = token_bytes >> 4;
            const auto* s16 = reinterpret_cast<const uint4*>(src);
            auto* d16 = reinterpret_cast<uint4*>(dst);
            for (size_t j = tid; j < n16; j += 256) {
                d16[j] = s16[j];
            }
        } else {
            for (size_t j = tid; j < token_bytes; j += 256) {
                dst[j] = src[j];
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float spine_safe_logp(float prob, int32_t id, uint32_t bad) {
    if (bad || id < 0 || !__builtin_isfinite(prob) || prob <= 0.0f) return -1.0e30f;
    return logf(fmaxf(prob, 1.0e-30f));
}

__global__ __launch_bounds__(1)
void mtp_spine_tree16_init_kernel(SpineTree16State31B* __restrict__ st,
                                  const int32_t* __restrict__ d_root_token,
                                  const uint32_t* __restrict__ d_root_pos,
                                  const Top2Prob31B* __restrict__ d_d0_top2) {
    const int32_t root_tok = d_root_token[0];
    const uint32_t root_pos = d_root_pos[0];
    const Top2Prob31B d0 = d_d0_top2[0];

    const bool bad0 = (d0.bad != 0u) || (d0.id0 < 0);
    const int32_t tok1 = bad0 ? 0 : d0.id0;
    const bool valid2 = (!bad0) && (d0.id1 >= 0) && __builtin_isfinite(d0.prob1) && (d0.prob1 > 0.0f);
    const int32_t tok2 = valid2 ? d0.id1 : tok1;

    st->kv_base = root_pos;
    st->any_bad = bad0 ? 1u : 0u;

    // Node 0: root
    st->tokens[0] = root_tok;
    st->positions[0] = static_cast<int32_t>(root_pos);
    st->parents[0] = -1;
    st->tree_mask[0] = static_cast<uint16_t>(1u << 0);
    st->node_depth[0] = 0;
    st->cum_logprob[0] = 0.0f;

    // Node 1: spine child (d0.id0)
    st->tokens[1] = tok1;
    st->positions[1] = static_cast<int32_t>(root_pos + 1u);
    st->parents[1] = 0;
    st->tree_mask[1] = static_cast<uint16_t>((1u << 0) | (1u << 1));
    st->node_depth[1] = 1;
    st->cum_logprob[1] = spine_safe_logp(d0.prob0, d0.id0, d0.bad);

    // Node 2: side branch (d0.id1)
    st->tokens[2] = tok2;
    st->positions[2] = static_cast<int32_t>(root_pos + 1u);
    st->parents[2] = 0;
    st->tree_mask[2] = static_cast<uint16_t>((1u << 0) | (1u << 2));
    st->node_depth[2] = 1;
    st->cum_logprob[2] = valid2 ? spine_safe_logp(d0.prob1, d0.id1, d0.bad) : -1.0e30f;

    #pragma unroll
    for (int i = 3; i < 16; ++i) {
        st->tokens[i] = 0;
        st->positions[i] = static_cast<int32_t>(root_pos);
        st->parents[i] = -1;
        st->tree_mask[i] = 0u;
        st->node_depth[i] = 0;
        st->cum_logprob[i] = -1.0e30f;
    }

    st->frontier_idx[0] = 1;
    st->frontier_idx[1] = 2;
    st->frontier_tokens[0] = tok1;
    st->frontier_tokens[1] = tok2;
    st->frontier_pos[0] = static_cast<int32_t>(root_pos + 1u);
    st->frontier_pos[1] = static_cast<int32_t>(root_pos + 1u);
    st->num_nodes = 3;
}

__global__ __launch_bounds__(1)
void mtp_spine_tree16_step_kernel(SpineTree16State31B* __restrict__ st,
                                  int depth,
                                  const Top2Prob31B* __restrict__ d_top2_pair,
                                  bool final_depth) {
    const int32_t p0 = st->frontier_idx[0];
    const int32_t p1 = st->frontier_idx[1];
    const Top2Prob31B t0 = d_top2_pair[0];
    const Top2Prob31B t1 = d_top2_pair[1];

    if (t0.bad != 0u || t1.bad != 0u || t0.id0 < 0) {
        st->any_bad = 1u;
    }

    const int32_t base = st->num_nodes;
    const int32_t child_depth = depth + 1;
    const int32_t child_pos = static_cast<int32_t>(st->kv_base + static_cast<uint32_t>(child_depth));
    const float lp_p0 = st->cum_logprob[p0];
    const float lp_p1 = st->cum_logprob[p1];

    // Always promote slot0.id0 as the next spine node at index `base` (guarantees K=7 linear chain!).
    const int32_t spine_tok = (t0.bad == 0u && t0.id0 >= 0) ? t0.id0 : 0;
    const float spine_lp = lp_p0 + spine_safe_logp(t0.prob0, t0.id0, t0.bad);
    st->tokens[base] = spine_tok;
    st->positions[base] = child_pos;
    st->parents[base] = p0;
    st->tree_mask[base] = static_cast<uint16_t>(st->tree_mask[p0] | (1u << base));
    st->node_depth[base] = child_depth;
    st->cum_logprob[base] = spine_lp;

    struct Cand {
        int32_t parent;
        int32_t tok;
        float lp;
        int valid;
        int order;
    };
    auto make_cand = [&](int32_t parent, float parent_lp, int32_t id, float prob, uint32_t bad, int ord) -> Cand {
        const bool ok = (bad == 0u) && (id >= 0) && __builtin_isfinite(prob) && (prob > 0.0f) && (parent_lp > -1.0e29f);
        return Cand{
            parent,
            ok ? id : spine_tok,
            ok ? (parent_lp + logf(fmaxf(prob, 1.0e-30f))) : -1.0e30f,
            ok ? 1 : 0,
            ord
        };
    };

    Cand c[3] = {
        make_cand(p0, lp_p0, t0.id1, t0.prob1, t0.bad, 0),
        make_cand(p1, lp_p1, t1.id0, t1.prob0, t1.bad, 1),
        make_cand(p1, lp_p1, t1.id1, t1.prob1, t1.bad, 2),
    };

    auto better = [](const Cand& a, const Cand& b) -> bool {
        if (a.valid != b.valid) return a.valid > b.valid;
        if (a.lp != b.lp) return a.lp > b.lp;
        return a.order < b.order;
    };
    // 3-element sorting network (descending)
    if (better(c[1], c[0])) { Cand tmp = c[0]; c[0] = c[1]; c[1] = tmp; }
    if (better(c[2], c[1])) { Cand tmp = c[1]; c[1] = c[2]; c[2] = tmp; }
    if (better(c[1], c[0])) { Cand tmp = c[0]; c[0] = c[1]; c[1] = tmp; }

    // Promote best remaining candidate c[0] at base + 1.
    const int32_t idx1 = base + 1;
    st->tokens[idx1] = c[0].tok;
    st->positions[idx1] = child_pos;
    st->parents[idx1] = c[0].parent;
    st->tree_mask[idx1] = static_cast<uint16_t>(st->tree_mask[c[0].parent] | (1u << idx1));
    st->node_depth[idx1] = child_depth;
    st->cum_logprob[idx1] = c[0].lp;

    if (!final_depth) {
        st->frontier_idx[0] = base;
        st->frontier_idx[1] = idx1;
        st->frontier_tokens[0] = spine_tok;
        st->frontier_tokens[1] = c[0].tok;
        st->frontier_pos[0] = child_pos;
        st->frontier_pos[1] = child_pos;
        st->num_nodes = base + 2;
    } else {
        // Final depth (depth == 6): also promote c[1] as leaf at base + 2 -> 16 nodes exact!
        const int32_t idx2 = base + 2;
        st->tokens[idx2] = c[1].tok;
        st->positions[idx2] = child_pos;
        st->parents[idx2] = c[1].parent;
        st->tree_mask[idx2] = static_cast<uint16_t>(st->tree_mask[c[1].parent] | (1u << idx2));
        st->node_depth[idx2] = child_depth;
        st->cum_logprob[idx2] = c[1].lp;
        st->num_nodes = base + 3;
    }
}

__global__ __launch_bounds__(256)
void mtp_spine_tree16_embed_concat_kernel(const unsigned char* __restrict__ embd_q4,
                                          const SpineTree16State31B* __restrict__ st,
                                          const float* __restrict__ d_h_prev_pair,
                                          float* __restrict__ out_xh,
                                          int vocab, int cols, float scale) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int32_t tok_i = st->frontier_tokens[b];
    const uint32_t tok = (tok_i >= 0 && tok_i < vocab) ? static_cast<uint32_t>(tok_i) : 0u;
    int h_slot = 0;
    if (b == 1) {
        const int32_t f0 = st->frontier_idx[0];
        const int32_t f1 = st->frontier_idx[1];
        const bool same_parent = (f0 >= 0 && f0 < 16 && f1 >= 0 && f1 < 16) &&
                                 (st->parents[f1] == st->parents[f0]);
        h_slot = same_parent ? 0 : 1;
    }
    const int blocks = cols >> 5;
    const unsigned char* row_ptr = embd_q4 + size_t(tok) * size_t(blocks) * 18;
    const float* h_row = d_h_prev_pair + size_t(h_slot) * size_t(cols);
    float* xh_row = out_xh + size_t(b) * size_t(cols) * 2;

    for (int c = tid; c < cols; c += 256) {
        const int qb = c >> 5;
        const int rem = c & 31;
        const unsigned char* bp = row_ptr + size_t(qb) * 18;
        const float d = load_q4_scale(bp);
        const uint8_t packed = bp[2 + (rem & 15)];
        const int q = ((rem < 16) ? int(packed & 0xFu) : int(packed >> 4)) - 8;
        xh_row[c] = (d * float(q)) * scale;
        xh_row[cols + c] = h_row[c];
    }
}

__global__ __launch_bounds__(256)
void gelu_gate_31b_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                          float* __restrict__ out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_tanh_exact(gate[i]) * up[i];
    }
}

__global__ __launch_bounds__(256)
void softcap_logits_31b_kernel(float* __restrict__ logits, size_t n, float softcap) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        logits[i] = softcap * tanhf(logits[i] / softcap);
    }
}

__global__ __launch_bounds__(256)
void split_fp32_to_half_pair_kernel(const float* __restrict__ src,
                                    __half* __restrict__ dst_hi,
                                    __half* __restrict__ dst_lo,
                                    size_t n, uint32_t* __restrict__ status) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = src[i];
    uint32_t err = 0;
    if (!__builtin_isfinite(v)) err |= 2u;
    if (__builtin_fabsf(v) > 65504.0f) err |= 4u;
    const __half hi = __float2half_rn(v);
    const float rem = (v - __half2float(hi)) * 256.0f;
    const __half lo = __float2half_rn(rem);
    dst_hi[i] = hi;
    dst_lo[i] = lo;
    if (err && status) atomicOr(status, err);
}

__global__ __launch_bounds__(256)
void cast_fp32_to_half_kernel(const float* __restrict__ src,
                              __half* __restrict__ dst,
                              size_t n, uint32_t* __restrict__ status) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = src[i];
    uint32_t err = 0;
    if (!__builtin_isfinite(v)) err |= 2u;
    if (__builtin_fabsf(v) > 65504.0f) err |= 4u;
    dst[i] = __float2half_rn(v);
    if (err && status) atomicOr(status, err);
}

__global__ __launch_bounds__(256)
void split_fp32_to_half_strided_kernel(const float* __restrict__ src,
                                       __half* __restrict__ dst_hi,
                                       __half* __restrict__ dst_lo,
                                       int n_rows, int k_tile, int k_total, int k_offset,
                                       uint32_t* __restrict__ status) {
    const size_t total = size_t(n_rows) * size_t(k_tile);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = int(idx / size_t(k_tile));
    const int col = int(idx % size_t(k_tile));
    const float v = src[size_t(row) * size_t(k_total) + size_t(k_offset + col)];
    uint32_t err = 0;
    if (!__builtin_isfinite(v)) err |= 2u;
    if (__builtin_fabsf(v) > 65504.0f) err |= 4u;
    const __half hi = __float2half_rn(v);
    const __half lo = __float2half_rn((v - __half2float(hi)) * 256.0f);
    dst_hi[idx] = hi;
    dst_lo[idx] = lo;
    if (err && status) atomicOr(status, err);
}

__global__ __launch_bounds__(256)
void cast_fp32_to_half_strided_kernel(const float* __restrict__ src,
                                      __half* __restrict__ dst,
                                      int n_rows, int k_tile, int k_total, int k_offset,
                                      uint32_t* __restrict__ status) {
    const size_t total = size_t(n_rows) * size_t(k_tile);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = int(idx / size_t(k_tile));
    const int col = int(idx % size_t(k_tile));
    const float v = src[size_t(row) * size_t(k_total) + size_t(k_offset + col)];
    uint32_t err = 0;
    if (!__builtin_isfinite(v)) err |= 2u;
    if (__builtin_fabsf(v) > 65504.0f) err |= 4u;
    dst[idx] = __float2half_rn(v);
    if (err && status) atomicOr(status, err);
}

// Checked batched argmax (2-stage reduction per batch row).
struct ArgmaxPartial31B {
    float val;
    int32_t idx;
    uint32_t bad;
};

constexpr int kArgmaxChunks = 256;

__device__ __forceinline__ void argmax_combine(float& bv, int32_t& bi, uint32_t& bbad,
                                               float v, int32_t i, uint32_t bad) {
    bbad |= bad;
    if (v > bv || (v == bv && i >= 0 && (bi < 0 || i < bi))) {
        bv = v;
        bi = i;
    }
}

__global__ __launch_bounds__(256)
void argmax_stage1_kernel(const float* __restrict__ logits, int vocab,
                          ArgmaxPartial31B* __restrict__ partials,
                          float softcap) {
    const int chunk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* row = logits + size_t(b) * vocab;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    uint32_t bad = 0;

    const int stride = gridDim.x * 256;
    for (int i = chunk * 256 + tid; i < vocab; i += stride) {
        const float raw = row[i];
        if (!__builtin_isfinite(raw)) {
            bad = 1u;
        } else {
            const float val = (softcap > 0.0f) ? (softcap * tanhf(raw / softcap)) : raw;
            if (val > best_v || (val == best_v && (best_i < 0 || i < best_i))) {
                best_v = val;
                best_i = i;
            }
        }
    }

    // Wave reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        const uint32_t ob = __shfl_xor(bad, off, 32);
        argmax_combine(best_v, best_i, bad, ov, oi, ob);
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ uint32_t sb[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        sv[wave] = best_v;
        si[wave] = best_i;
        sb[wave] = bad;
    }
    __syncthreads();

    if (wave == 0) {
        best_v = (lane < 8) ? sv[lane] : -INFINITY;
        best_i = (lane < 8) ? si[lane] : -1;
        bad = (lane < 8) ? sb[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const uint32_t ob = __shfl_xor(bad, off, 32);
            argmax_combine(best_v, best_i, bad, ov, oi, ob);
        }
        if (lane == 0) {
            partials[size_t(b) * gridDim.x + chunk] = ArgmaxPartial31B{best_v, best_i, bad};
        }
    }
}

__global__ __launch_bounds__(256)
void argmax_stage2_kernel(const ArgmaxPartial31B* __restrict__ partials, int chunks,
                          int32_t* __restrict__ ids, float* __restrict__ values) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;

    float best_v = -INFINITY;
    int32_t best_i = -1;
    uint32_t bad = 0;
    if (tid < chunks) {
        const ArgmaxPartial31B p = partials[size_t(b) * chunks + tid];
        best_v = p.val;
        best_i = p.idx;
        bad = p.bad;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        const uint32_t ob = __shfl_xor(bad, off, 32);
        argmax_combine(best_v, best_i, bad, ov, oi, ob);
    }

    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ uint32_t sb[8];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    if (lane == 0) {
        sv[wave] = best_v;
        si[wave] = best_i;
        sb[wave] = bad;
    }
    __syncthreads();

    if (wave == 0) {
        best_v = (lane < 8) ? sv[lane] : -INFINITY;
        best_i = (lane < 8) ? si[lane] : -1;
        bad = (lane < 8) ? sb[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            const uint32_t ob = __shfl_xor(bad, off, 32);
            argmax_combine(best_v, best_i, bad, ov, oi, ob);
        }
        if (lane == 0) {
            if (bad || best_i < 0) {
                ids[b] = -1;
                if (values) values[b] = NAN;
            } else {
                ids[b] = best_i;
                if (values) values[b] = best_v;
            }
        }
    }
}

template<int B>
void launch_q4_matvec_b(const unsigned char* w, const float* x, float* y,
                        int rows, int cols, hipStream_t stream) {
    const dim3 grid((rows + 7) / 8);
    hipLaunchKernelGGL(q4_matvec_batch_kernel<B>, grid, dim3(128), 0, stream,
                       w, x, y, rows, cols);
}

template<int B>
void launch_q4_multi_b(const MultiProjDesc31B& desc, const float* x, int cols,
                       uint32_t total_tiles, hipStream_t stream) {
    hipLaunchKernelGGL(q4_multi_proj_kernel<B>, dim3(total_tiles), dim3(128), 0, stream,
                       desc, x, cols);
}

template<int B>
void launch_q4_gate_up_b(const unsigned char* wg, const unsigned char* wu,
                         const float* x, float* out, int rows, int cols,
                         hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    hipLaunchKernelGGL(q4_gate_up_gelu_kernel<B>, grid, dim3(128), 0, stream,
                       wg, wu, x, out, rows, cols);
}

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

void rms_norm_31b(const float* x, const float* w, float* out,
                  int rows, int cols, float eps, hipStream_t stream,
                  _Float16* out_fp16) {
    require(x != nullptr && out != nullptr, "rms_norm_31b: null pointer");
    require(rows > 0 && cols > 0, "rms_norm_31b: non-positive shape");
    require(std::isfinite(eps) && eps > 0.0f, "rms_norm_31b: invalid eps");

    const dim3 grid(static_cast<unsigned>(rows));
    const bool wfp16 = (out_fp16 != nullptr);
    switch (cols) {
        case 256:
            if (wfp16) hipLaunchKernelGGL((rms_norm_fixed_kernel<256, true>), grid, dim3(256), 0, stream, x, w, out, out_fp16, eps);
            else       hipLaunchKernelGGL((rms_norm_fixed_kernel<256, false>), grid, dim3(256), 0, stream, x, w, out, nullptr, eps);
            break;
        case 512:
            if (wfp16) hipLaunchKernelGGL((rms_norm_fixed_kernel<512, true>), grid, dim3(256), 0, stream, x, w, out, out_fp16, eps);
            else       hipLaunchKernelGGL((rms_norm_fixed_kernel<512, false>), grid, dim3(256), 0, stream, x, w, out, nullptr, eps);
            break;
        case 1024:
            if (wfp16) hipLaunchKernelGGL((rms_norm_fixed_kernel<1024, true>), grid, dim3(256), 0, stream, x, w, out, out_fp16, eps);
            else       hipLaunchKernelGGL((rms_norm_fixed_kernel<1024, false>), grid, dim3(256), 0, stream, x, w, out, nullptr, eps);
            break;
        case 5376:
            if (wfp16) hipLaunchKernelGGL((rms_norm_fixed_kernel<5376, true>), grid, dim3(256), 0, stream, x, w, out, out_fp16, eps);
            else       hipLaunchKernelGGL((rms_norm_fixed_kernel<5376, false>), grid, dim3(256), 0, stream, x, w, out, nullptr, eps);
            break;
        default:
            hipLaunchKernelGGL(rms_norm_generic_kernel, grid, dim3(256), 0, stream, x, w, out, out_fp16, cols, eps);
            break;
    }
    check_hip(hipGetLastError());
}

void post_attn_norm_dense_31b(const float* att_raw, const float* post_w,
                              const float* res_in, const float* ffn_w,
                              float* res_out, float* ffn_in,
                              int rows, int cols, float eps, hipStream_t stream,
                              _Float16* out_fp16) {
    require(att_raw && post_w && res_in && ffn_w && res_out && (ffn_in || out_fp16),
            "post_attn_norm_dense_31b: null pointer");
    require(ffn_in == nullptr || res_out != ffn_in, "post_attn_norm_dense_31b: res_out aliases ffn_in");
    require(rows > 0 && cols > 0, "post_attn_norm_dense_31b: non-positive shape");
    require(std::isfinite(eps) && eps > 0.0f, "post_attn_norm_dense_31b: invalid eps");

    const dim3 grid(static_cast<unsigned>(rows));
    const bool wfp32 = (ffn_in != nullptr);
    const bool wfp16 = (out_fp16 != nullptr);
    auto launch_fixed = [&]<int C>() {
        if (wfp32 && wfp16)      hipLaunchKernelGGL((post_attn_norm_dense_fixed_kernel<C, true, true>),  grid, dim3(256), 0, stream, att_raw, post_w, res_in, ffn_w, res_out, ffn_in, out_fp16, eps);
        else if (wfp32)          hipLaunchKernelGGL((post_attn_norm_dense_fixed_kernel<C, true, false>), grid, dim3(256), 0, stream, att_raw, post_w, res_in, ffn_w, res_out, ffn_in, nullptr, eps);
        else                     hipLaunchKernelGGL((post_attn_norm_dense_fixed_kernel<C, false, true>), grid, dim3(256), 0, stream, att_raw, post_w, res_in, ffn_w, res_out, nullptr, out_fp16, eps);
    };
    if (cols == 5376) {
        launch_fixed.template operator()<5376>();
    } else if (cols == 1024) {
        launch_fixed.template operator()<1024>();
    } else {
        hipLaunchKernelGGL(post_attn_norm_dense_generic_kernel, grid, dim3(256), 0, stream,
                           att_raw, post_w, res_in, ffn_w, res_out, ffn_in, out_fp16, cols, eps);
    }
    check_hip(hipGetLastError());
}

void ffn_finish_dense_31b(const float* ffn_raw, const float* post_w,
                          const float* res_in, const float* layer_scale,
                          const float* next_norm_w, float* out,
                          float* next_norm_out, int rows, int cols,
                          float eps, hipStream_t stream,
                          _Float16* out_fp16) {
    require(ffn_raw && post_w && res_in && out, "ffn_finish_dense_31b: null pointer");
    require((next_norm_w == nullptr) ? (next_norm_out == nullptr) : (next_norm_out != nullptr || out_fp16 != nullptr),
            "ffn_finish_dense_31b: next_norm_w requires next_norm_out or out_fp16");
    require(next_norm_out == nullptr || next_norm_out != out,
            "ffn_finish_dense_31b: next_norm_out aliases out");
    require(rows > 0 && cols > 0, "ffn_finish_dense_31b: non-positive shape");
    require(std::isfinite(eps) && eps > 0.0f, "ffn_finish_dense_31b: invalid eps");

    const dim3 grid(static_cast<unsigned>(rows));
    const bool wfp32 = (next_norm_out != nullptr);
    const bool wfp16 = (out_fp16 != nullptr);
    auto launch_fixed = [&]<int C>() {
        if (wfp32 && wfp16)      hipLaunchKernelGGL((ffn_finish_dense_fixed_kernel<C, true, true>),   grid, dim3(256), 0, stream, ffn_raw, post_w, res_in, layer_scale, next_norm_w, out, next_norm_out, out_fp16, eps);
        else if (wfp32)          hipLaunchKernelGGL((ffn_finish_dense_fixed_kernel<C, true, false>),  grid, dim3(256), 0, stream, ffn_raw, post_w, res_in, layer_scale, next_norm_w, out, next_norm_out, nullptr, eps);
        else if (wfp16)          hipLaunchKernelGGL((ffn_finish_dense_fixed_kernel<C, false, true>),  grid, dim3(256), 0, stream, ffn_raw, post_w, res_in, layer_scale, next_norm_w, out, nullptr, out_fp16, eps);
        else                     hipLaunchKernelGGL((ffn_finish_dense_fixed_kernel<C, false, false>), grid, dim3(256), 0, stream, ffn_raw, post_w, res_in, layer_scale, next_norm_w, out, nullptr, nullptr, eps);
    };
    if (cols == 5376) {
        launch_fixed.template operator()<5376>();
    } else if (cols == 1024) {
        launch_fixed.template operator()<1024>();
    } else {
        hipLaunchKernelGGL(ffn_finish_dense_generic_kernel, grid, dim3(256), 0, stream,
                           ffn_raw, post_w, res_in, layer_scale, next_norm_w, out, next_norm_out, out_fp16, cols, eps);
    }
    check_hip(hipGetLastError());
}

void q4_matvec_batch_31b(const void* w, const float* x, float* y,
                         int rows, int cols, int batch, hipStream_t stream) {
    require(w && x && y, "q4_matvec_batch_31b: null pointer");
    require(rows > 0 && cols > 0 && (cols % 32) == 0, "q4_matvec_batch_31b: invalid shape");
    require(batch >= 1, "q4_matvec_batch_31b: batch must be >= 1");

    const auto* wb = static_cast<const unsigned char*>(w);
    int off = 0;
    while (off < batch) {
        const int cur = std::min(8, batch - off);
        const float* xb = x + size_t(off) * cols;
        float* yb = y + size_t(off) * rows;
        switch (cur) {
            case 1: launch_q4_matvec_b<1>(wb, xb, yb, rows, cols, stream); break;
            case 2: launch_q4_matvec_b<2>(wb, xb, yb, rows, cols, stream); break;
            case 3: launch_q4_matvec_b<3>(wb, xb, yb, rows, cols, stream); break;
            case 4: launch_q4_matvec_b<4>(wb, xb, yb, rows, cols, stream); break;
            case 5: launch_q4_matvec_b<5>(wb, xb, yb, rows, cols, stream); break;
            case 6: launch_q4_matvec_b<6>(wb, xb, yb, rows, cols, stream); break;
            case 7: launch_q4_matvec_b<7>(wb, xb, yb, rows, cols, stream); break;
            case 8: launch_q4_matvec_b<8>(wb, xb, yb, rows, cols, stream); break;
        }
        off += cur;
    }
    check_hip(hipGetLastError());
}

void q4_multi_proj_31b(const Q4Proj31B* projs, int count,
                       const float* x, int cols, int batch, hipStream_t stream) {
    require(projs && x, "q4_multi_proj_31b: null pointer");
    require(count == 2 || count == 3, "q4_multi_proj_31b: count must be 2 or 3");
    require(cols > 0 && (cols % 32) == 0, "q4_multi_proj_31b: invalid cols");
    require(batch >= 1, "q4_multi_proj_31b: batch must be >= 1");

    MultiProjDesc31B base_desc{};
    base_desc.count = count;
    uint32_t acc_tiles = 0;
    for (int i = 0; i < count; ++i) {
        require(projs[i].weights && projs[i].output && projs[i].rows > 0,
                "q4_multi_proj_31b: invalid projection entry");
        base_desc.weights[i] = static_cast<const unsigned char*>(projs[i].weights);
        base_desc.output[i] = projs[i].output;
        base_desc.rows[i] = projs[i].rows;
        acc_tiles += static_cast<uint32_t>((projs[i].rows + 7) / 8);
        base_desc.tile_ends[i] = acc_tiles;
    }

    int off = 0;
    while (off < batch) {
        const int cur = std::min(8, batch - off);
        MultiProjDesc31B desc = base_desc;
        for (int i = 0; i < count; ++i) {
            desc.output[i] = base_desc.output[i] + size_t(off) * base_desc.rows[i];
        }
        const float* xb = x + size_t(off) * cols;
        switch (cur) {
            case 1: launch_q4_multi_b<1>(desc, xb, cols, acc_tiles, stream); break;
            case 2: launch_q4_multi_b<2>(desc, xb, cols, acc_tiles, stream); break;
            case 3: launch_q4_multi_b<3>(desc, xb, cols, acc_tiles, stream); break;
            case 4: launch_q4_multi_b<4>(desc, xb, cols, acc_tiles, stream); break;
            case 5: launch_q4_multi_b<5>(desc, xb, cols, acc_tiles, stream); break;
            case 6: launch_q4_multi_b<6>(desc, xb, cols, acc_tiles, stream); break;
            case 7: launch_q4_multi_b<7>(desc, xb, cols, acc_tiles, stream); break;
            case 8: launch_q4_multi_b<8>(desc, xb, cols, acc_tiles, stream); break;
        }
        off += cur;
    }
    check_hip(hipGetLastError());
}

void q4_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                         const float* x, float* out,
                         int rows, int cols, int batch, hipStream_t stream) {
    require(w_gate && w_up && x && out, "q4_gate_up_gelu_31b: null pointer");
    require(rows > 0 && cols > 0 && (cols % 32) == 0, "q4_gate_up_gelu_31b: invalid shape");
    require(batch >= 1, "q4_gate_up_gelu_31b: batch must be >= 1");

    const auto* wg = static_cast<const unsigned char*>(w_gate);
    const auto* wu = static_cast<const unsigned char*>(w_up);
    int off = 0;
    while (off < batch) {
        const int cur = std::min(8, batch - off);
        const float* xb = x + size_t(off) * cols;
        float* ob = out + size_t(off) * rows;
        switch (cur) {
            case 1: launch_q4_gate_up_b<1>(wg, wu, xb, ob, rows, cols, stream); break;
            case 2: launch_q4_gate_up_b<2>(wg, wu, xb, ob, rows, cols, stream); break;
            case 3: launch_q4_gate_up_b<3>(wg, wu, xb, ob, rows, cols, stream); break;
            case 4: launch_q4_gate_up_b<4>(wg, wu, xb, ob, rows, cols, stream); break;
            case 5: launch_q4_gate_up_b<5>(wg, wu, xb, ob, rows, cols, stream); break;
            case 6: launch_q4_gate_up_b<6>(wg, wu, xb, ob, rows, cols, stream); break;
            case 7: launch_q4_gate_up_b<7>(wg, wu, xb, ob, rows, cols, stream); break;
            case 8: launch_q4_gate_up_b<8>(wg, wu, xb, ob, rows, cols, stream); break;
        }
        off += cur;
    }
    check_hip(hipGetLastError());
}

void q4_wmma_small_n_31b(const void* w, const float* x, float* y,
                         int rows, int cols, int batch, hipStream_t stream) {
    require(w && x && y, "q4_wmma_small_n_31b: null pointer");
    require(rows > 0 && cols > 0 && (cols % 32) == 0, "q4_wmma_small_n_31b: invalid shape");
    require(batch >= 1, "q4_wmma_small_n_31b: batch must be >= 1");

    if (batch == 1) {
        q4_matvec_batch_31b(w, x, y, rows, cols, 1, stream);
        return;
    }

    const auto* wb = static_cast<const unsigned char*>(w);
    const dim3 grid((rows + 63) / 64);
    int off = 0;
    while (off < batch) {
        const int cur = std::min(16, batch - off);
        hipLaunchKernelGGL(q4_wmma_small_n_kernel, grid, dim3(128), 0, stream,
                           wb, x + size_t(off) * cols, y + size_t(off) * rows,
                           rows, cols, cur);
        off += cur;
    }
    check_hip(hipGetLastError());
}

void dequant_q4_half_strided_31b(const void* w, __half* dst,
                                 int m_rows, int k_tile, int k_total, int k_offset,
                                 uint32_t* status, hipStream_t stream,
                                 bool allow_fp16_round) {
    require(w && dst, "dequant_q4_half_strided_31b: null pointer");
    require(m_rows > 0 && k_tile > 0 && k_total > 0, "dequant_q4_half_strided_31b: non-positive shape");
    require((k_tile % 32) == 0 && (k_total % 32) == 0 && (k_offset % 32) == 0,
            "dequant_q4_half_strided_31b: k_tile/k_total/k_offset must be multiples of 32");
    require(k_offset >= 0 && k_offset + k_tile <= k_total,
            "dequant_q4_half_strided_31b: slice out of range");

    const int k_tile_blocks = k_tile >> 5;
    const int k_total_blocks = k_total >> 5;
    const int k_off_blocks = k_offset >> 5;
    const size_t total_blocks = size_t(m_rows) * size_t(k_tile_blocks);
    const dim3 grid(static_cast<unsigned>((total_blocks + 255) / 256));
    hipLaunchKernelGGL(dequant_q4_half_strided_kernel, grid, dim3(256), 0, stream,
                       static_cast<const unsigned char*>(w), dst,
                       m_rows, k_tile_blocks, k_total_blocks, k_off_blocks,
                       status, allow_fp16_round);
    check_hip(hipGetLastError());
}

void embed_lookup_scaled_31b(const void* target_embd_q4, const uint32_t* d_tokens,
                             float* out, int count, int vocab, int cols, float scale,
                             hipStream_t stream) {
    require(target_embd_q4 && d_tokens && out, "embed_lookup_scaled_31b: null pointer");
    require(count > 0 && vocab > 0 && cols > 0 && (cols % 32) == 0,
            "embed_lookup_scaled_31b: invalid shape");
    hipLaunchKernelGGL(embed_lookup_scaled_kernel, dim3(static_cast<unsigned>(count)), dim3(256), 0, stream,
                       static_cast<const unsigned char*>(target_embd_q4), d_tokens, out,
                       vocab, cols, scale);
    check_hip(hipGetLastError());
}

void embed_concat_31b(const void* target_embd_q4, const uint32_t* d_tok,
                      const float* d_h, float* out_xh, float scale,
                      hipStream_t stream) {
    embed_concat_batch_31b(target_embd_q4, d_tok, d_h, out_xh, 1, scale, stream);
}

void embed_concat_batch_31b(const void* target_embd_q4, const uint32_t* d_tokens,
                            const float* d_h, float* out_xh, int batch, float scale,
                            hipStream_t stream) {
    require(target_embd_q4 && d_tokens && d_h && out_xh, "embed_concat_batch_31b: null pointer");
    require(batch >= 1 && batch <= kGemma4_31B_MaxBatch, "embed_concat_batch_31b: invalid batch");
    hipLaunchKernelGGL(embed_concat_31b_kernel, dim3(static_cast<unsigned>(batch)), dim3(256), 0, stream,
                       static_cast<const unsigned char*>(target_embd_q4), d_tokens, d_h, out_xh,
                       kGemma4_31B_Vocab, kGemma4_31B_Hidden, scale);
    check_hip(hipGetLastError());
}

void mtp_chain_draft_token_31b(const int32_t* d_argmax_id, uint32_t* d_tok,
                               int32_t* d_draft_chain, uint32_t* d_bad,
                               int step_idx, int vocab, hipStream_t stream) {
    require(d_argmax_id && d_tok && d_draft_chain && d_bad, "mtp_chain_draft_token_31b: null pointer");
    require(step_idx >= 0 && step_idx < kGemma4_31B_MaxBatch && vocab >= 1,
            "mtp_chain_draft_token_31b: invalid args");
    hipLaunchKernelGGL(mtp_chain_draft_token_kernel, dim3(1), dim3(1), 0, stream,
                       d_argmax_id, d_tok, d_draft_chain, d_bad, step_idx, vocab);
    check_hip(hipGetLastError());
}

size_t top2_softmax_batch_31b_workspace_bytes(int vocab, int batch) {
    require(vocab >= 1 && vocab <= kGemma4_31B_Vocab, "top2_softmax_batch_31b: invalid vocab");
    require(batch >= 1 && batch <= kGemma4_31B_MaxBatch, "top2_softmax_batch_31b: invalid batch");
    const int chunks = std::min(kArgmaxChunks, (vocab + 255) / 256);
    return size_t(batch) * size_t(chunks) * sizeof(Top2Partial31B);
}

void top2_softmax_batch_31b(const float* logits, int vocab, int batch,
                            Top2Prob31B* out, void* workspace, size_t workspace_bytes,
                            hipStream_t stream) {
    require(logits && out && workspace, "top2_softmax_batch_31b: null pointer");
    require(vocab >= 1 && vocab <= kGemma4_31B_Vocab, "top2_softmax_batch_31b: invalid vocab");
    require(batch >= 1 && batch <= kGemma4_31B_MaxBatch, "top2_softmax_batch_31b: invalid batch");
    const size_t need = top2_softmax_batch_31b_workspace_bytes(vocab, batch);
    require(workspace_bytes >= need, "top2_softmax_batch_31b: workspace too small");

    const int chunks = std::min(kArgmaxChunks, (vocab + 255) / 256);
    auto* partials = static_cast<Top2Partial31B*>(workspace);
    hipLaunchKernelGGL(top2_softmax_stage1_kernel,
                       dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(batch)),
                       dim3(256), 0, stream, logits, vocab, partials);
    hipLaunchKernelGGL(top2_softmax_stage2_kernel,
                       dim3(static_cast<unsigned>(batch)),
                       dim3(256), 0, stream, partials, chunks, out);
    check_hip(hipGetLastError());
}

void compact_kv_slots_31b(void* const* d_buf_ptrs, int num_bufs, size_t token_bytes,
                          const KvCompactMove31B* moves, int num_moves,
                          hipStream_t stream) {
    if (num_moves == 0 || num_bufs == 0 || token_bytes == 0) return;
    require(d_buf_ptrs && moves, "compact_kv_slots_31b: null pointer");
    require(num_bufs > 0 && num_moves >= 1 && num_moves <= 15, "compact_kv_slots_31b: invalid counts");
    KvCompactMoves15 packed{};
    packed.count = num_moves;
    for (int i = 0; i < num_moves; ++i) packed.m[i] = moves[i];
    hipLaunchKernelGGL(compact_kv_slots_31b_kernel, dim3(static_cast<unsigned>(num_bufs)),
                       dim3(256), 0, stream, d_buf_ptrs, token_bytes, packed);
    check_hip(hipGetLastError());
}

void mtp_spine_tree16_init_31b(SpineTree16State31B* st,
                               const int32_t* d_root_token,
                               const uint32_t* d_root_pos,
                               const Top2Prob31B* d_d0_top2,
                               hipStream_t stream) {
    require(st && d_root_token && d_root_pos && d_d0_top2, "mtp_spine_tree16_init_31b: null pointer");
    hipLaunchKernelGGL(mtp_spine_tree16_init_kernel, dim3(1), dim3(1), 0, stream,
                       st, d_root_token, d_root_pos, d_d0_top2);
    check_hip(hipGetLastError());
}

void mtp_spine_tree16_step_31b(SpineTree16State31B* st,
                               int depth,
                               const Top2Prob31B* d_top2_pair,
                               bool final_depth,
                               hipStream_t stream) {
    require(st && d_top2_pair, "mtp_spine_tree16_step_31b: null pointer");
    require(depth >= 1 && depth <= 6, "mtp_spine_tree16_step_31b: depth must be in 1..6");
    require(!final_depth || depth == 6, "mtp_spine_tree16_step_31b: final_depth requires depth == 6");
    hipLaunchKernelGGL(mtp_spine_tree16_step_kernel, dim3(1), dim3(1), 0, stream,
                       st, depth, d_top2_pair, final_depth);
    check_hip(hipGetLastError());
}

void mtp_spine_tree16_embed_concat_31b(const void* target_embd_q4,
                                       const SpineTree16State31B* st,
                                       const float* d_h_prev_pair,
                                       float* out_xh,
                                       float scale,
                                       hipStream_t stream) {
    require(target_embd_q4 && st && d_h_prev_pair && out_xh,
            "mtp_spine_tree16_embed_concat_31b: null pointer");
    hipLaunchKernelGGL(mtp_spine_tree16_embed_concat_kernel, dim3(2), dim3(256), 0, stream,
                       static_cast<const unsigned char*>(target_embd_q4),
                       st, d_h_prev_pair, out_xh,
                       kGemma4_31B_Vocab, kGemma4_31B_Hidden, scale);
    check_hip(hipGetLastError());
}

void gelu_gate_31b(const float* gate, const float* up, float* out, size_t n,
                   hipStream_t stream) {
    require(gate && up && out, "gelu_gate_31b: null pointer");
    if (n == 0) return;
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(gelu_gate_31b_kernel, grid, dim3(256), 0, stream, gate, up, out, n);
    check_hip(hipGetLastError());
}

void softcap_logits_31b(float* logits, size_t n, float softcap, hipStream_t stream) {
    require(logits != nullptr, "softcap_logits_31b: null pointer");
    if (n == 0 || softcap <= 0.0f) return;
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(softcap_logits_31b_kernel, grid, dim3(256), 0, stream, logits, n, softcap);
    check_hip(hipGetLastError());
}

size_t argmax_batch_31b_workspace_bytes(int vocab, int batch) {
    require(vocab >= 1 && vocab <= kGemma4_31B_Vocab, "argmax_batch_31b: invalid vocab");
    require(batch >= 1 && batch <= 64, "argmax_batch_31b: invalid batch");
    const int chunks = std::min(kArgmaxChunks, (vocab + 255) / 256);
    return size_t(batch) * size_t(chunks) * sizeof(ArgmaxPartial31B);
}

void argmax_batch_31b(const float* logits, int vocab, int32_t* ids, int batch,
                      void* workspace, size_t workspace_bytes,
                      float* values, float softcap, hipStream_t stream) {
    require(logits && ids && workspace, "argmax_batch_31b: null pointer");
    require(vocab >= 1 && vocab <= kGemma4_31B_Vocab, "argmax_batch_31b: invalid vocab");
    require(batch >= 1 && batch <= 64, "argmax_batch_31b: invalid batch");
    require(std::isfinite(softcap) && softcap >= 0.0f, "argmax_batch_31b: invalid softcap");
    const size_t need = argmax_batch_31b_workspace_bytes(vocab, batch);
    require(workspace_bytes >= need, "argmax_batch_31b: workspace too small");

    const int chunks = std::min(kArgmaxChunks, (vocab + 255) / 256);
    auto* partials = static_cast<ArgmaxPartial31B*>(workspace);
    hipLaunchKernelGGL(argmax_stage1_kernel, dim3(static_cast<unsigned>(chunks), static_cast<unsigned>(batch)),
                       dim3(256), 0, stream, logits, vocab, partials, softcap);
    hipLaunchKernelGGL(argmax_stage2_kernel, dim3(static_cast<unsigned>(batch)),
                       dim3(256), 0, stream, partials, chunks, ids, values);
    check_hip(hipGetLastError());
}

void split_fp32_to_half_pair_31b(const float* src, __half* dst_hi, __half* dst_lo,
                                 size_t n, uint32_t* status, hipStream_t stream) {
    require(src && dst_hi && dst_lo, "split_fp32_to_half_pair_31b: null pointer");
    if (n == 0) return;
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(split_fp32_to_half_pair_kernel, grid, dim3(256), 0, stream,
                       src, dst_hi, dst_lo, n, status);
    check_hip(hipGetLastError());
}

void cast_fp32_to_half_31b(const float* src, __half* dst, size_t n,
                           uint32_t* status, hipStream_t stream) {
    require(src && dst, "cast_fp32_to_half_31b: null pointer");
    if (n == 0) return;
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(cast_fp32_to_half_kernel, grid, dim3(256), 0, stream,
                       src, dst, n, status);
    check_hip(hipGetLastError());
}

namespace detail31b {

void split_fp32_to_half_strided_31b(const float* src, __half* dst_hi, __half* dst_lo,
                                    int n_rows, int k_tile, int k_total, int k_offset,
                                    uint32_t* status, hipStream_t stream) {
    const size_t total = size_t(n_rows) * size_t(k_tile);
    if (total == 0) return;
    if (k_tile == k_total && k_offset == 0) {
        split_fp32_to_half_pair_31b(src, dst_hi, dst_lo, total, status, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    hipLaunchKernelGGL(split_fp32_to_half_strided_kernel, grid, dim3(256), 0, stream,
                       src, dst_hi, dst_lo, n_rows, k_tile, k_total, k_offset, status);
    check_hip(hipGetLastError());
}

void cast_fp32_to_half_strided_31b(const float* src, __half* dst,
                                   int n_rows, int k_tile, int k_total, int k_offset,
                                   uint32_t* status, hipStream_t stream) {
    const size_t total = size_t(n_rows) * size_t(k_tile);
    if (total == 0) return;
    if (k_tile == k_total && k_offset == 0) {
        cast_fp32_to_half_31b(src, dst, total, status, stream);
        return;
    }
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    hipLaunchKernelGGL(cast_fp32_to_half_strided_kernel, grid, dim3(256), 0, stream,
                       src, dst, n_rows, k_tile, k_total, k_offset, status);
    check_hip(hipGetLastError());
}

} // namespace detail31b

} // namespace g4::gpu
