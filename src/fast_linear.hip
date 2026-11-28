#include "g4/fast_linear.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <array>

// Original native implementation, 2026-11-17. Q4 layout and invalid-ID
// semantics cross-checked against src/kernels.hip, SHA256
// b3e7c7cdcffc1e7a07700eee8b8fbbebded9373a8c3a3ea57f3b092aef07fd7c.
// No external engine code or runtime dependency; FP32 activation arithmetic.
namespace g4::gpu {
namespace {
constexpr int threads = 128;

struct HalfParts { uint32_t hi, lo; };
struct MultiProjection {
    const unsigned char* weights[3]{};
    float* output[3]{};
    int rows[3]{};
    uint32_t tiles[3]{};
};
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ HalfPair as_half_pair(uint32_t bits) {
    return __builtin_bit_cast(HalfPair, bits);
}
__device__ __forceinline__ uint32_t pair_bits(HalfPair value) {
    return __builtin_bit_cast(uint32_t, value);
}

__device__ __forceinline__ uint32_t load_packed4(const unsigned char* p) {
    // Q4_0 block starts alternate modulo four. memcpy preserves the true
    // two-byte alignment rather than dereferencing an unaligned uint32_t*.
    uint32_t value;
    __builtin_memcpy(&value, __builtin_assume_aligned(p, 2), sizeof(value));
    return value;
}
__device__ __forceinline__ float load_scale(const unsigned char* p) {
    __half_raw raw;
    __builtin_memcpy(&raw.x, __builtin_assume_aligned(p, 2), sizeof(raw.x));
    const __half scale = raw;
    return __half2float(scale);
}
__device__ __forceinline__ float4 load_x4(const float* p) {
    float4 value;
    __builtin_memcpy(&value, p, sizeof(value));
    return value;
}

// Bitwise-exact Q4_0 nibble dequantization: XOR 0x88888888 turns unsigned 0..15
// nibbles into signed 4-bit two's-complement -8..+7, lowering directly to
// v_xor_b32 + 8x v_bfe_i32 + v_cvt_f32_i32 + v_fma_mix_f32 (0 v_add_nc_u32).
__device__ __forceinline__ void dequant8(float d, uint32_t q, float a[8]) {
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

__device__ __forceinline__ void fma8(const float a[8], float4 lo, float4 hi, float acc[4]) {
    acc[0] = __builtin_fmaf(a[0], lo.x, acc[0]);
    acc[1] = __builtin_fmaf(a[1], lo.y, acc[1]);
    acc[2] = __builtin_fmaf(a[2], lo.z, acc[2]);
    acc[3] = __builtin_fmaf(a[3], lo.w, acc[3]);
    acc[0] = __builtin_fmaf(a[4], hi.x, acc[0]);
    acc[1] = __builtin_fmaf(a[5], hi.y, acc[1]);
    acc[2] = __builtin_fmaf(a[6], hi.z, acc[2]);
    acc[3] = __builtin_fmaf(a[7], hi.w, acc[3]);
}

__global__ void repack_q4(const unsigned char* __restrict__ source,
                           uint32_t* __restrict__ payload, uint16_t* __restrict__ scales,
                           int rows, int blocks, size_t tiles_per_expert, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int local = i % 16;
    const size_t tile_block = i / 16;
    const int qb = tile_block % blocks;
    const size_t tile = tile_block / blocks;
    const size_t expert = tile / tiles_per_expert;
    const size_t row = (tile % tiles_per_expert) * 16 + local;
    uint16_t scale = 0;
    uint32_t word[4]{};
    if (row < size_t(rows)) {
        const unsigned char* p = source + ((expert * rows + row) * blocks + qb) * 18;
        __builtin_memcpy(&scale, __builtin_assume_aligned(p, 2), 2);
#pragma unroll
        for (int j = 0; j < 4; ++j) word[j] = load_packed4(p + 2 + j * 4);
    }
    scales[i] = scale;
#pragma unroll
    for (int j = 0; j < 4; ++j) payload[tile_block * 64 + j * 16 + local] = word[j];
}

template<int Splits>
__global__ __launch_bounds__(Splits * 32)
void repacked_gemv(const uint32_t* __restrict__ payload,
                    const uint16_t* __restrict__ scales, const float* __restrict__ x,
                    float* __restrict__ y, int rows, int cols,
                    const int32_t* __restrict__ ids, int experts,
                    size_t tiles_per_expert, size_t stride, int group) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    const int local = lane & 15;
    const size_t row = size_t(blockIdx.x) * 16 + local;
    const int b = blockIdx.y, e = ids ? ids[b] : 0;
    if (e < 0 || e >= experts) {
        if (threadIdx.x < 16 && row < size_t(rows)) y[size_t(b) * rows + row] = NAN;
        return;
    }
    const float* xx = x + size_t(b / group) * stride;
    const int blocks = cols / 32;
    const size_t tile = size_t(e) * tiles_per_expert + blockIdx.x;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int qb = wave + (lane >> 4) * Splits; qb < blocks; qb += Splits * 2) {
        const size_t index = tile * blocks + qb;
        __half_raw raw; raw.x = scales[index * 16 + local];
        const __half scale = raw;
        const float d = __half2float(scale);
#pragma unroll
        for (int word = 0; word < 4; ++word) {
            const uint32_t q = payload[index * 64 + word * 16 + local];
            const float4 lo = load_x4(xx + qb * 32 + word * 4);
            const float4 hi = load_x4(xx + qb * 32 + word * 4 + 16);
            a0 = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, a0);
            a1 = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, a1);
            a2 = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, a2);
            a3 = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, a3);
            a0 = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, a0);
            a1 = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, a1);
            a2 = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, a2);
            a3 = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, a3);
        }
    }
    float v = (a0 + a1) + (a2 + a3);
    v += __shfl_down(v, 16, 32);
    __shared__ float partial[Splits][16];
    if (lane < 16) partial[wave][local] = v;
    __syncthreads();
    if (threadIdx.x < 16 && row < size_t(rows)) {
        float result = 0;
#pragma unroll
        for (int s = 0; s < Splits; ++s) result += partial[s][local];
        y[size_t(b) * rows + row] = result;
    }
}

__global__ __launch_bounds__(threads)
void block32_gemv(const unsigned char* __restrict__ w, const float* __restrict__ x,
                   float* __restrict__ y, int rows, int cols,
                   const int32_t* __restrict__ ids, int experts, size_t stride, int group) {
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= size_t(rows)) return;
    const int lane = threadIdx.x & 31, b = blockIdx.y;
    const int e = ids ? ids[b] : 0;
    if (e < 0 || e >= experts) {
        if (!lane) y[size_t(b) * rows + row] = NAN;
        return;
    }
    const int blocks = cols / 32;
    const unsigned char* ww = w + (size_t(e) * rows + row) * size_t(blocks) * 18;
    const float* xx = x + size_t(b / group) * stride;
    float acc[8]{};
    for (int qb = lane; qb < blocks; qb += 32) {
        const unsigned char* p = ww + size_t(qb) * 18;
        uint4 packed;
        __builtin_memcpy(&packed, __builtin_assume_aligned(p + 2, 2), sizeof(packed));
        const float d = load_scale(p);
        const uint32_t words[4]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = words[j];
            const float4 lo = load_x4(xx + qb * 32 + j * 4);
            const float4 hi = load_x4(xx + qb * 32 + j * 4 + 16);
            acc[0] = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, acc[0]);
            acc[1] = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, acc[1]);
            acc[2] = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, acc[2]);
            acc[3] = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, acc[3]);
            acc[4] = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, acc[4]);
            acc[5] = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, acc[5]);
            acc[6] = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, acc[6]);
            acc[7] = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, acc[7]);
        }
    }
    float v = ((acc[0] + acc[1]) + (acc[2] + acc[3])) +
              ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
    if (!lane) y[size_t(b) * rows + row] = v;
}

template<int Count, int BlockThreads = threads, int Vectors = 1>
__global__ __launch_bounds__(BlockThreads)
void multi_project(MultiProjection plan, const float* __restrict__ x,
                     int cols, size_t stride) {
    uint32_t tile = blockIdx.x;
    int projection = 0;
    if (tile >= plan.tiles[0]) {
        tile -= plan.tiles[0]; projection = 1;
        if constexpr (Count == 3)
            if (tile >= plan.tiles[1]) { tile -= plan.tiles[1]; projection = 2; }
    }
    const size_t row = size_t(tile) * (BlockThreads / 32) + threadIdx.x / 32;
    const int rows = plan.rows[projection];
    if (row >= size_t(rows)) return;
    const int lane = threadIdx.x & 31, offset = (lane & 3) * 4;
    const int blocks = cols / 32;
    const unsigned char* ww = plan.weights[projection] + row * size_t(blocks) * 18;
    float acc[Vectors][4]{};
#pragma unroll 2
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const unsigned char* p = ww + size_t(qb) * 18;
        float a[8];
        dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            const float* xx = x + (size_t(blockIdx.y) * Vectors + b) * stride;
            fma8(a, load_x4(xx + col), load_x4(xx + col + 16), acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        if (!lane) plan.output[projection][(size_t(blockIdx.y) * Vectors + b) * rows + row] = v;
    }
}

// Register-only 2 rows/wave (8 rows/CTA, zero LDS, zero barriers) multi_project
// halving x-vector L0/L1 reads per weight row at B=4 while preserving 16 waves/SIMD
// and bitwise-identical packed4 FP32 reduction order.
template<int Count, int Vectors>
__global__ __launch_bounds__(threads)
void multi_project_rows2(MultiProjection plan, const float* __restrict__ x,
                         int cols, size_t stride) {
    uint32_t tile = blockIdx.x;
    int projection = 0;
    if (tile >= plan.tiles[0]) {
        tile -= plan.tiles[0]; projection = 1;
        if constexpr (Count == 3)
            if (tile >= plan.tiles[1]) { tile -= plan.tiles[1]; projection = 2; }
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, offset = (lane & 3) * 4;
    const size_t first_row = size_t(tile) * 8 + size_t(wave) * 2;
    const int rows = plan.rows[projection];
    if (first_row >= size_t(rows)) return;
    const int blocks = cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = plan.weights[projection] + first_row * row_bytes;
    const bool full_tile = (first_row + 2 <= size_t(rows));
    float acc[2][Vectors][4]{};
    if (full_tile) {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const unsigned char* p0 = ww + size_t(qb) * 18;
            const unsigned char* p1 = ww + row_bytes + size_t(qb) * 18;
            const float d0 = load_scale(p0), d1 = load_scale(p1);
            const uint32_t q0 = load_packed4(p0 + 2 + offset), q1 = load_packed4(p1 + 2 + offset);
            float a0[8], a1[8];
            dequant8(d0, q0, a0);
            dequant8(d1, q1, a1);
            const int col = qb * 32 + offset;
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* xx = x + size_t(b) * stride;
                const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
                fma8(a0, lo, hi, acc[0][b]);
                fma8(a1, lo, hi, acc[1][b]);
            }
        }
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const unsigned char* p0 = ww + size_t(qb) * 18;
            float a0[8];
            dequant8(load_scale(p0), load_packed4(p0 + 2 + offset), a0);
            const int col = qb * 32 + offset;
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* xx = x + size_t(b) * stride;
                fma8(a0, load_x4(xx + col), load_x4(xx + col + 16), acc[0][b]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (full_tile || first_row + r < size_t(rows)) {
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
                for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
                if (!lane) plan.output[projection][size_t(b) * rows + first_row + r] = v;
            }
        }
    }
}

template<int Vectors = 1>
__global__ __launch_bounds__(threads)
void gate_up(const unsigned char* __restrict__ gate,
               const unsigned char* __restrict__ up, const float* __restrict__ x,
               float* __restrict__ out, int rows, int cols, size_t stride) {
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= size_t(rows)) return;
    const int lane = threadIdx.x & 31, offset = (lane & 3) * 4, blocks = cols / 32;
    const size_t start = row * size_t(blocks) * 18;
    // Single-pass gate+up for all batch sizes: shares x loads across both weight
    // matrices with zero LDS/barriers while keeping <=96 VGPRs (16 waves/SIMD).
    float ag[Vectors][4]{}, au[Vectors][4]{};
    auto step = [&](int qb) {
        const unsigned char* gp = gate + start + size_t(qb) * 18;
        const unsigned char* up_p = up + start + size_t(qb) * 18;
        const float dg = load_scale(gp), du = load_scale(up_p);
        const uint32_t qg = load_packed4(gp + 2 + offset), qu = load_packed4(up_p + 2 + offset);
        float wg[8], wu[8];
        dequant8(dg, qg, wg);
        dequant8(du, qu, wu);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            const float* xx = x + (size_t(blockIdx.y) * Vectors + b) * stride;
            const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
            fma8(wg, lo, hi, ag[b]);
            fma8(wu, lo, hi, au[b]);
        }
    };
    if constexpr (Vectors <= 2) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    }
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        float g = (ag[b][0] + ag[b][1]) + (ag[b][2] + ag[b][3]);
        float u = (au[b][0] + au[b][1]) + (au[b][2] + au[b][3]);
        for (int delta = 16; delta; delta /= 2) {
            g += __shfl_down(g, delta, 32);
            u += __shfl_down(u, delta, 32);
        }
        if (!lane)
            out[(size_t(blockIdx.y) * Vectors + b) * rows + row] = 0.5f * g *
                (1 + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    }
}

template<int Vectors>
__device__ __forceinline__ void router_f32_accumulate(
    const float* __restrict__ rw, const float* __restrict__ router_x,
    size_t b_base, size_t router_stride, int router_cols, int tid, float v[Vectors]) {
    // Keep exact left-to-right j = tid, tid+256, ... FP32 summation order while
    // overlapping bursts of 4 global loads for the hot H=2816 (11*256) shape.
    if (router_cols == 2816) {
        auto step4 = [&](int base_j) {
            const float w0 = rw[base_j], w1 = rw[base_j + 256],
                        w2 = rw[base_j + 512], w3 = rw[base_j + 768];
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* rx = router_x + (b_base + b) * router_stride;
                const float x0 = rx[base_j], x1 = rx[base_j + 256],
                            x2 = rx[base_j + 512], x3 = rx[base_j + 768];
                v[b] += x0 * w0;
                v[b] += x1 * w1;
                v[b] += x2 * w2;
                v[b] += x3 * w3;
            }
        };
        step4(tid);
        step4(tid + 1024);
        {
            const int base_j = tid + 2048;
            const float w0 = rw[base_j], w1 = rw[base_j + 256], w2 = rw[base_j + 512];
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* rx = router_x + (b_base + b) * router_stride;
                const float x0 = rx[base_j], x1 = rx[base_j + 256], x2 = rx[base_j + 512];
                v[b] += x0 * w0;
                v[b] += x1 * w1;
                v[b] += x2 * w2;
            }
        }
    } else {
        for (int j = tid; j < router_cols; j += 256) {
            const float wv = rw[j];
#pragma unroll
            for (int b = 0; b < Vectors; ++b)
                v[b] += router_x[(b_base + b) * router_stride + j] * wv;
        }
    }
}

template<bool Ordered, int Vectors = 1, int RowsPerWave = 1>
__global__ __launch_bounds__(256)
void down_router(const unsigned char* __restrict__ down_w,
                   const float* __restrict__ down_x, float* __restrict__ down_y,
                   int down_rows, int down_cols, const float* __restrict__ router_w,
                   const float* __restrict__ router_x, float* __restrict__ router_y,
                   int router_rows, int router_cols, size_t down_stride,
                   size_t router_stride) {
    __shared__ float s[256];
    const int tid = threadIdx.x;
    const size_t b_base = size_t(blockIdx.y) * Vectors;
    // Schedule F32 router CTAs FIRST (blockIdx.x < router_rows) so they overlap
    // behind the much longer Q4 dense down wave instead of stalling at tail.
    if (blockIdx.x < uint32_t(router_rows)) {
        const int row = int(blockIdx.x);
        const float* rw = router_w + size_t(row) * router_cols;
        float v[Vectors]{};
        router_f32_accumulate<Vectors>(rw, router_x, b_base, router_stride, router_cols, tid, v);
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            if (b > 0) __syncthreads();
            s[tid] = v[b];
            __syncthreads();
            if constexpr (Ordered) {
                if (tid < 32) {
                    const float a = s[tid] + s[tid + 128];
                    const float bb = s[tid + 64] + s[tid + 192];
                    const float c = s[tid + 32] + s[tid + 160];
                    const float d = s[tid + 96] + s[tid + 224];
                    float total = (a + bb) + (c + d);
                    for (int delta = 16; delta; delta /= 2)
                        total += __shfl_down(total, delta, 32);
                    if (!tid) router_y[(b_base + b) * router_rows + row] = total;
                }
            } else {
                for (int n = 128; n; n /= 2) {
                    if (tid < n) s[tid] += s[tid + n];
                    __syncthreads();
                }
                if (!tid) router_y[(b_base + b) * router_rows + row] = s[0];
            }
        }
        return;
    }
    const int lane = tid & 31, wave = tid >> 5, offset = (lane & 3) * 4;
    const uint32_t down_tile = blockIdx.x - uint32_t(router_rows);
    const size_t first_row = size_t(down_tile) * (8 * RowsPerWave) + size_t(wave) * RowsPerWave;
    if (first_row >= size_t(down_rows)) return;
    const int blocks = down_cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = down_w + first_row * row_bytes;
    const bool full_tile = (first_row + RowsPerWave <= size_t(down_rows));
    float acc[RowsPerWave][Vectors][4]{};
    if (full_tile) {
        auto step = [&](int qb) {
            float d[RowsPerWave];
            uint32_t q[RowsPerWave];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                d[r] = load_scale(p);
                q[r] = load_packed4(p + 2 + offset);
            }
            float a[RowsPerWave][8];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) dequant8(d[r], q[r], a[r]);
            const int col = qb * 32 + offset;
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* xx = down_x + (b_base + b) * down_stride;
                const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
#pragma unroll
                for (int r = 0; r < RowsPerWave; ++r) fma8(a[r], lo, hi, acc[r][b]);
            }
        };
        if constexpr (RowsPerWave == 1 && Vectors <= 2) {
#pragma unroll 2
            for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
        } else {
            for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
        }
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                if (first_row + r < size_t(down_rows)) {
                    const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                    float a[8];
                    dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
#pragma unroll
                    for (int b = 0; b < Vectors; ++b) {
                        const float* xx = down_x + (b_base + b) * down_stride;
                        fma8(a, load_x4(xx + col), load_x4(xx + col + 16), acc[r][b]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        if (full_tile || first_row + r < size_t(down_rows)) {
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
                for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
                if (!lane) down_y[(b_base + b) * down_rows + first_row + r] = v;
            }
        }
    }
}

// C1 DAG fusion preserves the existing packed4/GELU arithmetic. The expert
// row mapping follows decode_wmma.hip's native FP32 gate_up (2026-11-17).
// Source SHA256: b073bcdbb06174cb85ec108c553081c551d8abd898554a3aef9903d84e949cc5.
__device__ __forceinline__ void dag_gate_up_row(const unsigned char* gate,
    const unsigned char* up, const float* x, float* out, size_t row, int cols) {
    const int lane = threadIdx.x & 31, blocks = cols / 32;
    const size_t start = row * size_t(blocks) * 18;
    const float* xx = x;
    float acc[2][4]{};
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int offset = (lane & 3) * 4;
        const float4 lo = load_x4(xx + qb * 32 + offset);
        const float4 hi = load_x4(xx + qb * 32 + offset + 16);
#pragma unroll
        for (int which = 0; which < 2; ++which) {
            const unsigned char* p = (which ? up : gate) + start + size_t(qb) * 18;
            const uint32_t q = load_packed4(p + 2 + offset);
            const float d = load_scale(p);
            acc[which][0] = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, acc[which][0]);
            acc[which][1] = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, acc[which][1]);
            acc[which][2] = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, acc[which][2]);
            acc[which][3] = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, acc[which][3]);
            acc[which][0] = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, acc[which][0]);
            acc[which][1] = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, acc[which][1]);
            acc[which][2] = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, acc[which][2]);
            acc[which][3] = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, acc[which][3]);
        }
    }
    float value[2]{};
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        float v = (acc[which][0] + acc[which][1]) + (acc[which][2] + acc[which][3]);
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        value[which] = v;
    }
    if (!lane) {
        const float a = value[0];
        out[row] = 0.5f * a *
            (1 + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a))) * value[1];
    }
}

__global__ __launch_bounds__(256)
void dag_gate_router(const unsigned char* gate, const unsigned char* up,
    const float* x, float* out, int rows, int cols, const float* rw,
    const float* rx, float* ry, int rc, uint32_t gate_tiles) {
    const int t = threadIdx.x;
    if (blockIdx.x < gate_tiles) {
        const size_t row = size_t(blockIdx.x) * 8 + t / 32;
        if (row < size_t(rows)) dag_gate_up_row(gate, up, x, out, row, cols);
        return;
    }
    const size_t row = blockIdx.x - gate_tiles;
    float v = 0;
    for (int j = t; j < rc; j += 256) v += rx[j] * rw[row * rc + j];
    __shared__ float s[256];
    s[t] = v;
    __syncthreads();
    if (t < 32) {
        const float a = s[t] + s[t + 128];
        const float b = s[t + 64] + s[t + 192];
        const float c = s[t + 32] + s[t + 160];
        const float d = s[t + 96] + s[t + 224];
        float total = (a + b) + (c + d);
        for (int delta = 16; delta; delta /= 2) total += __shfl_down(total, delta, 32);
        if (!t) ry[row] = total;
    }
}

__global__ __launch_bounds__(threads)
void dag_down_expert(const unsigned char* down_w, const float* down_x,
    float* down_y, int down_rows, int down_cols, const unsigned char* expert_w,
    const float* expert_x, const int32_t* ids, float* expert_y, int experts,
    int hidden, int expert_cols, uint32_t down_tiles, uint32_t expert_tiles) {
    const int tid = threadIdx.x;
    if (blockIdx.x >= down_tiles) {
        const uint32_t tile = blockIdx.x - down_tiles;
        const int selected = tile / expert_tiles;
        const size_t row = size_t(tile % expert_tiles) * 4 + tid / 32;
        if (row >= size_t(hidden)) return;
        const int e = ids[selected];
        float* out = expert_y + size_t(selected) * hidden;
        if (e < 0 || e >= experts) { if (!(tid & 31)) out[row] = NAN; return; }
        const size_t plane = size_t(hidden) * (expert_cols / 32) * 18;
        const auto* gate = expert_w + size_t(e) * 2 * plane;
        dag_gate_up_row(gate, gate + plane, expert_x, out, row, expert_cols);
        return;
    }
    const size_t row = size_t(blockIdx.x) * 4 + tid / 32;
    if (row >= size_t(down_rows)) return;
    const int lane = tid & 31, blocks = down_cols / 32;
    const unsigned char* ww = down_w + row * size_t(blocks) * 18;
    const float* xx = down_x;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int offset = (lane & 3) * 4;
        const unsigned char* p = ww + size_t(qb) * 18;
        const uint32_t q = load_packed4(p + 2 + offset);
        const float d = load_scale(p);
        const float4 lo = load_x4(xx + qb * 32 + offset);
        const float4 hi = load_x4(xx + qb * 32 + offset + 16);
        a0 = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, a0);
        a1 = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, a1);
        a2 = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, a2);
        a3 = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, a3);
        a0 = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, a0);
        a1 = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, a1);
        a2 = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, a2);
        a3 = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, a3);
    }
    float v = (a0 + a1) + (a2 + a3);
    for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
    if (!lane) down_y[row] = v;
}

// Builtin provenance: AMD ROCm Optimization Guide, floating-point dot-product
// builtins, accessed 2026-11-17. The local ROCm 10.2 compiler emits
// v_dot2acc_f32_f16 for __builtin_amdgcn_fdot2 on gfx1100. Correctness passed;
// reports/sprint-fast-linear-fdot2-c1.jsonl shows no useful performance gain.
// This opt-in experiment is not selected by fast_q4_matvec.
// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/
// compiler-builtins/cross-arch/arithmetic-ref/dot-float-builtins.html
__global__ void prepare_half_parts(const float* x, HalfParts* parts,
                                    uint32_t* fallback, int cols, size_t stride) {
    const int group = blockIdx.x;
    const float* input = x + size_t(group) * stride;
    uint32_t bad = 0;
    for (int pair = threadIdx.x; pair < cols / 2; pair += blockDim.x) {
        HalfPair hi{}, lo{};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float v = input[pair * 2 + i];
            const _Float16 h = _Float16(v);
            const float residual = (v - float(h)) * 256.f;
            const _Float16 l = _Float16(residual);
            bad |= !__builtin_isfinite(v) || __builtin_fabsf(v) > 65504.f ||
                !__builtin_isfinite(residual) || __builtin_fabsf(residual) > 65504.f ||
                // Avoid depending on a device's packed-half subnormal mode.
                (h != _Float16(0) && __builtin_fabsf(float(h)) < 0x1p-14f) ||
                (residual != 0 && l == _Float16(0));
            hi[i] = h; lo[i] = l;
        }
        parts[size_t(group) * (cols / 2) + pair] = {pair_bits(hi), pair_bits(lo)};
    }
    for (int delta = 16; delta; delta /= 2) bad |= __shfl_down(bad, delta, 32);
    __shared__ uint32_t flags[8];
    if (!(threadIdx.x & 31)) flags[threadIdx.x / 32] = bad;
    __syncthreads();
    if (!threadIdx.x) {
        uint32_t value = 0;
        for (int i = 0; i < 8; ++i) value |= flags[i];
        fallback[group] = value;
    }
}

__global__ __launch_bounds__(threads)
void fdot2_gemv(const unsigned char* __restrict__ w,
                 const float* __restrict__ x, float* __restrict__ y,
                 int rows, int cols, const int32_t* __restrict__ ids,
                 int experts, size_t stride, int group_size,
                 const HalfParts* __restrict__ parts,
                 const uint32_t* __restrict__ fallback) {
    const int lane = threadIdx.x & 31;
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= size_t(rows)) return;
    const int b = blockIdx.y;
    const int e = ids ? ids[b] : 0;
    if (e < 0 || e >= experts) {
        if (!lane) y[size_t(b) * rows + row] = NAN;
        return;
    }
    const int group = stride ? b / group_size : 0;
    const int blocks = cols / 32;
    const unsigned char* ww = w + (size_t(e) * rows + row) * size_t(blocks) * 18;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (fallback[group]) {
        const float* xx = x + size_t(group) * stride;
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int offset = (lane & 3) * 4;
            const unsigned char* p = ww + size_t(qb) * 18;
            const uint32_t q = load_packed4(p + 2 + offset);
            const float d = load_scale(p);
            const float4 lo = load_x4(xx + qb * 32 + offset);
            const float4 hi = load_x4(xx + qb * 32 + offset + 16);
            a0 = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, a0);
            a1 = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, a1);
            a2 = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, a2);
            a3 = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, a3);
            a0 = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, a0);
            a1 = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, a1);
            a2 = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, a2);
            a3 = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, a3);
        }
    } else {
        const HalfParts* input = parts + size_t(group) * (cols / 2);
        float high[2]{}, low[2]{};
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int offset = (lane & 3) * 4;
            const unsigned char* p = ww + size_t(qb) * 18;
            const uint32_t q = load_packed4(p + 2 + offset);
            const float d32 = load_scale(p);
            if (d32 != 0 && __builtin_fabsf(d32) < 0x1p-14f) {
                // Keep subnormal weight products independent of packed-half
                // denormal modes. Normal-weight dot2 remains the fast branch.
                const float* xx = x + size_t(group) * stride;
                const float4 lo = load_x4(xx + qb * 32 + offset);
                const float4 hi = load_x4(xx + qb * 32 + offset + 16);
                a0 = __builtin_fmaf(d32 * float(int(q & 15) - 8), lo.x, a0);
                a1 = __builtin_fmaf(d32 * float(int((q >> 8) & 15) - 8), lo.y, a1);
                a2 = __builtin_fmaf(d32 * float(int((q >> 16) & 15) - 8), lo.z, a2);
                a3 = __builtin_fmaf(d32 * float(int((q >> 24) & 15) - 8), lo.w, a3);
                a0 = __builtin_fmaf(d32 * float(int((q >> 4) & 15) - 8), hi.x, a0);
                a1 = __builtin_fmaf(d32 * float(int((q >> 12) & 15) - 8), hi.y, a1);
                a2 = __builtin_fmaf(d32 * float(int((q >> 20) & 15) - 8), hi.z, a2);
                a3 = __builtin_fmaf(d32 * float(int((q >> 28) & 15) - 8), hi.w, a3);
                continue;
            }
            const _Float16 d = _Float16(d32);
            const HalfPair scale{d, d};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int shift = pair * 16 + half * 4;
                    const HalfPair quant{_Float16(int((q >> shift) & 15) - 8),
                        _Float16(int((q >> (shift + 8)) & 15) - 8)};
                    const HalfPair weight = scale * quant;
                    const HalfParts value = input[qb * 16 + offset / 2 + pair + half * 8];
                    high[pair] = __builtin_amdgcn_fdot2(weight, as_half_pair(value.hi), high[pair], false);
                    low[pair] = __builtin_amdgcn_fdot2(weight, as_half_pair(value.lo), low[pair], false);
                }
            }
        }
        a0 += high[0]; a1 += high[1];
        a2 += low[0] * (1.f / 256.f); a3 += low[1] * (1.f / 256.f);
    }
    float v = (a0 + a1) + (a2 + a3);
    for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
    if (!lane) y[size_t(b) * rows + row] = v;
}

template<int RowsPerWave, int BlockThreads = threads>
__global__ __launch_bounds__(BlockThreads)
void packed_gemv(const unsigned char* __restrict__ w,
                 const float* __restrict__ x, float* __restrict__ y,
                 int rows, int cols, const int32_t* __restrict__ ids,
                 int experts, size_t input_stride, int group_size) {
    constexpr int rows_per_block = (BlockThreads / 32) * RowsPerWave;
    const int lane = threadIdx.x & 31, offset = (lane & 3) * 4;
    const size_t first_row = size_t(blockIdx.x) * rows_per_block +
                             (threadIdx.x / 32) * RowsPerWave;
    if (first_row >= size_t(rows)) return;
    const int b = blockIdx.y;
    const int e = ids ? ids[b] : 0;
    if (e < 0 || e >= experts) {
        if (lane == 0)
            for (int r = 0; r < RowsPerWave; ++r)
                if (first_row + r < size_t(rows))
                    y[size_t(b) * rows + first_row + r] = NAN;
        return;
    }
    const int blocks = cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = w + (size_t(e) * rows + first_row) * row_bytes;
    const float* xx = x + size_t(b / group_size) * input_stride;
    const bool full_tile = (first_row + RowsPerWave <= size_t(rows));
    float acc[RowsPerWave][4] = {};
    // Four lanes share each Q4 block; VDR=2 unroll overlaps two iterations of
    // global_load_d16_b16 + global_load_b32 + global_load_b128 with dequant/FMAs.
    if (full_tile) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
            const float4 lo = load_x4(xx + col);
            const float4 hi = load_x4(xx + col + 16);
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                float a[8];
                dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
                fma8(a, lo, hi, acc[r]);
            }
        }
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
            const float4 lo = load_x4(xx + col);
            const float4 hi = load_x4(xx + col + 16);
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                if (first_row + r < size_t(rows)) {
                    const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                    float a[8];
                    dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
                    fma8(a, lo, hi, acc[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        float v = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        if (lane == 0 && (full_tile || first_row + r < size_t(rows)))
            y[size_t(b) * rows + first_row + r] = v;
    }
}

// Independent vectors reuse the same Q4 payload and dequantized values.
// Each vector retains the scalar kernel's FP32 FMA and reduction order.
template<int Vectors = 2, int BlockThreads = threads>
__global__ __launch_bounds__(BlockThreads)
void packed_pair(const unsigned char* __restrict__ w, const float* __restrict__ x,
                 float* __restrict__ y, int rows, int cols, size_t stride) {
    constexpr int rows_per_block = BlockThreads / 32;
    const size_t row = size_t(blockIdx.x) * rows_per_block + (threadIdx.x >> 5);
    if (row >= size_t(rows)) return;
    const int lane = threadIdx.x & 31, offset = (lane & 3) * 4, blocks = cols / 32;
    const auto* ww = w + row * size_t(blocks) * 18;
    float acc[Vectors][4]{};
#pragma unroll 2
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const unsigned char* p = ww + size_t(qb) * 18;
        float a[8];
        dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            const auto* xx = x + size_t(b) * stride;
            const float4 lo = load_x4(xx + col);
            acc[b][0] = __builtin_fmaf(a[0], lo.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[1], lo.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[2], lo.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[3], lo.w, acc[b][3]);
            const float4 hi = load_x4(xx + col + 16);
            acc[b][0] = __builtin_fmaf(a[4], hi.x, acc[b][0]);
            acc[b][1] = __builtin_fmaf(a[5], hi.y, acc[b][1]);
            acc[b][2] = __builtin_fmaf(a[6], hi.z, acc[b][2]);
            acc[b][3] = __builtin_fmaf(a[7], hi.w, acc[b][3]);
        }
    }
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        if (!lane) y[size_t(b) * rows + row] = v;
    }
}

// Register-only multi-row batched GEMV (zero LDS, zero barriers): each wave
// processes RowsPerWave weight rows against Vectors inputs, cutting x-vector
// L0/L1 reads by RowsPerWave at B=4 while sustaining 16 waves/SIMD (<=96 VGPRs).
// Bitwise identical to packed4.
template<int RowsPerWave, int Vectors, int BlockThreads = threads>
__global__ __launch_bounds__(BlockThreads)
void packed_pair_multi(const unsigned char* __restrict__ w, const float* __restrict__ x,
                       float* __restrict__ y, int rows, int cols, size_t stride) {
    constexpr int rows_per_block = (BlockThreads / 32) * RowsPerWave;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, offset = (lane & 3) * 4;
    const size_t first_row = size_t(blockIdx.x) * rows_per_block + size_t(wave) * RowsPerWave;
    if (first_row >= size_t(rows)) return;
    const int blocks = cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = w + first_row * row_bytes;
    const bool full_tile = (first_row + RowsPerWave <= size_t(rows));
    float acc[RowsPerWave][Vectors][4]{};
    if (full_tile) {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            float d[RowsPerWave];
            uint32_t q[RowsPerWave];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                d[r] = load_scale(p);
                q[r] = load_packed4(p + 2 + offset);
            }
            float a[RowsPerWave][8];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) dequant8(d[r], q[r], a[r]);
            const int col = qb * 32 + offset;
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* xx = x + size_t(b) * stride;
                const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
#pragma unroll
                for (int r = 0; r < RowsPerWave; ++r) fma8(a[r], lo, hi, acc[r][b]);
            }
        }
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                if (first_row + r < size_t(rows)) {
                    const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                    float a[8];
                    dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
#pragma unroll
                    for (int b = 0; b < Vectors; ++b) {
                        const float* xx = x + size_t(b) * stride;
                        fma8(a, load_x4(xx + col), load_x4(xx + col + 16), acc[r][b]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        if (full_tile || first_row + r < size_t(rows)) {
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
                for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
                if (!lane) y[size_t(b) * rows + first_row + r] = v;
            }
        }
    }
}

// Phase 2b fused kernel helpers: exact hierarchical wave32 top-8 sort matching
// src/fast_misc.hip route_sort128<true>.
__device__ __forceinline__ void dr_route_compare(float& value, int& id, float other, int oid,
                                                 bool keep_best) {
    const bool other_better = other > value || (other == value && oid < id);
    if (other_better == keep_best) { value = other; id = oid; }
}
__device__ __forceinline__ void dr_route_wave_sort(float& value, int& id, int lane) {
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (int stride = width / 2; stride; stride /= 2) {
            const float other = __shfl_xor(value, stride, 32);
            const int oid = __shfl_xor(id, stride, 32);
            const bool keep_best = ((lane & stride) == 0) == ((lane & width) == 0);
            dr_route_compare(value, id, other, oid, keep_best);
        }
    }
}

template<int Vectors, int RowsPerWave = 1>
__global__ __launch_bounds__(256)
void down_router_top8_kernel(const unsigned char* __restrict__ down_w,
                             const float* __restrict__ down_x, float* __restrict__ down_y,
                             int down_rows, int down_cols, const float* __restrict__ router_w,
                             const float* __restrict__ router_x, float* __restrict__ router_y,
                             int32_t* __restrict__ ids, float* __restrict__ route_weights,
                             uint32_t* __restrict__ sync_counter, int router_cols,
                             size_t down_stride, size_t router_stride) {
    __shared__ struct {
        float s[256];
        float sort_vals[32];
        int sort_idx[32];
        int invalid[4];
        int is_last;
    } smem;
    const int tid = threadIdx.x;
    // Schedule the 128 F32 router CTAs + top-8 epilogue FIRST so they overlap
    // behind the Q4 dense down wave with zero tail bubble.
    if (blockIdx.x < 128u) {
        const int row = int(blockIdx.x);
        const float* rw = router_w + size_t(row) * router_cols;
        float v[Vectors]{};
        router_f32_accumulate<Vectors>(rw, router_x, 0, router_stride, router_cols, tid, v);
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            if (b > 0) __syncthreads();
            smem.s[tid] = v[b];
            __syncthreads();
            if (tid < 32) {
                const float a = smem.s[tid] + smem.s[tid + 128];
                const float bb = smem.s[tid + 64] + smem.s[tid + 192];
                const float c = smem.s[tid + 32] + smem.s[tid + 160];
                const float d = smem.s[tid + 96] + smem.s[tid + 224];
                float total = (a + bb) + (c + d);
                for (int delta = 16; delta; delta /= 2)
                    total += __shfl_down(total, delta, 32);
                if (!tid) router_y[size_t(b) * 128 + row] = total;
            }
        }
        // Publish router_y writes from all waves to L2 before signaling completion.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t done = __hip_atomic_fetch_add(
                sync_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            smem.is_last = (done == 127u) ? 1 : 0;
        }
        __syncthreads();
        if (!smem.is_last) return;
        // Invalidate per-WGP L0 caches on all surviving waves before reading router_y.
        (void)__hip_atomic_load(sync_counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        volatile const float* ry_vol = router_y;
        const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            if (b > 0) __syncthreads();
            if (tid < 128) {
                float value = ry_vol[size_t(b) * 128 + tid];
                int id = tid;
                const int bad = __any(!isfinite(value));
                if (!lane) smem.invalid[wave] = bad;
                __syncthreads();
                if (smem.invalid[0] || smem.invalid[1] || smem.invalid[2] || smem.invalid[3]) {
                    if (tid < 8) {
                        ids[size_t(b) * 8 + tid] = -1;
                        route_weights[size_t(b) * 8 + tid] = NAN;
                    }
                } else {
                    dr_route_wave_sort(value, id, lane);
                    if (lane < 8) {
                        smem.sort_vals[wave * 8 + lane] = value;
                        smem.sort_idx[wave * 8 + lane] = id;
                    }
                    __syncthreads();
                    if (wave == 0) {
                        value = smem.sort_vals[lane];
                        id = smem.sort_idx[lane];
                        dr_route_wave_sort(value, id, lane);
                        const float maximum = __shfl(value, 0, 32);
                        const float exponential = lane < 8 ? expf(value - maximum) : 0.f;
                        float denominator = 0.f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float term = __shfl(exponential, k, 32);
                            if (!lane) denominator += term;
                        }
                        denominator = __shfl(denominator, 0, 32);
                        if (lane < 8) {
                            ids[size_t(b) * 8 + lane] = id;
                            route_weights[size_t(b) * 8 + lane] = denominator ? exponential / denominator : NAN;
                        }
                    }
                }
            } else {
                __syncthreads();
                if (!(smem.invalid[0] || smem.invalid[1] || smem.invalid[2] || smem.invalid[3]))
                    __syncthreads();
            }
        }
        __syncthreads();
        if (tid == 0)
            __hip_atomic_store(sync_counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const int lane = tid & 31, wave = tid >> 5, offset = (lane & 3) * 4;
    const uint32_t down_tile = blockIdx.x - 128u;
    const size_t first_row = size_t(down_tile) * (8 * RowsPerWave) + size_t(wave) * RowsPerWave;
    if (first_row >= size_t(down_rows)) return;
    const int blocks = down_cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = down_w + first_row * row_bytes;
    const bool full_tile = (first_row + RowsPerWave <= size_t(down_rows));
    float acc[RowsPerWave][Vectors][4]{};
    if (full_tile) {
        auto step = [&](int qb) {
            float d[RowsPerWave];
            uint32_t q[RowsPerWave];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                d[r] = load_scale(p);
                q[r] = load_packed4(p + 2 + offset);
            }
            float a[RowsPerWave][8];
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) dequant8(d[r], q[r], a[r]);
            const int col = qb * 32 + offset;
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                const float* xx = down_x + size_t(b) * down_stride;
                const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
#pragma unroll
                for (int r = 0; r < RowsPerWave; ++r) fma8(a[r], lo, hi, acc[r][b]);
            }
        };
        if constexpr (RowsPerWave == 1 && Vectors <= 2) {
#pragma unroll 2
            for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
        } else {
            for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
        }
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) {
            const int col = qb * 32 + offset;
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                if (first_row + r < size_t(down_rows)) {
                    const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                    float a[8];
                    dequant8(load_scale(p), load_packed4(p + 2 + offset), a);
#pragma unroll
                    for (int b = 0; b < Vectors; ++b) {
                        const float* xx = down_x + size_t(b) * down_stride;
                        fma8(a, load_x4(xx + col), load_x4(xx + col + 16), acc[r][b]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        if (full_tile || first_row + r < size_t(down_rows)) {
#pragma unroll
            for (int b = 0; b < Vectors; ++b) {
                float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
                for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
                if (!lane) down_y[size_t(b) * down_rows + first_row + r] = v;
            }
        }
    }
}

template<class S> __device__ __forceinline__ S qkv_store(float x) { return S(x); }
template<> __device__ __forceinline__ __half qkv_store(float x) { return __float2half_rn(x); }

// Phase 2b fused QKV projection + ordered QK-RMSNorm + NeoX RoPE + KV scatter.
// Register-only GEMV (zero LDS/barriers during GEMV) with RowsPerWave=2 at B=2/4
// and per-head self-resetting atomic counters with full RDNA3 L0 coherence.
template<int Vectors, int HeadDim, bool SharedValue, class KvType, int RowsPerWave>
__global__ __launch_bounds__(256)
void qkv_transform_fused_kernel(
    const unsigned char* __restrict__ q_w, const unsigned char* __restrict__ k_w,
    const unsigned char* __restrict__ v_w, const float* __restrict__ x,
    float* __restrict__ out_q, float* __restrict__ tmp_k, float* __restrict__ tmp_v,
    KvType* __restrict__ cache_k, KvType* __restrict__ cache_v,
    const uint32_t* __restrict__ positions, const float* __restrict__ rope_tables,
    const float* __restrict__ qw, const float* __restrict__ kw,
    uint32_t* __restrict__ head_counters, FastQ4QkvFusedParams params) {
    __shared__ struct {
        float partial[256];
        float normalized[HeadDim];
        int is_last;
    } smem;
    constexpr int rows_per_cta = 8 * RowsPerWave;
    constexpr int ctas_per_head = HeadDim / rows_per_cta;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, offset = (lane & 3) * 4;
    const int head_idx = int(blockIdx.x) / ctas_per_head;
    const int local_tile = int(blockIdx.x) % ctas_per_head;
    const bool is_q = head_idx < params.query_heads;
    const bool is_k = !is_q && head_idx < params.query_heads + params.kv_heads;
    const int head = is_q ? head_idx : is_k ? head_idx - params.query_heads
                                            : head_idx - params.query_heads - params.kv_heads;
    const int heads = is_q ? params.query_heads : params.kv_heads;
    const int proj_rows = heads * HeadDim;
    const size_t first_row = size_t(head) * HeadDim + size_t(local_tile) * rows_per_cta +
                             size_t(wave) * RowsPerWave;
    const unsigned char* base_w = is_q ? q_w : is_k ? k_w : v_w;
    float* proj_out = is_q ? out_q : is_k ? tmp_k : tmp_v;
    const int blocks = params.cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = base_w + first_row * row_bytes;
    float acc[RowsPerWave][Vectors][4]{};
    auto step = [&](int qb) {
        float d[RowsPerWave];
        uint32_t q[RowsPerWave];
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
            d[r] = load_scale(p);
            q[r] = load_packed4(p + 2 + offset);
        }
        float a[RowsPerWave][8];
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) dequant8(d[r], q[r], a[r]);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            const float* xx = x + size_t(b) * params.cols;
            const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) fma8(a[r], lo, hi, acc[r][b]);
        }
    };
    if constexpr (RowsPerWave == 1 && Vectors <= 2) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
            for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
            if (!lane) proj_out[size_t(b) * proj_rows + first_row + r] = v;
        }
    }
    // Publish all 8 waves' writes to L2 before signaling head completion.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t done = __hip_atomic_fetch_add(
            head_counters + head_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        smem.is_last = (done == uint32_t(ctas_per_head - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!smem.is_last) return;
    // Invalidate per-WGP L0 caches on all waves before reading proj_out.
    (void)__hip_atomic_load(head_counters + head_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    volatile const float* proj_vol = proj_out;
    const float* weight = is_q ? qw : is_k ? kw : nullptr;
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        if (b > 0) __syncthreads();
        const size_t base = (size_t(b) * heads + head) * HeadDim;
        float values[HeadDim / 256], sum = 0.f;
#pragma unroll
        for (int j = 0; j < HeadDim / 256; ++j) {
            values[j] = proj_vol[base + tid + j * 256];
            sum = fmaf(values[j], values[j], sum);
        }
        smem.partial[tid] = sum;
        __syncthreads();
        if (tid < 32) {
            const float a = smem.partial[tid] + smem.partial[tid + 128];
            const float bb = smem.partial[tid + 64] + smem.partial[tid + 192];
            const float c = smem.partial[tid + 32] + smem.partial[tid + 160];
            const float d = smem.partial[tid + 96] + smem.partial[tid + 224];
            float tot = (a + bb) + (c + d);
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) tot += __shfl_down(tot, delta, 32);
            if (tid == 0) smem.partial[0] = rsqrtf(tot / HeadDim + params.eps);
        }
        __syncthreads();
        const float inv = smem.partial[0];
        size_t cache_base = 0;
        bool resident = false;
        if (!is_q) {
            const uint32_t p = positions[b];
            resident = params.ring || p < params.capacity;
            const uint32_t slot = params.ring ? p % params.capacity : p;
            cache_base = size_t(params.cache_row_offsets[b]) + (size_t(slot) * params.kv_heads + head) * HeadDim;
        }
        if (!is_q && !is_k) {
#pragma unroll
            for (int j = 0; j < HeadDim / 256; ++j) {
                const int d = tid + j * 256;
                const float value = values[j] * inv;
                if (resident) cache_v[cache_base + d] = qkv_store<KvType>(value);
            }
            continue;
        }
        if constexpr (SharedValue) {
            if (is_k) {
#pragma unroll
                for (int j = 0; j < HeadDim / 256; ++j) {
                    const int d = tid + j * 256;
                    const float value = values[j] * inv;
                    if (resident) cache_v[cache_base + d] = qkv_store<KvType>(value);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < HeadDim / 256; ++j) {
            const int d = tid + j * 256;
            smem.normalized[d] = values[j] * inv * (weight ? weight[d] : 1.f);
        }
        __syncthreads();
        if (tid < HeadDim / 2) {
            const size_t tab = size_t(b) * 768 + (HeadDim == 512 ? 256 : 0) + tid * 2;
            const float sn = rope_tables[tab], cs = rope_tables[tab + 1];
            const float a = smem.normalized[tid], bb = smem.normalized[tid + HeadDim / 2];
            const float lo = a * cs - bb * sn;
            const float hi = a * sn + bb * cs;
            if (is_q) {
                out_q[base + tid] = lo;
                out_q[base + tid + HeadDim / 2] = hi;
            }
            if (is_k && resident) {
                cache_k[cache_base + tid] = qkv_store<KvType>(lo);
                cache_k[cache_base + tid + HeadDim / 2] = qkv_store<KvType>(hi);
            }
        }
    }
    __syncthreads();
    if (tid == 0)
        __hip_atomic_store(head_counters + head_idx, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

// Phase 2c fused Attn Output Proj (rows==2816) + H2816 post_attention_norm_three
// in the last finishing CTA, with full RDNA3 L0 coherence and exact aliasing
// support (att_in==router_out, residual==residual_out, tmp_att_raw==moe_out).
template<int Vectors, int RowsPerWave>
__global__ __launch_bounds__(256)
void attn_out_post_norm_kernel(
    const unsigned char* __restrict__ out_w, const float* att_in, float* tmp_att_raw,
    int cols, const float* residual, const float* __restrict__ post_weight,
    const float* __restrict__ dense_weight, const float* __restrict__ moe_weight,
    const float* __restrict__ router_scale, float* residual_out,
    float* __restrict__ dense_out, float* moe_out, float* router_out,
    uint32_t* sync_counter, float eps, float router_scalar) {
    __shared__ struct {
        float partial[256];
        float vals[Vectors > 1 ? 2816 : 1];
        int is_last;
    } smem;
    constexpr int rows = 2816;
    constexpr int rows_per_cta = 8 * RowsPerWave;
    constexpr uint32_t total_ctas = uint32_t(rows / rows_per_cta);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, offset = (lane & 3) * 4;
    const size_t first_row = size_t(blockIdx.x) * rows_per_cta + size_t(wave) * RowsPerWave;
    const int blocks = cols / 32;
    const size_t row_bytes = size_t(blocks) * 18;
    const unsigned char* ww = out_w + first_row * row_bytes;
    float acc[RowsPerWave][Vectors][4]{};
    auto step = [&](int qb) {
        float d[RowsPerWave];
        uint32_t q[RowsPerWave];
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
            d[r] = load_scale(p);
            q[r] = load_packed4(p + 2 + offset);
        }
        float a[RowsPerWave][8];
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) dequant8(d[r], q[r], a[r]);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            const float* xx = att_in + size_t(b) * cols;
            const float4 lo = load_x4(xx + col), hi = load_x4(xx + col + 16);
#pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) fma8(a[r], lo, hi, acc[r][b]);
        }
    };
    if constexpr (RowsPerWave == 1 && Vectors <= 2) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    } else {
        for (int qb = lane >> 2; qb < blocks; qb += 8) step(qb);
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
#pragma unroll
        for (int b = 0; b < Vectors; ++b) {
            float v = (acc[r][b][0] + acc[r][b][1]) + (acc[r][b][2] + acc[r][b][3]);
            for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
            if (!lane) tmp_att_raw[size_t(b) * rows + first_row + r] = v;
        }
    }
    // Publish all waves' tmp_att_raw writes to L2 before signaling completion.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t done = __hip_atomic_fetch_add(
            sync_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        smem.is_last = (done == total_ctas - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (!smem.is_last) return;
    // Invalidate per-WGP L0 caches on all surviving waves before reading tmp_att_raw.
    (void)__hip_atomic_load(sync_counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const int cols_norm = rows;
    auto ordered_root = [&]() {
        const float a = smem.partial[tid] + smem.partial[tid + 128];
        const float bb = smem.partial[tid + 64] + smem.partial[tid + 192];
        const float c = smem.partial[tid + 32] + smem.partial[tid + 160];
        const float d = smem.partial[tid + 96] + smem.partial[tid + 224];
        float s = (a + bb) + (c + d);
#pragma unroll
        for (int delta = 16; delta; delta /= 2) s += __shfl_down(s, delta, 32);
        return s;
    };
#pragma unroll 1
    for (int b = 0; b < Vectors; ++b) {
        if (b > 0) __syncthreads();
        const uint32_t base = uint32_t(b) * 2816u;
        const float* att_b = tmp_att_raw + base;
        const float* res_b = residual + base;
        float* res_out_b = residual_out + base;
        float* dense_out_b = dense_out + base;
        float* moe_out_b = moe_out + base;
        float* router_out_b = router_out + base;
        volatile const float* att_vol_b = att_b;
        if constexpr (Vectors == 1) {
            float values[11], total = 0.f;
#pragma unroll
            for (int j = 0; j < 11; ++j) {
                values[j] = att_vol_b[j * 256 + tid];
                total = fmaf(values[j], values[j], total);
            }
            smem.partial[tid] = total;
            __syncthreads();
            if (tid < 32) {
                total = ordered_root();
                if (!tid) smem.partial[0] = rsqrtf(total / cols_norm + eps);
            }
            __syncthreads();
            float inv = smem.partial[0];
            total = 0.f;
#pragma unroll
            for (int j = 0; j < 11; ++j) {
                #pragma clang fp contract(off)
                const int col = j * 256 + tid;
                const float normalized = values[j] * inv;
                const float weighted = normalized * post_weight[col];
                values[j] = res_b[col] + weighted;
                res_out_b[col] = values[j];
                total = fmaf(values[j], values[j], total);
            }
            __syncthreads();
            smem.partial[tid] = total;
            __syncthreads();
            if (tid < 32) {
                total = ordered_root();
                if (!tid) smem.partial[0] = rsqrtf(total / cols_norm + eps);
            }
            __syncthreads();
            inv = smem.partial[0];
#pragma unroll
            for (int j = 0; j < 11; ++j) {
                #pragma clang fp contract(off)
                const int col = j * 256 + tid;
                const float normalized = values[j] * inv;
                dense_out_b[col] = normalized * dense_weight[col];
                moe_out_b[col] = normalized * moe_weight[col];
                const float scaled = normalized * router_scalar;
                router_out_b[col] = scaled * router_scale[col];
            }
        } else {
            float total = 0.f;
#pragma unroll 1
            for (int j = 0; j < 11; ++j) {
                const int col = j * 256 + tid;
                const float v = att_vol_b[col];
                smem.vals[col] = v;
                total = fmaf(v, v, total);
            }
            smem.partial[tid] = total;
            __syncthreads();
            if (tid < 32) {
                total = ordered_root();
                if (!tid) smem.partial[0] = rsqrtf(total / cols_norm + eps);
            }
            __syncthreads();
            float inv = smem.partial[0];
            total = 0.f;
#pragma unroll 1
            for (int j = 0; j < 11; ++j) {
                #pragma clang fp contract(off)
                const int col = j * 256 + tid;
                const float normalized = smem.vals[col] * inv;
                const float weighted = normalized * post_weight[col];
                const float added = res_b[col] + weighted;
                smem.vals[col] = added;
                res_out_b[col] = added;
                total = fmaf(added, added, total);
            }
            __syncthreads();
            smem.partial[tid] = total;
            __syncthreads();
            if (tid < 32) {
                total = ordered_root();
                if (!tid) smem.partial[0] = rsqrtf(total / cols_norm + eps);
            }
            __syncthreads();
            inv = smem.partial[0];
#pragma unroll 1
            for (int j = 0; j < 11; ++j) {
                #pragma clang fp contract(off)
                const int col = j * 256 + tid;
                const float normalized = smem.vals[col] * inv;
                dense_out_b[col] = normalized * dense_weight[col];
                moe_out_b[col] = normalized * moe_weight[col];
                const float scaled = normalized * router_scalar;
                router_out_b[col] = scaled * router_scale[col];
            }
        }
    }
    __syncthreads();
    if (tid == 0)
        __hip_atomic_store(sync_counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

void require(bool ok) {
    if (!ok) throw std::invalid_argument("fast_q4_matvec: invalid pointer, shape, stride, group, or variant");
}
void validate(const void* w, const float* x, const float* y, int rows, int cols,
              int batch, const int32_t* ids, int experts, size_t stride, int group) {
    require(w && x && y && rows > 0 && cols > 0 && cols % 32 == 0 &&
            batch > 0 && batch <= 65535 && experts > 0 && group > 0 &&
            (stride == 0 || stride >= size_t(cols)));
    require(reinterpret_cast<uintptr_t>(w) % 2 == 0 &&
            reinterpret_cast<uintptr_t>(x) % alignof(float) == 0 &&
            reinterpret_cast<uintptr_t>(y) % alignof(float) == 0 &&
            (!ids || reinterpret_cast<uintptr_t>(ids) % alignof(int32_t) == 0));
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    const size_t row_bytes = size_t(cols / 32) * 18;
    require(size_t(rows) <= limit / row_bytes / size_t(ids ? experts : 1));
    require(size_t(rows) <= limit / sizeof(float) / size_t(batch));
    const size_t last_group = size_t((batch - 1) / group);
    require(size_t(cols) <= limit / sizeof(float));
    require(last_group == 0 || stride <= (limit / sizeof(float) - size_t(cols)) / last_group);
}
} // namespace

const char* fast_q4_variant_name(FastQ4Variant v) noexcept {
    switch (v) {
    case FastQ4Variant::packed4: return "packed4";
    case FastQ4Variant::rows2: return "rows2";
    case FastQ4Variant::rows4: return "rows4";
    }
    return "invalid";
}
void fast_q4_matvec_variant(const void* w, const float* x, float* y, int rows,
                            int cols, int batch, const int32_t* ids, int experts,
                            size_t input_stride, int group_size,
                            FastQ4Variant variant, hipStream_t stream) {
    validate(w, x, y, rows, cols, batch, ids, experts, input_stride, group_size);
    const auto* packed = static_cast<const unsigned char*>(w);
    switch (variant) {
    case FastQ4Variant::packed4:
        packed_gemv<1><<<dim3((size_t(rows) + 3) / 4, batch), threads, 0, stream>>>(
            packed, x, y, rows, cols, ids, experts, input_stride, group_size);
        break;
    case FastQ4Variant::rows2:
        packed_gemv<2><<<dim3((size_t(rows) + 7) / 8, batch), threads, 0, stream>>>(
            packed, x, y, rows, cols, ids, experts, input_stride, group_size);
        break;
    case FastQ4Variant::rows4:
        packed_gemv<4><<<dim3((size_t(rows) + 15) / 16, batch), threads, 0, stream>>>(
            packed, x, y, rows, cols, ids, experts, input_stride, group_size);
        break;
    default: require(false);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess)
        throw std::runtime_error(std::string("fast_q4_matvec: ") + hipGetErrorString(error));
}
template<int Vectors>
static void dispatch_packed_pair(const unsigned char* packed, const float* x, float* y,
                                 int rows, int cols, size_t input_stride,
                                 hipStream_t stream) {
    if constexpr (Vectors == 2) {
        // At B=2, x fits inside 32 KB L0 (LM Head 22.5 KB, Local Attn Out 32 KB),
        // so 1-row/wave packed_pair<2> avoids dual weight-row L0 thrashing; 64 thr/CTA
        // on rows<=4096 cuts tail-wave loss on Attn Out (1408 CTAs vs 704).
        if (rows >= 256 && rows <= 4096) {
            packed_pair<2, 64><<<(size_t(rows) + 1) / 2, 64, 0, stream>>>(
                packed, x, y, rows, cols, input_stride);
        } else {
            packed_pair<2, threads><<<(size_t(rows) + 3) / 4, threads, 0, stream>>>(
                packed, x, y, rows, cols, input_stride);
        }
    } else {
        if (rows >= 256) {
            if (rows <= 4096) {
                packed_pair_multi<2, Vectors, 64><<<(size_t(rows) + 3) / 4, 64, 0, stream>>>(
                    packed, x, y, rows, cols, input_stride);
            } else {
                packed_pair_multi<2, Vectors, 128><<<(size_t(rows) + 7) / 8, 128, 0, stream>>>(
                    packed, x, y, rows, cols, input_stride);
            }
        } else {
            packed_pair<Vectors, threads><<<(size_t(rows) + 3) / 4, threads, 0, stream>>>(
                packed, x, y, rows, cols, input_stride);
        }
    }
}
template<bool ReuseC4>
static void launch_dense_matvec(const void* w, const float* x, float* y, int rows, int cols,
                    int batch, const int32_t* ids, int experts,
                    size_t input_stride, int group_size, hipStream_t stream) {
    const auto* packed = static_cast<const unsigned char*>(w);
    if constexpr (ReuseC4) {
        if (batch == 4 && !ids && group_size == 1) {
            validate(w, x, y, rows, cols, batch, ids, experts, input_stride, group_size);
            dispatch_packed_pair<4>(packed, x, y, rows, cols, input_stride, stream);
            const auto error = hipGetLastError();
            if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
            return;
        }
    }
    if (batch == 2 && !ids && group_size == 1) {
        validate(w, x, y, rows, cols, batch, ids, experts, input_stride, group_size);
        dispatch_packed_pair<2>(packed, x, y, rows, cols, input_stride, stream);
        const auto error = hipGetLastError();
        if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
        return;
    }
    const auto variant = ids && rows == 2816 && cols == 704
        ? FastQ4Variant::rows4 : FastQ4Variant::packed4;
    fast_q4_matvec_variant(w, x, y, rows, cols, batch, ids, experts,
                          input_stride, group_size, variant, stream);
}

template<bool ReuseC4>
static void launch_multi_project(const FastQ4Projection* projections, int count,
                            const float* x, int cols, int batch, size_t stride,
                            hipStream_t stream) {
    require(projections && (count == 2 || count == 3));
    const bool use_c4 = ReuseC4 && batch == 4;
    int max_rows = 0;
    for (int p = 0; p < count; ++p)
        if (projections[p].rows > max_rows) max_rows = projections[p].rows;
    const bool use_c4_rows2 = use_c4 && max_rows >= 256;
    const bool use_b2_64 = !use_c4 && batch == 2 && max_rows >= 256;
    const uint64_t rows_per_cta = use_c4_rows2 ? 8 : (use_b2_64 ? 2 : 4);
    MultiProjection plan{};
    uint64_t tiles = 0;
    // Validate every projection before submitting any GPU work.
    for (int p = 0; p < count; ++p) {
        const auto& item = projections[p];
        validate(item.weights, x, item.output, item.rows, cols, batch, nullptr, 1, stride, 1);
        plan.weights[p] = static_cast<const unsigned char*>(item.weights);
        plan.output[p] = item.output;
        plan.rows[p] = item.rows;
        plan.tiles[p] = uint32_t((uint64_t(item.rows) + rows_per_cta - 1) / rows_per_cta);
        tiles += plan.tiles[p];
    }
    require(tiles <= INT32_MAX);
    if (use_c4) {
        if (use_c4_rows2) {
            if (count == 2) multi_project_rows2<2, 4><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
            else multi_project_rows2<3, 4><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
        } else {
            if (count == 2) multi_project<2, threads, 4><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
            else multi_project<3, threads, 4><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
        }
    } else if (batch == 2) {
        if (use_b2_64) {
            if (count == 2) multi_project<2, 64, 2><<<uint32_t(tiles), 64, 0, stream>>>(plan, x, cols, stride);
            else multi_project<3, 64, 2><<<uint32_t(tiles), 64, 0, stream>>>(plan, x, cols, stride);
        } else {
            if (count == 2) multi_project<2, threads, 2><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
            else multi_project<3, threads, 2><<<uint32_t(tiles), threads, 0, stream>>>(plan, x, cols, stride);
        }
    } else if (count == 2) {
        multi_project<2><<<dim3(uint32_t(tiles), batch), threads, 0, stream>>>(plan, x, cols, stride);
    } else {
        multi_project<3><<<dim3(uint32_t(tiles), batch), threads, 0, stream>>>(plan, x, cols, stride);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

// Launch geometry only: eight independent one-row waves, original FP32 order.
void fast_q4_matvec_256(const void* w, const float* x, float* y, int rows, int cols,
    int batch, const int32_t* ids, int experts, size_t stride, int group,
    hipStream_t stream) {
    validate(w, x, y, rows, cols, batch, ids, experts, stride, group);
    packed_gemv<1, 256><<<dim3((size_t(rows) + 7) / 8, batch), 256, 0, stream>>>(
        static_cast<const unsigned char*>(w), x, y, rows, cols, ids, experts, stride, group);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

void fast_q4_multi_project_256(const FastQ4Projection* projections, int count,
                            const float* x, int cols, int batch, size_t stride,
                            hipStream_t stream) {
    require(projections && (count == 2 || count == 3));
    MultiProjection plan{};
    uint64_t tiles = 0;
    // Validate every projection before submitting any GPU work.
    for (int p = 0; p < count; ++p) {
        const auto& item = projections[p];
        validate(item.weights, x, item.output, item.rows, cols, batch, nullptr, 1, stride, 1);
        plan.weights[p] = static_cast<const unsigned char*>(item.weights);
        plan.output[p] = item.output;
        plan.rows[p] = item.rows;
        plan.tiles[p] = uint32_t((uint64_t(item.rows) + 7) / 8);
        tiles += plan.tiles[p];
    }
    require(tiles <= INT32_MAX);
    if (count == 2)
        multi_project<2, 256><<<dim3(uint32_t(tiles), batch), 256, 0, stream>>>(plan, x, cols, stride);
    else
        multi_project<3, 256><<<dim3(uint32_t(tiles), batch), 256, 0, stream>>>(plan, x, cols, stride);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template<bool ReuseC4>
static void launch_gate_up(const void* gate, const void* up, const float* x, float* out,
                     int rows, int cols, int batch, size_t stride, hipStream_t stream) {
    validate(gate, x, out, rows, cols, batch, nullptr, 1, stride, 1);
    validate(up, x, out, rows, cols, batch, nullptr, 1, stride, 1);
    const auto* g = static_cast<const unsigned char*>(gate);
    const auto* u = static_cast<const unsigned char*>(up);
    if (ReuseC4 && batch == 4) {
        gate_up<4><<<(size_t(rows) + 3) / 4, threads, 0, stream>>>(g, u, x, out, rows, cols, stride);
    } else if (batch == 2) {
        gate_up<2><<<(size_t(rows) + 3) / 4, threads, 0, stream>>>(g, u, x, out, rows, cols, stride);
    } else {
        gate_up<1><<<dim3((size_t(rows) + 3) / 4, batch), threads, 0, stream>>>(g, u, x, out, rows, cols, stride);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

void fast_q4_matvec(const void* w, const float* x, float* y, int rows, int cols,
                    int batch, const int32_t* ids, int experts, size_t stride,
                    int group, hipStream_t stream) {
    launch_dense_matvec<true>(w,x,y,rows,cols,batch,ids,experts,stride,group,stream);
}
void fast_q4_multi_project(const FastQ4Projection* p, int count, const float* x,
                            int cols, int batch, size_t stride, hipStream_t stream) {
    launch_multi_project<true>(p,count,x,cols,batch,stride,stream);
}
void fast_q4_gate_up(const void* gate, const void* up, const float* x, float* out,
                     int rows, int cols, int batch, size_t stride, hipStream_t stream) {
    launch_gate_up<true>(gate,up,x,out,rows,cols,batch,stride,stream);
}

// Same-build A/B references preserve the pre-C4 dispatch, including C1/C2.
namespace detail {
void fast_q4_matvec_c4_reference(const void* w, const float* x, float* y,
    int rows, int cols, int batch, size_t stride, hipStream_t stream) {
    launch_dense_matvec<false>(w,x,y,rows,cols,batch,nullptr,1,stride,1,stream);
}
void fast_q4_multi_project_c4_reference(const FastQ4Projection* p, int count,
    const float* x, int cols, int batch, size_t stride, hipStream_t stream) {
    launch_multi_project<false>(p,count,x,cols,batch,stride,stream);
}
void fast_q4_gate_up_c4_reference(const void* gate, const void* up, const float* x,
    float* out, int rows, int cols, int batch, size_t stride, hipStream_t stream) {
    launch_gate_up<false>(gate,up,x,out,rows,cols,batch,stride,stream);
}
} // namespace detail

template<bool Ordered, int Vectors, int RowsPerWave>
static void dispatch_down_router_vec(const unsigned char* dw, const float* dx, float* dy,
                                     int down_rows, int down_cols, const float* rw,
                                     const float* rx, float* ry, int router_rows,
                                     int router_cols, size_t down_stride, size_t router_stride,
                                     uint32_t grid_y, hipStream_t stream) {
    const uint32_t rows_per_cta = uint32_t(8 * RowsPerWave);
    const uint32_t tiles = uint32_t((uint64_t(down_rows) + rows_per_cta - 1) / rows_per_cta);
    require(uint64_t(tiles) + uint32_t(router_rows) <= INT32_MAX);
    const dim3 grid(tiles + uint32_t(router_rows), grid_y);
    down_router<Ordered, Vectors, RowsPerWave><<<grid, 256, 0, stream>>>(
        dw, dx, dy, down_rows, down_cols, rw, rx, ry, router_rows, router_cols,
        down_stride, router_stride);
}

template<bool Ordered>
static void launch_down_router(const void* down_w, const float* down_x, float* down_y,
                          int down_rows, int down_cols, const float* router_w,
                          const float* router_x, float* router_y, int router_rows,
                          int router_cols, int batch, size_t down_stride,
                          size_t router_stride, hipStream_t stream) {
    validate(down_w, down_x, down_y, down_rows, down_cols, batch, nullptr, 1, down_stride, 1);
    require(router_w && router_x && router_y && router_rows > 0 && router_cols > 0 &&
            (router_stride == 0 || router_stride >= size_t(router_cols)) &&
            reinterpret_cast<uintptr_t>(router_w) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(router_x) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(router_y) % 4 == 0);
    constexpr size_t limit = std::numeric_limits<size_t>::max() / sizeof(float);
    require(size_t(router_rows) <= limit / size_t(router_cols) &&
            size_t(router_rows) <= limit / size_t(batch) &&
            (batch == 1 || router_stride <= (limit - size_t(router_cols)) / size_t(batch - 1)));
    const auto* dw = static_cast<const unsigned char*>(down_w);
    if (batch == 4) {
        if (down_rows >= 256)
            dispatch_down_router_vec<Ordered, 4, 2>(dw, down_x, down_y, down_rows, down_cols,
                router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, 1, stream);
        else
            dispatch_down_router_vec<Ordered, 4, 1>(dw, down_x, down_y, down_rows, down_cols,
                router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, 1, stream);
    } else if (batch == 3) {
        dispatch_down_router_vec<Ordered, 3, 1>(dw, down_x, down_y, down_rows, down_cols,
            router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, 1, stream);
    } else if (batch == 2) {
        if (down_rows >= 256)
            dispatch_down_router_vec<Ordered, 2, 2>(dw, down_x, down_y, down_rows, down_cols,
                router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, 1, stream);
        else
            dispatch_down_router_vec<Ordered, 2, 1>(dw, down_x, down_y, down_rows, down_cols,
                router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, 1, stream);
    } else {
        dispatch_down_router_vec<Ordered, 1, 1>(dw, down_x, down_y, down_rows, down_cols,
            router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride,
            uint32_t(batch), stream);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void fast_q4_down_router(const void* down_w, const float* down_x, float* down_y,
                          int down_rows, int down_cols, const float* router_w,
                          const float* router_x, float* router_y, int router_rows,
                          int router_cols, int batch, size_t down_stride,
                          size_t router_stride, hipStream_t stream) {
    launch_down_router<false>(down_w, down_x, down_y, down_rows, down_cols, router_w,
        router_x, router_y, router_rows, router_cols, batch, down_stride, router_stride, stream);
}
void fast_q4_down_router_ordered(const void* down_w, const float* down_x, float* down_y,
                                  int down_rows, int down_cols, const float* router_w,
                                  const float* router_x, float* router_y, int router_rows,
                                  int router_cols, int batch, size_t down_stride,
                                  size_t router_stride, hipStream_t stream) {
    launch_down_router<true>(down_w, down_x, down_y, down_rows, down_cols, router_w,
        router_x, router_y, router_rows, router_cols, batch, down_stride, router_stride, stream);
}

template<int Vectors, int RowsPerWave>
static void dispatch_down_router_top8(const unsigned char* dw, const float* dx, float* dy,
                                      int down_rows, int down_cols, const float* rw,
                                      const float* rx, float* ry, int32_t* ids,
                                      float* route_weights, uint32_t* sync_counter,
                                      int router_cols, size_t down_stride, size_t router_stride,
                                      hipStream_t stream) {
    const uint32_t rows_per_cta = uint32_t(8 * RowsPerWave);
    const uint32_t tiles = uint32_t((uint64_t(down_rows) + rows_per_cta - 1) / rows_per_cta);
    const uint32_t grid = tiles + 128u;
    down_router_top8_kernel<Vectors, RowsPerWave><<<grid, 256, 0, stream>>>(
        dw, dx, dy, down_rows, down_cols, rw, rx, ry, ids, route_weights, sync_counter,
        router_cols, down_stride, router_stride);
}

void fast_q4_down_router_top8(const void* down_w, const float* down_x, float* down_y,
                              int down_rows, int down_cols, const float* router_w,
                              const float* router_x, float* router_y, int32_t* ids,
                              float* route_weights, uint32_t* sync_counter,
                              int router_rows, int router_cols, int batch,
                              size_t down_stride, size_t router_stride, hipStream_t stream) {
    validate(down_w, down_x, down_y, down_rows, down_cols, batch, nullptr, 1, down_stride, 1);
    require(batch >= 1 && batch <= 4 && router_rows == 128 && router_cols > 0 &&
            router_w && router_x && router_y && ids && route_weights && sync_counter &&
            (router_stride == 0 || router_stride >= size_t(router_cols)) &&
            uintptr_t(router_w) % 4 == 0 && uintptr_t(router_x) % 4 == 0 &&
            uintptr_t(router_y) % 4 == 0 && uintptr_t(ids) % 4 == 0 &&
            uintptr_t(route_weights) % 4 == 0 && uintptr_t(sync_counter) % 4 == 0);
    const auto* dw = static_cast<const unsigned char*>(down_w);
    if (batch == 4) {
        if (down_rows >= 256)
            dispatch_down_router_top8<4, 2>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
                router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
        else
            dispatch_down_router_top8<4, 1>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
                router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
    } else if (batch == 3) {
        dispatch_down_router_top8<3, 1>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
            router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
    } else if (batch == 2) {
        if (down_rows >= 256)
            dispatch_down_router_top8<2, 2>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
                router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
        else
            dispatch_down_router_top8<2, 1>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
                router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
    } else {
        dispatch_down_router_top8<1, 1>(dw, down_x, down_y, down_rows, down_cols, router_w, router_x,
            router_y, ids, route_weights, sync_counter, router_cols, down_stride, router_stride, stream);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template<int Vectors>
__global__ __launch_bounds__(256)
void f32_router_top8_kernel(const float* __restrict__ router_w,
                            const float* __restrict__ router_x,
                            float* __restrict__ router_y,
                            int32_t* __restrict__ ids,
                            float* __restrict__ route_weights,
                            uint32_t* __restrict__ sync_counter,
                            int router_cols, size_t router_stride) {
    __shared__ struct {
        float s[256];
        float sort_vals[32];
        int sort_idx[32];
        int invalid[4];
        int is_last;
    } smem;
    const int tid = threadIdx.x;
    const int row = int(blockIdx.x);
    if (row >= 128) return;
    const float* rw = router_w + size_t(row) * router_cols;
    float v[Vectors]{};
    router_f32_accumulate<Vectors>(rw, router_x, 0, router_stride, router_cols, tid, v);
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        if (b > 0) __syncthreads();
        smem.s[tid] = v[b];
        __syncthreads();
        if (tid < 32) {
            const float a = smem.s[tid] + smem.s[tid + 128];
            const float bb = smem.s[tid + 64] + smem.s[tid + 192];
            const float c = smem.s[tid + 32] + smem.s[tid + 160];
            const float d = smem.s[tid + 96] + smem.s[tid + 224];
            float total = (a + bb) + (c + d);
            for (int delta = 16; delta; delta /= 2)
                total += __shfl_down(total, delta, 32);
            if (!tid) router_y[size_t(b) * 128 + row] = total;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t done = __hip_atomic_fetch_add(
            sync_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        smem.is_last = (done == 127u) ? 1 : 0;
    }
    __syncthreads();
    if (!smem.is_last) return;
    (void)__hip_atomic_load(sync_counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    volatile const float* ry_vol = router_y;
    const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
    for (int b = 0; b < Vectors; ++b) {
        if (b > 0) __syncthreads();
        if (tid < 128) {
            float value = ry_vol[size_t(b) * 128 + tid];
            int id = tid;
            const int bad = __any(!isfinite(value));
            if (!lane) smem.invalid[wave] = bad;
            __syncthreads();
            if (smem.invalid[0] || smem.invalid[1] || smem.invalid[2] || smem.invalid[3]) {
                if (tid < 8) {
                    ids[size_t(b) * 8 + tid] = -1;
                    route_weights[size_t(b) * 8 + tid] = NAN;
                }
            } else {
                dr_route_wave_sort(value, id, lane);
                if (lane < 8) {
                    smem.sort_vals[wave * 8 + lane] = value;
                    smem.sort_idx[wave * 8 + lane] = id;
                }
                __syncthreads();
                if (wave == 0) {
                    value = smem.sort_vals[lane];
                    id = smem.sort_idx[lane];
                    dr_route_wave_sort(value, id, lane);
                    const float maximum = __shfl(value, 0, 32);
                    const float exponential = lane < 8 ? expf(value - maximum) : 0.f;
                    float denominator = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float term = __shfl(exponential, k, 32);
                        if (!lane) denominator += term;
                    }
                    denominator = __shfl(denominator, 0, 32);
                    if (lane < 8) {
                        ids[size_t(b) * 8 + lane] = id;
                        route_weights[size_t(b) * 8 + lane] = denominator ? exponential / denominator : NAN;
                    }
                }
            }
        } else {
            __syncthreads();
            if (!(smem.invalid[0] || smem.invalid[1] || smem.invalid[2] || smem.invalid[3]))
                __syncthreads();
        }
    }
    __syncthreads();
    if (tid == 0)
        __hip_atomic_store(sync_counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

void fast_f32_router_top8(const float* router_w, const float* router_x,
                          float* router_y, int32_t* ids, float* route_weights,
                          uint32_t* sync_counter, int router_rows,
                          int router_cols, int batch, size_t router_stride,
                          hipStream_t stream) {
    require(batch >= 1 && batch <= 4 && router_rows == 128 && router_cols > 0 &&
            router_w && router_x && router_y && ids && route_weights && sync_counter &&
            (router_stride == 0 || router_stride >= size_t(router_cols)) &&
            uintptr_t(router_w) % 4 == 0 && uintptr_t(router_x) % 4 == 0 &&
            uintptr_t(router_y) % 4 == 0 && uintptr_t(ids) % 4 == 0 &&
            uintptr_t(route_weights) % 4 == 0 && uintptr_t(sync_counter) % 4 == 0);
    if (batch == 4)
        f32_router_top8_kernel<4><<<128u, 256, 0, stream>>>(
            router_w, router_x, router_y, ids, route_weights, sync_counter, router_cols, router_stride);
    else if (batch == 3)
        f32_router_top8_kernel<3><<<128u, 256, 0, stream>>>(
            router_w, router_x, router_y, ids, route_weights, sync_counter, router_cols, router_stride);
    else if (batch == 2)
        f32_router_top8_kernel<2><<<128u, 256, 0, stream>>>(
            router_w, router_x, router_y, ids, route_weights, sync_counter, router_cols, router_stride);
    else
        f32_router_top8_kernel<1><<<128u, 256, 0, stream>>>(
            router_w, router_x, router_y, ids, route_weights, sync_counter, router_cols, router_stride);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template<int Vectors, int HeadDim, bool SharedValue, class KvType, int RowsPerWave>
static void dispatch_qkv_fused_inner(
    const unsigned char* q_w, const unsigned char* k_w, const unsigned char* v_w,
    const float* x, float* out_q, float* tmp_k, float* tmp_v,
    KvType* cache_k, KvType* cache_v, const uint32_t* positions,
    const float* rope_tables, const float* qw, const float* kw,
    uint32_t* head_counters, const FastQ4QkvFusedParams& params,
    uint32_t total_heads, hipStream_t stream) {
    const uint32_t grid = total_heads * uint32_t(HeadDim / (8 * RowsPerWave));
    qkv_transform_fused_kernel<Vectors, HeadDim, SharedValue, KvType, RowsPerWave>
        <<<grid, 256, 0, stream>>>(q_w, k_w, v_w, x, out_q, tmp_k, tmp_v, cache_k, cache_v,
            positions, rope_tables, qw, kw, head_counters, params);
}

template<int Vectors, int RowsPerWave, class KvType>
static void dispatch_qkv_fused_shape(
    const unsigned char* q_w, const unsigned char* k_w, const unsigned char* v_w,
    const float* x, float* out_q, float* tmp_k, float* tmp_v,
    KvType* cache_k, KvType* cache_v, const uint32_t* positions,
    const float* rope_tables, const float* qw, const float* kw,
    uint32_t* head_counters, const FastQ4QkvFusedParams& params,
    uint32_t total_heads, hipStream_t stream) {
    if (params.head_dim == 256) {
        if (params.value_from_key)
            dispatch_qkv_fused_inner<Vectors, 256, true, KvType, RowsPerWave>(q_w, k_w, v_w, x,
                out_q, tmp_k, tmp_v, cache_k, cache_v, positions, rope_tables, qw, kw,
                head_counters, params, total_heads, stream);
        else
            dispatch_qkv_fused_inner<Vectors, 256, false, KvType, RowsPerWave>(q_w, k_w, v_w, x,
                out_q, tmp_k, tmp_v, cache_k, cache_v, positions, rope_tables, qw, kw,
                head_counters, params, total_heads, stream);
    } else {
        if (params.value_from_key)
            dispatch_qkv_fused_inner<Vectors, 512, true, KvType, RowsPerWave>(q_w, k_w, v_w, x,
                out_q, tmp_k, tmp_v, cache_k, cache_v, positions, rope_tables, qw, kw,
                head_counters, params, total_heads, stream);
        else
            dispatch_qkv_fused_inner<Vectors, 512, false, KvType, RowsPerWave>(q_w, k_w, v_w, x,
                out_q, tmp_k, tmp_v, cache_k, cache_v, positions, rope_tables, qw, kw,
                head_counters, params, total_heads, stream);
    }
}

void fast_q4_qkv_transform_fused(
    const void* q_w, const void* k_w, const void* v_w, const float* x,
    float* out_q, float* tmp_k, float* tmp_v, void* cache_k, void* cache_v,
    const uint32_t* positions, const float* rope_tables,
    const float* q_norm_weight, const float* k_norm_weight,
    uint32_t* head_counters, const FastQ4QkvFusedParams& p, hipStream_t stream) {
    require(p.batch >= 1 && p.batch <= 4 && p.query_heads > 0 && p.kv_heads > 0 &&
            (p.head_dim == 256 || p.head_dim == 512) && p.cols > 0 && p.cols % 32 == 0 &&
            p.capacity > 0 && std::isfinite(p.eps) && p.eps > 0 &&
            p.query_heads + p.kv_heads * (p.value_from_key ? 1 : 2) <= 32);
    validate(q_w, x, out_q, p.query_heads * p.head_dim, p.cols, p.batch, nullptr, 1, p.cols, 1);
    validate(k_w, x, tmp_k, p.kv_heads * p.head_dim, p.cols, p.batch, nullptr, 1, p.cols, 1);
    if (!p.value_from_key)
        validate(v_w, x, tmp_v, p.kv_heads * p.head_dim, p.cols, p.batch, nullptr, 1, p.cols, 1);
    require(cache_k && cache_v && cache_k != cache_v && positions && rope_tables && head_counters &&
            uintptr_t(head_counters) % 4 == 0);
    const uint32_t total_heads = uint32_t(p.query_heads + p.kv_heads * (p.value_from_key ? 1 : 2));
    const auto* qw_bytes = static_cast<const unsigned char*>(q_w);
    const auto* kw_bytes = static_cast<const unsigned char*>(k_w);
    const auto* vw_bytes = static_cast<const unsigned char*>(v_w);
    auto launch = [&](auto* ck, auto* cv) {
        if (p.batch == 4)
            dispatch_qkv_fused_shape<4, 2>(qw_bytes, kw_bytes, vw_bytes, x, out_q, tmp_k, tmp_v,
                ck, cv, positions, rope_tables, q_norm_weight, k_norm_weight, head_counters, p, total_heads, stream);
        else if (p.batch == 3)
            dispatch_qkv_fused_shape<3, 1>(qw_bytes, kw_bytes, vw_bytes, x, out_q, tmp_k, tmp_v,
                ck, cv, positions, rope_tables, q_norm_weight, k_norm_weight, head_counters, p, total_heads, stream);
        else if (p.batch == 2)
            dispatch_qkv_fused_shape<2, 2>(qw_bytes, kw_bytes, vw_bytes, x, out_q, tmp_k, tmp_v,
                ck, cv, positions, rope_tables, q_norm_weight, k_norm_weight, head_counters, p, total_heads, stream);
        else
            dispatch_qkv_fused_shape<1, 1>(qw_bytes, kw_bytes, vw_bytes, x, out_q, tmp_k, tmp_v,
                ck, cv, positions, rope_tables, q_norm_weight, k_norm_weight, head_counters, p, total_heads, stream);
    };
    if (p.kv_fp32) launch(static_cast<float*>(cache_k), static_cast<float*>(cache_v));
    else launch(static_cast<__half*>(cache_k), static_cast<__half*>(cache_v));
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template<int Vectors, int RowsPerWave>
static void dispatch_attn_out_post_norm(
    const unsigned char* out_w, const float* att_in, float* tmp_att_raw,
    int cols, const float* residual, const float* post_weight,
    const float* dense_weight, const float* moe_weight, const float* router_scale,
    float* residual_out, float* dense_out, float* moe_out, float* router_out,
    uint32_t* sync_counter, float eps, float router_scalar, hipStream_t stream) {
    constexpr uint32_t grid = uint32_t(2816 / (8 * RowsPerWave));
    attn_out_post_norm_kernel<Vectors, RowsPerWave><<<grid, 256, 0, stream>>>(
        out_w, att_in, tmp_att_raw, cols, residual, post_weight, dense_weight,
        moe_weight, router_scale, residual_out, dense_out, moe_out, router_out,
        sync_counter, eps, router_scalar);
}

void fast_q4_attn_out_post_norm(
    const void* out_w, const float* att_in, float* tmp_att_raw,
    int cols, const float* residual, const float* post_weight,
    const float* dense_weight, const float* moe_weight,
    const float* router_scale, float* residual_out, float* dense_out,
    float* moe_out, float* router_out, uint32_t* sync_counter,
    int batch, float eps, float router_scalar, hipStream_t stream) {
    validate(out_w, att_in, tmp_att_raw, 2816, cols, batch, nullptr, 1, size_t(cols), 1);
    require(batch >= 1 && batch <= 4 && residual && post_weight && dense_weight &&
            moe_weight && router_scale && residual_out && dense_out && moe_out &&
            router_out && sync_counter && std::isfinite(eps) && eps > 0.f &&
            std::isfinite(router_scalar) &&
            uintptr_t(residual) % 4 == 0 && uintptr_t(post_weight) % 4 == 0 &&
            uintptr_t(dense_weight) % 4 == 0 && uintptr_t(moe_weight) % 4 == 0 &&
            uintptr_t(router_scale) % 4 == 0 && uintptr_t(residual_out) % 4 == 0 &&
            uintptr_t(dense_out) % 4 == 0 && uintptr_t(moe_out) % 4 == 0 &&
            uintptr_t(router_out) % 4 == 0 && uintptr_t(sync_counter) % 4 == 0);
    const auto* w = static_cast<const unsigned char*>(out_w);
    if (batch == 4)
        dispatch_attn_out_post_norm<4, 2>(w, att_in, tmp_att_raw, cols, residual, post_weight,
            dense_weight, moe_weight, router_scale, residual_out, dense_out, moe_out,
            router_out, sync_counter, eps, router_scalar, stream);
    else if (batch == 3)
        dispatch_attn_out_post_norm<3, 1>(w, att_in, tmp_att_raw, cols, residual, post_weight,
            dense_weight, moe_weight, router_scale, residual_out, dense_out, moe_out,
            router_out, sync_counter, eps, router_scalar, stream);
    else if (batch == 2)
        dispatch_attn_out_post_norm<2, 2>(w, att_in, tmp_att_raw, cols, residual, post_weight,
            dense_weight, moe_weight, router_scale, residual_out, dense_out, moe_out,
            router_out, sync_counter, eps, router_scalar, stream);
    else
        dispatch_attn_out_post_norm<1, 1>(w, att_in, tmp_att_raw, cols, residual, post_weight,
            dense_weight, moe_weight, router_scale, residual_out, dense_out, moe_out,
            router_out, sync_counter, eps, router_scalar, stream);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}


void fast_q4_gate_up_router(const void* gate_w, const void* up_w, const float* x,
    float* out, int rows, int cols, const float* router_w, const float* router_x,
    float* router_y, int router_rows, int router_cols, hipStream_t stream) {
    validate(gate_w, x, out, rows, cols, 1, nullptr, 1, 0, 1);
    validate(up_w, x, out, rows, cols, 1, nullptr, 1, 0, 1);
    require(router_w && router_x && router_y && router_rows > 0 && router_cols > 0 &&
        uintptr_t(router_w) % 4 == 0 && uintptr_t(router_x) % 4 == 0 && uintptr_t(router_y) % 4 == 0);
    require(size_t(router_rows) <= std::numeric_limits<size_t>::max() / 4 / size_t(router_cols));
    const uint32_t tiles = (uint64_t(rows) + 7) / 8;
    require(uint64_t(tiles) + uint32_t(router_rows) <= INT32_MAX);
    dag_gate_router<<<tiles + uint32_t(router_rows), 256, 0, stream>>>(
        static_cast<const unsigned char*>(gate_w), static_cast<const unsigned char*>(up_w),
        x, out, rows, cols, router_w, router_x, router_y, router_cols, tiles);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

void fast_q4_dense_down_expert_gate_up(const void* down_w, const float* down_x,
    float* down_y, int down_rows, int down_cols, const void* expert_w,
    const float* expert_x, const int32_t* ids, float* expert_y, int experts,
    int selected, int hidden, int expert_cols, hipStream_t stream) {
    validate(down_w, down_x, down_y, down_rows, down_cols, 1, nullptr, 1, 0, 1);
    require(ids && hidden > 0 && hidden <= INT32_MAX / 2);
    validate(expert_w, expert_x, expert_y, 2 * hidden, expert_cols, selected,
        ids, experts, 0, 1);
    const uint32_t dt = (uint64_t(down_rows) + 3) / 4, et = (uint64_t(hidden) + 3) / 4;
    require(uint64_t(dt) + uint64_t(et) * selected <= INT32_MAX);
    dag_down_expert<<<dt + et * uint32_t(selected), threads, 0, stream>>>(
        static_cast<const unsigned char*>(down_w), down_x, down_y, down_rows, down_cols,
        static_cast<const unsigned char*>(expert_w), expert_x, ids, expert_y,
        experts, hidden, expert_cols, dt, et);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

size_t fast_q4_repack_bytes(int rows, int cols, int experts) {
    require(rows > 0 && cols > 0 && cols % 32 == 0 && experts > 0);
    const size_t tiles = (uint64_t(rows) + 15) / 16;
    const size_t blocks = cols / 32;
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    require(tiles <= (limit - 255) / size_t(experts) / blocks / (16 * 18));
    const size_t count = tiles * experts * blocks * 16;
    return ((count * 16 + 255) & ~size_t(255)) + count * 2;
}
void fast_q4_repack(const void* original, void* repacked, size_t bytes,
                     int rows, int cols, int experts, hipStream_t stream) {
    const size_t need = fast_q4_repack_bytes(rows, cols, experts);
    require(original && repacked && bytes >= need &&
            reinterpret_cast<uintptr_t>(original) % 2 == 0 &&
            reinterpret_cast<uintptr_t>(repacked) % 256 == 0);
    const size_t tiles = (uint64_t(rows) + 15) / 16;
    const size_t count = tiles * experts * (cols / 32) * 16;
    require((count + 255) / 256 <= INT32_MAX);
    auto* payload = static_cast<uint32_t*>(repacked);
    auto* scales = reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(repacked) +
        ((count * 16 + 255) & ~size_t(255)));
    repack_q4<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<const unsigned char*>(original), payload, scales, rows, cols / 32, tiles, count);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void fast_q4_repacked_matvec(const void* repacked, size_t bytes,
                              const float* x, float* y, int rows, int cols, int batch,
                              const int32_t* ids, int experts, size_t stride, int group,
                              FastQ4RepackVariant variant, hipStream_t stream) {
    validate(repacked, x, y, rows, cols, batch, ids, experts, stride, group);
    require(reinterpret_cast<uintptr_t>(repacked) % 256 == 0 &&
            bytes >= fast_q4_repack_bytes(rows, cols, experts));
    const size_t tiles = (uint64_t(rows) + 15) / 16;
    const size_t count = tiles * experts * (cols / 32) * 16;
    const auto* payload = static_cast<const uint32_t*>(repacked);
    const auto* scales = reinterpret_cast<const uint16_t*>(
        static_cast<const unsigned char*>(repacked) + ((count * 16 + 255) & ~size_t(255)));
    const dim3 grid(tiles, batch);
    switch (variant) {
    case FastQ4RepackVariant::split2:
        repacked_gemv<2><<<grid, 64, 0, stream>>>(payload, scales, x, y, rows, cols,
            ids, experts, tiles, stride, group); break;
    case FastQ4RepackVariant::split4:
        repacked_gemv<4><<<grid, 128, 0, stream>>>(payload, scales, x, y, rows, cols,
            ids, experts, tiles, stride, group); break;
    case FastQ4RepackVariant::split8:
        repacked_gemv<8><<<grid, 256, 0, stream>>>(payload, scales, x, y, rows, cols,
            ids, experts, tiles, stride, group); break;
    default: require(false);
    }
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

void fast_q4_block32(const void* w, const float* x, float* y, int rows, int cols,
                      int batch, const int32_t* ids, int experts, size_t stride,
                      int group, hipStream_t stream) {
    validate(w, x, y, rows, cols, batch, ids, experts, stride, group);
    block32_gemv<<<dim3((size_t(rows) + 3) / 4, batch), threads, 0, stream>>>(
        static_cast<const unsigned char*>(w), x, y, rows, cols, ids, experts, stride, group);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

bool fast_q4_weights_exact_half(const void* host_q4, size_t bytes) noexcept {
    if (!host_q4 || !bytes || bytes % 18) return false;
    std::array<unsigned char, 65536> seen{};
    const auto* data = static_cast<const unsigned char*>(host_q4);
    for (size_t b = 0; b < bytes / 18; ++b) {
        const uint16_t bits = unsigned(data[b * 18]) | (unsigned(data[b * 18 + 1]) << 8);
        if (seen[bits]) continue;
        seen[bits] = 1;
        __half_raw raw; raw.x = bits;
        const __half h = raw;
        const float scale = __half2float(h);
        if (!std::isfinite(scale)) return false;
        for (int q = -8; q < 8; ++q) {
            const float value = scale * float(q);
            if (!std::isfinite(value) || __half2float(__float2half_rn(value)) != value)
                return false;
        }
    }
    return true;
}
size_t fast_q4_fdot2_workspace_bytes(int cols, int batch, size_t stride, int group) {
    require(cols > 0 && cols % 32 == 0 && batch > 0 && batch <= 65535 && group > 0 &&
            (stride == 0 || stride >= size_t(cols)));
    const size_t groups = stride ? size_t((batch - 1) / group + 1) : 1;
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    require(size_t(cols) <= (limit - sizeof(uint32_t)) / sizeof(float) / groups);
    require(groups == 1 || stride <= (limit / sizeof(float) - size_t(cols)) / (groups - 1));
    return groups * (size_t(cols / 2) * sizeof(HalfParts) + sizeof(uint32_t));
}
void fast_q4_fdot2_prepare(const float* x, void* scratch, size_t bytes,
                           int cols, int batch, size_t stride, int group,
                           hipStream_t stream) {
    const size_t need = fast_q4_fdot2_workspace_bytes(cols, batch, stride, group);
    require(x && scratch && bytes >= need && reinterpret_cast<uintptr_t>(x) % 4 == 0 &&
            reinterpret_cast<uintptr_t>(scratch) % 4 == 0);
    const int groups = stride ? (batch - 1) / group + 1 : 1;
    auto* parts = static_cast<HalfParts*>(scratch);
    auto* fallback = reinterpret_cast<uint32_t*>(parts + size_t(groups) * (cols / 2));
    prepare_half_parts<<<groups, 256, 0, stream>>>(x, parts, fallback, cols, stride);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void fast_q4_fdot2_prepared(const void* w, const float* x, float* y, int rows,
                            int cols, int batch, const int32_t* ids, int experts,
                            size_t stride, int group, bool exact,
                            const void* scratch, size_t bytes, hipStream_t stream) {
    validate(w, x, y, rows, cols, batch, ids, experts, stride, group);
    if (!exact) {
        fast_q4_matvec(w, x, y, rows, cols, batch, ids, experts, stride, group, stream);
        return;
    }
    const size_t need = fast_q4_fdot2_workspace_bytes(cols, batch, stride, group);
    require(scratch && bytes >= need && reinterpret_cast<uintptr_t>(scratch) % 4 == 0);
    const int groups = stride ? (batch - 1) / group + 1 : 1;
    const auto* parts = static_cast<const HalfParts*>(scratch);
    const auto* fallback = reinterpret_cast<const uint32_t*>(parts + size_t(groups) * (cols / 2));
    fdot2_gemv<<<dim3((size_t(rows) + 3) / 4, batch), threads, 0, stream>>>(
        static_cast<const unsigned char*>(w), x, y, rows, cols, ids, experts,
        stride, group, parts, fallback);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
void fast_q4_fdot2_matvec(const void* w, const float* x, float* y, int rows,
                          int cols, int batch, const int32_t* ids, int experts,
                          size_t stride, int group, bool exact, void* scratch,
                          size_t bytes, hipStream_t stream) {
    validate(w, x, y, rows, cols, batch, ids, experts, stride, group);
    if (exact) fast_q4_fdot2_prepare(x, scratch, bytes, cols, batch, stride, group, stream);
    fast_q4_fdot2_prepared(w, x, y, rows, cols, batch, ids, experts, stride, group,
                           exact, scratch, bytes, stream);
}
} // namespace g4::gpu
