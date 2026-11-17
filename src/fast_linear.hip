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
    const int lane = threadIdx.x & 31;
    const int blocks = cols / 32;
    const unsigned char* ww = plan.weights[projection] + row * size_t(blocks) * 18;
    float acc[Vectors][4]{};
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int offset = (lane & 3) * 4;
        const unsigned char* p = ww + size_t(qb) * 18;
        const uint32_t q = load_packed4(p + 2 + offset);
        const float d = load_scale(p);
#pragma unroll
        for(int b=0;b<Vectors;++b){
            const float* xx=x+(size_t(blockIdx.y)*Vectors+b)*stride;
            const float4 lo=load_x4(xx+qb*32+offset),hi=load_x4(xx+qb*32+offset+16);
            acc[b][0]=__builtin_fmaf(d*float(int(q&15)-8),lo.x,acc[b][0]);
            acc[b][1]=__builtin_fmaf(d*float(int((q>>8)&15)-8),lo.y,acc[b][1]);
            acc[b][2]=__builtin_fmaf(d*float(int((q>>16)&15)-8),lo.z,acc[b][2]);
            acc[b][3]=__builtin_fmaf(d*float(int((q>>24)&15)-8),lo.w,acc[b][3]);
            acc[b][0]=__builtin_fmaf(d*float(int((q>>4)&15)-8),hi.x,acc[b][0]);
            acc[b][1]=__builtin_fmaf(d*float(int((q>>12)&15)-8),hi.y,acc[b][1]);
            acc[b][2]=__builtin_fmaf(d*float(int((q>>20)&15)-8),hi.z,acc[b][2]);
            acc[b][3]=__builtin_fmaf(d*float(int((q>>28)&15)-8),hi.w,acc[b][3]);
        }
    }
#pragma unroll
    for(int b=0;b<Vectors;++b){
        float v=(acc[b][0]+acc[b][1])+(acc[b][2]+acc[b][3]);
        for(int delta=16;delta;delta/=2)v+=__shfl_down(v,delta,32);
        if(!lane)plan.output[projection][(size_t(blockIdx.y)*Vectors+b)*rows+row]=v;
    }
}

template<int Vectors=1>
__global__ __launch_bounds__(threads)
void gate_up(const unsigned char* __restrict__ gate,
               const unsigned char* __restrict__ up, const float* __restrict__ x,
               float* __restrict__ out, int rows, int cols, size_t stride) {
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    if (row >= size_t(rows)) return;
    const int lane = threadIdx.x & 31, blocks = cols / 32;
    const size_t start = row * size_t(blocks) * 18;
    float acc[Vectors][2][4]{};
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int offset = (lane & 3) * 4;
#pragma unroll
        for (int which = 0; which < 2; ++which) {
            const unsigned char* p = (which ? up : gate) + start + size_t(qb) * 18;
            const uint32_t q = load_packed4(p + 2 + offset);
            const float d = load_scale(p);
#pragma unroll
            for(int b=0;b<Vectors;++b){
            const float* xx=x+(size_t(blockIdx.y)*Vectors+b)*stride;
            const float4 lo=load_x4(xx+qb*32+offset),hi=load_x4(xx+qb*32+offset+16);
            acc[b][which][0] = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, acc[b][which][0]);
            acc[b][which][1] = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, acc[b][which][1]);
            acc[b][which][2] = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, acc[b][which][2]);
            acc[b][which][3] = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, acc[b][which][3]);
            acc[b][which][0] = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, acc[b][which][0]);
            acc[b][which][1] = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, acc[b][which][1]);
            acc[b][which][2] = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, acc[b][which][2]);
            acc[b][which][3] = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, acc[b][which][3]);
            }
        }
    }
#pragma unroll
    for(int b=0;b<Vectors;++b){
    float value[2]{};
#pragma unroll
    for (int which = 0; which < 2; ++which) {
        float v = (acc[b][which][0] + acc[b][which][1]) + (acc[b][which][2] + acc[b][which][3]);
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        value[which] = v;
    }
    if (!lane) {
        const float a = value[0];
        out[(size_t(blockIdx.y)*Vectors+b)*rows+row] = 0.5f * a *
            (1 + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a))) * value[1];
    }
    }
}

template<bool Ordered>
__global__ __launch_bounds__(256)
void down_router(const unsigned char* __restrict__ down_w,
                   const float* __restrict__ down_x, float* __restrict__ down_y,
                   int down_rows, int down_cols, const float* __restrict__ router_w,
                   const float* __restrict__ router_x, float* __restrict__ router_y,
                   int router_rows, int router_cols, size_t down_stride,
                   size_t router_stride, uint32_t down_tiles) {
    const int tid = threadIdx.x, b = blockIdx.y;
    if (blockIdx.x >= down_tiles) {
        const int row = blockIdx.x - down_tiles;
        if (row >= router_rows) return;
        const float* xx = router_x + size_t(b) * router_stride;
        float v = 0;
        // Keep this loop and tree in the exact source order of mv(quant=false)
        // in src/batch_kernels.hip: T=256, no warp or reassociated reduction.
        for (int j = tid; j < router_cols; j += 256)
            v += xx[j] * router_w[size_t(row) * router_cols + j];
        __shared__ float s[256];
        s[tid] = v;
        __syncthreads();
        if constexpr (Ordered) {
            if (tid < 32) {
                // Exact stride-128/64/32 grouping from the original tree.
                // Same native transformation as fast_misc ordered_tree_root.
                const float a = s[tid] + s[tid + 128];
                const float bb = s[tid + 64] + s[tid + 192];
                const float c = s[tid + 32] + s[tid + 160];
                const float d = s[tid + 96] + s[tid + 224];
                float total = (a + bb) + (c + d);
                for (int delta = 16; delta; delta /= 2)
                    total += __shfl_down(total, delta, 32);
                if (!tid) router_y[size_t(b) * router_rows + row] = total;
            }
        } else {
            for (int n = 128; n; n /= 2) {
                if (tid < n) s[tid] += s[tid + n];
                __syncthreads();
            }
            if (!tid) router_y[size_t(b) * router_rows + row] = s[0];
        }
        return;
    }
    const size_t row = size_t(blockIdx.x) * 8 + tid / 32;
    if (row >= size_t(down_rows)) return;
    const int lane = tid & 31, blocks = down_cols / 32;
    const unsigned char* ww = down_w + row * size_t(blocks) * 18;
    const float* xx = down_x + size_t(b) * down_stride;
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
    if (!lane) down_y[size_t(b) * down_rows + row] = v;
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
    const int lane = threadIdx.x & 31;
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
    float acc[RowsPerWave][4] = {};
    // Four lanes share each Q4 block; each reads four consecutive bytes and
    // two FP32 vectors. Eight quant blocks (256 columns) are covered per wave.
    for (int qb = lane >> 2; qb < blocks; qb += 8) {
        const int offset = (lane & 3) * 4;
        const float4 lo = load_x4(xx + qb * 32 + offset);
        const float4 hi = load_x4(xx + qb * 32 + offset + 16);
#pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            if (first_row + r < size_t(rows)) {
                const unsigned char* p = ww + size_t(r) * row_bytes + size_t(qb) * 18;
                const float d = load_scale(p);
                const uint32_t q = load_packed4(p + 2 + offset);
                // Scale times a four-bit integer is exact in FP32 for every
                // finite FP16 scale. Each accumulator keeps FP32 throughout.
                acc[r][0] = __builtin_fmaf(d * float(int(q & 15) - 8), lo.x, acc[r][0]);
                acc[r][1] = __builtin_fmaf(d * float(int((q >> 8) & 15) - 8), lo.y, acc[r][1]);
                acc[r][2] = __builtin_fmaf(d * float(int((q >> 16) & 15) - 8), lo.z, acc[r][2]);
                acc[r][3] = __builtin_fmaf(d * float(int((q >> 24) & 15) - 8), lo.w, acc[r][3]);
                acc[r][0] = __builtin_fmaf(d * float(int((q >> 4) & 15) - 8), hi.x, acc[r][0]);
                acc[r][1] = __builtin_fmaf(d * float(int((q >> 12) & 15) - 8), hi.y, acc[r][1]);
                acc[r][2] = __builtin_fmaf(d * float(int((q >> 20) & 15) - 8), hi.z, acc[r][2]);
                acc[r][3] = __builtin_fmaf(d * float(int((q >> 28) & 15) - 8), hi.w, acc[r][3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        float v = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
#pragma unroll
        for (int delta = 16; delta; delta /= 2) v += __shfl_down(v, delta, 32);
        if (lane == 0 && first_row + r < size_t(rows))
            y[size_t(b) * rows + first_row + r] = v;
    }
}

// Two independent vectors reuse the same Q4 payload and dequantized values.
// Each vector retains the scalar kernel's FP32 FMA and reduction order.
__global__ __launch_bounds__(threads)
void packed_pair(const unsigned char* __restrict__ w,const float* __restrict__ x,
                 float* __restrict__ y,int rows,int cols,size_t stride) {
    const size_t row=size_t(blockIdx.x)*4+threadIdx.x/32;
    if(row>=size_t(rows))return;
    const int lane=threadIdx.x&31,blocks=cols/32;
    const auto* ww=w+row*size_t(blocks)*18;
    float acc[2][4]{};
    for(int qb=lane>>2;qb<blocks;qb+=8){
        const int offset=(lane&3)*4;
        const auto* p=ww+size_t(qb)*18;
        const float d=load_scale(p);const uint32_t q=load_packed4(p+2+offset);
        const float a[8]={d*float(int(q&15)-8),d*float(int((q>>8)&15)-8),
            d*float(int((q>>16)&15)-8),d*float(int((q>>24)&15)-8),
            d*float(int((q>>4)&15)-8),d*float(int((q>>12)&15)-8),
            d*float(int((q>>20)&15)-8),d*float(int((q>>28)&15)-8)};
        #pragma unroll
        for(int b=0;b<2;++b){
            const auto* xx=x+size_t(b)*stride;
            const float4 lo=load_x4(xx+qb*32+offset),hi=load_x4(xx+qb*32+offset+16);
            acc[b][0]=__builtin_fmaf(a[0],lo.x,acc[b][0]);
            acc[b][1]=__builtin_fmaf(a[1],lo.y,acc[b][1]);
            acc[b][2]=__builtin_fmaf(a[2],lo.z,acc[b][2]);
            acc[b][3]=__builtin_fmaf(a[3],lo.w,acc[b][3]);
            acc[b][0]=__builtin_fmaf(a[4],hi.x,acc[b][0]);
            acc[b][1]=__builtin_fmaf(a[5],hi.y,acc[b][1]);
            acc[b][2]=__builtin_fmaf(a[6],hi.z,acc[b][2]);
            acc[b][3]=__builtin_fmaf(a[7],hi.w,acc[b][3]);
        }
    }
    #pragma unroll
    for(int b=0;b<2;++b){
        float v=(acc[b][0]+acc[b][1])+(acc[b][2]+acc[b][3]);
        for(int delta=16;delta;delta/=2)v+=__shfl_down(v,delta,32);
        if(!lane)y[size_t(b)*rows+row]=v;
    }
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
void fast_q4_matvec(const void* w, const float* x, float* y, int rows, int cols,
                    int batch, const int32_t* ids, int experts,
                    size_t input_stride, int group_size, hipStream_t stream) {
    if(batch==2 && !ids && group_size==1){
        validate(w,x,y,rows,cols,batch,ids,experts,input_stride,group_size);
        packed_pair<<<(size_t(rows)+3)/4,threads,0,stream>>>(
            static_cast<const unsigned char*>(w),x,y,rows,cols,input_stride);
        const auto error=hipGetLastError();
        if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
        return;
    }
    const auto variant = ids && rows == 2816 && cols == 704
        ? FastQ4Variant::rows4 : FastQ4Variant::packed4;
    fast_q4_matvec_variant(w, x, y, rows, cols, batch, ids, experts,
                          input_stride, group_size, variant, stream);
}

void fast_q4_multi_project(const FastQ4Projection* projections, int count,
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
        plan.tiles[p] = uint32_t((uint64_t(item.rows) + 3) / 4);
        tiles += plan.tiles[p];
    }
    require(tiles <= INT32_MAX);
    if(batch==2){
        if(count==2)multi_project<2,threads,2><<<uint32_t(tiles),threads,0,stream>>>(plan,x,cols,stride);
        else multi_project<3,threads,2><<<uint32_t(tiles),threads,0,stream>>>(plan,x,cols,stride);
    }else if (count == 2)
        multi_project<2><<<dim3(uint32_t(tiles), batch), threads, 0, stream>>>(plan, x, cols, stride);
    else
        multi_project<3><<<dim3(uint32_t(tiles), batch), threads, 0, stream>>>(plan, x, cols, stride);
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

void fast_q4_gate_up(const void* gate, const void* up, const float* x, float* out,
                     int rows, int cols, int batch, size_t stride, hipStream_t stream) {
    validate(gate, x, out, rows, cols, batch, nullptr, 1, stride, 1);
    validate(up, x, out, rows, cols, batch, nullptr, 1, stride, 1);
    if(batch==2)gate_up<2><<<(size_t(rows)+3)/4,threads,0,stream>>>(
        static_cast<const unsigned char*>(gate),static_cast<const unsigned char*>(up),
        x,out,rows,cols,stride);
    else gate_up<1><<<dim3((size_t(rows) + 3) / 4, batch), threads, 0, stream>>>(
        static_cast<const unsigned char*>(gate), static_cast<const unsigned char*>(up),
        x, out, rows, cols, stride);
    const auto error = hipGetLastError();
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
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
    const uint32_t tiles = (uint64_t(down_rows) + 7) / 8;
    require(uint64_t(tiles) + uint32_t(router_rows) <= INT32_MAX);
    down_router<Ordered><<<dim3(tiles + uint32_t(router_rows), batch), 256, 0, stream>>>(
        static_cast<const unsigned char*>(down_w), down_x, down_y, down_rows, down_cols,
        router_w, router_x, router_y, router_rows, router_cols, down_stride, router_stride, tiles);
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
