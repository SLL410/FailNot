#pragma once

#include "g4/arch/wmma_gfx12.hpp"
#include "g4/decode_attention_wmma.hpp"
#include <cmath>
#include <cstdint>

// Dedicated RDNA4 (gfx1200 / gfx1201) decode GQA WMMA partial kernel.
// On RDNA4, lanes 0..15 hold C rows 0..7 and lanes 16..31 hold rows 8..15.
// Interleaving (qhi[r], qlo[r]) and (phi[r], plo[r]) into adjacent M rows (2*r, 2*r+1)
// keeps both high and residual products in the same lane with zero cross-half shuffles.
namespace g4::gpu::arch_gfx12 {

__device__ __forceinline__ float da_sum32(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down(x, d, 32);
    return __shfl(x, 0, 32);
}

__device__ __forceinline__ float da_max32(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_down(x, d, 32));
    return __shfl(x, 0, 32);
}

__global__ __launch_bounds__(128) void wmma_partial_gfx12(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ scratch, FastAttention a, uint32_t *__restrict__ status) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int D = 512, R = 8, N = 64;
    constexpr float residual_scale = 256.f;
    alignas(32) __shared__ _Float16 qhi[R * D], qlo[R * D];
    __shared__ float scores[R * N];
    __shared__ _Float16 phi[R * N], plo[R * N];
    __shared__ float maxima[R], denominator[R], alpha[R];
    __shared__ uint32_t bad[R], first, last;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
    const int half = lane >> 4, k_off = half * 8;
    const int kh = blockIdx.x, split = blockIdx.y, query = blockIdx.z;
    if (tid < R) { bad[tid] = 0; maxima[tid] = -INFINITY; denominator[tid] = 0; }
    if (tid == 0) {
        const uint32_t position = positions[query];
        const uint32_t limit = a.position_upper_bound ? a.position_upper_bound : a.capacity;
        const bool valid = position < limit && position < a.capacity;
        const uint32_t end = valid ? position + 1 : 0;
        const uint32_t begin = valid ? min(a.kv_begin, end) : 0;
        const uint32_t length = (end - begin + a.splits - 1) / a.splits;
        first = min(end, begin + uint32_t(split) * length);
        last = min(end, first + length);
        if (!valid) atomicOr(status, uint32_t(fast_attention_wmma_invalid_position));
    }
    __syncthreads();
    const bool invalid_position = positions[query] >=
        (a.position_upper_bound ? a.position_upper_bound : a.capacity) || positions[query] >= a.capacity;
    if (tid < R && invalid_position) bad[tid] = fast_attention_wmma_invalid_position;
    __syncthreads();
    for (int i = tid; i < R * D; i += 128) {
        const int row = i / D;
        float x = q[(size_t(query) * 16 + kh * R + row) * D + i % D];
        uint32_t flag = 0;
        if (!__builtin_isfinite(x)) flag = fast_attention_wmma_nonfinite;
        else if (__builtin_fabsf(x) > 65504.f) flag = fast_attention_wmma_query_overflow;
        if (flag) { atomicOr(status, flag); atomicOr(bad + row, flag); x = 0; }
        const _Float16 h = _Float16(x);
        qhi[i] = h; qlo[i] = _Float16((x - float(h)) * residual_scale);
    }
    __syncthreads();
    const uint64_t offset = a.separate_caches ? a.cache_row_offsets[query] : 0;
    const auto *keys = reinterpret_cast<const _Float16 *>(k + offset);
    const auto *values = reinterpret_cast<const _Float16 *>(v + offset);
    Float8 output[8]{};
    for (uint32_t p = first; p < last; p += N) {
        Float8 dots{};
        const int key_index = wave * 16 + (lane & 15);
        const bool resident = p + key_index < last;
        const size_t kb = (size_t(p + key_index) * 2 + kh) * D;
#pragma nounroll
        for (int kk = 0; kk < D; kk += 16) {
            const int row = (lane & 15) >> 1;
            const auto *query_half = (lane & 1) == 0 ? qhi : qlo;
            const Half8 a_fragment = *reinterpret_cast<const Half8 *>(query_half + row * D + kk + k_off);
            Half8 b{};
            if (resident) __builtin_memcpy(&b, keys + kb + kk + k_off, sizeof(b));
            dots = wmma_f32_16x16x16_f16(a_fragment, b, dots);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int row = half * 4 + g;
            float x = dots[2 * g] + dots[2 * g + 1] / residual_scale;
            if (!resident || bad[row]) x = -INFINITY;
            else if (!__builtin_isfinite(x)) {
                atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
                atomicOr(bad + row, uint32_t(fast_attention_wmma_nonfinite)); x = -INFINITY;
            }
            scores[row * N + key_index] = x;
        }
        __syncthreads();
        for (int row = wave; row < R; row += 4) {
            const float x = scores[row * N + lane], y = scores[row * N + lane + 32];
            const float old = maxima[row], nm = fmaxf(old, da_max32(fmaxf(x, y)));
            const float scale = old == -INFINITY ? 0.f : expf(old - nm);
            const float px = x == -INFINITY ? 0.f : expf(x - nm);
            const float py = y == -INFINITY ? 0.f : expf(y - nm);
            const _Float16 hx = _Float16(px), hy = _Float16(py);
            phi[row * N + lane] = hx; phi[row * N + lane + 32] = hy;
            plo[row * N + lane] = _Float16((px - float(hx)) * residual_scale);
            plo[row * N + lane + 32] = _Float16((py - float(hy)) * residual_scale);
            const float den = da_sum32(px + py);
            if (lane == 0) {
                maxima[row] = nm; denominator[row] = denominator[row] * scale + den; alpha[row] = scale;
            }
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 8; ++part) {
            Float8 values_acc{};
            const int column = part * 64 + wave * 16 + (lane & 15);
#pragma nounroll
            for (int kk = 0; kk < N; kk += 16) {
                const int p_row = (lane & 15) >> 1;
                const auto *p_half = (lane & 1) == 0 ? phi : plo;
                Half8 a_fragment{}, b;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    a_fragment[d] = p_half[p_row * N + kk + k_off + d];
                    const size_t vb = (size_t(p + kk + k_off + d) * 2 + kh) * D;
                    b[d] = p + kk + k_off + d < last ? values[vb + column] : _Float16(0);
                }
                values_acc = wmma_f32_16x16x16_f16(a_fragment, b, values_acc);
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int row = half * 4 + g;
                output[part][g] = output[part][g] * alpha[row] +
                    values_acc[2 * g] + values_acc[2 * g + 1] / residual_scale;
                if (!__builtin_isfinite(output[part][g])) {
                    atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
                    atomicOr(bad + row, uint32_t(fast_attention_wmma_nonfinite));
                }
            }
        }
        __syncthreads();
    }
    for (int row = tid; row < R; row += 128) {
        float *record = scratch + ((size_t(query) * 16 + kh * R + row) * a.splits + split) * 514;
        record[0] = bad[row] ? -INFINITY : maxima[row];
        record[1] = bad[row] ? 0.f : denominator[row];
    }
#pragma unroll
    for (int part = 0; part < 8; ++part) {
        const int column = part * 64 + wave * 16 + (lane & 15);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int row = half * 4 + g;
            float *record = scratch + ((size_t(query) * 16 + kh * R + row) * a.splits + split) * 514;
            record[2 + column] = bad[row] ? NAN : output[part][g];
        }
    }
#else
    constexpr int R = 8;
    if (threadIdx.x == 0) atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
    for (int i = threadIdx.x; i < R * 514; i += 128) {
        const int row = i / 514, d = i % 514;
        const size_t rh = size_t(blockIdx.z) * 16 + blockIdx.x * R + row;
        scratch[(rh * a.splits + blockIdx.y) * 514 + d] = d == 0 ? -INFINITY : (d == 1 ? 0.f : NAN);
    }
    __builtin_trap();
#endif
}

} // namespace g4::gpu::arch_gfx12
