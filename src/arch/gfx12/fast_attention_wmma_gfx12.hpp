#pragma once

#include "g4/arch/wmma_gfx12.hpp"
#include "g4/fast_attention.hpp"
#include <cmath>
#include <cstdint>

// Dedicated RDNA4 (gfx1200 / gfx1201) tiled online-softmax WMMA attention kernel.
// Isolated from src/fast_attention_wmma.hip so gfx1100 stays untouched.
namespace g4::gpu::arch_gfx12 {

#if G4_DEVICE_WMMA_GFX12
__device__ __forceinline__ float fa_sum32(float x) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) x += __shfl_down(x, delta, 32);
    return __shfl(x, 0, 32);
}
__device__ __forceinline__ float fa_max32(float x) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) x = fmaxf(x, __shfl_down(x, delta, 32));
    return __shfl(x, 0, 32);
}
#endif

template<int KD, int VD, bool Cached = false>
__global__ __launch_bounds__(VD == 512 ? 256 : 128) void attention_wmma_tile_gfx12(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ out, FastAttention a, uint32_t *__restrict__ status,
    const __half *__restrict__ cached_hi = nullptr, const __half *__restrict__ cached_lo = nullptr,
    const uint32_t *__restrict__ cached_bad = nullptr) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int M = 16, N = 64, PS = 66;
    constexpr float q_residual_scale = 2048.f, p_residual_scale = 65536.f;
    constexpr int QS = KD + 2;
    constexpr int waves = VD == 512 ? 8 : 4;
    constexpr int block_threads = waves * 32;
    constexpr int value_stride = waves * 16;
    __shared__ _Float16 qhi[Cached ? 1 : M * QS], qlo[Cached ? 1 : M * QS];
    __shared__ _Float16 value_panel[Cached ? value_stride * PS : 1];
    __shared__ float scores[M * PS];
    __shared__ _Float16 phi[M * PS], plo[M * PS];
    __shared__ float maxima[M], denominator[M], alpha[M];
    __shared__ uint32_t starts[M], ends[M], bad[M], slots[N], first, last;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
    const int half = lane >> 4, k_off = half * 8;
    const int head = blockIdx.x, row0 = int(blockIdx.y) * M;
    const int kh = head / (a.query_heads / a.kv_heads);
    const auto *keys = reinterpret_cast<const _Float16 *>(k);
    const auto *values = reinterpret_cast<const _Float16 *>(v);
    if (tid < M) {
        const int row = row0 + tid;
        const uint32_t limit = a.position_upper_bound ? a.position_upper_bound :
            (a.ring ? (1u << 30) : a.capacity);
        const uint32_t p = row < a.queries ? positions[row] : limit;
        const bool valid = p < limit && (a.ring || p < a.capacity);
        uint32_t query_bad = 0;
        if constexpr (Cached) {
            if (row < a.queries) query_bad = cached_bad[size_t(row) * a.query_heads + head];
        }
        bad[tid] = valid && !query_bad ? 0 : 1;
        starts[tid] = ends[tid] = 0;
        if (valid) {
            const uint32_t end = p + 1;
            uint32_t begin = a.kv_begin;
            if (a.window && end > a.window) begin = max(begin, end - a.window);
            starts[tid] = min(begin, end); ends[tid] = end;
        } else if (row < a.queries) atomicOr(status, uint32_t(fast_attention_wmma_invalid_position));
        maxima[tid] = -INFINITY; denominator[tid] = 0;
    }
    __syncthreads();
    if constexpr (!Cached) {
        for (int i = tid; i < M * KD; i += block_threads) {
            const int row = i / KD, d = i % KD;
            float x = row0 + row < a.queries ? q[(size_t(row0 + row) * a.query_heads + head) * KD + d] : 0;
            uint32_t flag = 0;
            if (!__builtin_isfinite(x)) flag = fast_attention_wmma_nonfinite;
            else if (__builtin_fabsf(x) > 65504.f) flag = fast_attention_wmma_query_overflow;
            if (flag) {
                atomicOr(status, flag); atomicOr(bad + row, 1u); x = 0;
            }
            const _Float16 hi = _Float16(x);
            qhi[row * QS + d] = hi;
            qlo[row * QS + d] = _Float16((x - float(hi)) * q_residual_scale);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t begin = 0xffffffffu, end = 0;
        for (int row = 0; row < M; ++row) {
            if (!bad[row] && starts[row] < ends[row]) {
                begin = min(begin, starts[row]); end = max(end, ends[row]);
            }
        }
        first = end ? begin : 0; last = end;
    }
    __syncthreads();
    Float8 output[VD / value_stride]{};
    for (uint32_t p = first; p < last; p += N) {
        if (tid < N) {
            const uint32_t key = p + tid;
            slots[tid] = a.ring ? key % a.capacity : key;
        }
        __syncthreads();
        if (wave < 4) {
            Float8 hi{}, lo{};
            const int key_index = wave * 16 + (lane & 15);
            const bool resident = p + key_index < last;
            const size_t base = (size_t(slots[key_index]) * a.kv_heads + kh) * KD;
#pragma nounroll
            for (int kk = 0; kk < KD; kk += 16) {
                Half8 ah, al;
                if constexpr (Cached) {
                    const int row = row0 + (lane & 15);
                    const size_t qb = (size_t(row) * a.query_heads + head) * KD + kk + k_off;
                    ah = row < a.queries ? *reinterpret_cast<const Half8 *>(cached_hi + qb) : Half8{};
                    al = row < a.queries ? *reinterpret_cast<const Half8 *>(cached_lo + qb) : Half8{};
                } else {
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        ah[d] = qhi[(lane & 15) * QS + kk + k_off + d];
                        al[d] = qlo[(lane & 15) * QS + kk + k_off + d];
                    }
                }
                const Half8 b = resident ? *reinterpret_cast<const Half8 *>(keys + base + kk + k_off) : Half8{};
                hi = wmma_f32_16x16x16_f16(ah, b, hi);
                lo = wmma_f32_16x16x16_f16(al, b, lo);
            }
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = half * 8 + g;
                const uint32_t key = p + key_index;
                float value = hi[g] + lo[g] * (1.f / q_residual_scale);
                const bool visible = !bad[row] && key >= starts[row] && key < ends[row];
                if (!visible) value = -INFINITY;
                else if (!__builtin_isfinite(value)) {
                    atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
                    atomicOr(bad + row, 1u); value = -INFINITY;
                }
                scores[row * PS + key_index] = value;
            }
        }
        __syncthreads();
        for (int row = wave; row < M; row += waves) {
            const float x = scores[row * PS + lane], y = scores[row * PS + lane + 32];
            const float old_max = maxima[row];
            const float nm = fmaxf(old_max, fa_max32(fmaxf(x, y)));
            const float scale = old_max == -INFINITY ? 0.f : expf(old_max - nm);
            const float px = x == -INFINITY ? 0.f : expf(x - nm);
            const float py = y == -INFINITY ? 0.f : expf(y - nm);
            const _Float16 hx = _Float16(px), hy = _Float16(py);
            phi[row * PS + lane] = hx; phi[row * PS + lane + 32] = hy;
            plo[row * PS + lane] = _Float16((px - float(hx)) * p_residual_scale);
            plo[row * PS + lane + 32] = _Float16((py - float(hy)) * p_residual_scale);
            const float sum = fa_sum32(px + py);
            if (lane == 0) {
                maxima[row] = nm; denominator[row] = denominator[row] * scale + sum; alpha[row] = scale;
            }
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < VD / value_stride; ++part) {
            Float8 hi{}, lo{};
            const int column = part * value_stride + wave * 16 + (lane & 15);
            if constexpr (Cached) {
                for (int i = tid; i < N * value_stride; i += block_threads) {
                    const int key = i / value_stride, col = i % value_stride;
                    const size_t base = (size_t(slots[key]) * a.kv_heads + kh) * VD + part * value_stride;
                    value_panel[col * PS + key] = p + key < last ? values[base + col] : _Float16(0);
                }
                __syncthreads();
            }
#pragma nounroll
            for (int kk = 0; kk < N; kk += 16) {
                Half8 ah, al, b;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    ah[d] = phi[(lane & 15) * PS + kk + k_off + d];
                    al[d] = plo[(lane & 15) * PS + kk + k_off + d];
                    if constexpr (Cached) b[d] = value_panel[(wave * 16 + (lane & 15)) * PS + kk + k_off + d];
                    else {
                        const size_t base = (size_t(slots[kk + k_off + d]) * a.kv_heads + kh) * VD;
                        b[d] = p + kk + k_off + d < last ? values[base + column] : _Float16(0);
                    }
                }
                hi = wmma_f32_16x16x16_f16(ah, b, hi);
                lo = wmma_f32_16x16x16_f16(al, b, lo);
            }
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int row = half * 8 + g;
                output[part][g] = output[part][g] * alpha[row] +
                    (hi[g] + lo[g] * (1.f / p_residual_scale));
            }
            if constexpr (Cached) __syncthreads();
        }
        __syncthreads();
    }
#pragma unroll
    for (int part = 0; part < VD / value_stride; ++part) {
        const int column = part * value_stride + wave * 16 + (lane & 15);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = half * 8 + g;
            if (row0 + row >= a.queries) continue;
            float result = denominator[row] ? output[part][g] / denominator[row] : 0;
            if (bad[row]) result = NAN;
            if (!__builtin_isfinite(result)) atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
            out[(size_t(row0 + row) * a.query_heads + head) * VD + column] = result;
        }
    }
#else
    (void)q; (void)k; (void)v; (void)positions; (void)out; (void)a; (void)status;
    (void)cached_hi; (void)cached_lo; (void)cached_bad;
    __builtin_trap();
#endif
}

} // namespace g4::gpu::arch_gfx12
