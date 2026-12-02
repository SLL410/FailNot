#pragma once

#include "g4/arch/wmma_gfx12.hpp"
#include "g4/prefill_wmma.hpp"
#include <hip/hip_fp16.h>
#include <cstdint>

// Dedicated RDNA4 (gfx1200 / gfx1201) Q4_0 WMMA prefill kernels.
// Isolated from src/prefill_wmma.hip so RDNA3 (gfx1100) kernels stay untouched and
// future R9700 (gfx1201) tuning has a clean, self-contained home.
namespace g4::gpu::detail {
struct Q4WmmaRoutes {
    uint32_t* status;
    int *counts, *offsets, *tiles, *cursors, *assignments;
};
} // namespace g4::gpu::detail

namespace g4::gpu::arch_gfx12 {

using Routes = g4::gpu::detail::Q4WmmaRoutes;

#if G4_DEVICE_WMMA_GFX12
__device__ __forceinline__ void flag_bits(uint32_t bits, uint32_t* a, uint32_t* b) {
    if (a) atomicOr(a, bits);
    if (b && b != a) atomicOr(b, bits);
}

__device__ __forceinline__ float dequant_q4(const unsigned char* w, size_t row, int k, int cols) {
    const auto* b = w + (row * size_t(cols / 32) + k / 32) * 18;
    const uint16_t bits = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
    const float d = __half2float(__ushort_as_half(bits));
    const int q = b[2 + (k & 15)];
    return d * float(((k & 16) ? (q >> 4) : (q & 15)) - 8);
}

template <bool Dual>
__device__ __forceinline__ void split_fp32(float v, _Float16& hi, _Float16& lo, uint32_t* status, uint32_t* extra) {
    if (!__builtin_isfinite(v)) flag_bits(q4_wmma_nonfinite, status, extra);
    else if (__builtin_fabsf(v) > 65504.f) flag_bits(q4_wmma_half_overflow, status, extra);
    hi = _Float16(v);
    if constexpr (Dual) lo = _Float16((v - float(hi)) * 256.f);
}
#endif

template <bool Short>
__global__ __launch_bounds__(128) void subgroup_gemm_gfx12(
    const unsigned char* w, const float* x, float* y,
    int rows, int cols, int experts, int top, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int BK = 32, Stride = BK + 2;
    __shared__ _Float16 xh[32 * Stride], xl[32 * Stride];
    __shared__ int assignment[32];
    __shared__ const float* input[32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32, task = blockIdx.y;
    const int half = lane >> 4, k_off = half * 8;
    auto* status = route.status;
    if (!tid && !blockIdx.x && !task && extra && extra != status) {
        const uint32_t bits = atomicOr(status, 0u);
        if (bits) atomicOr(extra, bits);
    }
    if (task >= route.tiles[experts]) return;
    int lo = 0, hi = experts;
    while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
    const int expert = lo, first = (task - route.tiles[lo]) * 32, count = route.counts[lo];
    const int panels = Short && count - first <= 16 ? 1 : 2;
    if (tid < panels * 16) {
        const int a = first + tid < count ? route.assignments[route.offsets[expert] + first + tid] : -1;
        assignment[tid] = a;
        input[tid] = a >= 0 ? x + size_t(a / top) * cols : nullptr;
    }
    __syncthreads();
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    Float8 accum[2]{};
    for (int k0 = 0; k0 < cols; k0 += BK) {
        for (int i = tid; i < panels * 16 * BK; i += 128) {
            const int n = i / BK, k = i % BK;
            const auto* p = input[n];
            const float v = p && k0 + k < cols ? p[k0 + k] : 0.f;
            _Float16 low = 0;
            split_fp32<true>(v, xh[n * Stride + k], low, status, extra);
            xl[n * Stride + k] = low;
        }
        __syncthreads();
        #pragma unroll
        for (int block = 0; block < BK; block += 32) {
            // RDNA4 non-replicated K-split: lane r loads bytes 0..7 and lane r+16 loads bytes 8..15 (0 shuffles).
            uint32_t words[2] = {0u, 0u};
            uint16_t sb = 0u;
            if (wr < rows && k0 + block < cols) {
                const auto* p = w + ((size_t(expert) * rows + wr) * (cols / 32) + (k0 + block) / 32) * 18;
                __builtin_memcpy(&sb, p, 2);
                __builtin_memcpy(&words[0], p + 2 + half * 8, 4);
                __builtin_memcpy(&words[1], p + 6 + half * 8, 4);
            }
            Half8 a0{}, a1{};
            uint32_t err_bits = 0u;
            unpack_q4_half8_from_words(sb, words, a0, a1, err_bits, false,
                                       q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            if (err_bits) flag_bits(err_bits, status, extra);
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n >= panels) break;
                Half8 b0, b1, l0, l1;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int i = (n * 16 + (lane & 15)) * Stride + block + k_off + k;
                    b0[k] = xh[i]; b1[k] = xh[i + 16];
                    l0[k] = xl[i]; l1[k] = xl[i + 16];
                }
                Float8 partial{}, correction{};
                partial = wmma_f32_16x16x16_f16(a0, b0, partial);
                partial = wmma_f32_16x16x16_f16(a1, b1, partial);
                correction = wmma_f32_16x16x16_f16(a0, l0, correction);
                correction = wmma_f32_16x16x16_f16(a1, l1, correction);
                accum[n] += partial + correction * (1.f / 256.f);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n >= panels) break;
        const int index = assignment[n * 16 + (lane & 15)];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = int(blockIdx.x) * 64 + wave * 16 + half * 8 + g;
            if (index >= 0 && row < rows) {
                const float v = accum[n][g];
                if (!__builtin_isfinite(v)) flag_bits(q4_wmma_nonfinite, status, extra);
                y[size_t(index) * rows + row] = v;
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols;
    (void)experts; (void)top; (void)route; (void)extra;
    __builtin_trap();
#endif
}

template <bool Grouped, bool RoutedInput, bool Dual, bool ExactWeight = false, bool CachedRoutes = false>
__global__ __launch_bounds__(128) void gemm_gfx12(
    const unsigned char* w, const float* x, float* y,
    int tokens, int rows, int cols, int experts, int top_k, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int tile = 32, threads = 128, lds_stride = 34;
    __shared__ _Float16 wh[tile * lds_stride], xh[tile * lds_stride];
    __shared__ _Float16 wl[ExactWeight ? 1 : tile * lds_stride], xl[Dual ? tile * lds_stride : 1];
    __shared__ int assignment[tile];
    __shared__ const float* input_row[CachedRoutes ? tile : 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
    const int half = lane >> 4, k_off = half * 8;
    const int row0 = int(blockIdx.x) * tile;
    int expert = 0, first = int(blockIdx.y) * tile, count = tokens;
    uint32_t* status = nullptr;
    if constexpr (Grouped) {
        status = route.status;
        if (tid == 0 && blockIdx.x == 0 && blockIdx.y == 0 && extra && extra != status) {
            const uint32_t bits = atomicOr(status, 0u);
            if (bits) atomicOr(extra, bits);
        }
        const int task = blockIdx.y;
        if (task >= route.tiles[experts]) return;
        int lo = 0, hi = experts;
        while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
        expert = lo; first = (task - route.tiles[expert]) * tile; count = route.counts[expert];
    }
    if (tid < tile) {
        int a = -1;
        if (first + tid < count) {
            if constexpr (Grouped) a = route.assignments[route.offsets[expert] + first + tid];
            else a = first + tid;
        }
        assignment[tid] = a;
        if constexpr (CachedRoutes) {
            const int source = a / top_k;
            input_row[tid] = a >= 0 ? x + size_t(source) * cols : nullptr;
        }
    }
    __syncthreads();
    static_assert(!CachedRoutes || (Grouped && !RoutedInput && ExactWeight && Dual));
    Float8 acc{};
    for (int k0 = 0; k0 < cols; k0 += tile) {
        for (int i = tid; i < tile * tile; i += threads) {
            const int r = i / tile, k = i % tile;
            float exact_weight = 0.f, b = 0.f;
            if (row0 + r < rows) exact_weight = dequant_q4(w, size_t(expert) * rows + row0 + r, k0 + k, cols);
            const float a = ExactWeight ? exact_weight : exact_weight * .125f;
            if constexpr (CachedRoutes) {
                const float* input = input_row[r];
                if (input) b = input[k0 + k];
            } else {
                const int index = assignment[r];
                if (index >= 0) {
                    const int input = Grouped && !RoutedInput ? index / top_k : index;
                    b = x[size_t(input) * cols + k0 + k];
                }
            }
            _Float16 al = 0, bl = 0;
            const int lds = r * lds_stride + k;
            split_fp32<false>(a, wh[lds], al, status, extra);
            if constexpr (!ExactWeight) al = _Float16((a - float(wh[lds])) * 256.f);
            split_fp32<Dual>(b, xh[lds], bl, status, extra);
            if constexpr (!ExactWeight) wl[lds] = al;
            const float reconstructed = ExactWeight ? float(wh[lds]) :
                (float(wh[lds]) + float(al) * (1.f / 256.f)) * 8.f;
            if (reconstructed != exact_weight)
                flag_bits(q4_wmma_weight_reconstruction, status, extra);
            if constexpr (Dual) xl[lds] = bl;
        }
        __syncthreads();
        Float8 partial{}, partial_weight{}, partial_input{}, partial_low{};
        #pragma unroll
        for (int kk = 0; kk < tile; kk += 16) {
            Half8 a, b, al, bl;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int ai = ((wave / 2) * 16 + (lane & 15)) * lds_stride + kk + k_off + k;
                const int bi = ((wave % 2) * 16 + (lane & 15)) * lds_stride + kk + k_off + k;
                a[k] = wh[ai]; b[k] = xh[bi];
                if constexpr (!ExactWeight) al[k] = wl[ai];
                if constexpr (Dual) bl[k] = xl[bi];
            }
            partial = wmma_f32_16x16x16_f16(a, b, partial);
            if constexpr (!ExactWeight)
                partial_weight = wmma_f32_16x16x16_f16(al, b, partial_weight);
            if constexpr (Dual) {
                partial_input = wmma_f32_16x16x16_f16(a, bl, partial_input);
                if constexpr (!ExactWeight)
                    partial_low = wmma_f32_16x16x16_f16(al, bl, partial_low);
            }
        }
        if constexpr (ExactWeight) acc += partial + partial_input * (1.f / 256.f);
        else if constexpr (Dual)
            acc += partial + (partial_weight + partial_input + partial_low * (1.f / 256.f)) * (1.f / 256.f);
        else acc += partial + partial_weight * (1.f / 256.f);
        __syncthreads();
    }
    const int index = assignment[(wave % 2) * 16 + (lane & 15)];
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int row = row0 + (wave / 2) * 16 + half * 8 + g;
        if (index >= 0 && row < rows) {
            const float result = ExactWeight ? acc[g] : acc[g] * 8.f;
            if (!__builtin_isfinite(result)) flag_bits(q4_wmma_nonfinite, status, extra);
            y[size_t(index) * rows + row] = result;
        }
    }
#else
    (void)w; (void)x; (void)y; (void)tokens; (void)rows; (void)cols;
    (void)experts; (void)top_k; (void)route; (void)extra;
    __builtin_trap();
#endif
}

template <bool Routed, bool HalfWeights, int BN, int BK, int Threads, bool Grouped = true>
__global__ __launch_bounds__(Threads) void gemm_exact_tiled_gfx12(
    const unsigned char* w, const float* x, float* y,
    int tokens, int rows, int cols, int experts, int top, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int BM = 64, Stride = BK + 2, NFrags = BN / 16;
    constexpr int MStep = (Threads / 32 / NFrags) * 16, Reps = BM / MStep;
    __shared__ _Float16 wh[BM * Stride], xh[BN * Stride], xl[BN * Stride];
    __shared__ int assignment[BN];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32, task = blockIdx.y;
    const int half = lane >> 4, k_off = half * 8;
    uint32_t* status = Grouped ? route.status : nullptr;
    int expert = 0, first = task * BN, count = tokens;
    if constexpr (Grouped) {
        if (tid == 0 && blockIdx.x == 0 && task == 0 && extra && extra != status) {
            const uint32_t bits = atomicOr(status, 0u);
            if (bits) atomicOr(extra, bits);
        }
        if (task >= route.tiles[experts]) return;
        int lo = 0, hi = experts;
        while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
        expert = lo; const int local = task - route.tiles[expert];
        if constexpr (BN == 64) { if (local & 1) return; }
        first = local * 32; count = route.counts[expert];
    }
    const int row0 = int(blockIdx.x) * BM;
    if (tid < BN) {
        int a = -1;
        if (first + tid < count) {
            if constexpr (Grouped) a = route.assignments[route.offsets[expert] + first + tid];
            else a = first + tid;
        }
        assignment[tid] = a;
    }
    __syncthreads();
    Float8 accum[Reps]{};
    for (int k0 = 0; k0 < cols; k0 += BK) {
        for (int i = tid; i < BM * BK; i += Threads) {
            const int r = i / BK, k = i % BK; float value = 0;
            if (row0 + r < rows && k0 + k < cols) {
                const size_t wr = size_t(expert) * rows + row0 + r;
                if constexpr (HalfWeights) value = float(reinterpret_cast<const _Float16*>(w)[wr * cols + k0 + k]);
                else value = dequant_q4(w, wr, k0 + k, cols);
            }
            const _Float16 h = _Float16(value);
            if (!__builtin_isfinite(value)) flag_bits(q4_wmma_nonfinite, status, extra);
            if constexpr (!HalfWeights) {
                if (float(h) != value) flag_bits(q4_wmma_weight_reconstruction, status, extra);
            }
            wh[r * Stride + k] = h;
        }
        for (int i = tid; i < BN * BK; i += Threads) {
            const int n = i / BK, k = i % BK, index = assignment[n]; float value = 0;
            if (index >= 0 && k0 + k < cols) value = x[size_t(Routed ? index : index / top) * cols + k0 + k];
            _Float16 low = 0;
            split_fp32<true>(value, xh[n * Stride + k], low, status, extra);
            xl[n * Stride + k] = low;
        }
        __syncthreads();
        #pragma unroll
        for (int block = 0; block < BK; block += 32) {
            Float8 partial[Reps]{}, correction[Reps]{};
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                Half8 b, bl;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int at = ((wave % NFrags) * 16 + (lane & 15)) * Stride + block + kk + k_off + k;
                    b[k] = xh[at]; bl[k] = xl[at];
                }
                #pragma unroll
                for (int rep = 0; rep < Reps; ++rep) {
                    Half8 a;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int r = (wave / NFrags) * 16 + rep * MStep + (lane & 15);
                        a[k] = wh[r * Stride + block + kk + k_off + k];
                    }
                    partial[rep] = wmma_f32_16x16x16_f16(a, b, partial[rep]);
                    correction[rep] = wmma_f32_16x16x16_f16(a, bl, correction[rep]);
                }
            }
            #pragma unroll
            for (int rep = 0; rep < Reps; ++rep) accum[rep] += partial[rep] + correction[rep] * (1.f / 256.f);
        }
        __syncthreads();
    }
    const int index = assignment[(wave % NFrags) * 16 + (lane & 15)];
    #pragma unroll
    for (int rep = 0; rep < Reps; ++rep) {
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = row0 + (wave / NFrags) * 16 + rep * MStep + half * 8 + g;
            if (index >= 0 && row < rows) {
                const float value = accum[rep][g];
                if (!__builtin_isfinite(value)) flag_bits(q4_wmma_nonfinite, status, extra);
                y[size_t(index) * rows + row] = value;
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)tokens; (void)rows; (void)cols;
    (void)experts; (void)top; (void)route; (void)extra;
    __builtin_trap();
#endif
}

template <bool Routed, bool HalfWeights, bool Grouped = true>
__global__ __launch_bounds__(128) void gemm_exact_register_gfx12(
    const unsigned char* w, const float* x, float* y,
    int tokens, int rows, int cols, int experts, int top, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int Stride = 34;
    __shared__ _Float16 xh[32 * Stride], xl[32 * Stride];
    __shared__ int assignment[32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32, task = blockIdx.y;
    const int half = lane >> 4, k_off = half * 8;
    uint32_t* status = Grouped ? route.status : nullptr;
    int expert = 0, first = task * 32, count = tokens;
    if constexpr (Grouped) {
        if (!tid && !blockIdx.x && !task && extra && extra != status) {
            const uint32_t bits = atomicOr(status, 0u);
            if (bits) atomicOr(extra, bits);
        }
        if (task >= route.tiles[experts]) return;
        int lo = 0, hi = experts;
        while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
        expert = lo; first = (task - route.tiles[expert]) * 32; count = route.counts[expert];
    }
    if (tid < 32) {
        int a = -1;
        if (first + tid < count) {
            if constexpr (Grouped) a = route.assignments[route.offsets[expert] + first + tid];
            else a = first + tid;
        }
        assignment[tid] = a;
    }
    __syncthreads();
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    Float8 accum[2]{};
    for (int k0 = 0; k0 < cols; k0 += 32) {
        for (int i = tid; i < 32 * 32; i += 128) {
            const int n = i / 32, k = i % 32, index = assignment[n];
            const float value = index >= 0 ? x[size_t(Routed ? index : index / top) * cols + k0 + k] : 0.f;
            _Float16 low = 0;
            split_fp32<true>(value, xh[n * Stride + k], low, status, extra);
            xl[n * Stride + k] = low;
        }
        Half8 a0{}, a1{};
        if (wr < rows) {
            const size_t row = size_t(expert) * rows + wr;
            if constexpr (HalfWeights) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    a0[k] = reinterpret_cast<const _Float16*>(w)[row * cols + k0 + k_off + k];
                    a1[k] = reinterpret_cast<const _Float16*>(w)[row * cols + k0 + 16 + k_off + k];
                }
            } else {
                const auto* p = w + (row * (cols / 32) + k0 / 32) * 18;
                const float d = __half2float(__ushort_as_half(uint16_t(p[0]) | (uint16_t(p[1]) << 8)));
                bool mismatch = false;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int packed = p[2 + k_off + k];
                    const float v0 = d * float((packed & 15) - 8), v1 = d * float((packed >> 4) - 8);
                    a0[k] = _Float16(v0); a1[k] = _Float16(v1);
                    mismatch |= float(a0[k]) != v0 || float(a1[k]) != v1;
                }
                if (!__builtin_isfinite(d)) flag_bits(q4_wmma_nonfinite, status, extra);
                if (mismatch) flag_bits(q4_wmma_weight_reconstruction, status, extra);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            Half8 b0, b1, l0, l1;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = (n * 16 + (lane & 15)) * Stride + k_off + k;
                b0[k] = xh[i]; b1[k] = xh[i + 16];
                l0[k] = xl[i]; l1[k] = xl[i + 16];
            }
            Float8 partial{}, correction{};
            partial = wmma_f32_16x16x16_f16(a0, b0, partial);
            partial = wmma_f32_16x16x16_f16(a1, b1, partial);
            correction = wmma_f32_16x16x16_f16(a0, l0, correction);
            correction = wmma_f32_16x16x16_f16(a1, l1, correction);
            accum[n] += partial + correction * (1.f / 256.f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int index = assignment[n * 16 + (lane & 15)];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = int(blockIdx.x) * 64 + wave * 16 + half * 8 + g;
            if (index >= 0 && row < rows) {
                const float value = accum[n][g];
                if (!__builtin_isfinite(value)) flag_bits(q4_wmma_nonfinite, status, extra);
                y[size_t(index) * rows + row] = value;
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)tokens; (void)rows; (void)cols;
    (void)experts; (void)top; (void)route; (void)extra;
    __builtin_trap();
#endif
}

template <bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm_hi_gfx12(
    const unsigned char* __restrict__ w, const void* __restrict__ split_x,
    float* __restrict__ y, int rows, int cols, int experts, int top,
    Routes route, uint32_t* extra, bool allow_fp16_round,
    const void* const* __restrict__ weight_ptrs = nullptr) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int KBlocks = Aligned4 ? 2 : 1;
    __shared__ uint4 s_x[KBlocks][64 * 4];
    const int task = blockIdx.y;
    if (task >= route.tiles[experts]) return;
    int expert = 0, limit = experts;
    while (expert + 1 < limit) {
        const int mid = (expert + limit) / 2;
        if (route.tiles[mid] <= task) expert = mid;
        else limit = mid;
    }
    const int local = task - route.tiles[expert];
    if (local & 1) return;
    const int first = local * 32;
    const int count = route.counts[expert] - first;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4;
    const int blocks = cols / 32;
    const auto* __restrict__ ids = route.assignments + route.offsets[expert] + first;
    const auto* __restrict__ frag_u4 = static_cast<const uint4*>(split_x);
    const int tok0 = tid >> 2, u4 = tid & 3;
    const int swz0 = tok0 * 4 + ((u4 + (tok0 >> 1)) & 3);
    const size_t row_u4_stride = size_t(blocks) * 4;
    const int a0 = tok0 < count ? ids[tok0] : -1;
    const int a1 = (tok0 + 32) < count ? ids[tok0 + 32] : -1;
    const uint4* __restrict__ src0 = a0 < 0 ? nullptr : frag_u4 + size_t(Routed ? a0 : a0 / top) * row_u4_stride + u4;
    const uint4* __restrict__ src1 = a1 < 0 ? nullptr : frag_u4 + size_t(Routed ? a1 : a1 / top) * row_u4_stride + u4;
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    const unsigned char* exp_base = weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w + size_t(expert) * size_t(rows) * size_t(blocks) * 18);
    const unsigned char* __restrict__ wr_p = (wr >= rows || !exp_base) ? nullptr : exp_base + size_t(wr) * size_t(blocks) * 18;
    const int lds_row0 = (lane & 15) * 4;
    const int swz_shift = ((lane & 15) >> 1) & 3;
    Float8 acc0{}, acc1{}, acc2{}, acc3{};
    uint32_t err_bits = 0;
    for (int block = 0; block < blocks; block += KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0, 0, 0, 0}, x0_1{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; x0_1 = src0[4]; src0 += 8; }
            s_x[0][swz0] = x0_0;
            s_x[1][swz0] = x0_1;
            if (count > 32) {
                uint4 x1_0{0, 0, 0, 0}, x1_1{0, 0, 0, 0};
                if (src1) { x1_0 = src1[0]; x1_1 = src1[4]; src1 += 8; }
                s_x[0][swz0 + 128] = x1_0;
                s_x[1][swz0 + 128] = x1_1;
            }
        } else {
            uint4 x0_0{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; src0 += 4; }
            s_x[0][swz0] = x0_0;
            if (count > 32) {
                uint4 x1_0{0, 0, 0, 0};
                if (src1) { x1_0 = src1[0]; src1 += 4; }
                s_x[0][swz0 + 128] = x1_0;
            }
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0, v1; uint32_t v4;
            routed_weight_load_pair_aligned4_gfx12(wr_p, lane, v0, v4, v1);
            if (wr_p) wr_p += 36;
            Half8 w0, w1;
            const uint16_t scale1 = routed_weight_unpack_even_gfx12(
                v0, v4, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_hi_gfx12(acc0, &s_x[0][lds_row0], swz_shift, half, w0, w1);
            if (count > 16) routed_partial_lds_hi_gfx12(acc1, &s_x[0][lds_row0 + 64], swz_shift, half, w0, w1);
            if (count > 32) routed_partial_lds_hi_gfx12(acc2, &s_x[0][lds_row0 + 128], swz_shift, half, w0, w1);
            if (count > 48) routed_partial_lds_hi_gfx12(acc3, &s_x[0][lds_row0 + 192], swz_shift, half, w0, w1);
            routed_weight_unpack_odd_gfx12(
                scale1, v1, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_hi_gfx12(acc0, &s_x[1][lds_row0], swz_shift, half, w0, w1);
            if (count > 16) routed_partial_lds_hi_gfx12(acc1, &s_x[1][lds_row0 + 64], swz_shift, half, w0, w1);
            if (count > 32) routed_partial_lds_hi_gfx12(acc2, &s_x[1][lds_row0 + 128], swz_shift, half, w0, w1);
            if (count > 48) routed_partial_lds_hi_gfx12(acc3, &s_x[1][lds_row0 + 192], swz_shift, half, w0, w1);
        } else {
            Half8 w0, w1;
            routed_weight_gfx12<Aligned>(
                wr_p, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            if (wr_p) wr_p += 18;
            routed_partial_lds_hi_gfx12(acc0, &s_x[0][lds_row0], swz_shift, half, w0, w1);
            if (count > 16) routed_partial_lds_hi_gfx12(acc1, &s_x[0][lds_row0 + 64], swz_shift, half, w0, w1);
            if (count > 32) routed_partial_lds_hi_gfx12(acc2, &s_x[0][lds_row0 + 128], swz_shift, half, w0, w1);
            if (count > 48) routed_partial_lds_hi_gfx12(acc3, &s_x[0][lds_row0 + 192], swz_shift, half, w0, w1);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int n = half * 8 + g;
        if (wr < rows && n < count) {
            const float v = acc0[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n]) * rows + wr] = v;
        }
        if (wr < rows && n + 16 < count) {
            const float v = acc1[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 16]) * rows + wr] = v;
        }
        if (wr < rows && n + 32 < count) {
            const float v = acc2[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 32]) * rows + wr] = v;
        }
        if (wr < rows && n + 48 < count) {
            const float v = acc3[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 48]) * rows + wr] = v;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_bits(err_bits, route.status, extra);
#else
    (void)w; (void)split_x; (void)y; (void)rows; (void)cols; (void)experts;
    (void)top; (void)route; (void)extra; (void)allow_fp16_round; (void)weight_ptrs;
    __builtin_trap();
#endif
}

template <bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm_bn64_gfx12(
    const unsigned char* __restrict__ w, const void* __restrict__ split_x,
    float* __restrict__ y, int rows, int cols, int experts, int top,
    Routes route, uint32_t* extra, bool allow_fp16_round,
    const void* const* __restrict__ weight_ptrs = nullptr) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int KBlocks = Aligned4 ? 2 : 1;
    __shared__ uint4 s_x[KBlocks][64 * 8];
    const int task = blockIdx.y;
    if (task >= route.tiles[experts]) return;
    int expert = 0, limit = experts;
    while (expert + 1 < limit) {
        const int mid = (expert + limit) / 2;
        if (route.tiles[mid] <= task) expert = mid;
        else limit = mid;
    }
    const int local = task - route.tiles[expert];
    if (local & 1) return;
    const int first = local * 32;
    const int count = route.counts[expert] - first;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4;
    const int blocks = cols / 32;
    const auto* __restrict__ ids = route.assignments + route.offsets[expert] + first;
    const auto* __restrict__ frag_u4 = static_cast<const uint4*>(split_x);
    const int tok0 = tid >> 3, u4 = tid & 7;
    const int swz0 = tok0 * 8 + ((u4 + tok0) & 7);
    const size_t row_u4_stride = size_t(blocks) * 8;
    const int a0 = tok0 < count ? ids[tok0] : -1;
    const int a1 = (tok0 + 16) < count ? ids[tok0 + 16] : -1;
    const int a2 = (tok0 + 32) < count ? ids[tok0 + 32] : -1;
    const int a3 = (tok0 + 48) < count ? ids[tok0 + 48] : -1;
    const uint4* __restrict__ src0 = a0 < 0 ? nullptr : frag_u4 + size_t(Routed ? a0 : a0 / top) * row_u4_stride + u4;
    const uint4* __restrict__ src1 = a1 < 0 ? nullptr : frag_u4 + size_t(Routed ? a1 : a1 / top) * row_u4_stride + u4;
    const uint4* __restrict__ src2 = a2 < 0 ? nullptr : frag_u4 + size_t(Routed ? a2 : a2 / top) * row_u4_stride + u4;
    const uint4* __restrict__ src3 = a3 < 0 ? nullptr : frag_u4 + size_t(Routed ? a3 : a3 / top) * row_u4_stride + u4;
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    const unsigned char* exp_base = weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w + size_t(expert) * size_t(rows) * size_t(blocks) * 18);
    const unsigned char* __restrict__ wr_p = (wr >= rows || !exp_base) ? nullptr : exp_base + size_t(wr) * size_t(blocks) * 18;
    const int lds_row0 = (lane & 15) * 8;
    const int tok_mod8 = lane & 7;
    Float8 acc0{}, acc1{}, acc2{}, acc3{};
    uint32_t err_bits = 0;
    for (int block = 0; block < blocks; block += KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0, 0, 0, 0}, x0_1{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; x0_1 = src0[8]; src0 += 16; }
            s_x[0][swz0] = x0_0; s_x[1][swz0] = x0_1;
            if (count > 16) {
                uint4 x1_0{0, 0, 0, 0}, x1_1{0, 0, 0, 0};
                if (src1) { x1_0 = src1[0]; x1_1 = src1[8]; src1 += 16; }
                s_x[0][swz0 + 128] = x1_0; s_x[1][swz0 + 128] = x1_1;
            }
            if (count > 32) {
                uint4 x2_0{0, 0, 0, 0}, x2_1{0, 0, 0, 0};
                if (src2) { x2_0 = src2[0]; x2_1 = src2[8]; src2 += 16; }
                s_x[0][swz0 + 256] = x2_0; s_x[1][swz0 + 256] = x2_1;
            }
            if (count > 48) {
                uint4 x3_0{0, 0, 0, 0}, x3_1{0, 0, 0, 0};
                if (src3) { x3_0 = src3[0]; x3_1 = src3[8]; src3 += 16; }
                s_x[0][swz0 + 384] = x3_0; s_x[1][swz0 + 384] = x3_1;
            }
        } else {
            uint4 x0_0{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; src0 += 8; }
            s_x[0][swz0] = x0_0;
            if (count > 16) { uint4 v{0, 0, 0, 0}; if (src1) { v = src1[0]; src1 += 8; } s_x[0][swz0 + 128] = v; }
            if (count > 32) { uint4 v{0, 0, 0, 0}; if (src2) { v = src2[0]; src2 += 8; } s_x[0][swz0 + 256] = v; }
            if (count > 48) { uint4 v{0, 0, 0, 0}; if (src3) { v = src3[0]; src3 += 8; } s_x[0][swz0 + 384] = v; }
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0, v1; uint32_t v4;
            routed_weight_load_pair_aligned4_gfx12(wr_p, lane, v0, v4, v1);
            if (wr_p) wr_p += 36;
            Half8 w0, w1;
            const uint16_t scale1 = routed_weight_unpack_even_gfx12(
                v0, v4, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_swz_gfx12(acc0, &s_x[0][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[0][lds_row0 + 128], tok_mod8, half, w0, w1);
            if (count > 32) routed_partial_lds_swz_gfx12(acc2, &s_x[0][lds_row0 + 256], tok_mod8, half, w0, w1);
            if (count > 48) routed_partial_lds_swz_gfx12(acc3, &s_x[0][lds_row0 + 384], tok_mod8, half, w0, w1);
            routed_weight_unpack_odd_gfx12(
                scale1, v1, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_swz_gfx12(acc0, &s_x[1][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[1][lds_row0 + 128], tok_mod8, half, w0, w1);
            if (count > 32) routed_partial_lds_swz_gfx12(acc2, &s_x[1][lds_row0 + 256], tok_mod8, half, w0, w1);
            if (count > 48) routed_partial_lds_swz_gfx12(acc3, &s_x[1][lds_row0 + 384], tok_mod8, half, w0, w1);
        } else {
            Half8 w0, w1;
            routed_weight_gfx12<Aligned>(
                wr_p, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            if (wr_p) wr_p += 18;
            routed_partial_lds_swz_gfx12(acc0, &s_x[0][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[0][lds_row0 + 128], tok_mod8, half, w0, w1);
            if (count > 32) routed_partial_lds_swz_gfx12(acc2, &s_x[0][lds_row0 + 256], tok_mod8, half, w0, w1);
            if (count > 48) routed_partial_lds_swz_gfx12(acc3, &s_x[0][lds_row0 + 384], tok_mod8, half, w0, w1);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int n = half * 8 + g;
        if (wr < rows && n < count) {
            const float v = acc0[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n]) * rows + wr] = v;
        }
        if (wr < rows && n + 16 < count) {
            const float v = acc1[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 16]) * rows + wr] = v;
        }
        if (wr < rows && n + 32 < count) {
            const float v = acc2[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 32]) * rows + wr] = v;
        }
        if (wr < rows && n + 48 < count) {
            const float v = acc3[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 48]) * rows + wr] = v;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_bits(err_bits, route.status, extra);
#else
    (void)w; (void)split_x; (void)y; (void)rows; (void)cols; (void)experts;
    (void)top; (void)route; (void)extra; (void)allow_fp16_round; (void)weight_ptrs;
    __builtin_trap();
#endif
}

template <bool Routed, bool Aligned, bool Aligned4>
__global__ __launch_bounds__(128) void routed_fragments_gemm_gfx12(
    const unsigned char* __restrict__ w, const void* __restrict__ split_x,
    float* __restrict__ y, int rows, int cols, int experts, int top,
    Routes route, uint32_t* extra, bool allow_fp16_round,
    const void* const* __restrict__ weight_ptrs = nullptr) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int KBlocks = Aligned4 ? 2 : 1;
    __shared__ uint4 s_x[KBlocks][32 * 8];
    const int task = blockIdx.y;
    if (task >= route.tiles[experts]) return;
    int expert = 0, limit = experts;
    while (expert + 1 < limit) {
        const int mid = (expert + limit) / 2;
        if (route.tiles[mid] <= task) expert = mid;
        else limit = mid;
    }
    const int first = (task - route.tiles[expert]) * 32;
    const int count = route.counts[expert] - first;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, half = lane >> 4;
    const int blocks = cols / 32;
    const auto* __restrict__ ids = route.assignments + route.offsets[expert] + first;
    const auto* __restrict__ frag_u4 = static_cast<const uint4*>(split_x);
    const int tok0 = tid >> 3, u4 = tid & 7;
    const int swz0 = tok0 * 8 + ((u4 + tok0) & 7);
    const size_t row_u4_stride = size_t(blocks) * 8;
    const int a0 = tok0 < count ? ids[tok0] : -1;
    const int a1 = (tok0 + 16) < count ? ids[tok0 + 16] : -1;
    const uint4* __restrict__ src0 = a0 < 0 ? nullptr : frag_u4 + size_t(Routed ? a0 : a0 / top) * row_u4_stride + u4;
    const uint4* __restrict__ src1 = a1 < 0 ? nullptr : frag_u4 + size_t(Routed ? a1 : a1 / top) * row_u4_stride + u4;
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    const unsigned char* exp_base = weight_ptrs
        ? static_cast<const unsigned char*>(weight_ptrs[expert])
        : (w + size_t(expert) * size_t(rows) * size_t(blocks) * 18);
    const unsigned char* __restrict__ wr_p = (wr >= rows || !exp_base) ? nullptr : exp_base + size_t(wr) * size_t(blocks) * 18;
    const int lds_row0 = (lane & 15) * 8;
    const int tok_mod8 = lane & 7;
    Float8 acc0{}, acc1{};
    uint32_t err_bits = 0;
    for (int block = 0; block < blocks; block += KBlocks) {
        if constexpr (Aligned4) {
            uint4 x0_0{0, 0, 0, 0}, x0_1{0, 0, 0, 0}, x1_0{0, 0, 0, 0}, x1_1{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; x0_1 = src0[8]; src0 += 16; }
            if (src1) { x1_0 = src1[0]; x1_1 = src1[8]; src1 += 16; }
            s_x[0][swz0] = x0_0; s_x[1][swz0] = x0_1;
            if (count > 16) { s_x[0][swz0 + 128] = x1_0; s_x[1][swz0 + 128] = x1_1; }
        } else {
            uint4 x0_0{0, 0, 0, 0}, x1_0{0, 0, 0, 0};
            if (src0) { x0_0 = src0[0]; src0 += 8; }
            if (src1) { x1_0 = src1[0]; src1 += 8; }
            s_x[0][swz0] = x0_0;
            if (count > 16) s_x[0][swz0 + 128] = x1_0;
        }
        __syncthreads();
        if constexpr (Aligned4) {
            uint4 v0, v1; uint32_t v4;
            routed_weight_load_pair_aligned4_gfx12(wr_p, lane, v0, v4, v1);
            if (wr_p) wr_p += 36;
            Half8 w0, w1;
            const uint16_t scale1 = routed_weight_unpack_even_gfx12(
                v0, v4, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_swz_gfx12(acc0, &s_x[0][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[0][lds_row0 + 128], tok_mod8, half, w0, w1);
            routed_weight_unpack_odd_gfx12(
                scale1, v1, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            routed_partial_lds_swz_gfx12(acc0, &s_x[1][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[1][lds_row0 + 128], tok_mod8, half, w0, w1);
        } else {
            Half8 w0, w1;
            routed_weight_gfx12<Aligned>(
                wr_p, lane, w0, w1, err_bits, allow_fp16_round,
                q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
            if (wr_p) wr_p += 18;
            routed_partial_lds_swz_gfx12(acc0, &s_x[0][lds_row0], tok_mod8, half, w0, w1);
            if (count > 16) routed_partial_lds_swz_gfx12(acc1, &s_x[0][lds_row0 + 128], tok_mod8, half, w0, w1);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int n = half * 8 + g;
        if (wr < rows && n < count) {
            const float v = acc0[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n]) * rows + wr] = v;
        }
        if (wr < rows && n + 16 < count) {
            const float v = acc1[g];
            if (!__builtin_isfinite(v)) err_bits |= q4_wmma_nonfinite;
            y[size_t(ids[n + 16]) * rows + wr] = v;
        }
    }
    if (__builtin_expect(err_bits != 0u, 0)) flag_bits(err_bits, route.status, extra);
#else
    (void)w; (void)split_x; (void)y; (void)rows; (void)cols; (void)experts;
    (void)top; (void)route; (void)extra; (void)allow_fp16_round; (void)weight_ptrs;
    __builtin_trap();
#endif
}

template <bool Routed, bool Short>
__global__ __launch_bounds__(128) void subgroup_gemm_3slice_gfx12(
    const unsigned char* w, const float* x, float* y,
    int rows, int cols, int experts, int top, Routes route, uint32_t* extra) {
#if G4_DEVICE_WMMA_GFX12
    constexpr int BK = 32, Stride = BK + 2;
    __shared__ _Float16 x0[32 * Stride], x1[32 * Stride], x2[32 * Stride];
    __shared__ int assignment[32];
    __shared__ const float* input[32];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32, task = blockIdx.y;
    const int half = lane >> 4, k_off = half * 8;
    auto* status = route.status;
    if (!tid && !blockIdx.x && !task && extra && extra != status) {
        const uint32_t bits = atomicOr(status, 0u);
        if (bits) atomicOr(extra, bits);
    }
    if (task >= route.tiles[experts]) return;
    int lo = 0, hi = experts;
    while (lo + 1 < hi) { const int mid = (lo + hi) / 2; if (route.tiles[mid] <= task) lo = mid; else hi = mid; }
    const int expert = lo, first = (task - route.tiles[lo]) * 32, count = route.counts[lo];
    const int panels = Short && count - first <= 16 ? 1 : 2;
    if (tid < panels * 16) {
        const int a = first + tid < count ? route.assignments[route.offsets[expert] + first + tid] : -1;
        assignment[tid] = a;
        input[tid] = a >= 0 ? x + size_t(Routed ? a : (a / top)) * cols : nullptr;
    }
    __syncthreads();
    const int wr = int(blockIdx.x) * 64 + wave * 16 + (lane & 15);
    Float8 accum[2]{};
    for (int k0 = 0; k0 < cols; k0 += BK) {
        for (int i = tid; i < panels * 16 * BK; i += 128) {
            const int n = i / BK, k = i % BK;
            const auto* p = input[n];
            const float v = p && k0 + k < cols ? p[k0 + k] : 0.f;
            if (!__builtin_isfinite(v)) flag_bits(q4_wmma_nonfinite, status, extra);
            else if (__builtin_fabsf(v) > 65504.f) flag_bits(q4_wmma_half_overflow, status, extra);
            const _Float16 h0 = _Float16(v);
            const float r1 = (v - float(h0)) * 256.f;
            const _Float16 h1 = _Float16(r1);
            const _Float16 h2 = _Float16((r1 - float(h1)) * 256.f);
            x0[n * Stride + k] = h0;
            x1[n * Stride + k] = h1;
            x2[n * Stride + k] = h2;
        }
        __syncthreads();
        uint32_t words[2] = {0u, 0u};
        uint16_t sb = 0u;
        if (wr < rows) {
            const auto* p = w + ((size_t(expert) * rows + wr) * (cols / 32) + k0 / 32) * 18;
            __builtin_memcpy(&sb, p, 2);
            __builtin_memcpy(&words[0], p + 2 + half * 8, 4);
            __builtin_memcpy(&words[1], p + 6 + half * 8, 4);
        }
        Half8 a0{}, a1{};
        uint32_t err_bits = 0u;
        unpack_q4_half8_from_words(sb, words, a0, a1, err_bits, false,
                                   q4_wmma_nonfinite, q4_wmma_half_overflow, q4_wmma_weight_reconstruction);
        if (err_bits) flag_bits(err_bits, status, extra);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (n >= panels) break;
            Half8 b0, b1, m0, m1, t0, t1;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = (n * 16 + (lane & 15)) * Stride + k_off + k;
                b0[k] = x0[i]; b1[k] = x0[i + 16];
                m0[k] = x1[i]; m1[k] = x1[i + 16];
                t0[k] = x2[i]; t1[k] = x2[i + 16];
            }
            Float8 p0{}, p1{}, p2{}, r0{}, r1{}, r2{};
            p0 = wmma_f32_16x16x16_f16(a0, b0, p0);
            p1 = wmma_f32_16x16x16_f16(a0, m0, p1);
            p2 = wmma_f32_16x16x16_f16(a0, t0, p2);
            accum[n] += p0 + p1 * (1.f / 256.f) + p2 * (1.f / 65536.f);
            r0 = wmma_f32_16x16x16_f16(a1, b1, r0);
            r1 = wmma_f32_16x16x16_f16(a1, m1, r1);
            r2 = wmma_f32_16x16x16_f16(a1, t1, r2);
            accum[n] += r0 + r1 * (1.f / 256.f) + r2 * (1.f / 65536.f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        if (n >= panels) break;
        const int index = assignment[n * 16 + (lane & 15)];
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int row = int(blockIdx.x) * 64 + wave * 16 + half * 8 + g;
            if (index >= 0 && row < rows) {
                const float v = accum[n][g];
                if (!__builtin_isfinite(v)) flag_bits(q4_wmma_nonfinite, status, extra);
                y[size_t(index) * rows + row] = v;
            }
        }
    }
#else
    (void)w; (void)x; (void)y; (void)rows; (void)cols;
    (void)experts; (void)top; (void)route; (void)extra;
    __builtin_trap();
#endif
}

} // namespace g4::gpu::arch_gfx12
