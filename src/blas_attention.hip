#include "g4/blas_attention.hpp"
#include "g4/blas_local_attention.hpp"
#include "blas_local_pv.hpp"
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

// Original project implementation; no vendored kernel code. rocBLAS API and
// default-math semantics checked against the isolated ROCm 10.2 SDK headers.
namespace g4::gpu {
namespace {
constexpr int D = 512, B = 256;
void hip_check(hipError_t s) {
    if (s != hipSuccess) throw std::runtime_error(std::string("BlasAttention HIP: ") + hipGetErrorString(s));
}
void blas_check(rocblas_status s) {
    if (s != rocblas_status_success)
        throw std::runtime_error("BlasAttention rocBLAS status=" + std::to_string(int(s)));
}
struct Range { uintptr_t first, last; };
Range range(const void* p, size_t bytes, size_t alignment) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(p);
    if (!p || first % alignment || bytes > UINTPTR_MAX - first)
        throw std::invalid_argument("BlasAttention invalid buffer alignment/extent");
    return {first, first + bytes};
}
void disjoint(const Range* r, int n) {
    for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j)
        if (r[i].first < r[j].last && r[j].first < r[i].last)
            throw std::invalid_argument("BlasAttention overlapping buffers");
}

// First tile uses beta=0 in PV GEMM, so pack_query does not need to zero acc.
template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 128 : 256)
void pack_query(const float* __restrict__ input, float* __restrict__ q,
                float* __restrict__ stats, int rows) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t dst = (size_t(kh) * rows + r) * D;
    const size_t src = (size_t(r >> 3) * 16 + kh * 8 + (r & 7)) * D;
    if constexpr (Vec4) {
        reinterpret_cast<float4*>(q + dst)[t] = reinterpret_cast<const float4*>(input + src)[t];
    } else {
        for (int d = t; d < D; d += B) q[dst + d] = input[src + d];
    }
    if (!t) {
        stats[(size_t(kh) * rows + r) * 2] = -INFINITY;
        stats[(size_t(kh) * rows + r) * 2 + 1] = 0.f;
    }
}

union Half8Pack {
    uint4 u;
    __half2 h[4];
};

// Vectorized cache pack: 2D grid (count, 2) eliminates all 64-bit integer
// divisions/modulos and issues coalesced 128-bit loads & float4 stores.
// PackV=false packs K only (used in Pass 1 of multi-tile global attention).
template<class S, bool Vec, bool PackV = true>
__global__ __launch_bounds__(Vec ? (std::is_same_v<S, __half> ? 64 : 128) : 256)
void pack_cache(const S* __restrict__ k, const S* __restrict__ v,
                float* __restrict__ pk, float* __restrict__ pv,
                uint32_t first, int ld, const int32_t* __restrict__ page_table) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const uint32_t pos = first + uint32_t(token);
    const uint32_t phys = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;
    const size_t src = (size_t(phys) * 2 + kh) * D;
    const size_t dst = (size_t(kh) * ld + token) * D;
    if constexpr (Vec && std::is_same_v<S, __half>) {
        Half8Pack kp;
        kp.u = reinterpret_cast<const uint4*>(k + src)[t];
        const float2 k0 = __half22float2(kp.h[0]), k1 = __half22float2(kp.h[1]);
        const float2 k2 = __half22float2(kp.h[2]), k3 = __half22float2(kp.h[3]);
        float4* __restrict__ dk = reinterpret_cast<float4*>(pk + dst);
        dk[t * 2] = make_float4(k0.x, k0.y, k1.x, k1.y);
        dk[t * 2 + 1] = make_float4(k2.x, k2.y, k3.x, k3.y);
        if constexpr (PackV) {
            Half8Pack vp;
            vp.u = reinterpret_cast<const uint4*>(v + src)[t];
            const float2 v0 = __half22float2(vp.h[0]), v1 = __half22float2(vp.h[1]);
            const float2 v2 = __half22float2(vp.h[2]), v3 = __half22float2(vp.h[3]);
            float4* __restrict__ dv = reinterpret_cast<float4*>(pv + dst);
            dv[t * 2] = make_float4(v0.x, v0.y, v1.x, v1.y);
            dv[t * 2 + 1] = make_float4(v2.x, v2.y, v3.x, v3.y);
        }
    } else if constexpr (Vec && std::is_same_v<S, float>) {
        reinterpret_cast<float4*>(pk + dst)[t] = reinterpret_cast<const float4*>(k + src)[t];
        if constexpr (PackV)
            reinterpret_cast<float4*>(pv + dst)[t] = reinterpret_cast<const float4*>(v + src)[t];
    } else {
        for (int d = t; d < D; d += B) {
            pk[dst + d] = float(k[src + d]);
            if constexpr (PackV) pv[dst + d] = float(v[src + d]);
        }
    }
}

template<bool Maximum>
__device__ __forceinline__ float history_pair(float a, float b) {
    if constexpr (Maximum) return fmaxf(a, b);
    return a + b;
}
template<bool Maximum>
__device__ __forceinline__ float history_reduce(float value, float* scratch) {
    const int t = threadIdx.x;
    scratch[t] = value;
    __syncthreads();
    if (t < 32) {
        const float a = history_pair<Maximum>(scratch[t], scratch[t + 128]);
        const float b = history_pair<Maximum>(scratch[t + 64], scratch[t + 192]);
        const float c = history_pair<Maximum>(scratch[t + 32], scratch[t + 160]);
        const float d = history_pair<Maximum>(scratch[t + 96], scratch[t + 224]);
        value = history_pair<Maximum>(history_pair<Maximum>(a, b), history_pair<Maximum>(c, d));
        #pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            value = history_pair<Maximum>(value, __shfl_down(value, stride, 32));
    }
    return value;
}

// Pass 1 (multi-tile, non-final tiles): update global row max & denominator
// without modifying scores or touching acc.
__global__ __launch_bounds__(B)
void softmax_stats_only(const float* __restrict__ scores, float* __restrict__ stats,
                        int rows, int ld, int count, uint32_t first, uint32_t start) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows + r;
    const float* __restrict__ s = scores + row * ld;
    const uint64_t end = uint64_t(start) + uint64_t(r >> 3) + 1;
    __shared__ float reduce[B], maximum, alpha;
    if (count <= 2048 && (count & 3) == 0 && (ld & 3) == 0) {
        const int count4 = count >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
        float4 v0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 v1 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        auto load_masked = [&](int j4) -> float4 {
            const uint64_t base = uint64_t(first) + uint64_t(j4) * 4;
            if (base >= end) return make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            const float4 v = s4[j4];
            if (base + 4 <= end) return v;
            return make_float4(base + 0 < end ? v.x : -INFINITY,
                               base + 1 < end ? v.y : -INFINITY,
                               base + 2 < end ? v.z : -INFINITY,
                               base + 3 < end ? v.w : -INFINITY);
        };
        if (t < count4) v0 = load_masked(t);
        if (t + B < count4) v1 = load_masked(t + B);
        float mx = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                         fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            const float old = stats[row * 2];
            maximum = fmaxf(old, mx);
            alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        auto tile_sum = [&](int j4, float4 v) -> float {
            const uint64_t base = uint64_t(first) + uint64_t(j4) * 4;
            if (m == -INFINITY || base >= end) return 0.f;
            if (base + 4 <= end)
                return (expf(v.x - m) + expf(v.y - m)) + (expf(v.z - m) + expf(v.w - m));
            float acc_s = 0.f;
            if (base + 0 < end) acc_s += expf(v.x - m);
            if (base + 1 < end) acc_s += expf(v.y - m);
            if (base + 2 < end) acc_s += expf(v.z - m);
            if (base + 3 < end) acc_s += expf(v.w - m);
            return acc_s;
        };
        float den = 0.f;
        if (t < count4) den += tile_sum(t, v0);
        if (t + B < count4) den += tile_sum(t + B, v1);
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = stats[row * 2 + 1] * alpha + den;
    } else if (count <= 2048) {
        float reg[8];
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            const float val = vis ? s[j] : -INFINITY;
            reg[i] = val;
            mx = fmaxf(mx, val);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            const float old = stats[row * 2];
            maximum = fmaxf(old, mx);
            alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            if (vis && m != -INFINITY) den += expf(reg[i] - m);
        }
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = stats[row * 2 + 1] * alpha + den;
    } else {
        float mx = -INFINITY;
        for (int j = t; j < count; j += B) {
            if (uint64_t(first) + uint64_t(j) < end) mx = fmaxf(mx, s[j]);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            const float old = stats[row * 2];
            maximum = fmaxf(old, mx);
            alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        for (int j = t; j < count; j += B) {
            if (uint64_t(first) + uint64_t(j) < end && m != -INFINITY) den += expf(s[j] - m);
        }
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = stats[row * 2 + 1] * alpha + den;
    }
}

// Fast Pass 1 stats-only kernel for complete 2048-token history tiles (no future keys).
__global__ __launch_bounds__(B)
void history_stats_only(const float* __restrict__ scores, float* __restrict__ stats) {
    constexpr int width = 2048;
    const size_t row = blockIdx.x;
    const int t = threadIdx.x;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scores + row * width);
    __shared__ float scratch[B], maximum, alpha;
    const float4 v0 = s4[t];
    const float4 v1 = s4[t + B];
    float mx = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                     fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    mx = history_reduce<true>(mx, scratch);
    if (!t) {
        const float old = stats[2 * row];
        maximum = fmaxf(old, mx);
        alpha = old == -INFINITY ? 0.f : expf(old - maximum);
        stats[2 * row] = maximum;
    }
    __syncthreads();
    const float m = maximum;
    float den = (expf(v0.x - m) + expf(v0.y - m)) + (expf(v0.z - m) + expf(v0.w - m))
              + (expf(v1.x - m) + expf(v1.y - m)) + (expf(v1.z - m) + expf(v1.w - m));
    den = history_reduce<false>(den, scratch);
    if (!t) stats[2 * row + 1] = stats[2 * row + 1] * alpha + den;
}

// Final tile (also the sole tile when kv_end <= tile): finalize global row
// statistics and write normalized FP32 probabilities P = exp(s - m) / den
// BEFORE PV GEMM. Uses the exact 256-thread tree order of reference_fp16::softmax
// and IEEE FP32 division (__fdiv_rn) so single-tile global attention is bitwise
// aligned with the independent FP16-KV oracle.
template<bool SingleTile>
__global__ __launch_bounds__(B)
void softmax_finish_normalize(float* __restrict__ scores, float* __restrict__ stats,
                              int rows, int ld, int count, uint32_t first, uint32_t start) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows + r;
    float* __restrict__ s = scores + row * ld;
    const uint64_t end = uint64_t(start) + uint64_t(r >> 3) + 1;
    __shared__ float reduce[B], maximum, alpha, denom;
    if (count <= 2048) {
        float reg[8];
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            const float val = vis ? s[j] : -INFINITY;
            reg[i] = val;
            mx = fmaxf(mx, val);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            if constexpr (SingleTile) {
                (void)stats;
                maximum = mx;
                alpha = 0.f;
            } else {
                const float old = stats[row * 2];
                maximum = fmaxf(old, mx);
                alpha = old == -INFINITY ? 0.f : expf(old - maximum);
                stats[row * 2] = maximum;
            }
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            const float p = (vis && m != -INFINITY) ? expf(reg[i] - m) : 0.f;
            reg[i] = p;
            den += p;
        }
        den = history_reduce<false>(den, reduce);
        if (!t) {
            if constexpr (SingleTile) {
                denom = den;
            } else {
                const float total_den = stats[row * 2 + 1] * alpha + den;
                stats[row * 2 + 1] = total_den;
                denom = total_den;
            }
        }
        __syncthreads();
        const float d = denom;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            if (j < count) {
                const bool vis = uint64_t(first) + uint64_t(j) < end;
                s[j] = (vis && d > 0.f) ? __fdiv_rn(reg[i], d) : 0.f;
            }
        }
    } else {
        float mx = -INFINITY;
        for (int j = t; j < count; j += B) {
            if (uint64_t(first) + uint64_t(j) < end) mx = fmaxf(mx, s[j]);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            if constexpr (SingleTile) {
                (void)stats;
                maximum = mx;
                alpha = 0.f;
            } else {
                const float old = stats[row * 2];
                maximum = fmaxf(old, mx);
                alpha = old == -INFINITY ? 0.f : expf(old - maximum);
                stats[row * 2] = maximum;
            }
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        for (int j = t; j < count; j += B) {
            const float p = (uint64_t(first) + uint64_t(j) < end && m != -INFINITY) ? expf(s[j] - m) : 0.f;
            s[j] = p;
            den += p;
        }
        den = history_reduce<false>(den, reduce);
        if (!t) {
            if constexpr (SingleTile) {
                denom = den;
            } else {
                const float total_den = stats[row * 2 + 1] * alpha + den;
                stats[row * 2 + 1] = total_den;
                denom = total_den;
            }
        }
        __syncthreads();
        const float d = denom;
        for (int j = t; j < count; j += B) {
            const bool vis = uint64_t(first) + uint64_t(j) < end;
            s[j] = (vis && d > 0.f) ? __fdiv_rn(s[j], d) : 0.f;
        }
    }
}

// Pass 2 (multi-tile, non-final tiles): normalize scores in-place using the
// finalized global row max and denominator. Zero reductions or shared memory.
__global__ __launch_bounds__(B)
void softmax_normalize_pass2(float* __restrict__ scores, const float* __restrict__ stats,
                             int rows, int ld, int count, uint32_t first, uint32_t start) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows + r;
    float* __restrict__ s = scores + row * ld;
    const float m = stats[row * 2];
    const float d = stats[row * 2 + 1];
    const uint64_t end = uint64_t(start) + uint64_t(r >> 3) + 1;
    const bool valid = (m != -INFINITY && d > 0.f);
    if ((count & 3) == 0 && (ld & 3) == 0) {
        const int count4 = count >> 2;
        float4* __restrict__ s4 = reinterpret_cast<float4*>(s);
        for (int j4 = t; j4 < count4; j4 += B) {
            const uint64_t base = uint64_t(first) + uint64_t(j4) * 4;
            if (!valid || base >= end) {
                s4[j4] = make_float4(0.f, 0.f, 0.f, 0.f);
            } else if (base + 4 <= end) {
                const float4 v = s4[j4];
                s4[j4] = make_float4(__fdiv_rn(expf(v.x - m), d),
                                     __fdiv_rn(expf(v.y - m), d),
                                     __fdiv_rn(expf(v.z - m), d),
                                     __fdiv_rn(expf(v.w - m), d));
            } else {
                const float4 v = s4[j4];
                s4[j4] = make_float4(base + 0 < end ? __fdiv_rn(expf(v.x - m), d) : 0.f,
                                     base + 1 < end ? __fdiv_rn(expf(v.y - m), d) : 0.f,
                                     base + 2 < end ? __fdiv_rn(expf(v.z - m), d) : 0.f,
                                     base + 3 < end ? __fdiv_rn(expf(v.w - m), d) : 0.f);
            }
        }
    } else {
        for (int j = t; j < count; j += B) {
            const bool vis = uint64_t(first) + uint64_t(j) < end;
            s[j] = (vis && valid) ? __fdiv_rn(expf(s[j] - m), d) : 0.f;
        }
    }
}

// Fast Pass 2 normalization for complete 2048-token history tiles (no future keys).
__global__ __launch_bounds__(B)
void history_normalize_pass2(float* __restrict__ scores, const float* __restrict__ stats) {
    constexpr int width = 2048;
    const size_t row = blockIdx.x;
    const int t = threadIdx.x;
    const float m = stats[2 * row];
    const float d = stats[2 * row + 1];
    float4* __restrict__ s4 = reinterpret_cast<float4*>(scores + row * width);
    if (m != -INFINITY && d > 0.f) {
        const float4 v0 = s4[t];
        const float4 v1 = s4[t + B];
        s4[t] = make_float4(__fdiv_rn(expf(v0.x - m), d), __fdiv_rn(expf(v0.y - m), d),
                            __fdiv_rn(expf(v0.z - m), d), __fdiv_rn(expf(v0.w - m), d));
        s4[t + B] = make_float4(__fdiv_rn(expf(v1.x - m), d), __fdiv_rn(expf(v1.y - m), d),
                                __fdiv_rn(expf(v1.z - m), d), __fdiv_rn(expf(v1.w - m), d));
    } else {
        s4[t] = make_float4(0.f, 0.f, 0.f, 0.f);
        s4[t + B] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// Probabilities were already normalized before PV GEMM, so unpack copies acc directly.
template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 128 : 256)
void unpack(const float* __restrict__ acc, float* __restrict__ out, int rows) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows + r;
    const size_t dst = (size_t(r >> 3) * 16 + kh * 8 + (r & 7)) * D;
    if constexpr (Vec4) {
        reinterpret_cast<float4*>(out + dst)[t] = reinterpret_cast<const float4*>(acc + row * D)[t];
    } else {
        for (int d = t; d < D; d += B) out[dst + d] = acc[row * D + d];
    }
}

// 1-pass FlashAttention online-softmax: updates row max/denom, writes unnormalized
// exp(s - m_new) into scores (0 for masked future keys), and rescales acc *= alpha
// in-place when !FirstTile. Eliminates Pass-2 QK SGEMM on multi-tile global prefill.
template<bool FirstTile>
__global__ __launch_bounds__(B)
void history_online_softmax(float* __restrict__ scores, float* __restrict__ stats,
                            float* __restrict__ acc) {
    constexpr int width = 2048;
    const size_t row = blockIdx.x;
    const int t = threadIdx.x;
    float4* __restrict__ s4 = reinterpret_cast<float4*>(scores + row * width);
    __shared__ float scratch[B], maximum, alpha;
    const float4 v0 = s4[t];
    const float4 v1 = s4[t + B];
    float mx = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                     fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    mx = history_reduce<true>(mx, scratch);
    if (!t) {
        if constexpr (FirstTile) {
            maximum = mx;
            alpha = 0.f;
        } else {
            const float old = stats[2 * row];
            maximum = fmaxf(old, mx);
            alpha = old == -INFINITY ? 0.f : expf(old - maximum);
        }
        stats[2 * row] = maximum;
    }
    __syncthreads();
    const float m = maximum;
    const float4 p0 = make_float4(expf(v0.x - m), expf(v0.y - m), expf(v0.z - m), expf(v0.w - m));
    const float4 p1 = make_float4(expf(v1.x - m), expf(v1.y - m), expf(v1.z - m), expf(v1.w - m));
    s4[t] = p0;
    s4[t + B] = p1;
    float den = (p0.x + p0.y) + (p0.z + p0.w) + (p1.x + p1.y) + (p1.z + p1.w);
    den = history_reduce<false>(den, scratch);
    if (!t) stats[2 * row + 1] = FirstTile ? den : (stats[2 * row + 1] * alpha + den);
    if constexpr (!FirstTile) {
        const float a = alpha;
        if (a != 1.f) {
            float* __restrict__ ar = acc + row * D;
            ar[t] *= a;
            ar[t + B] *= a;
        }
    }
}

template<bool FirstTile>
__global__ __launch_bounds__(B)
void softmax_online_rescale(float* __restrict__ scores, float* __restrict__ stats,
                            float* __restrict__ acc, int rows, int ld, int count,
                            uint32_t first, uint32_t start) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows + r;
    float* __restrict__ s = scores + row * ld;
    const uint64_t end = uint64_t(start) + uint64_t(r >> 3) + 1;
    __shared__ float reduce[B], maximum, alpha;
    if (count <= 2048) {
        float reg[8];
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            const float val = vis ? s[j] : -INFINITY;
            reg[i] = val;
            mx = fmaxf(mx, val);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            if constexpr (FirstTile) {
                maximum = mx;
                alpha = 0.f;
            } else {
                const float old = stats[row * 2];
                maximum = fmaxf(old, mx);
                alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            }
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            if (j < count) {
                const bool vis = uint64_t(first) + uint64_t(j) < end;
                const float p = (vis && m != -INFINITY) ? expf(reg[i] - m) : 0.f;
                s[j] = p;
                den += p;
            }
        }
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = FirstTile ? den : (stats[row * 2 + 1] * alpha + den);
    } else {
        float mx = -INFINITY;
        for (int j = t; j < count; j += B) {
            if (uint64_t(first) + uint64_t(j) < end) mx = fmaxf(mx, s[j]);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            if constexpr (FirstTile) {
                maximum = mx;
                alpha = 0.f;
            } else {
                const float old = stats[row * 2];
                maximum = fmaxf(old, mx);
                alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            }
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        for (int j = t; j < count; j += B) {
            const bool vis = uint64_t(first) + uint64_t(j) < end;
            const float p = (vis && m != -INFINITY) ? expf(s[j] - m) : 0.f;
            s[j] = p;
            den += p;
        }
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = FirstTile ? den : (stats[row * 2 + 1] * alpha + den);
    }
    if constexpr (!FirstTile) {
        const float a = alpha;
        if (a != 1.f) {
            float* __restrict__ ar = acc + row * D;
            ar[t] *= a;
            ar[t + B] *= a;
        }
    }
}

template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 128 : 256)
void unpack_div(const float* __restrict__ acc, const float* __restrict__ stats,
                float* __restrict__ out, int row_stride) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * row_stride + r;
    const size_t dst = (size_t(r >> 3) * 16 + kh * 8 + (r & 7)) * D;
    const float d = stats[row * 2 + 1];
    if constexpr (Vec4) {
        const float4 v = reinterpret_cast<const float4*>(acc + row * D)[t];
        reinterpret_cast<float4*>(out + dst)[t] = d > 0.f
            ? make_float4(__fdiv_rn(v.x, d), __fdiv_rn(v.y, d), __fdiv_rn(v.z, d), __fdiv_rn(v.w, d))
            : make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        for (int i = t; i < D; i += B)
            out[dst + i] = d > 0.f ? __fdiv_rn(acc[row * D + i], d) : 0.f;
    }
}

// --- FP16 WMMA Global Attention helpers (online_softmax fast path only) ---
__device__ __forceinline__ uint32_t attn_h2_u32(__half2 h) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 128 : 256)
void pack_query_half(const float* __restrict__ input, __half* __restrict__ q,
                     float* __restrict__ stats, int rows, int rows_pad) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows_pad + r;
    const size_t dst = row * D;
    if (r < rows) {
        const size_t src = (size_t(r >> 3) * 16 + kh * 8 + (r & 7)) * D;
        if constexpr (Vec4) {
            const float4 v = reinterpret_cast<const float4*>(input + src)[t];
            const uint2 h4 = make_uint2(attn_h2_u32(__floats2half2_rn(v.x, v.y)),
                                        attn_h2_u32(__floats2half2_rn(v.z, v.w)));
            reinterpret_cast<uint2*>(q + dst)[t] = h4;
        } else {
            for (int d = t; d < D; d += B) q[dst + d] = __float2half_rn(input[src + d]);
        }
    } else {
        if constexpr (Vec4) {
            reinterpret_cast<uint2*>(q + dst)[t] = make_uint2(0u, 0u);
        } else {
            const __half z = __float2half_rn(0.f);
            for (int d = t; d < D; d += B) q[dst + d] = z;
        }
    }
    if (!t) {
        stats[row * 2] = -INFINITY;
        stats[row * 2 + 1] = 0.f;
    }
}

// Copies K and V as raw __half directly from the KV cache (zero FP32 expansion)
// and zero-pads tail tokens [count..count_pad) so WMMA K-dimensions are 16-aligned.
template<class S, bool Vec>
__global__ __launch_bounds__(Vec ? (std::is_same_v<S, __half> ? 64 : 128) : 256)
void pack_cache_half(const S* __restrict__ k, const S* __restrict__ v,
                     __half* __restrict__ pk, __half* __restrict__ pv,
                     uint32_t first, int count, int ld,
                     const int32_t* __restrict__ page_table) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t dst = (size_t(kh) * ld + token) * D;
    if (token >= count) {
        if constexpr (Vec && std::is_same_v<S, __half>) {
            reinterpret_cast<uint4*>(pk + dst)[t] = make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(pv + dst)[t] = make_uint4(0, 0, 0, 0);
        } else if constexpr (Vec) {
            reinterpret_cast<uint2*>(pk + dst)[t] = make_uint2(0, 0);
            reinterpret_cast<uint2*>(pv + dst)[t] = make_uint2(0, 0);
        } else {
            for (int d = t; d < D; d += B) { pk[dst + d] = __half(0); pv[dst + d] = __half(0); }
        }
        return;
    }
    const uint32_t pos = first + uint32_t(token);
    const uint32_t phys = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;
    const size_t src = (size_t(phys) * 2 + kh) * D;
    if constexpr (Vec && std::is_same_v<S, __half>) {
        reinterpret_cast<uint4*>(pk + dst)[t] = reinterpret_cast<const uint4*>(k + src)[t];
        reinterpret_cast<uint4*>(pv + dst)[t] = reinterpret_cast<const uint4*>(v + src)[t];
    } else if constexpr (Vec && std::is_same_v<S, float>) {
        const float4 kv = reinterpret_cast<const float4*>(k + src)[t];
        const float4 vv = reinterpret_cast<const float4*>(v + src)[t];
        reinterpret_cast<uint2*>(pk + dst)[t] = make_uint2(attn_h2_u32(__floats2half2_rn(kv.x, kv.y)),
                                                           attn_h2_u32(__floats2half2_rn(kv.z, kv.w)));
        reinterpret_cast<uint2*>(pv + dst)[t] = make_uint2(attn_h2_u32(__floats2half2_rn(vv.x, vv.y)),
                                                           attn_h2_u32(__floats2half2_rn(vv.z, vv.w)));
    } else {
        for (int d = t; d < D; d += B) {
            pk[dst + d] = __float2half_rn(float(k[src + d]));
            pv[dst + d] = __float2half_rn(float(v[src + d]));
        }
    }
}

__device__ __forceinline__ float load_global_quant_elem(const unsigned char* __restrict__ row,
                                                        int d, KvFormat fmt) {
    if (fmt == KvFormat::f16) return __half2float(reinterpret_cast<const __half*>(row)[d]);
    if (fmt == KvFormat::f32) return reinterpret_cast<const float*>(row)[d];
    if (fmt == KvFormat::q8_0) {
        const float s = __half2float(reinterpret_cast<const __half*>(row + D)[d >> 5]);
        return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
    }
    const float s = __half2float(reinterpret_cast<const __half*>(row + (D >> 1))[d >> 5]);
    const uint8_t b = row[d >> 1];
    const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
    return float(q) * s;
}

__global__ __launch_bounds__(B)
void pack_cache_quant_half(const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
                           __half* __restrict__ pk, __half* __restrict__ pv,
                           KvFormat k_fmt, KvFormat v_fmt,
                           uint32_t first, int count, int ld,
                           const int32_t* __restrict__ page_table) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t dst = (size_t(kh) * ld + token) * D;
    if (token >= count) {
        const __half z = __float2half_rn(0.f);
        pk[dst + t] = z; pk[dst + t + B] = z;
        pv[dst + t] = z; pv[dst + t + B] = z;
        return;
    }
    const size_t k_rb = kv_head_row_bytes(k_fmt, D);
    const size_t v_rb = kv_head_row_bytes(v_fmt, D);
    const uint32_t pos = first + uint32_t(token);
    const uint32_t phys = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;
    const size_t idx = size_t(phys) * 2 + kh;
    const unsigned char* kr = k + idx * k_rb;
    const unsigned char* vr = v + idx * v_rb;
    pk[dst + t]     = __float2half_rn(load_global_quant_elem(kr, t, k_fmt));
    pk[dst + t + B] = __float2half_rn(load_global_quant_elem(kr, t + B, k_fmt));
    pv[dst + t]     = __float2half_rn(load_global_quant_elem(vr, t, v_fmt));
    pv[dst + t + B] = __float2half_rn(load_global_quant_elem(vr, t + B, v_fmt));
}

template<bool PackV>
__global__ __launch_bounds__(B)
void pack_cache_quant_f32(const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
                          float* __restrict__ pk, float* __restrict__ pv,
                          KvFormat k_fmt, KvFormat v_fmt,
                          uint32_t first, int ld,
                          const int32_t* __restrict__ page_table) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t dst = (size_t(kh) * ld + token) * D;
    const size_t k_rb = kv_head_row_bytes(k_fmt, D);
    const uint32_t pos = first + uint32_t(token);
    const uint32_t phys = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;
    const size_t idx = size_t(phys) * 2 + kh;
    const unsigned char* kr = k + idx * k_rb;
    pk[dst + t]     = load_global_quant_elem(kr, t, k_fmt);
    pk[dst + t + B] = load_global_quant_elem(kr, t + B, k_fmt);
    if constexpr (PackV) {
        const size_t v_rb = kv_head_row_bytes(v_fmt, D);
        const unsigned char* vr = v + idx * v_rb;
        pv[dst + t]     = load_global_quant_elem(vr, t, v_fmt);
        pv[dst + t + B] = load_global_quant_elem(vr, t + B, v_fmt);
    }
}

// Writes unnormalized FP16 probabilities P = half(exp(s - m_new)) in-place into
// the first half of each row's FP32 scores slice (stride = 2*ld halfs, zero race).
template<bool FirstTile>
__global__ __launch_bounds__(B)
void history_online_softmax_half(float* __restrict__ scores, float* __restrict__ stats,
                                 float* __restrict__ acc, int rows, int rows_pad) {
    constexpr int width = 2048;
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows_pad + r;
    float* __restrict__ s = scores + row * width;
    if (r >= rows) {
        uint2* __restrict__ p4 = reinterpret_cast<uint2*>(s);
        p4[t] = make_uint2(0u, 0u);
        p4[t + B] = make_uint2(0u, 0u);
        return;
    }
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(s);
    __shared__ float scratch[B], maximum, alpha;
    const float4 v0 = s4[t];
    const float4 v1 = s4[t + B];
    float mx = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                     fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
    mx = history_reduce<true>(mx, scratch);
    if (!t) {
        if constexpr (FirstTile) {
            maximum = mx;
            alpha = 0.f;
        } else {
            const float old = stats[2 * row];
            maximum = fmaxf(old, mx);
            alpha = old == -INFINITY ? 0.f : expf(old - maximum);
        }
        stats[2 * row] = maximum;
    }
    __syncthreads();
    const float m = maximum;
    const float4 p0 = make_float4(expf(v0.x - m), expf(v0.y - m), expf(v0.z - m), expf(v0.w - m));
    const float4 p1 = make_float4(expf(v1.x - m), expf(v1.y - m), expf(v1.z - m), expf(v1.w - m));
    // All 256 threads have already loaded all 2048 floats into registers; safe
    // to write 2048 halfs in-place into the first half of this row's slice.
    uint2* __restrict__ p4 = reinterpret_cast<uint2*>(s);
    p4[t] = make_uint2(attn_h2_u32(__floats2half2_rn(p0.x, p0.y)),
                       attn_h2_u32(__floats2half2_rn(p0.z, p0.w)));
    p4[t + B] = make_uint2(attn_h2_u32(__floats2half2_rn(p1.x, p1.y)),
                           attn_h2_u32(__floats2half2_rn(p1.z, p1.w)));
    float den = (p0.x + p0.y) + (p0.z + p0.w) + (p1.x + p1.y) + (p1.z + p1.w);
    den = history_reduce<false>(den, scratch);
    if (!t) stats[2 * row + 1] = FirstTile ? den : (stats[2 * row + 1] * alpha + den);
    if constexpr (!FirstTile) {
        const float a = alpha;
        if (a != 1.f) {
            float* __restrict__ ar = acc + row * D;
            ar[t] *= a;
            ar[t + B] *= a;
        }
    }
}

template<bool FirstTile>
__global__ __launch_bounds__(B)
void softmax_online_rescale_half(float* __restrict__ scores, float* __restrict__ stats,
                                 float* __restrict__ acc, int rows, int rows_pad, int ld, int count,
                                 int count_pad, uint32_t first, uint32_t start) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t row = size_t(kh) * rows_pad + r;
    float* __restrict__ s = scores + row * ld;
    if (r >= rows) {
        if (count_pad <= 2048) {
            __half* __restrict__ ph = reinterpret_cast<__half*>(s);
            const __half z = __float2half_rn(0.f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int j = i * B + t;
                if (j < count_pad) ph[j] = z;
            }
        }
        return;
    }
    const uint64_t end = uint64_t(start) + uint64_t(r >> 3) + 1;
    __shared__ float reduce[B], maximum, alpha;
    if (count_pad <= 2048) {
        float reg[8];
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
            const float val = vis ? s[j] : -INFINITY;
            reg[i] = val;
            mx = fmaxf(mx, val);
        }
        mx = history_reduce<true>(mx, reduce);
        if (!t) {
            if constexpr (FirstTile) {
                maximum = mx;
                alpha = 0.f;
            } else {
                const float old = stats[row * 2];
                maximum = fmaxf(old, mx);
                alpha = old == -INFINITY ? 0.f : expf(old - maximum);
            }
            stats[row * 2] = maximum;
        }
        __syncthreads();
        const float m = maximum;
        float den = 0.f;
        __half* __restrict__ ph = reinterpret_cast<__half*>(s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i * B + t;
            if (j < count_pad) {
                const bool vis = j < count && uint64_t(first) + uint64_t(j) < end;
                const float p = (vis && m != -INFINITY) ? expf(reg[i] - m) : 0.f;
                ph[j] = __float2half_rn(p);
                den += p;
            }
        }
        den = history_reduce<false>(den, reduce);
        if (!t) stats[row * 2 + 1] = FirstTile ? den : (stats[row * 2 + 1] * alpha + den);
    }
    if constexpr (!FirstTile) {
        const float a = alpha;
        if (a != 1.f) {
            float* __restrict__ ar = acc + row * D;
            ar[t] *= a;
            ar[t + B] *= a;
        }
    }
}

struct GlobalLtAlgoEntry {
    hipblasLtMatmulAlgo_t qk_algo{};
    hipblasLtMatmulAlgo_t pv_algo{};
    bool has_qk = false;
    bool has_pv = false;
};
struct GlobalLtAlgoCache {
    std::mutex mu;
    std::map<std::pair<hipblasLtHandle_t, int>, GlobalLtAlgoEntry> entries;
};
GlobalLtAlgoCache& global_lt_algo_cache() {
    static GlobalLtAlgoCache cache;
    return cache;
}
bool discover_global_algo(hipblasLtHandle_t handle, int kind,
                          int M, int N, int K, int lda, int ldb, int ldc,
                          int64_t stride_a, int64_t stride_b, int64_t stride_c,
                          bool require_beta1,
                          const void* ptr_a, const void* ptr_b, void* ptr_c,
                          void* blas_ws, size_t max_ws, hipStream_t stream,
                          hipblasLtMatmulAlgo_t& out_algo) {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    struct Guard {
        hipblasLtMatmulDesc_t& op;
        hipblasLtMatrixLayout_t &la, &lb, &lc;
        hipblasLtMatmulPreference_t& pref;
        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        ~Guard() {
            if (ev0) (void)hipEventDestroy(ev0);
            if (ev1) (void)hipEventDestroy(ev1);
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (lc) (void)hipblasLtMatrixLayoutDestroy(lc);
            if (lb) (void)hipblasLtMatrixLayoutDestroy(lb);
            if (la) (void)hipblasLtMatrixLayoutDestroy(la);
            if (op) (void)hipblasLtMatmulDescDestroy(op);
        }
    } guard{op, la, lb, lc, pref};

    if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS)
        return false;
    const hipblasOperation_t ta = (kind == 0) ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t tb = HIPBLAS_OP_N;
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    const int a_r = (kind == 0) ? K : M, a_c = (kind == 0) ? M : K;
    if (hipblasLtMatrixLayoutCreate(&la, HIP_R_16F, a_r, a_c, lda) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&lb, HIP_R_16F, K, N, ldb) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&lc, HIP_R_32F, M, N, ldc) != HIPBLAS_STATUS_SUCCESS)
        return false;
    const int batch = 2;
    hipblasLtMatrixLayoutSetAttribute(la, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    hipblasLtMatrixLayoutSetAttribute(lb, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    hipblasLtMatrixLayoutSetAttribute(lc, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
    hipblasLtMatrixLayoutSetAttribute(la, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
    hipblasLtMatrixLayoutSetAttribute(lb, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
    hipblasLtMatrixLayoutSetAttribute(lc, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));

    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS)
        return false;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
    hipblasLtMatmulHeuristicResult_t hres[16]{};
    int hcnt = 0;
    if (hipblasLtMatmulAlgoGetHeuristic(handle, op, la, lb, lc, lc, pref, 16, hres, &hcnt) != HIPBLAS_STATUS_SUCCESS || hcnt <= 0)
        return false;

    const float one = 1.f, zero = 0.f;
    std::vector<hipblasLtMatmulAlgo_t> cands;
    cands.reserve(size_t(hcnt));
    for (int i = 0; i < hcnt; ++i) {
        if (hres[i].state != HIPBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
        size_t req0 = 0, req1 = 0;
        if (hipblaslt_ext::matmulIsAlgoSupported(handle, op, &one, la, lb, &zero, lc, lc, hres[i].algo, req0) != HIPBLAS_STATUS_SUCCESS)
            continue;
        if (require_beta1 &&
            hipblaslt_ext::matmulIsAlgoSupported(handle, op, &one, la, lb, &one, lc, lc, hres[i].algo, req1) != HIPBLAS_STATUS_SUCCESS)
            continue;
        if (std::max({hres[i].workspaceSize, req0, req1}) <= max_ws) {
            cands.push_back(hres[i].algo);
        }
    }
    if (cands.empty()) return false;
    if (cands.size() == 1 || !ptr_a || !ptr_b || !ptr_c) {
        out_algo = cands.front();
        return true;
    }
    if (hipEventCreate(&guard.ev0) != hipSuccess || hipEventCreate(&guard.ev1) != hipSuccess) {
        (void)hipGetLastError();
        out_algo = cands.front();
        return true;
    }

    float best_ms = std::numeric_limits<float>::infinity();
    bool found = false;
    for (const auto& cand : cands) {
        // Warmup (both beta=0 and beta=1 when required) + 2 timed trials on preallocated scratch.
        if (hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &zero, ptr_c, lc, ptr_c, lc,
                            &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            continue;
        }
        if (require_beta1 &&
            hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &one, ptr_c, lc, ptr_c, lc,
                            &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            continue;
        }
        if (hipEventRecord(guard.ev0, stream) != hipSuccess) {
            (void)hipGetLastError();
            continue;
        }
        bool ok = true;
        if (require_beta1) {
            if (hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &zero, ptr_c, lc, ptr_c, lc,
                                &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &one, ptr_c, lc, ptr_c, lc,
                                &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
                ok = false;
            }
        } else {
            for (int rep = 0; rep < 2; ++rep) {
                if (hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &zero, ptr_c, lc, ptr_c, lc,
                                    &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
            }
        }
        if (!ok || hipEventRecord(guard.ev1, stream) != hipSuccess ||
            hipEventSynchronize(guard.ev1) != hipSuccess || hipGetLastError() != hipSuccess) {
            (void)hipGetLastError();
            continue;
        }
        float ms = 0.f;
        if (hipEventElapsedTime(&ms, guard.ev0, guard.ev1) != hipSuccess || !(ms >= 0.f)) {
            (void)hipGetLastError();
            continue;
        }
        if (ms < best_ms) {
            best_ms = ms;
            out_algo = cand;
            found = true;
        }
    }
    if (!found) {
        out_algo = cands.front();
        found = true;
    }
    return found;
}
}
struct BlasAttention::Impl {
    BlasAttentionConfig config;
    detail::BlasAttentionLayout layout;
    void* workspace;
    hipStream_t stream;
    int device = -1;
    rocblas_handle handle = nullptr;
    hipblasLtHandle_t lt_handle = nullptr;
    bool owns_lt = false;
    bool local_pv_loaded = false;
    struct LtPlan {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        hipblasLtMatmulAlgo_t algo{};
        size_t ws = 0;
        ~LtPlan() {
            if (op) hipblasLtMatmulDescDestroy(op);
            if (a) hipblasLtMatrixLayoutDestroy(a);
            if (b) hipblasLtMatrixLayoutDestroy(b);
            if (c) hipblasLtMatrixLayoutDestroy(c);
        }
    };
    using LtKey = std::tuple<int, int, int, int, int, int, int>; // kind(0=QK,1=PV), M, N, K, lda, ldb, ldc
    std::map<LtKey, std::unique_ptr<LtPlan>> lt_plans;
    hipblasLtMatmulAlgo_t qk_algo_{}, pv_algo_{};
    bool has_qk_algo_ = false, has_pv_algo_ = false;
    bool global_discovered_ = false;
    bool use_wmma_attn = false;
    detail::LocalPvModule local_pv;
    detail::LocalLtPtr local_lt;
    Impl(const BlasAttentionConfig& c, void* p, hipStream_t s) : config(c), layout(c), workspace(p), stream(s) {}
    ~Impl() {
        lt_plans.clear();
        local_lt.reset();
        if (owns_lt && lt_handle) {
            auto& cache = global_lt_algo_cache();
            {
                std::lock_guard<std::mutex> lock(cache.mu);
                cache.entries.erase({lt_handle, device});
            }
            (void)hipblasLtDestroy(lt_handle);
        }
        if (handle) (void)rocblas_destroy_handle(handle);
    }
    bool load_cached_global_algos() {
        if (!lt_handle) return false;
        auto& cache = global_lt_algo_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.entries.find({lt_handle, device});
        if (it == cache.entries.end()) return false;
        qk_algo_ = it->second.qk_algo;
        pv_algo_ = it->second.pv_algo;
        has_qk_algo_ = it->second.has_qk;
        has_pv_algo_ = it->second.has_pv;
        global_discovered_ = true;
        return true;
    }
    bool resolve_wmma_buffers(int rows_pad, int tile,
                              __half*& pq_h, float*& acc_w, __half*& pk_h, __half*& pv_h,
                              float*& scores_w, float*& stats_w) const {
        const int max_rows_cap = config.max_queries * 8;
        if (rows_pad <= max_rows_cap) {
            pq_h = reinterpret_cast<__half*>(at(layout.q));
            acc_w = at(layout.acc);
            pk_h = reinterpret_cast<__half*>(at(layout.k));
            pv_h = reinterpret_cast<__half*>(at(layout.v));
            scores_w = at(layout.scores);
            stats_w = at(layout.stats);
            return true;
        }
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        size_t off = 0;
        const size_t q_off = off; off += align256(size_t(2) * rows_pad * D * sizeof(__half));
        const size_t a_off = off; off += align256(size_t(2) * rows_pad * D * sizeof(float));
        const size_t k_off = off; off += align256(size_t(2) * tile * D * sizeof(__half));
        const size_t v_off = off; off += align256(size_t(2) * tile * D * sizeof(__half));
        const size_t s_off = off; off += align256(size_t(2) * rows_pad * tile * sizeof(float));
        const size_t st_off = off; off += align256(size_t(2) * rows_pad * 2 * sizeof(float));
        if (off > layout.blas) return false;
        auto* base = static_cast<unsigned char*>(workspace);
        pq_h = reinterpret_cast<__half*>(base + q_off);
        acc_w = reinterpret_cast<float*>(base + a_off);
        pk_h = reinterpret_cast<__half*>(base + k_off);
        pv_h = reinterpret_cast<__half*>(base + v_off);
        scores_w = reinterpret_cast<float*>(base + s_off);
        stats_w = reinterpret_cast<float*>(base + st_off);
        return true;
    }
    void ensure_global_algos_discovered() {
        if (global_discovered_ || !lt_handle) return;
        if (load_cached_global_algos()) return;
        const int probe_count = std::min(2048, config.tile_tokens);
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        auto calc_offsets = [&](int pr, size_t& q_off, size_t& a_off, size_t& k_off,
                                size_t& v_off, size_t& s_off) -> size_t {
            size_t off = 0;
            q_off = off; off += align256(size_t(2) * pr * D * sizeof(__half));
            a_off = off; off += align256(size_t(2) * pr * D * sizeof(float));
            k_off = off; off += align256(size_t(2) * probe_count * D * sizeof(__half));
            v_off = off; off += align256(size_t(2) * probe_count * D * sizeof(__half));
            s_off = off; off += align256(size_t(2) * pr * probe_count * sizeof(float));
            return off;
        };
        int probe_rows = std::min(4096, (config.max_queries * 8 + 15) & ~15);
        size_t q_off = 0, a_off = 0, k_off = 0, v_off = 0, s_off = 0;
        size_t need_bytes = calc_offsets(probe_rows, q_off, a_off, k_off, v_off, s_off);
        if (need_bytes > layout.blas) {
            probe_rows = std::min(4096, (config.max_queries * 8) & ~15);
            if (probe_rows >= 16)
                need_bytes = calc_offsets(probe_rows, q_off, a_off, k_off, v_off, s_off);
        }
        global_discovered_ = true;
        if (probe_rows < 16 || need_bytes > layout.blas) return;
        if (hipMemsetAsync(workspace, 0, need_bytes, stream) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
        auto* base = static_cast<unsigned char*>(workspace);
        void* lt_ws = base + layout.blas;
        const size_t max_ws = config.blas_workspace_bytes;
        has_qk_algo_ = discover_global_algo(
            lt_handle, 0, probe_count, probe_rows, D, D, D, probe_count,
            int64_t(probe_count) * D, int64_t(probe_rows) * D, int64_t(probe_count) * probe_rows,
            /*require_beta1=*/false,
            base + k_off, base + q_off, base + s_off,
            lt_ws, max_ws, stream, qk_algo_);
        has_pv_algo_ = discover_global_algo(
            lt_handle, 1, D, probe_rows, probe_count, D, 2 * probe_count, D,
            int64_t(probe_count) * D, int64_t(probe_rows) * (2 * probe_count), int64_t(probe_rows) * D,
            /*require_beta1=*/true,
            base + v_off, base + s_off, base + a_off,
            lt_ws, max_ws, stream, pv_algo_);
        (void)hipStreamSynchronize(stream);
        if (has_qk_algo_ || has_pv_algo_) {
            auto& cache = global_lt_algo_cache();
            std::lock_guard<std::mutex> lock(cache.mu);
            if (cache.entries.size() >= 64) cache.entries.clear();
            cache.entries[{lt_handle, device}] = GlobalLtAlgoEntry{qk_algo_, pv_algo_, has_qk_algo_, has_pv_algo_};
        }
    }
    void ensure_rocblas() {
        if (handle) return;
        blas_check(rocblas_create_handle(&handle));
        try {
            const size_t rb_bytes = layout.compact_wmma
                ? std::max(config.blas_workspace_bytes, size_t(8ull << 20))
                : config.blas_workspace_bytes;
            void* rb_ws = layout.compact_wmma
                ? static_cast<unsigned char*>(workspace) + (layout.total - rb_bytes)
                : static_cast<unsigned char*>(workspace) + layout.blas;
            blas_check(rocblas_set_workspace(handle, rb_ws, rb_bytes));
            blas_check(rocblas_set_stream(handle, stream));
            blas_check(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
            blas_check(rocblas_set_atomics_mode(handle, rocblas_atomics_not_allowed));
            blas_check(rocblas_set_math_mode(handle, rocblas_default_math));
        } catch (...) {
            (void)rocblas_destroy_handle(handle);
            handle = nullptr;
            throw;
        }
    }
    float* at(size_t offset) const { return reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + offset); }
    LtPlan* get_lt_plan(int kind, int M, int N, int K, int lda, int ldb, int ldc,
                        int64_t stride_a, int64_t stride_b, int64_t stride_c) {
        if (!lt_handle) return nullptr;
        const LtKey key{kind, M, N, K, lda, ldb, ldc};
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) return it->second.get();
        auto p = std::make_unique<LtPlan>();
        if (hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS)
            return lt_plans.emplace(key, nullptr).first->second.get();
        const hipblasOperation_t ta = (kind == 0) ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t tb = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        const int a_r = (kind == 0) ? K : M, a_c = (kind == 0) ? M : K;
        if (hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, a_r, a_c, lda) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, K, N, ldb) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p->c, HIP_R_32F, M, N, ldc) != HIPBLAS_STATUS_SUCCESS)
            return lt_plans.emplace(key, nullptr).first->second.get();
        const int batch = 2;
        hipblasLtMatrixLayoutSetAttribute(p->a, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->b, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->c, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->a, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        hipblasLtMatrixLayoutSetAttribute(p->b, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        hipblasLtMatrixLayoutSetAttribute(p->c, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));

        const size_t max_ws = config.blas_workspace_bytes;
        const float one = 1.f, zero = 0.f;
        const bool require_beta1 = (kind == 1);
        bool picked = false;
        // Fast path: reuse per-handle discovered canonical QK/PV algos with zero heuristic overhead.
        if ((kind == 0 && has_qk_algo_) || (kind == 1 && has_pv_algo_)) {
            auto cand = (kind == 0) ? qk_algo_ : pv_algo_;
            size_t req0 = 0, req1 = 0;
            if (hipblaslt_ext::matmulIsAlgoSupported(lt_handle, p->op, &one, p->a, p->b, &zero, p->c, p->c, cand, req0) == HIPBLAS_STATUS_SUCCESS &&
                (!require_beta1 || hipblaslt_ext::matmulIsAlgoSupported(lt_handle, p->op, &one, p->a, p->b, &one, p->c, p->c, cand, req1) == HIPBLAS_STATUS_SUCCESS) &&
                std::max(req0, req1) <= max_ws) {
                p->algo = cand;
                p->ws = std::max(req0, req1);
                picked = true;
            }
        }
        if (!picked) {
            hipblasLtMatmulPreference_t pref = nullptr;
            if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
                hipblasLtMatmulHeuristicResult_t hres[16]{};
                int hcnt = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(lt_handle, p->op, p->a, p->b, p->c, p->c, pref, 16, hres, &hcnt) == HIPBLAS_STATUS_SUCCESS) {
                    for (int i = 0; i < hcnt; ++i) {
                        if (hres[i].state != HIPBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
                        size_t req0 = 0, req1 = 0;
                        if (hipblaslt_ext::matmulIsAlgoSupported(lt_handle, p->op, &one, p->a, p->b, &zero, p->c, p->c, hres[i].algo, req0) == HIPBLAS_STATUS_SUCCESS &&
                            (!require_beta1 || hipblaslt_ext::matmulIsAlgoSupported(lt_handle, p->op, &one, p->a, p->b, &one, p->c, p->c, hres[i].algo, req1) == HIPBLAS_STATUS_SUCCESS) &&
                            std::max({hres[i].workspaceSize, req0, req1}) <= max_ws) {
                            p->algo = hres[i].algo;
                            p->ws = std::max({hres[i].workspaceSize, req0, req1});
                            picked = true;
                            break;
                        }
                    }
                }
                hipblasLtMatmulPreferenceDestroy(pref);
            }
        }
        if (!picked) p.reset();
        return lt_plans.emplace(key, std::move(p)).first->second.get();
    }
    template<class S> void run(const float* q, const S* k, const S* v, float* out, const PrefillAttention& a,
                               const int32_t* page_table = nullptr) {
        if(config.include_local && a.window){
            BlasLocalAttentionConfig lc{config.enabled,config.max_queries,config.blas_workspace_bytes,true,true,config.online_softmax};
            void* lt_ws = static_cast<unsigned char*>(workspace) + layout.blas;
            const bool can_local_wmma = std::is_same_v<S, __half> && config.online_softmax &&
                                        local_lt && detail::local_wmma_layout_enabled();
            if (!can_local_wmma) {
                ensure_rocblas();
                if (!local_pv_loaded && config.max_queries == 512) {
                    local_pv.load_supported();
                    local_pv_loaded = true;
                }
            }
            detail::blas_local_attention(handle,lc,
                workspace,layout.blas,stream,q,k,v,out,a,local_pv.function(),local_pv.qk(),
                local_lt.get(), lt_ws, config.blas_workspace_bytes);
            return;
        }
        BlasAttention::validate(a, config);
        const size_t qb = size_t(a.N) * 16 * D * sizeof(float);
        const size_t kb = size_t(a.capacity) * 2 * D * sizeof(S);
        const Range ranges[] = {range(q, qb, alignof(float)), range(k, kb, alignof(S)),
            range(v, kb, alignof(S)), range(out, qb, alignof(float)), range(workspace, layout.total, 256)};
        disjoint(ranges, 5);
        int current; hip_check(hipGetDevice(&current));
        if (current != device) throw std::invalid_argument("BlasAttention execution device changed");
        hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
        if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("BlasAttention capture unsupported");
        const int rows = a.N * 8, tile = config.tile_tokens;
        float *pq = at(layout.q), *acc = at(layout.acc), *pk = at(layout.k), *pv = at(layout.v);
        float *scores = at(layout.scores), *stats = at(layout.stats);
        const bool q_vec4 = (reinterpret_cast<uintptr_t>(q) & 15) == 0;
        const bool kv_vec = (reinterpret_cast<uintptr_t>(k) & 15) == 0 && (reinterpret_cast<uintptr_t>(v) & 15) == 0;
        const bool out_vec4 = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
        const float one = 1, zero = 0;
        const bool single_tile = a.kv_end <= uint32_t(tile);
        // FP16 WMMA Global Attention (online_softmax fast path only): ~3-5x faster
        // QK and PV via hipBLASLt F16xF16->F32 with FP32 online softmax & acc.
        // Padded rows_pad handles all a.N >= 1 (including N < 64 and odd tail chunks)
        // without falling back to rocBLAS.
        if (use_wmma_attn && config.online_softmax && a.N >= 1 && tile <= 2048) {
            const int rows_pad = (rows + 15) & ~15;
            __half *pq_h = nullptr, *pk_h = nullptr, *pv_h = nullptr;
            float *acc_w = nullptr, *scores_w = nullptr, *stats_w = nullptr;
            if (resolve_wmma_buffers(rows_pad, tile, pq_h, acc_w, pk_h, pv_h, scores_w, stats_w)) {
                if (!global_discovered_) ensure_global_algos_discovered();
                void* lt_ws = static_cast<unsigned char*>(workspace) + layout.blas;
                if (q_vec4) pack_query_half<true><<<dim3(rows_pad, 2), 128, 0, stream>>>(q, pq_h, stats_w, rows, rows_pad);
                else pack_query_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(q, pq_h, stats_w, rows, rows_pad);
                hip_check(hipGetLastError());
                bool all_ok = true;
                for (uint64_t first = 0; first < a.kv_end; first += tile) {
                    const int count = int(std::min<uint64_t>(tile, uint64_t(a.kv_end) - first));
                    const int count_pad = (count + 15) & ~15;
                    const int ld = tile;
                    const bool is_first = (first == 0);
                    auto* qk_plan = get_lt_plan(0, count_pad, rows_pad, D, D, D, ld,
                                                int64_t(ld) * D, int64_t(rows_pad) * D, int64_t(ld) * rows_pad);
                    auto* pv_plan = get_lt_plan(1, D, rows_pad, count_pad, D, 2 * ld, D,
                                                int64_t(ld) * D, int64_t(rows_pad) * (2 * ld), int64_t(rows_pad) * D);
                    if (!qk_plan || !pv_plan ||
                        qk_plan->ws > config.blas_workspace_bytes || pv_plan->ws > config.blas_workspace_bytes) {
                        all_ok = false;
                        break;
                    }
                    if (kv_vec) {
                        constexpr int pt = std::is_same_v<S, __half> ? 64 : 128;
                        pack_cache_half<S, true><<<dim3(count_pad, 2), pt, 0, stream>>>(k, v, pk_h, pv_h, uint32_t(first), count, ld, page_table);
                    } else {
                        pack_cache_half<S, false><<<dim3(count_pad, 2), B, 0, stream>>>(k, v, pk_h, pv_h, uint32_t(first), count, ld, page_table);
                    }
                    hip_check(hipGetLastError());
                    if (hipblasLtMatmul(lt_handle, qk_plan->op, &one, pk_h, qk_plan->a, pq_h, qk_plan->b,
                                        &zero, scores_w, qk_plan->c, scores_w, qk_plan->c, &qk_plan->algo,
                                        lt_ws, config.blas_workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasAttention hipBLASLt QK failed");
                    const bool full_hist = (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1);
                    if (is_first) {
                        if (full_hist) history_online_softmax_half<true><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad);
                        else softmax_online_rescale_half<true><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad, ld, count, count_pad, uint32_t(first), a.start_position);
                    } else {
                        if (full_hist) history_online_softmax_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad);
                        else softmax_online_rescale_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad, ld, count, count_pad, uint32_t(first), a.start_position);
                    }
                    hip_check(hipGetLastError());
                    const float beta = is_first ? zero : one;
                    if (hipblasLtMatmul(lt_handle, pv_plan->op, &one, pv_h, pv_plan->a, scores_w, pv_plan->b,
                                        &beta, acc_w, pv_plan->c, acc_w, pv_plan->c, &pv_plan->algo,
                                        lt_ws, config.blas_workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasAttention hipBLASLt PV failed");
                }
                if (all_ok) {
                    if (out_vec4) unpack_div<true><<<dim3(rows, 2), 128, 0, stream>>>(acc_w, stats_w, out, rows_pad);
                    else unpack_div<false><<<dim3(rows, 2), B, 0, stream>>>(acc_w, stats_w, out, rows_pad);
                    hip_check(hipGetLastError());
                    return;
                }
            }
        }
        ensure_rocblas();
        if (layout.compact_wmma) {
            auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
            const size_t actual_rows = size_t(a.N) * 16;
            size_t off = 0;
            pq = at(off); off += align256(actual_rows * D * sizeof(float));
            acc = at(off); off += align256(actual_rows * D * sizeof(float));
            pk = at(off); off += align256(2 * size_t(tile) * D * sizeof(float));
            pv = at(off); off += align256(2 * size_t(tile) * D * sizeof(float));
            scores = at(off); off += align256(actual_rows * size_t(tile) * sizeof(float));
            stats = at(off); off += align256(actual_rows * 2 * sizeof(float));
            const size_t rb_bytes = std::max(config.blas_workspace_bytes, size_t(8ull << 20));
            if (off > layout.total - rb_bytes)
                throw std::runtime_error("BlasAttention FP32 fallback exceeds compact WMMA workspace");
        }
        if (q_vec4) pack_query<true><<<dim3(rows, 2), 128, 0, stream>>>(q, pq, stats, rows);
        else pack_query<false><<<dim3(rows, 2), B, 0, stream>>>(q, pq, stats, rows);
        hip_check(hipGetLastError());
        const uint64_t last_first = single_tile ? 0ull : ((uint64_t(a.kv_end) - 1) / uint64_t(tile)) * uint64_t(tile);
        auto launch_pack = [&](uint32_t first, int count, int ld, bool pack_v) {
            if (kv_vec) {
                constexpr int pack_threads = std::is_same_v<S, __half> ? 64 : 128;
                if (pack_v) pack_cache<S, true, true><<<dim3(count, 2), pack_threads, 0, stream>>>(k, v, pk, pv, first, ld, page_table);
                else pack_cache<S, true, false><<<dim3(count, 2), pack_threads, 0, stream>>>(k, v, pk, pv, first, ld, page_table);
            } else {
                if (pack_v) pack_cache<S, false, true><<<dim3(count, 2), B, 0, stream>>>(k, v, pk, pv, first, ld, page_table);
                else pack_cache<S, false, false><<<dim3(count, 2), B, 0, stream>>>(k, v, pk, pv, first, ld, page_table);
            }
            hip_check(hipGetLastError());
        };
        if (config.online_softmax && !single_tile) {
            for (uint64_t first = 0; first < a.kv_end; first += tile) {
                const int count = int(std::min<uint64_t>(tile, uint64_t(a.kv_end) - first));
                const int ld = tile;
                const bool is_first = (first == 0);
                launch_pack(uint32_t(first), count, ld, true);
                blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
                    count, rows, D, &one, pk, D, rocblas_stride(ld) * D, pq, D, rocblas_stride(rows) * D,
                    &zero, scores, ld, rocblas_stride(ld) * rows, 2));
                const bool full_hist = (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1);
                if (is_first) {
                    if (full_hist) history_online_softmax<true><<<2 * rows, B, 0, stream>>>(scores, stats, acc);
                    else softmax_online_rescale<true><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, acc, rows, ld, count, uint32_t(first), a.start_position);
                } else {
                    if (full_hist) history_online_softmax<false><<<2 * rows, B, 0, stream>>>(scores, stats, acc);
                    else softmax_online_rescale<false><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, acc, rows, ld, count, uint32_t(first), a.start_position);
                }
                hip_check(hipGetLastError());
                const float beta = is_first ? zero : one;
                blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
                    D, rows, count, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                    &beta, acc, D, rocblas_stride(rows) * D, 2));
            }
            if (out_vec4) unpack_div<true><<<dim3(rows, 2), 128, 0, stream>>>(acc, stats, out, rows);
            else unpack_div<false><<<dim3(rows, 2), B, 0, stream>>>(acc, stats, out, rows);
            hip_check(hipGetLastError());
            return;
        }
        // Pass 1: obtain finalized global row statistics over the visible prefix.
        // For single-tile (kv_end <= tile), this is the only pass. For multi-tile,
        // non-final tiles pack K only and accumulate stats; the final tile packs
        // K+V, finalizes stats, normalizes its scores in-place, and writes acc
        // via PV GEMM (beta=0) so its QK GEMM is never recomputed in Pass 2.
        for (uint64_t first = 0; first < a.kv_end; first += tile) {
            const int count = int(std::min<uint64_t>(tile, uint64_t(a.kv_end) - first));
            // Keep the original leading dimension so rocBLAS solution selection
            // (and therefore FP32 accumulation order) is unchanged.
            const int ld = tile;
            const bool is_last = (first == last_first);
            launch_pack(uint32_t(first), count, ld, is_last);
            // Column major: K^T[count,D] * Q[D,N*8], batch_count=2.
            blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
                count, rows, D, &one, pk, D, rocblas_stride(ld) * D, pq, D, rocblas_stride(rows) * D,
                &zero, scores, ld, rocblas_stride(ld) * rows, 2));
            if (is_last) {
                if (single_tile)
                    softmax_finish_normalize<true><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, rows, ld, count, uint32_t(first), a.start_position);
                else
                    softmax_finish_normalize<false><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, rows, ld, count, uint32_t(first), a.start_position);
                hip_check(hipGetLastError());
                // V[D,count] * P_norm[count,N*8]; first PV write uses beta=0.
                blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
                    D, rows, count, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                    &zero, acc, D, rocblas_stride(rows) * D, 2));
            } else {
                if (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1)
                    history_stats_only<<<2 * rows, B, 0, stream>>>(scores, stats);
                else
                    softmax_stats_only<<<dim3(rows, 2), B, 0, stream>>>(scores, stats, rows, ld, count, uint32_t(first), a.start_position);
                hip_check(hipGetLastError());
            }
        }
        // Pass 2 (multi-tile only): recompute normalized FP32 probabilities for
        // tiles 0..T-2 using finalized global stats and accumulate V * P_norm.
        if (!single_tile) {
            for (uint64_t first = 0; first < last_first; first += tile) {
                const int count = tile;
                const int ld = tile;
                launch_pack(uint32_t(first), count, ld, true);
                blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
                    count, rows, D, &one, pk, D, rocblas_stride(ld) * D, pq, D, rocblas_stride(rows) * D,
                    &zero, scores, ld, rocblas_stride(ld) * rows, 2));
                if (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1)
                    history_normalize_pass2<<<2 * rows, B, 0, stream>>>(scores, stats);
                else
                    softmax_normalize_pass2<<<dim3(rows, 2), B, 0, stream>>>(scores, stats, rows, ld, count, uint32_t(first), a.start_position);
                hip_check(hipGetLastError());
                blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
                    D, rows, count, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                    &one, acc, D, rocblas_stride(rows) * D, 2));
            }
        }
        if (out_vec4) unpack<true><<<dim3(rows, 2), 128, 0, stream>>>(acc, out, rows);
        else unpack<false><<<dim3(rows, 2), B, 0, stream>>>(acc, out, rows);
        hip_check(hipGetLastError());
    }
    void run_quant(const float* q, const void* k, const void* v,
                   KvFormat k_fmt, KvFormat v_fmt, float* out, const PrefillAttention& a,
                   const int32_t* page_table = nullptr) {
        if (k_fmt == KvFormat::f16 && v_fmt == KvFormat::f16) {
            run(q, static_cast<const __half*>(k), static_cast<const __half*>(v), out, a, page_table);
            return;
        }
        if (k_fmt == KvFormat::f32 && v_fmt == KvFormat::f32) {
            run(q, static_cast<const float*>(k), static_cast<const float*>(v), out, a, page_table);
            return;
        }
        if (config.include_local && a.window) {
            BlasLocalAttentionConfig lc{config.enabled, config.max_queries, config.blas_workspace_bytes, false, false, config.online_softmax};
            void* lt_ws = static_cast<unsigned char*>(workspace) + layout.blas;
            const bool can_local_wmma = config.online_softmax && local_lt && detail::local_wmma_layout_enabled();
            if (!can_local_wmma) ensure_rocblas();
            detail::blas_local_attention_quant(handle, lc, workspace, layout.blas, stream, q,
                k, v, k_fmt, v_fmt, out, a, local_lt.get(), lt_ws, config.blas_workspace_bytes);
            return;
        }
        BlasAttention::validate(a, config);
        const size_t qb = size_t(a.N) * 16 * D * sizeof(float);
        const size_t kb = size_t(a.capacity) * 2 * kv_head_row_bytes(k_fmt, D);
        const size_t vb = size_t(a.capacity) * 2 * kv_head_row_bytes(v_fmt, D);
        const Range ranges[] = {range(q, qb, alignof(float)), range(k, kb, 1),
            range(v, vb, 1), range(out, qb, alignof(float)), range(workspace, layout.total, 256)};
        disjoint(ranges, 5);
        int current; hip_check(hipGetDevice(&current));
        if (current != device) throw std::invalid_argument("BlasAttention execution device changed");
        hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
        if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("BlasAttention capture unsupported");
        const int rows = a.N * 8, tile = config.tile_tokens;
        float *pq = at(layout.q), *acc = at(layout.acc), *pk = at(layout.k), *pv = at(layout.v);
        float *scores = at(layout.scores), *stats = at(layout.stats);
        const bool q_vec4 = (reinterpret_cast<uintptr_t>(q) & 15) == 0;
        const bool out_vec4 = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
        const float one = 1, zero = 0;
        const auto* kb_ptr = static_cast<const unsigned char*>(k);
        const auto* vb_ptr = static_cast<const unsigned char*>(v);
        const bool single_tile = a.kv_end <= uint32_t(tile);

        if (use_wmma_attn && config.online_softmax && a.N >= 1 && tile <= 2048) {
            const int rows_pad = (rows + 15) & ~15;
            __half *pq_h = nullptr, *pk_h = nullptr, *pv_h = nullptr;
            float *acc_w = nullptr, *scores_w = nullptr, *stats_w = nullptr;
            if (resolve_wmma_buffers(rows_pad, tile, pq_h, acc_w, pk_h, pv_h, scores_w, stats_w)) {
                if (!global_discovered_) ensure_global_algos_discovered();
                void* lt_ws = static_cast<unsigned char*>(workspace) + layout.blas;
                if (q_vec4) pack_query_half<true><<<dim3(rows_pad, 2), 128, 0, stream>>>(q, pq_h, stats_w, rows, rows_pad);
                else pack_query_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(q, pq_h, stats_w, rows, rows_pad);
                hip_check(hipGetLastError());
                bool all_ok = true;
                for (uint64_t first = 0; first < a.kv_end; first += tile) {
                    const int count = int(std::min<uint64_t>(tile, uint64_t(a.kv_end) - first));
                    const int count_pad = (count + 15) & ~15;
                    const int ld = tile;
                    const bool is_first = (first == 0);
                    auto* qk_plan = get_lt_plan(0, count_pad, rows_pad, D, D, D, ld,
                                                int64_t(ld) * D, int64_t(rows_pad) * D, int64_t(ld) * rows_pad);
                    auto* pv_plan = get_lt_plan(1, D, rows_pad, count_pad, D, 2 * ld, D,
                                                int64_t(ld) * D, int64_t(rows_pad) * (2 * ld), int64_t(rows_pad) * D);
                    if (!qk_plan || !pv_plan ||
                        qk_plan->ws > config.blas_workspace_bytes || pv_plan->ws > config.blas_workspace_bytes) {
                        all_ok = false;
                        break;
                    }
                    pack_cache_quant_half<<<dim3(count_pad, 2), B, 0, stream>>>(
                        kb_ptr, vb_ptr, pk_h, pv_h, k_fmt, v_fmt, uint32_t(first), count, ld, page_table);
                    hip_check(hipGetLastError());
                    if (hipblasLtMatmul(lt_handle, qk_plan->op, &one, pk_h, qk_plan->a, pq_h, qk_plan->b,
                                        &zero, scores_w, qk_plan->c, scores_w, qk_plan->c, &qk_plan->algo,
                                        lt_ws, config.blas_workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasAttention hipBLASLt quant QK failed");
                    const bool full_hist = (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1);
                    if (is_first) {
                        if (full_hist) history_online_softmax_half<true><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad);
                        else softmax_online_rescale_half<true><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad, ld, count, count_pad, uint32_t(first), a.start_position);
                    } else {
                        if (full_hist) history_online_softmax_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad);
                        else softmax_online_rescale_half<false><<<dim3(rows_pad, 2), B, 0, stream>>>(scores_w, stats_w, acc_w, rows, rows_pad, ld, count, count_pad, uint32_t(first), a.start_position);
                    }
                    hip_check(hipGetLastError());
                    const float beta = is_first ? zero : one;
                    if (hipblasLtMatmul(lt_handle, pv_plan->op, &one, pv_h, pv_plan->a, scores_w, pv_plan->b,
                                        &beta, acc_w, pv_plan->c, acc_w, pv_plan->c, &pv_plan->algo,
                                        lt_ws, config.blas_workspace_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasAttention hipBLASLt quant PV failed");
                }
                if (all_ok) {
                    if (out_vec4) unpack_div<true><<<dim3(rows, 2), 128, 0, stream>>>(acc_w, stats_w, out, rows_pad);
                    else unpack_div<false><<<dim3(rows, 2), B, 0, stream>>>(acc_w, stats_w, out, rows_pad);
                    hip_check(hipGetLastError());
                    return;
                }
            }
        }
        ensure_rocblas();
        if (layout.compact_wmma) {
            auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
            const size_t actual_rows = size_t(a.N) * 16;
            size_t off = 0;
            pq = at(off); off += align256(actual_rows * D * sizeof(float));
            acc = at(off); off += align256(actual_rows * D * sizeof(float));
            pk = at(off); off += align256(2 * size_t(tile) * D * sizeof(float));
            pv = at(off); off += align256(2 * size_t(tile) * D * sizeof(float));
            scores = at(off); off += align256(actual_rows * size_t(tile) * sizeof(float));
            stats = at(off); off += align256(actual_rows * 2 * sizeof(float));
            const size_t rb_bytes = std::max(config.blas_workspace_bytes, size_t(8ull << 20));
            if (off > layout.total - rb_bytes)
                throw std::runtime_error("BlasAttention FP32 quant fallback exceeds compact WMMA workspace");
        }
        if (q_vec4) pack_query<true><<<dim3(rows, 2), 128, 0, stream>>>(q, pq, stats, rows);
        else pack_query<false><<<dim3(rows, 2), B, 0, stream>>>(q, pq, stats, rows);
        hip_check(hipGetLastError());
        for (uint64_t first = 0; first < a.kv_end; first += tile) {
            const int count = int(std::min<uint64_t>(tile, uint64_t(a.kv_end) - first));
            const int ld = tile;
            const bool is_first = (first == 0);
            pack_cache_quant_f32<true><<<dim3(count, 2), B, 0, stream>>>(
                kb_ptr, vb_ptr, pk, pv, k_fmt, v_fmt, uint32_t(first), ld, page_table);
            hip_check(hipGetLastError());
            blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
                count, rows, D, &one, pk, D, rocblas_stride(ld) * D, pq, D, rocblas_stride(rows) * D,
                &zero, scores, ld, rocblas_stride(ld) * rows, 2));
            const bool full_hist = (tile == 2048 && count == tile && first + uint64_t(count) <= uint64_t(a.start_position) + 1);
            if (single_tile) {
                softmax_finish_normalize<true><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, rows, ld, count, uint32_t(first), a.start_position);
            } else if (is_first) {
                if (full_hist) history_online_softmax<true><<<2 * rows, B, 0, stream>>>(scores, stats, acc);
                else softmax_online_rescale<true><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, acc, rows, ld, count, uint32_t(first), a.start_position);
            } else {
                if (full_hist) history_online_softmax<false><<<2 * rows, B, 0, stream>>>(scores, stats, acc);
                else softmax_online_rescale<false><<<dim3(rows, 2), B, 0, stream>>>(scores, stats, acc, rows, ld, count, uint32_t(first), a.start_position);
            }
            hip_check(hipGetLastError());
            const float beta = (single_tile || is_first) ? zero : one;
            blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
                D, rows, count, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                &beta, acc, D, rocblas_stride(rows) * D, 2));
        }
        if (single_tile) {
            if (out_vec4) unpack<true><<<dim3(rows, 2), 128, 0, stream>>>(acc, out, rows);
            else unpack<false><<<dim3(rows, 2), B, 0, stream>>>(acc, out, rows);
        } else {
            if (out_vec4) unpack_div<true><<<dim3(rows, 2), 128, 0, stream>>>(acc, stats, out, rows);
            else unpack_div<false><<<dim3(rows, 2), B, 0, stream>>>(acc, stats, out, rows);
        }
        hip_check(hipGetLastError());
    }
};
BlasAttention::BlasAttention(const BlasAttentionConfig& c, void* ws, size_t bytes,
                             hipStream_t stream, void* shared_lt_handle, bool skip_warmup) {
    const size_t need = workspace_bytes(c);
    if (!c.enabled || bytes < need) throw std::invalid_argument("BlasAttention disabled or insufficient workspace");
    (void)range(ws, need, 256);
    auto p = std::make_unique<Impl>(c, ws, stream);
    hip_check(hipGetDevice(&p->device));
    hipDeviceProp_t prop{}; hip_check(hipGetDeviceProperties(&prop, p->device));
    if (prop.warpSize != 32)
        throw std::invalid_argument("BlasAttention requires wave32");
    hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) throw std::invalid_argument("BlasAttention construction during capture");
    if (c.online_softmax) {
        const char* wmma_env = std::getenv("G4_GLOBAL_ATTN_WMMA");
        const bool allow_wmma = !(wmma_env && wmma_env[0] == '0' && wmma_env[1] == '\0');
        if (allow_wmma) {
            if (shared_lt_handle) {
                p->lt_handle = static_cast<hipblasLtHandle_t>(shared_lt_handle);
                p->owns_lt = false;
            } else if (hipblasLtCreate(&p->lt_handle) == HIPBLAS_STATUS_SUCCESS) {
                p->owns_lt = true;
            }
            if (p->lt_handle) {
                p->use_wmma_attn = true;
                p->load_cached_global_algos();
                if (c.include_local) p->local_lt = detail::create_local_lt(c.blas_workspace_bytes, p->lt_handle);
            }
        }
    }
    if (!p->use_wmma_attn) {
        p->ensure_rocblas();
    } else if (!skip_warmup && c.tile_tokens <= 2048) {
        p->ensure_global_algos_discovered();
    }
    if (c.include_local && c.max_queries == 512) {
        if (!p->use_wmma_attn || !p->local_lt || !detail::local_wmma_layout_enabled()) {
            p->local_pv.load_supported();
            p->local_pv_loaded = true;
        }
        // Eagerly load Tensile / hipBLASLt attention code objects on the preallocated
        // workspace during model init to eliminate the cold-start stall.
        if (!skip_warmup) {
            hip_check(hipMemsetAsync(ws, 0, p->layout.blas, stream));
            const int rows = 512 * 8, ld = c.tile_tokens;
            const float one = 1.f, zero = 0.f;
            float *pq = p->at(p->layout.q), *acc = p->at(p->layout.acc);
            float *pk = p->at(p->layout.k), *pv = p->at(p->layout.v), *scores = p->at(p->layout.scores);
            if (p->use_wmma_attn) {
                void* lt_ws = static_cast<unsigned char*>(ws) + p->layout.blas;
                for (int cnt : {512, 1024, 1536, ld}) {
                    if (cnt > ld) continue;
                    auto* qk_p = p->get_lt_plan(0, cnt, rows, D, D, D, ld,
                                                int64_t(ld) * D, int64_t(rows) * D, int64_t(ld) * rows);
                    auto* pv_p = p->get_lt_plan(1, D, rows, cnt, D, 2 * ld, D,
                                                int64_t(ld) * D, int64_t(rows) * (2 * ld), int64_t(rows) * D);
                    if (qk_p) (void)hipblasLtMatmul(p->lt_handle, qk_p->op, &one, pk, qk_p->a, pq, qk_p->b,
                                                    &zero, scores, qk_p->c, scores, qk_p->c, &qk_p->algo,
                                                    lt_ws, c.blas_workspace_bytes, stream);
                    if (pv_p) {
                        (void)hipblasLtMatmul(p->lt_handle, pv_p->op, &one, pv, pv_p->a, scores, pv_p->b,
                                              &zero, acc, pv_p->c, acc, pv_p->c, &pv_p->algo,
                                              lt_ws, c.blas_workspace_bytes, stream);
                        (void)hipblasLtMatmul(p->lt_handle, pv_p->op, &one, pv, pv_p->a, scores, pv_p->b,
                                              &one, acc, pv_p->c, acc, pv_p->c, &pv_p->algo,
                                              lt_ws, c.blas_workspace_bytes, stream);
                    }
                }
                if (p->local_lt)
                    detail::warmup_local_lt(p->local_lt.get(), ws, p->layout.blas, lt_ws, c.blas_workspace_bytes, stream);
            } else {
                for (int cnt : {512, ld}) {
                    if (cnt > ld) continue;
                    blas_check(rocblas_sgemm_strided_batched(p->handle, rocblas_operation_transpose, rocblas_operation_none,
                        cnt, rows, D, &one, pk, D, rocblas_stride(ld) * D, pq, D, rocblas_stride(rows) * D,
                        &zero, scores, ld, rocblas_stride(ld) * rows, 2));
                    blas_check(rocblas_sgemm_strided_batched(p->handle, rocblas_operation_none, rocblas_operation_none,
                        D, rows, cnt, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                        &zero, acc, D, rocblas_stride(rows) * D, 2));
                    blas_check(rocblas_sgemm_strided_batched(p->handle, rocblas_operation_none, rocblas_operation_none,
                        D, rows, cnt, &one, pv, D, rocblas_stride(ld) * D, scores, ld, rocblas_stride(ld) * rows,
                        &one, acc, D, rocblas_stride(rows) * D, 2));
                }
            }
            hip_check(hipStreamSynchronize(stream));
        }
    }
    impl_ = std::move(p);
}
BlasAttention::~BlasAttention() = default;
void BlasAttention::enqueue(const float* q, const __half* k, const __half* v, float* out, const PrefillAttention& a, const int32_t* page_table) {
    impl_->run(q, k, v, out, a, page_table);
}
void BlasAttention::enqueue(const float* q, const float* k, const float* v, float* out, const PrefillAttention& a, const int32_t* page_table) {
    impl_->run(q, k, v, out, a, page_table);
}
void BlasAttention::enqueue_quant(const float* q, const void* k, const void* v,
                                  KvFormat k_fmt, KvFormat v_fmt, float* out,
                                  const PrefillAttention& a, const int32_t* page_table) {
    impl_->run_quant(q, k, v, k_fmt, v_fmt, out, a, page_table);
}
bool BlasAttention::local_wmma_ready() const noexcept {
    return impl_ && impl_->config.online_softmax && impl_->config.include_local &&
           impl_->use_wmma_attn && detail::local_wmma_layout_enabled() &&
           detail::local_lt_ready(impl_->local_lt.get());
}
} // namespace g4::gpu
