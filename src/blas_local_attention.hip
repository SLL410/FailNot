#include "g4/blas_local_attention.hpp"
#include "blas_local_pv.hpp"
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <algorithm>
#include <cstdlib>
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

// Original project code adapted from the local global-attention candidate:
// src/blas_attention.hip SHA256 3db03ae81c77353ec632c178b0dfe3ebb4cea704b8f472098771ae999662676e.
// The specialized D256 PV module and its MIT license are in blas_local_pv/.
namespace g4::gpu {
namespace {
constexpr int D = 256, H = 16, KH = 8, G = 2, B = 256, W = 1024;
#include "blas_local_pv_tail.hpp"
void hip_check(hipError_t s) {
    if (s != hipSuccess) throw std::runtime_error(std::string("BlasLocalAttention HIP: ") + hipGetErrorString(s));
}
void blas_check(rocblas_status s) {
    if (s != rocblas_status_success)
        throw std::runtime_error("BlasLocalAttention rocBLAS status=" + std::to_string(int(s)));
}
void require(bool ok) {
    if (!ok) throw std::invalid_argument("BlasLocalAttention invalid argument");
}
uint32_t first_token(const PrefillAttention& a) {
    return a.start_position >= W ? a.start_position - (W - 1) : 0;
}
struct Range { uintptr_t first, last; };
Range range(const void* p, size_t bytes, size_t alignment) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(p);
    require(p && first % alignment == 0 && bytes <= UINTPTR_MAX - first);
    return {first, first + bytes};
}
void disjoint(const Range* r, int n) {
    for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j)
        require(r[i].first >= r[j].last || r[j].first >= r[i].last);
}

union LocalHalf8Pack {
    uint4 u;
    __half2 h[4];
};

template<bool Qk = false, bool Vec4 = false>
__global__ __launch_bounds__(Vec4 ? 64 : 256)
void pack_query(const float* __restrict__ input, float* __restrict__ q, int rows) {
    const int kh = blockIdx.y, t = threadIdx.x;
    if constexpr (Vec4) {
        const int r0 = blockIdx.x * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u;
            if (r < rows) {
                const int packed_row = Qk ? (r & ~255) + ((r & 128) >> 1) + ((r & 64) << 1) + (r & 63) : r;
                const size_t dst = (size_t(kh) * rows + packed_row) * D;
                const size_t src = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
                reinterpret_cast<float4*>(q + dst)[t] = reinterpret_cast<const float4*>(input + src)[t];
            }
        }
    } else {
        const int r = blockIdx.x;
        // QK pairs 64-row subtiles whose rocBLAS feature rotations agree.
        const int packed_row = Qk ? (r & ~255) + ((r & 128) >> 1) + ((r & 64) << 1) + (r & 63) : r;
        const size_t dst = (size_t(kh) * rows + packed_row) * D;
        const size_t src = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
        q[dst + t] = input[src + t];
    }
}

template<class S, bool Vec>
__global__ __launch_bounds__(Vec ? (std::is_same_v<S, __half> ? 32 : 64) : 256)
void gather(const S* __restrict__ k, const S* __restrict__ v,
            float* __restrict__ pk, float* __restrict__ pv,
            uint32_t first_slot, int count, uint32_t capacity, bool ring) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    uint32_t slot = first_slot + uint32_t(token);
    if (ring && slot >= capacity) slot -= capacity;
    const size_t src = (size_t(slot) * KH + kh) * D;
    const size_t dst = (size_t(kh) * count + token) * D;
    if constexpr (Vec && std::is_same_v<S, __half>) {
        LocalHalf8Pack kp, vp;
        kp.u = reinterpret_cast<const uint4*>(k + src)[t];
        vp.u = reinterpret_cast<const uint4*>(v + src)[t];
        const float2 k0 = __half22float2(kp.h[0]), k1 = __half22float2(kp.h[1]);
        const float2 k2 = __half22float2(kp.h[2]), k3 = __half22float2(kp.h[3]);
        const float2 v0 = __half22float2(vp.h[0]), v1 = __half22float2(vp.h[1]);
        const float2 v2 = __half22float2(vp.h[2]), v3 = __half22float2(vp.h[3]);
        float4* __restrict__ dk = reinterpret_cast<float4*>(pk + dst);
        float4* __restrict__ dv = reinterpret_cast<float4*>(pv + dst);
        dk[t * 2] = make_float4(k0.x, k0.y, k1.x, k1.y);
        dk[t * 2 + 1] = make_float4(k2.x, k2.y, k3.x, k3.y);
        dv[t * 2] = make_float4(v0.x, v0.y, v1.x, v1.y);
        dv[t * 2 + 1] = make_float4(v2.x, v2.y, v3.x, v3.y);
    } else if constexpr (Vec && std::is_same_v<S, float>) {
        reinterpret_cast<float4*>(pk + dst)[t] = reinterpret_cast<const float4*>(k + src)[t];
        reinterpret_cast<float4*>(pv + dst)[t] = reinterpret_cast<const float4*>(v + src)[t];
    } else {
        pk[dst + t] = float(k[src + t]);
        pv[dst + t] = float(v[src + t]);
    }
}

template<class S>
__global__ __launch_bounds__(B)
void gather_qk(const S* __restrict__ k, const S* __restrict__ v,
               float* __restrict__ pk, float* __restrict__ pv,
               uint32_t first_slot, uint32_t capacity, bool ring) {
    constexpr int pitch = 1536, count = pitch - 1;
    __shared__ float keys[32][33];
    const int x = threadIdx.x & 31, y = threadIdx.x >> 5;
    const int dim0 = blockIdx.x * 32, token0 = blockIdx.y * 32, kh = blockIdx.z;
    #pragma unroll
    for (int row = y; row < 32; row += B / 32) {
        const int t = token0 + row;
        float key = 0.f;
        if (t < count) {
            uint32_t slot = first_slot + uint32_t(t);
            if (ring && slot >= capacity) slot -= capacity;
            const size_t i = (size_t(slot) * KH + kh) * D + dim0 + x;
            key = float(k[i]);
            pv[(size_t(kh) * count + t) * D + dim0 + x] = float(v[i]);
        }
        keys[row][x] = key;
    }
    __syncthreads();
    #pragma unroll
    for (int row = y; row < 32; row += B / 32)
        pk[(size_t(kh) * D + dim0 + row) * pitch + token0 + x] = keys[x][row];
}

union LocalHalf4Pack {
    uint2 u;
    __half2 h[2];
};

// Vectorized 1-pass 32x32 transpose gather_qk for 16-byte aligned FP16 K/V:
// 32 rows x 8 threads/row = 256 threads, uint2 K/V loads, float4 pv/pk stores
// (4x fewer global memory instructions, zero inner loop).
__global__ __launch_bounds__(B)
void gather_qk_half_vec(const __half* __restrict__ k, const __half* __restrict__ v,
                        float* __restrict__ pk, float* __restrict__ pv,
                        uint32_t first_slot, uint32_t capacity, bool ring) {
    constexpr int pitch = 1536, count = pitch - 1;
    __shared__ float keys[32][33];
    const int x8 = threadIdx.x & 7, y32 = threadIdx.x >> 3;
    const int dim0 = blockIdx.x * 32, token0 = blockIdx.y * 32, kh = blockIdx.z;
    const int t = token0 + y32;
    float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
    if (t < count) {
        uint32_t slot = first_slot + uint32_t(t);
        if (ring && slot >= capacity) slot -= capacity;
        const size_t i = (size_t(slot) * KH + kh) * D + dim0 + x8 * 4;
        LocalHalf4Pack kp, vp;
        kp.u = *reinterpret_cast<const uint2*>(k + i);
        vp.u = *reinterpret_cast<const uint2*>(v + i);
        const float2 kf0 = __half22float2(kp.h[0]), kf1 = __half22float2(kp.h[1]);
        const float2 vf0 = __half22float2(vp.h[0]), vf1 = __half22float2(vp.h[1]);
        k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
        *reinterpret_cast<float4*>(pv + (size_t(kh) * count + t) * D + dim0 + x8 * 4) =
            make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
    }
    keys[y32][x8 * 4 + 0] = k0;
    keys[y32][x8 * 4 + 1] = k1;
    keys[y32][x8 * 4 + 2] = k2;
    keys[y32][x8 * 4 + 3] = k3;
    __syncthreads();
    const float4 out4 = make_float4(
        keys[x8 * 4 + 0][y32], keys[x8 * 4 + 1][y32],
        keys[x8 * 4 + 2][y32], keys[x8 * 4 + 3][y32]);
    *reinterpret_cast<float4*>(pk + (size_t(kh) * D + dim0 + y32) * pitch + token0 + x8 * 4) = out4;
}

template<bool Max> __device__ __forceinline__ float combine(float a, float b) {
    if constexpr (Max) return fmaxf(a, b);
    return a + b;
}
template<bool Max> __device__ __forceinline__ float wave_reduce_fast(float value, float* wtmp) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    #pragma unroll
    for (int n = 16; n; n >>= 1) value = combine<Max>(value, __shfl_down(value, n, 32));
    if (!lane) wtmp[wave] = value;
    __syncthreads();
    if (!wave) {
        value = lane < 8 ? wtmp[lane] : (Max ? -INFINITY : 0.f);
        #pragma unroll
        for (int n = 4; n; n >>= 1) value = combine<Max>(value, __shfl_down(value, n, 32));
        if (!lane) wtmp[8] = value;
    }
    __syncthreads();
    return wtmp[8];
}
template<bool Max> __device__ __forceinline__ float ordered_reduce(float value, float* tmp) {
    const int t = threadIdx.x;
    tmp[t] = value;
    __syncthreads();
    if (t < 32) {
        const float a = combine<Max>(tmp[t], tmp[t + 128]), b = combine<Max>(tmp[t + 64], tmp[t + 192]);
        const float c = combine<Max>(tmp[t + 32], tmp[t + 160]), d = combine<Max>(tmp[t + 96], tmp[t + 224]);
        value = combine<Max>(combine<Max>(a, b), combine<Max>(c, d));
        #pragma unroll
        for (int n = 16; n; n >>= 1) value = combine<Max>(value, __shfl_down(value, n, 32));
    }
    return value;
}

// Fast 2-barrier register-cached softmax for count < W (first chunks).
__global__ __launch_bounds__(B)
void softmax(float* __restrict__ scores, int rows, int count, uint32_t first, uint32_t start,
             uint32_t bidir_begin, uint32_t bidir_end) {
    const int r = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    float* __restrict__ s = scores + (size_t(kh) * rows + r) * count;
    const uint64_t q_pos = uint64_t(start) + uint64_t(r >> 1);
    const uint64_t begin = q_pos + 1 > W ? q_pos + 1 - W : 0;
    const uint64_t end = (bidir_begin < bidir_end && q_pos >= bidir_begin && q_pos < bidir_end)
                             ? max(q_pos + 1, uint64_t(bidir_end))
                             : (q_pos + 1);
    __shared__ float tmp[B], max_value, denom;
    float reg[4], mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = t + B * i;
        const uint64_t p = uint64_t(first) + uint64_t(j);
        const float val = (j < count && p >= begin && p < end) ? s[j] : -INFINITY;
        reg[i] = val;
        mx = fmaxf(mx, val);
    }
    mx = ordered_reduce<true>(mx, tmp);
    if (!t) max_value = mx;
    __syncthreads();
    const float m = max_value;
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = t + B * i;
        const uint64_t p = uint64_t(first) + uint64_t(j);
        reg[i] = (j < count && p >= begin && p < end) ? expf(reg[i] - m) : 0.f;
        sum += reg[i];
    }
    sum = ordered_reduce<false>(sum, tmp);
    if (!t) denom = sum;
    __syncthreads();
    // True FP32 division (not reciprocal-multiply) keeps the original rounding.
    const float d = denom;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t + B * i < count) s[t + B * i] = reg[i] / d;
}

// Fast active-window-only softmax for saturated native_pv (rows=1024, count=1535):
// reads ONLY the exact 1024 active keys [lo, lo+1024) (4 tiles, zero branches,
// 33% fewer loads & expf), uses 32 B LDS wave32 reduction + single inv_d multiply,
// and zeroes ONLY the narrow 128-row-block margins [block_lo, lo) and
// [lo+1024, min(1535, block_lo+1088)) actually read by g4_local_d256_pv / tail.
__global__ __launch_bounds__(B)
void softmax_register_native(float* __restrict__ scores) {
    constexpr int rows = 1024, count = 1535;
    const int r = blockIdx.x, t = threadIdx.x;
    float* __restrict__ row = scores + (size_t(blockIdx.y) * rows + r) * count;
    const int lo = r >> 1;
    const int block_lo = (r & ~127) >> 1;
    const int block_hi = min(count, block_lo + 1088);
    __shared__ float wtmp[9];
    float reg[4];
    float* __restrict__ active = row + lo;
    reg[0] = active[t];
    reg[1] = active[t + 256];
    reg[2] = active[t + 512];
    reg[3] = active[t + 768];
    const float m = wave_reduce_fast<true>(fmaxf(fmaxf(reg[0], reg[1]), fmaxf(reg[2], reg[3])), wtmp);
    reg[0] = expf(reg[0] - m);
    reg[1] = expf(reg[1] - m);
    reg[2] = expf(reg[2] - m);
    reg[3] = expf(reg[3] - m);
    const float d = wave_reduce_fast<false>((reg[0] + reg[1]) + (reg[2] + reg[3]), wtmp);
    const float inv_d = 1.f / d;
    active[t] = reg[0] * inv_d;
    active[t + 256] = reg[1] * inv_d;
    active[t + 512] = reg[2] * inv_d;
    active[t + 768] = reg[3] * inv_d;
    // Zero only the <=64 leading and <=64 trailing columns in this 128-row block's slab.
    const int pre = lo - block_lo;
    if (t < pre) row[block_lo + t] = 0.f;
    const int post_start = lo + W;
    const int post = block_hi - post_start;
    if (t < post) row[post_start + t] = 0.f;
}

__global__ __launch_bounds__(B)
void softmax_register(float* __restrict__ scores, int rows, int count, uint32_t first, uint32_t start,
                      uint32_t bidir_begin, uint32_t bidir_end) {
    constexpr int tiles = 6;
    const int r = blockIdx.x, t = threadIdx.x;
    float* __restrict__ row = scores + (size_t(blockIdx.y) * rows + r) * count;
    const uint64_t q_pos = uint64_t(start) + uint64_t(r >> 1);
    const int causal_hi = int(start - first) + (r >> 1) + 1;
    const int lo = max(0, causal_hi - W);
    int hi = causal_hi;
    if (bidir_begin < bidir_end && q_pos >= bidir_begin && q_pos < bidir_end) {
        hi = max(hi, min(count, int(uint64_t(bidir_end) - uint64_t(first))));
    }
    __shared__ float wtmp[9];
    float reg[tiles], mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        const int j = t + B * i;
        reg[i] = (j >= lo && j < hi) ? row[j] : -INFINITY;
        mx = fmaxf(mx, reg[i]);
    }
    const float m = wave_reduce_fast<true>(mx, wtmp);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        const int j = t + B * i;
        reg[i] = (j >= lo && j < hi) ? expf(reg[i] - m) : 0.f;
        sum += reg[i];
    }
    const float d = wave_reduce_fast<false>(sum, wtmp);
    const float inv_d = 1.f / d;
    #pragma unroll
    for (int i = 0; i < tiles; ++i)
        if (t + B * i < count) row[t + B * i] = reg[i] * inv_d;
}

template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 64 : 256)
void unpack(const float* __restrict__ acc, float* __restrict__ out, int rows, int row_stride) {
    const int kh = blockIdx.y, t = threadIdx.x;
    if constexpr (Vec4) {
        const int r0 = blockIdx.x * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u;
            if (r < rows) {
                const size_t src = (size_t(kh) * row_stride + r) * D;
                const size_t dst = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
                reinterpret_cast<float4*>(out + dst)[t] = reinterpret_cast<const float4*>(acc + src)[t];
            }
        }
    } else {
        const int r = blockIdx.x;
        const size_t dst = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
        const size_t src = (size_t(kh) * row_stride + r) * D;
        out[dst + t] = acc[src + t];
    }
}

template<bool Vec4>
__global__ __launch_bounds__(Vec4 ? 64 : 256)
void pack_query_local_half(const float* __restrict__ input, __half* __restrict__ q, int rows, int rows_pad) {
    const int kh = blockIdx.y, t = threadIdx.x;
    if constexpr (Vec4) {
        const int r0 = blockIdx.x * 4;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u;
            if (r < rows_pad) {
                const size_t dst = (size_t(kh) * rows_pad + r) * D;
                if (r < rows) {
                    const size_t src = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
                    const float4 f = reinterpret_cast<const float4*>(input + src)[t];
                    __half2 h0 = __floats2half2_rn(f.x, f.y);
                    __half2 h1 = __floats2half2_rn(f.z, f.w);
                    LocalHalf4Pack p; p.h[0] = h0; p.h[1] = h1;
                    reinterpret_cast<uint2*>(q + dst)[t] = p.u;
                } else {
                    reinterpret_cast<uint2*>(q + dst)[t] = uint2{0, 0};
                }
            }
        }
    } else {
        const int r = blockIdx.x;
        const size_t dst = (size_t(kh) * rows_pad + r) * D;
        if (r < rows) {
            const size_t src = (size_t(r >> 1) * H + kh * G + (r & 1)) * D;
            q[dst + t] = __float2half_rn(input[src + t]);
        } else {
            q[dst + t] = __float2half_rn(0.f);
        }
    }
}

template<bool Vec>
__global__ __launch_bounds__(Vec ? 32 : 256)
void gather_kv_local_half(const __half* __restrict__ k, const __half* __restrict__ v,
                          __half* __restrict__ pk, __half* __restrict__ pv,
                          uint32_t first_slot, int count, int count_pad, uint32_t capacity, bool ring) {
    const int token = blockIdx.x, kh = blockIdx.y, t = threadIdx.x;
    const size_t dst = (size_t(kh) * count_pad + token) * D;
    if (token < count) {
        uint32_t slot = first_slot + uint32_t(token);
        if (ring && slot >= capacity) slot -= capacity;
        const size_t src = (size_t(slot) * KH + kh) * D;
        if constexpr (Vec) {
            reinterpret_cast<uint4*>(pk + dst)[t] = reinterpret_cast<const uint4*>(k + src)[t];
            reinterpret_cast<uint4*>(pv + dst)[t] = reinterpret_cast<const uint4*>(v + src)[t];
        } else {
            pk[dst + t] = k[src + t];
            pv[dst + t] = v[src + t];
        }
    } else {
        if constexpr (Vec) {
            reinterpret_cast<uint4*>(pk + dst)[t] = uint4{0, 0, 0, 0};
            reinterpret_cast<uint4*>(pv + dst)[t] = uint4{0, 0, 0, 0};
        } else {
            pk[dst + t] = __float2half_rn(0.f);
            pv[dst + t] = __float2half_rn(0.f);
        }
    }
}

__device__ __forceinline__ float load_local_quant_elem(const unsigned char* __restrict__ row,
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
void gather_kv_local_quant_half(const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
                                __half* __restrict__ pk, __half* __restrict__ pv,
                                KvFormat k_fmt, KvFormat v_fmt,
                                uint32_t first_slot, int count, int count_pad,
                                uint32_t capacity, bool ring) {
    const int token = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    const size_t dst = (size_t(kh) * count_pad + token) * D + d;
    if (token < count) {
        uint32_t slot = first_slot + uint32_t(token);
        if (ring && slot >= capacity) slot -= capacity;
        const size_t k_rb = kv_head_row_bytes(k_fmt, D);
        const size_t v_rb = kv_head_row_bytes(v_fmt, D);
        const unsigned char* kr = k + (size_t(slot) * KH + kh) * k_rb;
        const unsigned char* vr = v + (size_t(slot) * KH + kh) * v_rb;
        pk[dst] = __float2half_rn(load_local_quant_elem(kr, d, k_fmt));
        pv[dst] = __float2half_rn(load_local_quant_elem(vr, d, v_fmt));
    } else {
        const __half z = __float2half_rn(0.f);
        pk[dst] = z;
        pv[dst] = z;
    }
}

__global__ __launch_bounds__(B)
void gather_kv_local_quant_f32(const unsigned char* __restrict__ k, const unsigned char* __restrict__ v,
                               float* __restrict__ pk, float* __restrict__ pv,
                               KvFormat k_fmt, KvFormat v_fmt,
                               uint32_t first_slot, int count, uint32_t capacity, bool ring) {
    const int token = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    uint32_t slot = first_slot + uint32_t(token);
    if (ring && slot >= capacity) slot -= capacity;
    const size_t k_rb = kv_head_row_bytes(k_fmt, D);
    const size_t v_rb = kv_head_row_bytes(v_fmt, D);
    const unsigned char* kr = k + (size_t(slot) * KH + kh) * k_rb;
    const unsigned char* vr = v + (size_t(slot) * KH + kh) * v_rb;
    const size_t dst = (size_t(kh) * count + token) * D + d;
    pk[dst] = load_local_quant_elem(kr, d, k_fmt);
    pv[dst] = load_local_quant_elem(vr, d, v_fmt);
}

// Fast saturated local softmax writing FP16 probabilities in-place into the first
// half of each float[1536] score row (zero extra workspace, ldb = 2 * 1536 for PV).
__global__ __launch_bounds__(B)
void softmax_local_half_sat1536(float* __restrict__ scores) {
    constexpr int rows = 1024, ld = 1536;
    const int r = blockIdx.x, t = threadIdx.x;
    float* __restrict__ row = scores + (size_t(blockIdx.y) * rows + r) * ld;
    const int lo = r >> 1;
    __shared__ float wtmp[9];
    float reg[4];
    const float* __restrict__ active = row + lo;
    reg[0] = active[t];
    reg[1] = active[t + 256];
    reg[2] = active[t + 512];
    reg[3] = active[t + 768];
    const float m = wave_reduce_fast<true>(fmaxf(fmaxf(reg[0], reg[1]), fmaxf(reg[2], reg[3])), wtmp);
    reg[0] = expf(reg[0] - m);
    reg[1] = expf(reg[1] - m);
    reg[2] = expf(reg[2] - m);
    reg[3] = expf(reg[3] - m);
    const float d = wave_reduce_fast<false>((reg[0] + reg[1]) + (reg[2] + reg[3]), wtmp);
    const float inv_d = 1.f / d;
    __half* __restrict__ out_h = reinterpret_cast<__half*>(row);
    out_h[lo + t] = __float2half_rn(reg[0] * inv_d);
    out_h[lo + t + 256] = __float2half_rn(reg[1] * inv_d);
    out_h[lo + t + 512] = __float2half_rn(reg[2] * inv_d);
    out_h[lo + t + 768] = __float2half_rn(reg[3] * inv_d);
    const __half z = __float2half_rn(0.f);
    if (t < lo) out_h[t] = z;
    if (t + 256 < lo) out_h[t + 256] = z;
    const int post_start = lo + W;
    const int post = ld - post_start;
    if (t < post) out_h[post_start + t] = z;
    if (t + 256 < post) out_h[post_start + t + 256] = z;
}

__global__ __launch_bounds__(B)
void softmax_local_half(float* __restrict__ scores, int rows, int rows_pad, int count, int count_pad,
                        uint32_t first, uint32_t start,
                        uint32_t bidir_begin, uint32_t bidir_end) {
    constexpr int tiles = 6;
    const int r = blockIdx.x, t = threadIdx.x;
    float* __restrict__ row = scores + (size_t(blockIdx.y) * rows_pad + r) * count_pad;
    __half* __restrict__ out_h = reinterpret_cast<__half*>(row);
    if (r >= rows) {
        const __half z = __float2half_rn(0.f);
        #pragma unroll
        for (int i = 0; i < tiles; ++i)
            if (t + B * i < count_pad) out_h[t + B * i] = z;
        return;
    }
    const uint64_t q_pos = uint64_t(start) + uint64_t(r >> 1);
    const int causal_hi = int(start - first) + (r >> 1) + 1;
    const int lo = max(0, causal_hi - W);
    int hi = causal_hi;
    if (bidir_begin < bidir_end && q_pos >= bidir_begin && q_pos < bidir_end) {
        hi = max(hi, min(count, int(uint64_t(bidir_end) - uint64_t(first))));
    }
    __shared__ float wtmp[9];
    float reg[tiles], mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        const int j = t + B * i;
        reg[i] = (j >= lo && j < hi) ? row[j] : -INFINITY;
        mx = fmaxf(mx, reg[i]);
    }
    const float m = wave_reduce_fast<true>(mx, wtmp);
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        const int j = t + B * i;
        reg[i] = (j >= lo && j < hi) ? expf(reg[i] - m) : 0.f;
        sum += reg[i];
    }
    const float d = wave_reduce_fast<false>(sum, wtmp);
    const float inv_d = d > 0.f ? (1.f / d) : 0.f;
    #pragma unroll
    for (int i = 0; i < tiles; ++i)
        if (t + B * i < count_pad) out_h[t + B * i] = __float2half_rn(reg[i] * inv_d);
}

bool local_wmma_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("G4_LOCAL_ATTN_WMMA");
        return !(env && env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}
} // namespace

namespace detail {
namespace {
struct LocalLtAlgoEntry {
    hipblasLtMatmulAlgo_t qk_algo{};
    hipblasLtMatmulAlgo_t pv_algo{};
    bool has_qk = false;
    bool has_pv = false;
};
struct LocalLtAlgoCache {
    std::mutex mu;
    std::map<std::pair<hipblasLtHandle_t, int>, LocalLtAlgoEntry> entries;
};
LocalLtAlgoCache& local_lt_algo_cache() {
    static LocalLtAlgoCache cache;
    return cache;
}
bool discover_local_algo(hipblasLtHandle_t handle, int kind,
                         int M, int N, int K, int lda, int ldb, int ldc,
                         int64_t stride_a, int64_t stride_b, int64_t stride_c,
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
    const int batch = KH;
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
        size_t req = 0;
        if (hipblaslt_ext::matmulIsAlgoSupported(handle, op, &one, la, lb, &zero, lc, lc, hres[i].algo, req) == HIPBLAS_STATUS_SUCCESS &&
            std::max(req, hres[i].workspaceSize) <= max_ws) {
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
        // 1 warmup + 2 timed trials on the preallocated scratch buffers.
        if (hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &zero, ptr_c, lc, ptr_c, lc,
                            &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            continue;
        }
        if (hipEventRecord(guard.ev0, stream) != hipSuccess) {
            (void)hipGetLastError();
            continue;
        }
        bool ok = true;
        for (int rep = 0; rep < 2; ++rep) {
            if (hipblasLtMatmul(handle, op, &one, ptr_a, la, ptr_b, lb, &zero, ptr_c, lc, ptr_c, lc,
                                &cand, blas_ws, max_ws, stream) != HIPBLAS_STATUS_SUCCESS) {
                ok = false;
                break;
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
} // namespace

struct LocalLtState {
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
    using Key = std::tuple<int, int, int, int, int, int, int>;
    hipblasLtHandle_t handle = nullptr;
    int device = -1;
    bool owns_handle = true;
    hipblasLtMatmulAlgo_t qk_algo{}, pv_algo{};
    bool has_qk = false, has_pv = false;
    bool discovered = false;
    size_t max_ws = 0;
    std::map<Key, std::unique_ptr<LtPlan>> plans;

    explicit LocalLtState(size_t blas_ws_bytes, hipblasLtHandle_t shared_handle = nullptr) : max_ws(blas_ws_bytes) {
        (void)hipGetDevice(&device);
        if (shared_handle) {
            handle = shared_handle;
            owns_handle = false;
        } else {
            if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) { handle = nullptr; return; }
            owns_handle = true;
        }
        load_cached_algos();
    }
    ~LocalLtState() {
        plans.clear();
        if (owns_handle && handle) {
            auto& cache = local_lt_algo_cache();
            {
                std::lock_guard<std::mutex> lock(cache.mu);
                cache.entries.erase({handle, device});
            }
            (void)hipblasLtDestroy(handle);
        }
    }

    bool load_cached_algos() {
        if (!handle) return false;
        auto& cache = local_lt_algo_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        auto it = cache.entries.find({handle, device});
        if (it == cache.entries.end()) return false;
        qk_algo = it->second.qk_algo;
        pv_algo = it->second.pv_algo;
        has_qk = it->second.has_qk;
        has_pv = it->second.has_pv;
        discovered = true;
        return true;
    }

    void ensure_discovered(void* scratch, size_t scratch_bytes, void* blas_ws, size_t blas_ws_bytes,
                           hipStream_t stream, int fallback_rows = 0, int fallback_count = 0) {
        if (discovered || !handle) return;
        if (load_cached_algos()) return;
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        auto calc_offsets = [&](int rows_pad, int count_pad,
                                size_t& q_off, size_t& k_off, size_t& v_off, size_t& s_off, size_t& a_off) -> size_t {
            size_t off = 0;
            q_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(__half));
            k_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
            v_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
            s_off = off; off += align256(size_t(KH) * rows_pad * count_pad * sizeof(float));
            a_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(float));
            return off;
        };
        int probe_rows = 0, probe_count = 0;
        size_t q_off = 0, k_off = 0, v_off = 0, s_off = 0, a_off = 0, need_bytes = 0;
        const std::pair<int, int> presets[] = {
            {1024, 1536}, {512, 1280}, {256, 1152}, {128, 1088}, {64, 1056}, {16, 1024},
            {fallback_rows, fallback_count}
        };
        for (const auto [pr, pc] : presets) {
            if (pr <= 0 || pc <= 0) continue;
            const size_t off = calc_offsets(pr, pc, q_off, k_off, v_off, s_off, a_off);
            if (off <= scratch_bytes) {
                probe_rows = pr;
                probe_count = pc;
                need_bytes = off;
                break;
            }
        }
        discovered = true;
        if (probe_rows <= 0 || !scratch) return;
        const size_t effective_ws = blas_ws ? std::min(max_ws, blas_ws_bytes) : 0;
        if (hipMemsetAsync(scratch, 0, need_bytes, stream) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
        auto* base = static_cast<unsigned char*>(scratch);
        has_qk = discover_local_algo(
            handle, 0, probe_count, probe_rows, D, D, D, probe_count,
            int64_t(probe_count) * D, int64_t(probe_rows) * D, int64_t(probe_count) * probe_rows,
            base + k_off, base + q_off, base + s_off,
            blas_ws, effective_ws, stream, qk_algo);
        has_pv = discover_local_algo(
            handle, 1, D, probe_rows, probe_count, D, 2 * probe_count, D,
            int64_t(probe_count) * D, int64_t(2 * probe_count) * probe_rows, int64_t(probe_rows) * D,
            base + v_off, base + s_off, base + a_off,
            blas_ws, effective_ws, stream, pv_algo);
        (void)hipStreamSynchronize(stream);
        if (has_qk || has_pv) {
            auto& cache = local_lt_algo_cache();
            std::lock_guard<std::mutex> lock(cache.mu);
            if (cache.entries.size() >= 64) cache.entries.clear();
            cache.entries[{handle, device}] = LocalLtAlgoEntry{qk_algo, pv_algo, has_qk, has_pv};
        }
    }

    LtPlan* get_plan(int kind, int M, int N, int K, int lda, int ldb, int ldc,
                     int64_t stride_a, int64_t stride_b, int64_t stride_c) {
        if (!handle) return nullptr;
        const Key key{kind, M, N, K, lda, ldb, ldc};
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.get();
        auto p = std::make_unique<LtPlan>();
        if (hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS)
            return plans.emplace(key, nullptr).first->second.get();
        const hipblasOperation_t ta = (kind == 0) ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        const hipblasOperation_t tb = HIPBLAS_OP_N;
        hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        const int a_r = (kind == 0) ? K : M, a_c = (kind == 0) ? M : K;
        if (hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, a_r, a_c, lda) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, K, N, ldb) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&p->c, HIP_R_32F, M, N, ldc) != HIPBLAS_STATUS_SUCCESS)
            return plans.emplace(key, nullptr).first->second.get();
        const int batch = KH;
        hipblasLtMatrixLayoutSetAttribute(p->a, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->b, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->c, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch, sizeof(batch));
        hipblasLtMatrixLayoutSetAttribute(p->a, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a));
        hipblasLtMatrixLayoutSetAttribute(p->b, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b));
        hipblasLtMatrixLayoutSetAttribute(p->c, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c));
        const float one = 1.f, zero = 0.f;
        bool picked = false;
        if ((kind == 0 && has_qk) || (kind == 1 && has_pv)) {
            auto cand = (kind == 0) ? qk_algo : pv_algo;
            size_t req = 0;
            if (hipblaslt_ext::matmulIsAlgoSupported(handle, p->op, &one, p->a, p->b, &zero, p->c, p->c, cand, req) == HIPBLAS_STATUS_SUCCESS &&
                req <= max_ws) {
                p->algo = cand;
                p->ws = req;
                picked = true;
            }
        }
        if (!picked) {
            hipblasLtMatmulPreference_t pref = nullptr;
            if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
                hipblasLtMatmulHeuristicResult_t hres[16]{};
                int hcnt = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(handle, p->op, p->a, p->b, p->c, p->c, pref, 16, hres, &hcnt) == HIPBLAS_STATUS_SUCCESS) {
                    for (int i = 0; i < hcnt; ++i) {
                        if (hres[i].state != HIPBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws) continue;
                        size_t req = 0;
                        if (hipblaslt_ext::matmulIsAlgoSupported(handle, p->op, &one, p->a, p->b, &zero, p->c, p->c, hres[i].algo, req) == HIPBLAS_STATUS_SUCCESS &&
                            std::max(req, hres[i].workspaceSize) <= max_ws) {
                            p->algo = hres[i].algo;
                            p->ws = std::max(req, hres[i].workspaceSize);
                            picked = true;
                            break;
                        }
                    }
                }
                hipblasLtMatmulPreferenceDestroy(pref);
            }
        }
        if (!picked) p.reset();
        return plans.emplace(key, std::move(p)).first->second.get();
    }
};

void LocalLtDeleter::operator()(LocalLtState* p) const noexcept { delete p; }
LocalLtPtr create_local_lt(size_t blas_workspace_bytes, void* shared_lt_handle) {
    return LocalLtPtr(new LocalLtState(blas_workspace_bytes, static_cast<hipblasLtHandle_t>(shared_lt_handle)));
}
bool local_wmma_layout_enabled() {
    return local_wmma_enabled();
}
void warmup_local_lt(LocalLtState* lt, void* scratch, size_t scratch_bytes,
                     void* blas_ws, size_t blas_ws_bytes, hipStream_t stream) {
    if (!lt || !lt->handle) return;
    lt->ensure_discovered(scratch, scratch_bytes, blas_ws, blas_ws_bytes, stream);
    auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
    const float one = 1.f, zero = 0.f;
    auto run_pair = [&](int rows_pad, int count_pad) {
        size_t off = 0;
        const size_t q_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(__half));
        const size_t k_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
        const size_t v_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
        const size_t s_off = off; off += align256(size_t(KH) * rows_pad * count_pad * sizeof(float));
        const size_t a_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(float));
        if (off > scratch_bytes) return;
        auto* base = static_cast<unsigned char*>(scratch);
        auto* qk = lt->get_plan(0, count_pad, rows_pad, D, D, D, count_pad,
                                int64_t(count_pad) * D, int64_t(rows_pad) * D, int64_t(count_pad) * rows_pad);
        auto* pv = lt->get_plan(1, D, rows_pad, count_pad, D, 2 * count_pad, D,
                                int64_t(count_pad) * D, int64_t(2 * count_pad) * rows_pad, int64_t(rows_pad) * D);
        if (qk) (void)hipblasLtMatmul(lt->handle, qk->op, &one, base + k_off, qk->a, base + q_off, qk->b,
                                      &zero, base + s_off, qk->c, base + s_off, qk->c, &qk->algo,
                                      blas_ws, blas_ws_bytes, stream);
        if (pv) (void)hipblasLtMatmul(lt->handle, pv->op, &one, base + v_off, pv->a, base + s_off, pv->b,
                                      &zero, base + a_off, pv->c, base + a_off, pv->c, &pv->algo,
                                      blas_ws, blas_ws_bytes, stream);
    };
    run_pair(1024, 1536);
    run_pair(1024, 512);
    run_pair(256, 128);
}
} // namespace detail

namespace {
template<class S>
void run(rocblas_handle handle, const BlasLocalAttentionConfig& c, void* ws, size_t bytes,
         hipStream_t stream, const float* q, const S* k, const S* v, float* out, const PrefillAttention& a,
         hipFunction_t native_pv, hipFunction_t native_qk,
         detail::LocalLtState* lt, void* lt_ws, size_t lt_ws_bytes) {
    BlasLocalAttention::validate(a, c);
    const detail::BlasLocalAttentionLayout l(c);
    require(c.enabled && bytes >= l.blas);
    const size_t qb = size_t(a.N) * H * D * sizeof(float), kb = size_t(a.capacity) * KH * D * sizeof(S);
    const Range ranges[] = {range(q, qb, alignof(float)), range(k, kb, alignof(S)), range(v, kb, alignof(S)),
        range(out, qb, alignof(float)), range(ws, bytes, 256)};
    disjoint(ranges, 5);
    hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
    require(capture == hipStreamCaptureStatusNone);
    const int rows = a.N * G, count = int(a.kv_end - first_token(a));
    const uint32_t first = first_token(a);
    const uint32_t first_slot = a.ring ? uint32_t(first % a.capacity) : first;
    const bool q_vec4 = (reinterpret_cast<uintptr_t>(q) & 15) == 0;
    const bool kv_vec = (reinterpret_cast<uintptr_t>(k) & 15) == 0 && (reinterpret_cast<uintptr_t>(v) & 15) == 0;
    const bool out_vec4 = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
    const float one = 1, zero = 0;

    const bool has_bidir = a.bidir_begin < a.bidir_end;
    // FP16 WMMA Local Attention via hipBLASLt (online_softmax fast path only):
    // uses direct __half KV gather (no FP32 expansion/transpose), in-place FP16 P
    // softmax (zero extra workspace), and per-handle discovered canonical QK/PV algos.
    if constexpr (std::is_same_v<S, __half>) {
        if (c.online_softmax && local_wmma_enabled() && lt && lt->handle) {
            const int rows_pad = (rows + 15) & ~15;
            const int count_pad = (count + 15) & ~15;
            auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t off = 0;
            const size_t q_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(__half));
            const size_t k_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
            const size_t v_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
            const size_t s_off = off; off += align256(size_t(KH) * rows_pad * count_pad * sizeof(float));
            const size_t a_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(float));
            if (off <= bytes) {
                if (!lt->discovered) {
                    lt->ensure_discovered(ws, bytes, lt_ws, lt_ws_bytes, stream, rows_pad, count_pad);
                }
                auto* qk_plan = lt->get_plan(0, count_pad, rows_pad, D, D, D, count_pad,
                                             int64_t(count_pad) * D, int64_t(rows_pad) * D, int64_t(count_pad) * rows_pad);
                auto* pv_plan = lt->get_plan(1, D, rows_pad, count_pad, D, 2 * count_pad, D,
                                             int64_t(count_pad) * D, int64_t(2 * count_pad) * rows_pad, int64_t(rows_pad) * D);
                if (qk_plan && pv_plan && qk_plan->ws <= lt_ws_bytes && pv_plan->ws <= lt_ws_bytes) {
                    auto* base = static_cast<unsigned char*>(ws);
                    auto* pq_h = reinterpret_cast<__half*>(base + q_off);
                    auto* pk_h = reinterpret_cast<__half*>(base + k_off);
                    auto* pv_h = reinterpret_cast<__half*>(base + v_off);
                    auto* sc_f = reinterpret_cast<float*>(base + s_off);
                    auto* ac_f = reinterpret_cast<float*>(base + a_off);
                    if (q_vec4) pack_query_local_half<true><<<dim3((rows_pad + 3) / 4, KH), 64, 0, stream>>>(q, pq_h, rows, rows_pad);
                    else pack_query_local_half<false><<<dim3(rows_pad, KH), B, 0, stream>>>(q, pq_h, rows, rows_pad);
                    if (kv_vec) gather_kv_local_half<true><<<dim3(count_pad, KH), 32, 0, stream>>>(k, v, pk_h, pv_h, first_slot, count, count_pad, a.capacity, a.ring);
                    else gather_kv_local_half<false><<<dim3(count_pad, KH), B, 0, stream>>>(k, v, pk_h, pv_h, first_slot, count, count_pad, a.capacity, a.ring);
                    hip_check(hipGetLastError());
                    if (hipblasLtMatmul(lt->handle, qk_plan->op, &one, pk_h, qk_plan->a, pq_h, qk_plan->b,
                                        &zero, sc_f, qk_plan->c, sc_f, qk_plan->c, &qk_plan->algo,
                                        lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasLocalAttention hipBLASLt QK failed");
                    if (!has_bidir && rows == 1024 && count == 1535)
                        softmax_local_half_sat1536<<<dim3(rows, KH), B, 0, stream>>>(sc_f);
                    else
                        softmax_local_half<<<dim3(rows_pad, KH), B, 0, stream>>>(sc_f, rows, rows_pad, count, count_pad, first, a.start_position, a.bidir_begin, a.bidir_end);
                    hip_check(hipGetLastError());
                    if (hipblasLtMatmul(lt->handle, pv_plan->op, &one, pv_h, pv_plan->a, sc_f, pv_plan->b,
                                        &zero, ac_f, pv_plan->c, ac_f, pv_plan->c, &pv_plan->algo,
                                        lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                        throw std::runtime_error("BlasLocalAttention hipBLASLt PV failed");
                    if (out_vec4) unpack<true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(ac_f, out, rows, rows_pad);
                    else unpack<false><<<dim3(rows, KH), B, 0, stream>>>(ac_f, out, rows, rows_pad);
                    hip_check(hipGetLastError());
                    return;
                }
            }
        }
    }

    require(handle != nullptr);
    hipStream_t actual_stream;
    rocblas_pointer_mode pointer; rocblas_atomics_mode atomics; rocblas_math_mode math;
    blas_check(rocblas_get_stream(handle, &actual_stream));
    blas_check(rocblas_get_pointer_mode(handle, &pointer));
    blas_check(rocblas_get_atomics_mode(handle, &atomics));
    blas_check(rocblas_get_math_mode(handle, &math));
    require(actual_stream == stream && pointer == rocblas_pointer_mode_host &&
            atomics == rocblas_atomics_not_allowed && math == rocblas_default_math);
    BlasLocalAttentionConfig fp32_cfg = c;
    fp32_cfg.online_softmax = false;
    const detail::BlasLocalAttentionLayout fp32_l(fp32_cfg);
    require(bytes >= fp32_l.blas);
    auto at = [&](size_t offset) { return reinterpret_cast<float*>(static_cast<unsigned char*>(ws) + offset); };
    float *pq = at(fp32_l.q), *pk = at(fp32_l.k), *pv = at(fp32_l.v), *scores = at(fp32_l.scores), *acc = at(fp32_l.acc);
    if (native_qk && rows == 1024 && count == 1535) {
        if (q_vec4) pack_query<true, true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(q, pq, rows);
        else pack_query<true, false><<<dim3(rows, KH), B, 0, stream>>>(q, pq, rows);
        if constexpr (std::is_same_v<S, __half>) {
            if (kv_vec) {
                gather_qk_half_vec<<<dim3(D / 32, 1536 / 32, KH), B, 0, stream>>>(
                    k, v, pk, pv, first_slot, a.capacity, a.ring);
            } else {
                gather_qk<<<dim3(D / 32, 1536 / 32, KH), B, 0, stream>>>(
                    k, v, pk, pv, first_slot, a.capacity, a.ring);
            }
        } else {
            gather_qk<<<dim3(D / 32, 1536 / 32, KH), B, 0, stream>>>(
                k, v, pk, pv, first_slot, a.capacity, a.ring);
        }
        hip_check(hipGetLastError());
        int inner = D;
        float alpha = 1.f, beta = 0.f;
        void* args[] = {&pq, &pk, &scores, &inner, &alpha, &beta};
        hip_check(hipModuleLaunchKernel(native_qk, 9, 8, KH, 128, 1, 1, 0, stream, args, nullptr));
    } else {
        if (q_vec4) pack_query<false, true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(q, pq, rows);
        else pack_query<false, false><<<dim3(rows, KH), B, 0, stream>>>(q, pq, rows);
        hip_check(hipGetLastError());
        if (kv_vec) {
            constexpr int gather_threads = std::is_same_v<S, __half> ? 32 : 64;
            gather<S, true><<<dim3(count, KH), gather_threads, 0, stream>>>(
                k, v, pk, pv, first_slot, count, a.capacity, a.ring);
        } else {
            gather<S, false><<<dim3(count, KH), B, 0, stream>>>(
                k, v, pk, pv, first_slot, count, a.capacity, a.ring);
        }
        hip_check(hipGetLastError());
        // Column-major K^T[count,D] * Q[D,N*2], eight KV groups.
        blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
            count, rows, D, &one, pk, D, rocblas_stride(count) * D, pq, D, rocblas_stride(rows) * D,
            &zero, scores, count, rocblas_stride(count) * rows, KH));
    }
    if (!has_bidir && native_pv && rows == 1024 && count == 1535)
        softmax_register_native<<<dim3(rows, KH), B, 0, stream>>>(scores);
    else if (count >= W)
        softmax_register<<<dim3(rows, KH), B, 0, stream>>>(scores, rows, count, first, a.start_position, a.bidir_begin, a.bidir_end);
    else softmax<<<dim3(rows, KH), B, 0, stream>>>(scores, rows, count, first, a.start_position, a.bidir_begin, a.bidir_end);
    hip_check(hipGetLastError());
    // V[D,count] * P[count,N*2]; all operands and accumulators stay FP32.
    if (!has_bidir && native_pv && rows == 1024 && count == 1535) {
        // A saturated row r sees logical keys [r/2, r/2 + 1024). The
        // native workgroup skips only zero panels shared by 128 query rows.
        int inner = 1088;
        float alpha = 1.f, beta = 0.f;
        void* args[] = {&scores, &pv, &acc, &inner, &alpha, &beta};
        hip_check(hipModuleLaunchKernel(native_pv, 2, 8, KH, 128, 1, 1, 0, stream, args, nullptr));
        local_pv_tail<<<dim3(128, KH), D, 0, stream>>>(scores, pv, acc);
        hip_check(hipGetLastError());
    } else {
        blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
            D, rows, count, &one, pv, D, rocblas_stride(count) * D, scores, count, rocblas_stride(count) * rows,
            &zero, acc, D, rocblas_stride(rows) * D, KH));
    }
    if (out_vec4) unpack<true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(acc, out, rows, rows);
    else unpack<false><<<dim3(rows, KH), B, 0, stream>>>(acc, out, rows, rows);
    hip_check(hipGetLastError());
}
} // namespace

detail::BlasLocalAttentionLayout::BlasLocalAttentionLayout(const BlasLocalAttentionConfig& c) {
    require(c.max_queries >= 1 && c.max_queries <= 512 && c.blas_workspace_bytes && c.blas_workspace_bytes % 256 == 0);
    total = 0;
    auto reserve = [&](size_t bytes) {
        require(bytes <= SIZE_MAX - 255);
        bytes = (bytes + 255) & ~size_t(255);
        require(bytes <= SIZE_MAX - total);
        const size_t offset = total; total += bytes; return offset;
    };
    if (c.online_softmax && local_wmma_enabled()) {
        const size_t rows_pad = (size_t(c.max_queries) * G + 15) & ~size_t(15);
        const size_t count_pad = (W + size_t(c.max_queries) - 1 + 15) & ~size_t(15);
        q = reserve(KH * rows_pad * D * sizeof(__half));
        k = reserve(KH * count_pad * D * sizeof(__half));
        v = reserve(KH * count_pad * D * sizeof(__half));
        scores = reserve(KH * rows_pad * count_pad * sizeof(float));
        acc = reserve(KH * rows_pad * D * sizeof(float));
        blas = reserve(c.blas_workspace_bytes);
        return;
    }
    const size_t rows = size_t(c.max_queries) * H, count = W + c.max_queries - 1;
    q = reserve(rows * D * sizeof(float));
    // One padded key permits the native QK tile to read complete vectors.
    k = reserve(KH * (count + (c.max_queries == 512)) * D * sizeof(float));
    v = reserve(KH * count * D * sizeof(float));
    scores = reserve(rows * count * sizeof(float));
    acc = reserve(rows * D * sizeof(float));
    blas = reserve(c.blas_workspace_bytes);
}
size_t BlasLocalAttention::workspace_bytes(const BlasLocalAttentionConfig& c) {
    return detail::BlasLocalAttentionLayout(c).total;
}
void BlasLocalAttention::validate(const PrefillAttention& a, const BlasLocalAttentionConfig& c) {
    (void)workspace_bytes(c);
    const bool has_bidir = a.bidir_begin < a.bidir_end;
    const uint32_t first = first_token(a);
    require(a.query_heads == H && a.kv_heads == KH && a.key_dim == D && a.value_dim == D &&
        a.N >= 1 && a.N <= c.max_queries && a.window == W &&
        uint64_t(a.start_position) + a.N <= UINT32_MAX &&
        (has_bidir ? (uint64_t(a.start_position) + a.N <= a.kv_end && a.bidir_end <= a.kv_end &&
                      uint64_t(a.kv_end) - first <= uint64_t(W) + uint64_t(c.max_queries) - 1)
                   : (uint64_t(a.start_position) + a.N == a.kv_end)) &&
        a.kv_begin <= first && uint64_t(a.kv_end) - a.kv_begin <= a.capacity &&
        (a.ring || a.capacity >= a.kv_end) && a.max_splits >= 1 && a.max_splits <= 64 &&
        size_t(a.capacity) <= SIZE_MAX / (KH * D * sizeof(float)));
}
namespace detail {
void blas_local_attention(rocblas_handle handle, const BlasLocalAttentionConfig& c, void* ws,
    size_t bytes, hipStream_t stream, const float* q, const __half* k, const __half* v, float* out,
    const PrefillAttention& a, hipFunction_t native_pv, hipFunction_t native_qk,
    LocalLtState* lt, void* lt_ws, size_t lt_ws_bytes) {
    run(handle, c, ws, bytes, stream, q, k, v, out, a, native_pv, native_qk, lt, lt_ws, lt_ws_bytes);
}
void blas_local_attention(rocblas_handle handle, const BlasLocalAttentionConfig& c, void* ws,
    size_t bytes, hipStream_t stream, const float* q, const float* k, const float* v, float* out,
    const PrefillAttention& a, hipFunction_t native_pv, hipFunction_t native_qk,
    LocalLtState* lt, void* lt_ws, size_t lt_ws_bytes) {
    run(handle, c, ws, bytes, stream, q, k, v, out, a, native_pv, native_qk, lt, lt_ws, lt_ws_bytes);
}
void blas_local_attention_quant(rocblas_handle handle, const BlasLocalAttentionConfig& c, void* ws,
    size_t bytes, hipStream_t stream, const float* q, const void* k, const void* v,
    KvFormat k_fmt, KvFormat v_fmt, float* out, const PrefillAttention& a,
    LocalLtState* lt, void* lt_ws, size_t lt_ws_bytes) {
    if (k_fmt == KvFormat::f16 && v_fmt == KvFormat::f16) {
        run(handle, c, ws, bytes, stream, q, static_cast<const __half*>(k), static_cast<const __half*>(v),
            out, a, nullptr, nullptr, lt, lt_ws, lt_ws_bytes);
        return;
    }
    if (k_fmt == KvFormat::f32 && v_fmt == KvFormat::f32) {
        run(handle, c, ws, bytes, stream, q, static_cast<const float*>(k), static_cast<const float*>(v),
            out, a, nullptr, nullptr, lt, lt_ws, lt_ws_bytes);
        return;
    }
    BlasLocalAttention::validate(a, c);
    const detail::BlasLocalAttentionLayout l(c);
    require(c.enabled && bytes >= l.blas);
    const size_t qb = size_t(a.N) * H * D * sizeof(float);
    const size_t kb = size_t(a.capacity) * KH * kv_head_row_bytes(k_fmt, D);
    const size_t vb = size_t(a.capacity) * KH * kv_head_row_bytes(v_fmt, D);
    const Range ranges[] = {range(q, qb, alignof(float)), range(k, kb, 1), range(v, vb, 1),
        range(out, qb, alignof(float)), range(ws, bytes, 256)};
    disjoint(ranges, 5);
    hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
    require(capture == hipStreamCaptureStatusNone);
    const int rows = a.N * G, count = int(a.kv_end - first_token(a));
    const uint32_t first = first_token(a);
    const uint32_t first_slot = a.ring ? uint32_t(first % a.capacity) : first;
    const bool q_vec4 = (reinterpret_cast<uintptr_t>(q) & 15) == 0;
    const bool out_vec4 = (reinterpret_cast<uintptr_t>(out) & 15) == 0;
    const float one = 1, zero = 0;
    const auto* kb_ptr = static_cast<const unsigned char*>(k);
    const auto* vb_ptr = static_cast<const unsigned char*>(v);
    const bool has_bidir = a.bidir_begin < a.bidir_end;

    if (c.online_softmax && local_wmma_enabled() && lt && lt->handle) {
        const int rows_pad = (rows + 15) & ~15;
        const int count_pad = (count + 15) & ~15;
        auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };
        size_t off = 0;
        const size_t q_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(__half));
        const size_t k_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
        const size_t v_off = off; off += align256(size_t(KH) * count_pad * D * sizeof(__half));
        const size_t s_off = off; off += align256(size_t(KH) * rows_pad * count_pad * sizeof(float));
        const size_t a_off = off; off += align256(size_t(KH) * rows_pad * D * sizeof(float));
        if (off <= bytes) {
            if (!lt->discovered) {
                lt->ensure_discovered(ws, bytes, lt_ws, lt_ws_bytes, stream, rows_pad, count_pad);
            }
            auto* qk_plan = lt->get_plan(0, count_pad, rows_pad, D, D, D, count_pad,
                                         int64_t(count_pad) * D, int64_t(rows_pad) * D, int64_t(count_pad) * rows_pad);
            auto* pv_plan = lt->get_plan(1, D, rows_pad, count_pad, D, 2 * count_pad, D,
                                         int64_t(count_pad) * D, int64_t(2 * count_pad) * rows_pad, int64_t(rows_pad) * D);
            if (qk_plan && pv_plan && qk_plan->ws <= lt_ws_bytes && pv_plan->ws <= lt_ws_bytes) {
                auto* base = static_cast<unsigned char*>(ws);
                auto* pq_h = reinterpret_cast<__half*>(base + q_off);
                auto* pk_h = reinterpret_cast<__half*>(base + k_off);
                auto* pv_h = reinterpret_cast<__half*>(base + v_off);
                auto* sc_f = reinterpret_cast<float*>(base + s_off);
                auto* ac_f = reinterpret_cast<float*>(base + a_off);
                if (q_vec4) pack_query_local_half<true><<<dim3((rows_pad + 3) / 4, KH), 64, 0, stream>>>(q, pq_h, rows, rows_pad);
                else pack_query_local_half<false><<<dim3(rows_pad, KH), B, 0, stream>>>(q, pq_h, rows, rows_pad);
                gather_kv_local_quant_half<<<dim3(count_pad, KH), B, 0, stream>>>(
                    kb_ptr, vb_ptr, pk_h, pv_h, k_fmt, v_fmt, first_slot, count, count_pad, a.capacity, a.ring);
                hip_check(hipGetLastError());
                if (hipblasLtMatmul(lt->handle, qk_plan->op, &one, pk_h, qk_plan->a, pq_h, qk_plan->b,
                                    &zero, sc_f, qk_plan->c, sc_f, qk_plan->c, &qk_plan->algo,
                                    lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("BlasLocalAttention hipBLASLt quant QK failed");
                if (!has_bidir && rows == 1024 && count == 1535)
                    softmax_local_half_sat1536<<<dim3(rows, KH), B, 0, stream>>>(sc_f);
                else
                    softmax_local_half<<<dim3(rows_pad, KH), B, 0, stream>>>(sc_f, rows, rows_pad, count, count_pad, first, a.start_position, a.bidir_begin, a.bidir_end);
                hip_check(hipGetLastError());
                if (hipblasLtMatmul(lt->handle, pv_plan->op, &one, pv_h, pv_plan->a, sc_f, pv_plan->b,
                                    &zero, ac_f, pv_plan->c, ac_f, pv_plan->c, &pv_plan->algo,
                                    lt_ws, lt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS)
                    throw std::runtime_error("BlasLocalAttention hipBLASLt quant PV failed");
                if (out_vec4) unpack<true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(ac_f, out, rows, rows_pad);
                else unpack<false><<<dim3(rows, KH), B, 0, stream>>>(ac_f, out, rows, rows_pad);
                hip_check(hipGetLastError());
                return;
            }
        }
    }

    require(handle != nullptr);
    BlasLocalAttentionConfig fp32_cfg = c;
    fp32_cfg.online_softmax = false;
    const detail::BlasLocalAttentionLayout fp32_l(fp32_cfg);
    require(bytes >= fp32_l.blas);
    auto at = [&](size_t offset) { return reinterpret_cast<float*>(static_cast<unsigned char*>(ws) + offset); };
    float *pq = at(fp32_l.q), *pk = at(fp32_l.k), *pv = at(fp32_l.v), *scores = at(fp32_l.scores), *acc = at(fp32_l.acc);
    if (q_vec4) pack_query<false, true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(q, pq, rows);
    else pack_query<false, false><<<dim3(rows, KH), B, 0, stream>>>(q, pq, rows);
    gather_kv_local_quant_f32<<<dim3(count, KH), B, 0, stream>>>(
        kb_ptr, vb_ptr, pk, pv, k_fmt, v_fmt, first_slot, count, a.capacity, a.ring);
    hip_check(hipGetLastError());
    blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_transpose, rocblas_operation_none,
        count, rows, D, &one, pk, D, rocblas_stride(count) * D, pq, D, rocblas_stride(rows) * D,
        &zero, scores, count, rocblas_stride(count) * rows, KH));
    if (count >= W) softmax_register<<<dim3(rows, KH), B, 0, stream>>>(scores, rows, count, first, a.start_position, a.bidir_begin, a.bidir_end);
    else softmax<<<dim3(rows, KH), B, 0, stream>>>(scores, rows, count, first, a.start_position, a.bidir_begin, a.bidir_end);
    hip_check(hipGetLastError());
    blas_check(rocblas_sgemm_strided_batched(handle, rocblas_operation_none, rocblas_operation_none,
        D, rows, count, &one, pv, D, rocblas_stride(count) * D, scores, count, rocblas_stride(count) * rows,
        &zero, acc, D, rocblas_stride(rows) * D, KH));
    if (out_vec4) unpack<true><<<dim3((rows + 3) / 4, KH), 64, 0, stream>>>(acc, out, rows, rows);
    else unpack<false><<<dim3(rows, KH), B, 0, stream>>>(acc, out, rows, rows);
    hip_check(hipGetLastError());
}
} // namespace detail
struct BlasLocalAttention::Impl {
    BlasLocalAttentionConfig config;
    detail::BlasLocalAttentionLayout layout;
    void* workspace;
    hipStream_t stream;
    int device = -1;
    rocblas_handle handle = nullptr;
    detail::LocalPvModule native_pv;
    detail::LocalLtPtr lt;
    Impl(const BlasLocalAttentionConfig& c, void* p, hipStream_t s) : config(c), layout(c), workspace(p), stream(s) {}
    ~Impl() { if (handle) (void)rocblas_destroy_handle(handle); }
    template<class S> void enqueue(const float* q, const S* k, const S* v, float* out, const PrefillAttention& a) {
        BlasLocalAttention::validate(a, config);
        int current; hip_check(hipGetDevice(&current)); require(current == device);
        const Range r[] = {range(q, size_t(std::max(0, a.N)) * H * D * sizeof(float), alignof(float)),
            range(k, size_t(a.capacity) * KH * D * sizeof(S), alignof(S)),
            range(v, size_t(a.capacity) * KH * D * sizeof(S), alignof(S)),
            range(out, size_t(std::max(0, a.N)) * H * D * sizeof(float), alignof(float)),
            range(workspace, layout.total, 256)};
        disjoint(r, 5);
        void* lt_ws = static_cast<unsigned char*>(workspace) + layout.blas;
        detail::blas_local_attention(handle, config, workspace, layout.blas, stream, q, k, v, out, a,
                                     native_pv.function(), native_pv.qk(),
                                     lt.get(), lt_ws, config.blas_workspace_bytes);
    }
};
BlasLocalAttention::BlasLocalAttention(const BlasLocalAttentionConfig& c, void* ws, size_t bytes, hipStream_t stream) {
    const size_t need = workspace_bytes(c);
    require(c.enabled && bytes >= need); (void)range(ws, need, 256);
    auto p = std::make_unique<Impl>(c, ws, stream);
    hip_check(hipGetDevice(&p->device));
    hipDeviceProp_t prop{}; hip_check(hipGetDeviceProperties(&prop, p->device));
    require(prop.warpSize == 32);
    hipStreamCaptureStatus capture; hip_check(hipStreamIsCapturing(stream, &capture));
    require(capture == hipStreamCaptureStatusNone);
    blas_check(rocblas_create_handle(&p->handle));
    blas_check(rocblas_set_workspace(p->handle, static_cast<unsigned char*>(ws) + p->layout.blas, c.blas_workspace_bytes));
    blas_check(rocblas_set_stream(p->handle, stream));
    blas_check(rocblas_set_pointer_mode(p->handle, rocblas_pointer_mode_host));
    blas_check(rocblas_set_atomics_mode(p->handle, rocblas_atomics_not_allowed));
    blas_check(rocblas_set_math_mode(p->handle, rocblas_default_math));
    if (c.max_queries == 512) p->native_pv.load_supported(c.native_pv, c.native_qk);
    if (c.online_softmax) {
        p->lt = detail::create_local_lt(c.blas_workspace_bytes);
        if (p->lt && local_wmma_enabled()) {
            p->lt->ensure_discovered(ws, p->layout.blas,
                                     static_cast<unsigned char*>(ws) + p->layout.blas,
                                     c.blas_workspace_bytes, stream);
        }
    }
    impl_ = std::move(p);
}
BlasLocalAttention::~BlasLocalAttention() = default;
void BlasLocalAttention::enqueue(const float* q, const __half* k, const __half* v, float* out, const PrefillAttention& a) {
    impl_->enqueue(q, k, v, out, a);
}
void BlasLocalAttention::enqueue(const float* q, const float* k, const float* v, float* out, const PrefillAttention& a) {
    impl_->enqueue(q, k, v, out, a);
}
} // namespace g4::gpu
