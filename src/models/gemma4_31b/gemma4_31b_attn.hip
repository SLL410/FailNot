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

constexpr double kInvTwoPi = 0.15915494309189533577;
constexpr double kTwoPi    = 6.28318530717958647692;

void check_hip(hipError_t e) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("gemma4_31b_attn HIP: ") + hipGetErrorString(e));
    }
}

void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("gemma4_31b_attn: ") + msg);
}

__device__ __forceinline__ float wave_sum_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float wave_max_32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, 32));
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

__device__ __forceinline__ float block_max_256(float v) {
    __shared__ float s_wave[8];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    v = wave_max_32(v);
    if (lane == 0) s_wave[wave] = v;
    __syncthreads();
    float total = -INFINITY;
    if (wave == 0) {
        total = (lane < 8) ? s_wave[lane] : -INFINITY;
        total = wave_max_32(total);
        if (lane == 0) s_wave[0] = total;
    }
    __syncthreads();
    const float result = s_wave[0];
    __syncthreads();
    return result;
}

// High-precision range-reduced sin/cos for positions up to 262144+.
__device__ __forceinline__ void rope_sincos_exact(uint32_t pos, double inv_2pi_omega,
                                                  float& sn, float& cs) {
    const double turns = double(pos) * inv_2pi_omega;
    const float rad = float((turns - floor(turns)) * kTwoPi);
    __sincosf(rad, &sn, &cs);
}

// Store 1 head row (D = 256 or 512) from registers/shared into KvFormat row.
// Requires blockDim.x == 256 (8 waves x 32 lanes; each wave handles one 32-element block per pass).
// Layout matches include/g4/kv_format.hpp and src/kv_quant.hip 100%.
template<KvFormat Fmt>
__device__ __forceinline__ void store_kv_head_256(const float* __restrict__ src,
                                                  unsigned char* __restrict__ dst,
                                                  int dim) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int passes = dim >> 8; // 1 for 256, 2 for 512
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const int blk = (p << 3) + wave;
        const float v = src[d];
        if constexpr (Fmt == KvFormat::f32) {
            reinterpret_cast<float*>(dst)[d] = v;
        } else if constexpr (Fmt == KvFormat::f16) {
            reinterpret_cast<__half*>(dst)[d] = __float2half_rn(v);
        } else if constexpr (Fmt == KvFormat::q8_0) {
            const float amax = wave_max_32(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = max(-127, min(127, q));
            reinterpret_cast<int8_t*>(dst)[d] = static_cast<int8_t>(q);
            if (lane == 0) reinterpret_cast<__half*>(dst + dim)[blk] = hs;
        } else if constexpr (Fmt == KvFormat::q4_0) {
            const float amax = wave_max_32(fabsf(v));
            const __half hs = __float2half_rn(amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f);
            const float rs = __half2float(hs);
            const float inv = rs > 0.0f ? (1.0f / rs) : 0.0f;
            int q = __float2int_rn(v * inv);
            q = max(-7, min(7, q)) + 8;
            const int q_hi = __shfl_down(q, 1, 32);
            if ((lane & 1) == 0) {
                dst[(blk << 4) + (lane >> 1)] = static_cast<uint8_t>((q & 0xFu) | ((q_hi & 0xFu) << 4));
            }
            if (lane == 0) reinterpret_cast<__half*>(dst + (dim >> 1))[blk] = hs;
        }
    }
}

// Runtime-format store helper (avoids exponential template bloat in KV-store kernels).
__device__ __forceinline__ void store_kv_head_rt(const float* __restrict__ src,
                                                 unsigned char* __restrict__ dst,
                                                 int dim, KvFormat fmt) {
    switch (fmt) {
        case KvFormat::f16:  store_kv_head_256<KvFormat::f16>(src, dst, dim); break;
        case KvFormat::f32:  store_kv_head_256<KvFormat::f32>(src, dst, dim); break;
        case KvFormat::q8_0: store_kv_head_256<KvFormat::q8_0>(src, dst, dim); break;
        case KvFormat::q4_0: store_kv_head_256<KvFormat::q4_0>(src, dst, dim); break;
    }
}

// Load element d = blk * 32 + lane from a KV head row of format Fmt.
template<KvFormat Fmt, int Dim>
__device__ __forceinline__ float load_kv_elem(const unsigned char* __restrict__ row, int d) {
    if constexpr (Fmt == KvFormat::f32) {
        return reinterpret_cast<const float*>(row)[d];
    } else if constexpr (Fmt == KvFormat::f16) {
        return __half2float(reinterpret_cast<const __half*>(row)[d]);
    } else if constexpr (Fmt == KvFormat::q8_0) {
        const float s = __half2float(reinterpret_cast<const __half*>(row + Dim)[d >> 5]);
        return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
    } else { // q4_0
        const float s = __half2float(reinterpret_cast<const __half*>(row + (Dim >> 1))[d >> 5]);
        const uint8_t b = row[d >> 1];
        const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
        return float(q) * s;
    }
}

__device__ __forceinline__ float load_kv_elem_rt(const unsigned char* __restrict__ row,
                                                 int dim, int d, KvFormat fmt) {
    switch (fmt) {
        case KvFormat::f16:  return __half2float(reinterpret_cast<const __half*>(row)[d]);
        case KvFormat::f32:  return reinterpret_cast<const float*>(row)[d];
        case KvFormat::q8_0: {
            const float s = __half2float(reinterpret_cast<const __half*>(row + dim)[d >> 5]);
            return float(reinterpret_cast<const int8_t*>(row)[d]) * s;
        }
        case KvFormat::q4_0: {
            const float s = __half2float(reinterpret_cast<const __half*>(row + (dim >> 1))[d >> 5]);
            const uint8_t b = row[d >> 1];
            const int q = ((d & 1) ? int(b >> 4) : int(b & 0xFu)) - 8;
            return float(q) * s;
        }
    }
    return 0.0f;
}

struct Offsets8 { int64_t o[kGemma4_31B_MaxBatch]; };
struct Sessions8 { uint32_t s[kGemma4_31B_MaxBatch]; };

Offsets8 pack_offsets(const int64_t src[kGemma4_31B_MaxBatch]) {
    Offsets8 r{};
    for (int i = 0; i < kGemma4_31B_MaxBatch; ++i) r.o[i] = src[i];
    return r;
}

Sessions8 pack_sessions(const uint32_t src[kGemma4_31B_MaxBatch]) {
    Sessions8 r{};
    for (int i = 0; i < kGemma4_31B_MaxBatch; ++i) r.s[i] = src[i];
    return r;
}

__device__ __forceinline__ uint32_t resolve_kv_slot(uint32_t pos, uint32_t capacity, bool ring,
                                                    const int32_t* __restrict__ page_table,
                                                    uint32_t page_table_stride, uint32_t session) {
    if (page_table) {
        const int32_t phys_page = page_table[size_t(session) * page_table_stride + (pos >> kKvPageShift)];
        return (uint32_t(phys_page) << kKvPageShift) | (pos & kKvPageMask);
    }
    return ring ? (pos % capacity) : pos;
}

// ============================================================================
// 1. QKV Norm + RoPE + KV Store Kernels (Local SWA, Global k_eq_v, MTP Q-only)
// ============================================================================

// Shared helper: 1 CTA (256 threads) transforms 1 head vector of length D (256 or 512):
//   RMSNorm (optional weight) -> NeoX RoPE (optional proportional factors) into s_tmp[D].
__device__ __forceinline__ void norm_and_rope_to_smem(const float* __restrict__ src,
                                                      const float* __restrict__ norm_w,
                                                      const float* __restrict__ rope_freqs,
                                                      float* __restrict__ s_buf,
                                                      int dim, uint32_t pos,
                                                      float eps, double rope_base,
                                                      bool apply_rope, bool prop_default_64) {
    const int tid = threadIdx.x;
    const int passes = dim >> 8; // 1 for 256, 2 for 512
    float sum_sq = 0.0f;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float v = src[d];
        s_buf[d] = v;
        sum_sq = __builtin_fmaf(v, v, sum_sq);
    }
    const float inv = rsqrtf(block_sum_256(sum_sq) / float(dim) + eps);
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float n = s_buf[d] * inv;
        s_buf[d] = norm_w ? (n * norm_w[d]) : n;
    }
    __syncthreads();

    if (apply_rope) {
        const int half = dim >> 1; // 128 for D=256, 256 for D=512
        if (tid < half) {
            bool do_rot = true;
            double factor = 1.0;
            if (rope_freqs) {
                const float f = rope_freqs[tid];
                if (f >= 1e20f) {
                    do_rot = false;
                } else {
                    factor = double(f);
                }
            } else if (prop_default_64 && tid >= 64) {
                do_rot = false;
            }
            if (do_rot) {
                const double omega = pow(rope_base, -2.0 * double(tid) / double(dim)) / factor;
                float sn, cs;
                rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
                const float x0 = s_buf[tid];
                const float x1 = s_buf[tid + half];
                s_buf[tid]        = x0 * cs - x1 * sn;
                s_buf[tid + half] = x0 * sn + x1 * cs;
            }
        }
        __syncthreads();
    }
}

// Local SWA fused Q/K/V norm + NeoX RoPE + KV store.
// Grid: (batch, query_heads + 2 * kv_heads) where:
//   head_idx < QH             -> Q head (in-place norm + RoPE)
//   QH <= head_idx < QH+KVH   -> K head (norm + RoPE -> store cache_k)
//   QH+KVH <= head_idx        -> V head (unweighted norm -> store cache_v)
__global__ __launch_bounds__(256)
void qkv_norm_rope_kvstore_local_kernel(float* __restrict__ q,
                                        const float* __restrict__ k_raw,
                                        const float* __restrict__ v_raw,
                                        const float* __restrict__ q_norm_w,
                                        const float* __restrict__ k_norm_w,
                                        unsigned char* __restrict__ cache_k,
                                        unsigned char* __restrict__ cache_v,
                                        const uint32_t* __restrict__ d_positions,
                                        uint32_t start_position,
                                        int qh, int kvh, int dim,
                                        uint32_t capacity, bool ring,
                                        bool separate_caches, bool stage_write,
                                        KvFormat k_fmt, KvFormat v_fmt,
                                        float eps, double rope_base,
                                        Offsets8 k_offs, Offsets8 v_offs) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int hidx = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_positions ? d_positions[row] : (start_position + uint32_t(row));
    const int sess_slot = (separate_caches && row < kGemma4_31B_MaxBatch) ? row : 0;

    if (hidx < qh) {
        if (!q) return;
        float* qp = q + (size_t(row) * qh + hidx) * dim;
        norm_and_rope_to_smem(qp, q_norm_w, nullptr, s_buf, dim, pos, eps, rope_base, true, false);
        const int passes = dim >> 8;
        for (int p = 0; p < passes; ++p) {
            const int d = (p << 8) + tid;
            qp[d] = s_buf[d];
        }
    } else if (hidx < qh + kvh) {
        if (!stage_write && !ring && pos >= capacity) return;
        if (stage_write && uint32_t(row) >= capacity) return;
        const int kh = hidx - qh;
        const float* kp = k_raw + (size_t(row) * kvh + kh) * dim;
        norm_and_rope_to_smem(kp, k_norm_w, nullptr, s_buf, dim, pos, eps, rope_base, true, false);
        const uint32_t slot = stage_write ? uint32_t(row) : (ring ? (pos % capacity) : pos);
        const size_t row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
        unsigned char* dst = cache_k + (stage_write ? 0 : k_offs.o[sess_slot])
                           + (size_t(slot) * kvh + kh) * row_bytes;
        store_kv_head_rt(s_buf, dst, dim, k_fmt);
    } else {
        if (!stage_write && !ring && pos >= capacity) return;
        if (stage_write && uint32_t(row) >= capacity) return;
        const int kh = hidx - (qh + kvh);
        const float* vp = v_raw + (size_t(row) * kvh + kh) * dim;
        // V uses unweighted RMSNorm and NO RoPE!
        norm_and_rope_to_smem(vp, nullptr, nullptr, s_buf, dim, pos, eps, rope_base, false, false);
        const uint32_t slot = stage_write ? uint32_t(row) : (ring ? (pos % capacity) : pos);
        const size_t row_bytes = kv_head_row_bytes(v_fmt, uint32_t(dim));
        unsigned char* dst = cache_v + (stage_write ? 0 : v_offs.o[sess_slot])
                           + (size_t(slot) * kvh + kh) * row_bytes;
        store_kv_head_rt(s_buf, dst, dim, v_fmt);
    }
}

// Global Full-layer fused Q/K norm + proportional RoPE + single-tensor k_eq_v (or dual-KV) store.
// Grid: (batch, query_heads + kv_heads).
__global__ __launch_bounds__(256)
void qkv_norm_rope_kvstore_global_kernel(float* __restrict__ q,
                                         const float* __restrict__ k_raw,
                                         const float* __restrict__ q_norm_w,
                                         const float* __restrict__ k_norm_w,
                                         const float* __restrict__ rope_freqs,
                                         unsigned char* __restrict__ cache_s,
                                         unsigned char* __restrict__ cache_v_dual,
                                         const uint32_t* __restrict__ d_positions,
                                         uint32_t start_position,
                                         int qh, int kvh, int dim,
                                         uint32_t capacity, bool separate_caches,
                                         bool keqv, KvFormat k_fmt, KvFormat v_fmt,
                                         float eps, double rope_base,
                                         Offsets8 k_offs, Offsets8 v_offs,
                                         const int32_t* __restrict__ page_table,
                                         uint32_t page_table_stride,
                                         Sessions8 sessions) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int hidx = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_positions ? d_positions[row] : (start_position + uint32_t(row));
    const int sess_slot = (separate_caches && row < kGemma4_31B_MaxBatch) ? row : 0;

    if (hidx < qh) {
        if (!q) return;
        float* qp = q + (size_t(row) * qh + hidx) * dim;
        norm_and_rope_to_smem(qp, q_norm_w, rope_freqs, s_buf, dim, pos, eps, rope_base, true, true);
        const int passes = dim >> 8;
        for (int p = 0; p < passes; ++p) {
            const int d = (p << 8) + tid;
            qp[d] = s_buf[d];
        }
    } else {
        if (!page_table && pos >= capacity) return;
        const int kh = hidx - qh;
        const float* kp = k_raw + (size_t(row) * kvh + kh) * dim;
        const uint32_t slot = resolve_kv_slot(pos, capacity, false, page_table, page_table_stride,
                                              sessions.s[sess_slot]);

        // Step 1: Compute unit-RMS S = rms_norm(k_raw, nullptr, eps) in s_buf[0..dim-1].
        norm_and_rope_to_smem(kp, nullptr, nullptr, s_buf, dim, pos, eps, rope_base, false, true);

        if (keqv) {
            // Single-tensor k_eq_v: store ONLY S into cache_s!
            const size_t s_row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
            unsigned char* dst_s = cache_s + (page_table ? 0 : k_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * s_row_bytes;
            store_kv_head_rt(s_buf, dst_s, dim, k_fmt);
        } else {
            // Dual-KV A/B fallback: store S into cache_v_dual, then apply w_k_norm + RoPE -> cache_s!
            const size_t v_row_bytes = kv_head_row_bytes(v_fmt, uint32_t(dim));
            unsigned char* dst_v = cache_v_dual + (page_table ? 0 : v_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * v_row_bytes;
            store_kv_head_rt(s_buf, dst_v, dim, v_fmt);
            __syncthreads();

            const int passes = dim >> 8;
            if (k_norm_w) {
                for (int p = 0; p < passes; ++p) {
                    const int d = (p << 8) + tid;
                    s_buf[d] *= k_norm_w[d];
                }
                __syncthreads();
            }
            const int half = dim >> 1;
            if (tid < half) {
                bool do_rot = true;
                double factor = 1.0;
                if (rope_freqs) {
                    const float f = rope_freqs[tid];
                    if (f >= 1e20f) do_rot = false;
                    else factor = double(f);
                } else if (tid >= 64) {
                    do_rot = false;
                }
                if (do_rot) {
                    const double omega = pow(rope_base, -2.0 * double(tid) / double(dim)) / factor;
                    float sn, cs;
                    rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
                    const float x0 = s_buf[tid];
                    const float x1 = s_buf[tid + half];
                    s_buf[tid]        = x0 * cs - x1 * sn;
                    s_buf[tid + half] = x0 * sn + x1 * cs;
                }
            }
            __syncthreads();
            const size_t k_row_bytes = kv_head_row_bytes(k_fmt, uint32_t(dim));
            unsigned char* dst_k = cache_s + (page_table ? 0 : k_offs.o[sess_slot])
                                 + (size_t(slot) * kvh + kh) * k_row_bytes;
            store_kv_head_rt(s_buf, dst_k, dim, k_fmt);
        }
    }
}

__global__ __launch_bounds__(256)
void q_norm_rope_mtp_kernel(float* __restrict__ q,
                            const float* __restrict__ q_norm_w,
                            const float* __restrict__ rope_freqs,
                            const uint32_t* __restrict__ d_pos,
                            int qh, int dim, float eps, double rope_base) {
    __shared__ float s_buf[512];
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = d_pos[row];

    float* qp = q + (size_t(row) * qh + h) * dim;
    norm_and_rope_to_smem(qp, q_norm_w, rope_freqs, s_buf, dim, pos, eps, rope_base, true, false);
    const int passes = dim >> 8;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        qp[d] = s_buf[d];
    }
}

// ============================================================================
// 2. Decode / Verify / MTP Attention Kernels (Local SWA & Global k_eq_v)
// ============================================================================

// Computes [kv_start, kv_end) and validates bounds for query position `pos`.
// Returns false on invalid position (caller writes NAN).
__device__ __forceinline__ bool compute_kv_range(uint32_t pos, uint32_t kv_begin, uint32_t window,
                                                 uint32_t capacity, bool ring, bool has_page_table,
                                                 bool exclusive_kv_end,
                                                 uint32_t& out_start, uint32_t& out_end) {
    if (exclusive_kv_end) {
        // MTP: target KV holds [kv_begin, pos). pos itself is NOT in KV yet.
        // For local SWA, pos - p_k < window  <=>  p_k >= pos + 1 - window.
        if (!ring && !has_page_table && pos > capacity) return false;
        if (pos <= kv_begin) {
            out_start = pos;
            out_end = pos;
            return true;
        }
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1 > window) {
            const uint32_t ws = pos + 1 - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos;
        return true;
    } else {
        // Target decode / verify: attend [max(kv_begin, pos + 1 - window), pos + 1).
        if (pos < kv_begin) return false;
        if (!ring && !has_page_table && pos >= capacity) return false;
        uint32_t s = kv_begin;
        if (window > 0 && pos + 1 > window) {
            const uint32_t ws = pos + 1 - window;
            if (ws > s) s = ws;
        }
        out_start = s;
        out_end = pos + 1;
        return true;
    }
}

// Local SWA Decode / Verify / MTP Attention:
// QH=32, KVH=16, D=256, G=2, W=1024, B=1..8.
// 2 waves (64 threads) per CTA -> both query heads sharing 1 KV head execute on the same CU!
// Each lane owns 8 elements: d = blk * 32 + lane (blk = 0..7) -> 100% coalesced!
template<KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(64)
void decode_attn_local_split_kernel(const float* __restrict__ q,
                                    const unsigned char* __restrict__ ck,
                                    const unsigned char* __restrict__ cv,
                                    const uint32_t* __restrict__ d_pos,
                                    float* __restrict__ out_or_partials,
                                    int qh, int kvh, uint32_t capacity,
                                    uint32_t kv_begin, uint32_t window,
                                    bool ring, bool separate_caches, bool exclusive_kv_end,
                                    int splits, Offsets8 k_offs, Offsets8 v_offs) {
    constexpr int D = 256;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int wave = threadIdx.x >> 5; // 0..1 (G = 2)
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;
    const int q_head = kh * g + wave;

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0, range_end = 0;
    const bool valid = compute_kv_range(pos, kv_begin, window, capacity, ring, false,
                                        exclusive_kv_end, range_start, range_end);

    if (!valid) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) dst[blk * 32 + lane] = NAN;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) part[2 + blk * 32 + lane] = NAN;
        }
        return;
    }

    const uint32_t total_keys = range_end - range_start;
    const uint32_t chunk = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk) : k0;

    if (k0 >= k1) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) dst[blk * 32 + lane] = 0.0f;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = -INFINITY; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 8; ++blk) part[2 + blk * 32 + lane] = 0.0f;
        }
        return;
    }

    const float* qp = q + (size_t(b) * qh + q_head) * D;
    float q_reg[8];
    #pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
        q_reg[blk] = qp[blk * 32 + lane];
    }

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* ck_base = ck + k_offs.o[sess_slot];
    const unsigned char* cv_base = cv + v_offs.o[sess_slot];
    const size_t k_row_bytes = kv_head_row_bytes(KFmt, D);
    const size_t v_row_bytes = kv_head_row_bytes(VFmt, D);

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8]{};

    for (uint32_t pk = k0; pk < k1; ++pk) {
        const uint32_t slot = ring ? (pk % capacity) : pk;
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck_base + row_idx * k_row_bytes;
        const unsigned char* v_row = cv_base + row_idx * v_row_bytes;

        float dot = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float kv = load_kv_elem<KFmt, D>(k_row, blk * 32 + lane);
            dot = __builtin_fmaf(q_reg[blk], kv, dot);
        }
        const float score = wave_sum_32(dot);

        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l = l * alpha + w;
        m = m_new;

        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const float vv = load_kv_elem<VFmt, D>(v_row, blk * 32 + lane);
            acc[blk] = __builtin_fmaf(w, vv, acc[blk] * alpha);
        }
    }

    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            dst[blk * 32 + lane] = acc[blk] * inv_l;
        }
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
        if (lane == 0) {
            part[0] = m;
            part[1] = l;
        }
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            part[2 + blk * 32 + lane] = acc[blk];
        }
    }
}

// Global Single-Tensor k_eq_v Decode / Verify / MTP Attention:
// QH=32, KVH=4, D=512, G=8, B=1..8, linear or paged, FP16/F32/Q8_0/Q4_0!
// 8 waves (256 threads) per CTA -> all 8 query heads sharing 1 KV head execute on the SAME CU!
// Lane l owns 16 elements: d = blk * 32 + l (blk = 0..15):
//   - Rotating pairs (j=0..63): (blk=0, blk=8) and (blk=1, blk=9) -> ZERO cross-lane shuffle!
//   - Unrotated dims (384/512): blk=2..7 and blk=10..15 -> w_k_norm pre-multiplied into Q ONCE!
template<KvFormat SFmt>
__global__ __launch_bounds__(256)
void decode_attn_global_keqv_split_kernel(const float* __restrict__ q,
                                          const unsigned char* __restrict__ c_s,
                                          const float* __restrict__ w_k_norm,
                                          const uint32_t* __restrict__ d_pos,
                                          float* __restrict__ out_or_partials,
                                          int qh, int kvh, uint32_t capacity,
                                          uint32_t kv_begin, bool separate_caches,
                                          bool exclusive_kv_end, int splits,
                                          double rope_base, Offsets8 s_offs,
                                          const int32_t* __restrict__ page_table,
                                          uint32_t page_table_stride, Sessions8 sessions) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int wave = threadIdx.x >> 5; // 0..7 (G = 8)
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;
    const int q_head = kh * g + wave;

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0, range_end = 0;
    const bool valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                        page_table != nullptr, exclusive_kv_end,
                                        range_start, range_end);

    if (!valid) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = NAN;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = NAN;
        }
        return;
    }

    const uint32_t total_keys = range_end - range_start;
    const uint32_t chunk = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk) : k0;

    if (k0 >= k1) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = 0.0f;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = -INFINITY; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = 0.0f;
        }
        return;
    }

    // Load Q[16] and pre-multiply w_k_norm into the 12 unrotated elements (blk 2..7, 10..15) ONCE!
    const float* qp = q + (size_t(b) * qh + q_head) * D;
    float q_reg[16];
    #pragma unroll
    for (int blk = 0; blk < 16; ++blk) {
        const int d = blk * 32 + lane;
        float qv = qp[d];
        const bool is_rot = (blk == 0 || blk == 1 || blk == 8 || blk == 9);
        if (!is_rot && w_k_norm) {
            qv *= w_k_norm[d];
        }
        q_reg[blk] = qv;
    }

    // Load the 4 rotating w_k_norm weights for pairs (0, 8) and (1, 9).
    const float wk0 = w_k_norm ? w_k_norm[0 * 32 + lane] : 1.0f;
    const float wk1 = w_k_norm ? w_k_norm[1 * 32 + lane] : 1.0f;
    const float wk8 = w_k_norm ? w_k_norm[8 * 32 + lane] : 1.0f;
    const float wk9 = w_k_norm ? w_k_norm[9 * 32 + lane] : 1.0f;

    // Precompute the 2 proportional RoPE frequencies for this lane ONCE!
    const double inv2pi_w0 = pow(rope_base, -2.0 * double(lane) / 512.0) * kInvTwoPi;
    const double inv2pi_w1 = pow(rope_base, -2.0 * double(32 + lane) / 512.0) * kInvTwoPi;

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* cs_base = page_table ? c_s : (c_s + s_offs.o[sess_slot]);
    const uint32_t session_id = sessions.s[sess_slot];
    const size_t s_row_bytes = kv_head_row_bytes(SFmt, D);

    float m = -INFINITY;
    float l = 0.0f;
    float acc[16]{};

    for (uint32_t pk = k0; pk < k1; ++pk) {
        const uint32_t slot = resolve_kv_slot(pk, capacity, false, page_table,
                                              page_table_stride, session_id);
        const unsigned char* s_row = cs_base + (size_t(slot) * kvh + kh) * s_row_bytes;

        float s_reg[16];
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            s_reg[blk] = load_kv_elem<SFmt, D>(s_row, blk * 32 + lane);
        }

        // On-the-fly 64-pair proportional RoPE + w_k_norm for pairs (0, 8) and (1, 9):
        float sn0, cs0, sn1, cs1;
        rope_sincos_exact(pk, inv2pi_w0, sn0, cs0);
        rope_sincos_exact(pk, inv2pi_w1, sn1, cs1);

        const float a0 = s_reg[0] * wk0;
        const float b0 = s_reg[8] * wk8;
        const float k0_rot = a0 * cs0 - b0 * sn0;
        const float k8_rot = a0 * sn0 + b0 * cs0;

        const float a1 = s_reg[1] * wk1;
        const float b1 = s_reg[9] * wk9;
        const float k1_rot = a1 * cs1 - b1 * sn1;
        const float k9_rot = a1 * sn1 + b1 * cs1;

        float dot = 0.0f;
        dot = __builtin_fmaf(q_reg[0], k0_rot, dot);
        dot = __builtin_fmaf(q_reg[1], k1_rot, dot);
        dot = __builtin_fmaf(q_reg[8], k8_rot, dot);
        dot = __builtin_fmaf(q_reg[9], k9_rot, dot);
        // Unrotated 12 elements: w_k_norm already folded into q_reg!
        #pragma unroll
        for (int blk = 2; blk <= 7; ++blk) {
            dot = __builtin_fmaf(q_reg[blk], s_reg[blk], dot);
        }
        #pragma unroll
        for (int blk = 10; blk <= 15; ++blk) {
            dot = __builtin_fmaf(q_reg[blk], s_reg[blk], dot);
        }

        const float score = wave_sum_32(dot);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l = l * alpha + w;
        m = m_new;

        // V == S directly! Zero second cache read!
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            acc[blk] = __builtin_fmaf(w, s_reg[blk], acc[blk] * alpha);
        }
    }

    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            dst[blk * 32 + lane] = acc[blk] * inv_l;
        }
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
        if (lane == 0) {
            part[0] = m;
            part[1] = l;
        }
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            part[2 + blk * 32 + lane] = acc[blk];
        }
    }
}

// Global Dual-KV A/B Fallback Kernel (!p.keqv): reads pre-rotated K from c_s and V from c_v_dual.
template<KvFormat KFmt, KvFormat VFmt>
__global__ __launch_bounds__(256)
void decode_attn_global_dual_split_kernel(const float* __restrict__ q,
                                          const unsigned char* __restrict__ ck,
                                          const unsigned char* __restrict__ cv,
                                          const uint32_t* __restrict__ d_pos,
                                          float* __restrict__ out_or_partials,
                                          int qh, int kvh, uint32_t capacity,
                                          uint32_t kv_begin, bool separate_caches,
                                          bool exclusive_kv_end, int splits,
                                          Offsets8 k_offs, Offsets8 v_offs,
                                          const int32_t* __restrict__ page_table,
                                          uint32_t page_table_stride, Sessions8 sessions) {
    constexpr int D = 512;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int b  = blockIdx.z;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = qh / kvh;
    if (wave >= g) return;
    const int q_head = kh * g + wave;

    const uint32_t pos = d_pos[b];
    uint32_t range_start = 0, range_end = 0;
    const bool valid = compute_kv_range(pos, kv_begin, 0u, capacity, false,
                                        page_table != nullptr, exclusive_kv_end,
                                        range_start, range_end);

    if (!valid) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = NAN;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = NAN; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = NAN;
        }
        return;
    }

    const uint32_t total_keys = range_end - range_start;
    const uint32_t chunk = (total_keys + uint32_t(splits) - 1u) / uint32_t(splits);
    const uint32_t k0 = range_start + uint32_t(sp) * chunk;
    const uint32_t k1 = (k0 < range_end) ? min(range_end, k0 + chunk) : k0;

    if (k0 >= k1) {
        if (splits == 1) {
            float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = 0.0f;
        } else {
            float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
            if (lane == 0) { part[0] = -INFINITY; part[1] = 0.0f; }
            #pragma unroll
            for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = 0.0f;
        }
        return;
    }

    const float* qp = q + (size_t(b) * qh + q_head) * D;
    float q_reg[16];
    #pragma unroll
    for (int blk = 0; blk < 16; ++blk) q_reg[blk] = qp[blk * 32 + lane];

    const int sess_slot = (separate_caches && b < kGemma4_31B_MaxBatch) ? b : 0;
    const unsigned char* ck_base = page_table ? ck : (ck + k_offs.o[sess_slot]);
    const unsigned char* cv_base = page_table ? cv : (cv + v_offs.o[sess_slot]);
    const uint32_t session_id = sessions.s[sess_slot];
    const size_t k_row_bytes = kv_head_row_bytes(KFmt, D);
    const size_t v_row_bytes = kv_head_row_bytes(VFmt, D);

    float m = -INFINITY;
    float l = 0.0f;
    float acc[16]{};

    for (uint32_t pk = k0; pk < k1; ++pk) {
        const uint32_t slot = resolve_kv_slot(pk, capacity, false, page_table,
                                              page_table_stride, session_id);
        const size_t row_idx = size_t(slot) * kvh + kh;
        const unsigned char* k_row = ck_base + row_idx * k_row_bytes;
        const unsigned char* v_row = cv_base + row_idx * v_row_bytes;

        float dot = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            const float kv = load_kv_elem<KFmt, D>(k_row, blk * 32 + lane);
            dot = __builtin_fmaf(q_reg[blk], kv, dot);
        }
        const float score = wave_sum_32(dot);
        const float m_new = fmaxf(m, score);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float w = expf(score - m_new);
        l = l * alpha + w;
        m = m_new;

        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) {
            const float vv = load_kv_elem<VFmt, D>(v_row, blk * 32 + lane);
            acc[blk] = __builtin_fmaf(w, vv, acc[blk] * alpha);
        }
    }

    if (splits == 1) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float* dst = out_or_partials + (size_t(b) * qh + q_head) * D;
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) dst[blk * 32 + lane] = acc[blk] * inv_l;
    } else {
        float* part = out_or_partials + ((size_t(b) * qh + q_head) * splits + sp) * (D + 2);
        if (lane == 0) { part[0] = m; part[1] = l; }
        #pragma unroll
        for (int blk = 0; blk < 16; ++blk) part[2 + blk * 32 + lane] = acc[blk];
    }
}

template<int Dim>
__global__ __launch_bounds__(256)
void merge_attn_splits_kernel(const float* __restrict__ partials,
                              float* __restrict__ out,
                              int qh, int splits) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* base = partials + (size_t(b) * qh + h) * size_t(splits) * (Dim + 2);
    float* dst = out + (size_t(b) * qh + h) * Dim;

    __shared__ float s_m[64];
    __shared__ float s_l[64];
    __shared__ float s_w[64];
    __shared__ float s_inv_l;
    __shared__ int s_state; // 0 = ok, 1 = empty, 2 = invalid (NaN)

    if (tid < splits) {
        s_m[tid] = base[size_t(tid) * (Dim + 2) + 0];
        s_l[tid] = base[size_t(tid) * (Dim + 2) + 1];
    }
    __syncthreads();

    if (tid == 0) {
        float m_max = -INFINITY;
        bool has_nan = false;
        bool has_any = false;
        for (int s = 0; s < splits; ++s) {
            const float ms = s_m[s];
            if (__builtin_isnan(ms)) {
                has_nan = true;
                break;
            }
            if (s_l[s] > 0.0f) {
                has_any = true;
                m_max = fmaxf(m_max, ms);
            }
        }
        if (has_nan) {
            s_state = 2;
        } else if (!has_any) {
            s_state = 1;
        } else {
            s_state = 0;
            float l_tot = 0.0f;
            for (int s = 0; s < splits; ++s) {
                const float ws = (s_l[s] > 0.0f) ? expf(s_m[s] - m_max) : 0.0f;
                s_w[s] = ws;
                l_tot += ws * s_l[s];
            }
            s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();

    const int passes = Dim >> 8; // 1 for 256, 2 for 512
    const int st = s_state;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        if (st == 2) {
            dst[d] = NAN;
        } else if (st == 1) {
            dst[d] = 0.0f;
        } else {
            float sum = 0.0f;
            for (int s = 0; s < splits; ++s) {
                const float ws = s_w[s];
                if (ws != 0.0f) {
                    sum = __builtin_fmaf(ws, base[size_t(s) * (Dim + 2) + 2 + d], sum);
                }
            }
            dst[d] = sum * s_inv_l;
        }
    }
}

// Dispatch helpers for all KvFormat pairs (4x4 = 16 instantiations).
template<KvFormat KFmt>
void launch_local_v_dispatch(KvFormat vf, dim3 grid, const float* q,
                             const unsigned char* ck, const unsigned char* cv,
                             const uint32_t* d_pos, float* dst,
                             const Attn31BParams& p, int splits,
                             Offsets8 k_offs, Offsets8 v_offs, hipStream_t stream) {
    switch (vf) {
        case KvFormat::f16:
            hipLaunchKernelGGL((decode_attn_local_split_kernel<KFmt, KvFormat::f16>), grid, dim3(64), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.separate_caches, p.exclusive_kv_end,
                               splits, k_offs, v_offs);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL((decode_attn_local_split_kernel<KFmt, KvFormat::f32>), grid, dim3(64), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.separate_caches, p.exclusive_kv_end,
                               splits, k_offs, v_offs);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL((decode_attn_local_split_kernel<KFmt, KvFormat::q8_0>), grid, dim3(64), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.separate_caches, p.exclusive_kv_end,
                               splits, k_offs, v_offs);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL((decode_attn_local_split_kernel<KFmt, KvFormat::q4_0>), grid, dim3(64), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.window, p.ring, p.separate_caches, p.exclusive_kv_end,
                               splits, k_offs, v_offs);
            break;
    }
}

template<KvFormat KFmt>
void launch_global_dual_v_dispatch(KvFormat vf, dim3 grid, const float* q,
                                   const unsigned char* ck, const unsigned char* cv,
                                   const uint32_t* d_pos, float* dst,
                                   const Attn31BParams& p, int splits,
                                   Offsets8 k_offs, Offsets8 v_offs, Sessions8 sessions,
                                   hipStream_t stream) {
    switch (vf) {
        case KvFormat::f16:
            hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KFmt, KvFormat::f16>), grid, dim3(256), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                               k_offs, v_offs, p.page_table, p.page_table_stride, sessions);
            break;
        case KvFormat::f32:
            hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KFmt, KvFormat::f32>), grid, dim3(256), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                               k_offs, v_offs, p.page_table, p.page_table_stride, sessions);
            break;
        case KvFormat::q8_0:
            hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KFmt, KvFormat::q8_0>), grid, dim3(256), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                               k_offs, v_offs, p.page_table, p.page_table_stride, sessions);
            break;
        case KvFormat::q4_0:
            hipLaunchKernelGGL((decode_attn_global_dual_split_kernel<KFmt, KvFormat::q4_0>), grid, dim3(256), 0, stream,
                               q, ck, cv, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                               p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                               k_offs, v_offs, p.page_table, p.page_table_stride, sessions);
            break;
    }
}

// ============================================================================
// 3. Prefill-Attention Helper Kernels (for gemma4_31b_blas.cpp)
// ============================================================================

__global__ __launch_bounds__(256)
void pack_prefill_q_half_kernel(const float* __restrict__ q, __half* __restrict__ q_h,
                                int N, int kv_heads, int group_size, int head_dim) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int qh_total = kv_heads * group_size;
    const float* src = q + (size_t(n) * qh_total + qh) * head_dim;
    // Row within kvh batch = n * group_size + g
    const size_t dst_row = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    __half* dst = q_h + dst_row * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        dst[d] = __float2half_rn(src[d]);
    }
}

__global__ __launch_bounds__(256)
void unpack_prefill_local_kv_tile_kernel(const unsigned char* __restrict__ ck,
                                         const unsigned char* __restrict__ cv,
                                         const unsigned char* __restrict__ sk,
                                         const unsigned char* __restrict__ sv,
                                         uint32_t stage_begin, uint32_t stage_count,
                                         __half* __restrict__ k_h, __half* __restrict__ v_h,
                                         uint32_t t0, int T, uint32_t capacity, bool ring,
                                         KvFormat k_fmt, KvFormat v_fmt,
                                         int kv_heads, int head_dim) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const uint32_t pos = t0 + uint32_t(t);

    const bool use_stage = (sk != nullptr && sv != nullptr &&
                            pos >= stage_begin && pos < stage_begin + stage_count);
    const uint32_t slot = use_stage ? (pos - stage_begin) : (ring ? (pos % capacity) : pos);
    const unsigned char* k_src_base = use_stage ? sk : ck;
    const unsigned char* v_src_base = use_stage ? sv : cv;
    const size_t k_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
    const size_t v_rb = kv_head_row_bytes(v_fmt, uint32_t(head_dim));
    const unsigned char* k_row = k_src_base + (size_t(slot) * kv_heads + kh) * k_rb;
    const unsigned char* v_row = v_src_base + (size_t(slot) * kv_heads + kh) * v_rb;

    __half* k_dst = k_h + (size_t(kh) * T + t) * head_dim;
    __half* v_dst = v_h + (size_t(kh) * T + t) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += 256) {
        k_dst[d] = __float2half_rn(load_kv_elem_rt(k_row, head_dim, d, k_fmt));
        v_dst[d] = __float2half_rn(load_kv_elem_rt(v_row, head_dim, d, v_fmt));
    }
}

__global__ __launch_bounds__(256)
void unpack_prefill_global_kv_tile_kernel(const unsigned char* __restrict__ cache_s,
                                          const unsigned char* __restrict__ cache_v_dual,
                                          const float* __restrict__ w_k_norm,
                                          const float* __restrict__ rope_freqs,
                                          const int32_t* __restrict__ page_table,
                                          __half* __restrict__ k_h, __half* __restrict__ v_h,
                                          uint32_t t0, int T,
                                          KvFormat k_fmt, KvFormat v_fmt,
                                          bool keqv, double rope_base,
                                          int kv_heads, int head_dim) {
    __shared__ float s_val[512];
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const uint32_t pos = t0 + uint32_t(t);
    const uint32_t slot = page_table
        ? ((uint32_t(page_table[pos >> kKvPageShift]) << kKvPageShift) | (pos & kKvPageMask))
        : pos;

    __half* k_dst = k_h + (size_t(kh) * T + t) * head_dim;
    __half* v_dst = v_h + (size_t(kh) * T + t) * head_dim;

    if (!keqv) {
        const size_t k_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
        const size_t v_rb = kv_head_row_bytes(v_fmt, uint32_t(head_dim));
        const unsigned char* k_row = cache_s + (size_t(slot) * kv_heads + kh) * k_rb;
        const unsigned char* v_row = cache_v_dual + (size_t(slot) * kv_heads + kh) * v_rb;
        for (int d = tid; d < head_dim; d += 256) {
            k_dst[d] = __float2half_rn(load_kv_elem_rt(k_row, head_dim, d, k_fmt));
            v_dst[d] = __float2half_rn(load_kv_elem_rt(v_row, head_dim, d, v_fmt));
        }
        return;
    }

    // Native k_eq_v unpack: V_h = half(S), K_h = half(RoPE_prop(S * w_k_norm, pos)).
    const size_t s_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
    const unsigned char* s_row = cache_s + (size_t(slot) * kv_heads + kh) * s_rb;
    const int passes = head_dim >> 8;
    for (int p = 0; p < passes; ++p) {
        const int d = (p << 8) + tid;
        const float sv = load_kv_elem_rt(s_row, head_dim, d, k_fmt);
        v_dst[d] = __float2half_rn(sv);
        s_val[d] = w_k_norm ? (sv * w_k_norm[d]) : sv;
    }
    __syncthreads();

    const int half = head_dim >> 1; // 256 for D=512
    if (tid < half) {
        bool do_rot = true;
        double factor = 1.0;
        if (rope_freqs) {
            const float f = rope_freqs[tid];
            if (f >= 1e20f) do_rot = false;
            else factor = double(f);
        } else if (tid >= 64) {
            do_rot = false;
        }
        const float x0 = s_val[tid];
        const float x1 = s_val[tid + half];
        if (do_rot) {
            const double omega = pow(rope_base, -2.0 * double(tid) / double(head_dim)) / factor;
            float sn, cs;
            rope_sincos_exact(pos, omega * kInvTwoPi, sn, cs);
            k_dst[tid]        = __float2half_rn(x0 * cs - x1 * sn);
            k_dst[tid + half] = __float2half_rn(x0 * sn + x1 * cs);
        } else {
            k_dst[tid]        = __float2half_rn(x0);
            k_dst[tid + half] = __float2half_rn(x1);
        }
    }
}

struct BidirTable31B {
    int count = 0;
    uint32_t begin[kMaxBidirSpans]{};
    uint32_t end[kMaxBidirSpans]{};
};

__device__ __forceinline__ uint64_t bidir_end_31b(const BidirTable31B& bm, uint64_t q_pos) {
    uint64_t end = q_pos + 1;
    #pragma unroll
    for (int i = 0; i < kMaxBidirSpans; ++i) {
        if (i >= bm.count) break;
        if (q_pos >= uint64_t(bm.begin[i]) && q_pos < uint64_t(bm.end[i])) {
            if (uint64_t(bm.end[i]) > end) end = uint64_t(bm.end[i]);
            break;
        }
    }
    return end;
}

__global__ __launch_bounds__(256)
void prefill_online_softmax_rescale_kernel(const float* __restrict__ scores_f32,
                                           __half* __restrict__ p_h,
                                           float* __restrict__ acc_f32,
                                           float* __restrict__ stats_ml,
                                           int N, int group_size, int head_dim,
                                           uint32_t start_position, uint32_t t0, int T,
                                           uint32_t window, BidirTable31B bm,
                                           bool first_tile) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int tid = threadIdx.x;

    const size_t row_idx = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    const float* s_row = scores_f32 + row_idx * T;
    __half* p_row = p_h + row_idx * T;
    float* acc_row = acc_f32 + row_idx * head_dim;
    float* ml_ptr = stats_ml + row_idx * 2;

    const uint64_t q_pos = uint64_t(start_position) + uint64_t(n);
    const uint64_t allow_end = (bm.count > 0) ? bidir_end_31b(bm, q_pos) : (q_pos + 1);
    const uint64_t allow_begin = (window > 0 && q_pos + 1 > uint64_t(window))
                               ? (q_pos + 1 - uint64_t(window)) : 0ull;

    float local_max = -INFINITY;
    for (int t = tid; t < T; t += 256) {
        const uint64_t k_pos = uint64_t(t0) + uint64_t(t);
        if (k_pos >= allow_begin && k_pos < allow_end) {
            local_max = fmaxf(local_max, s_row[t]);
        }
    }
    const float m_tile = block_max_256(local_max);

    const float m_old = first_tile ? -INFINITY : ml_ptr[0];
    const float l_old = first_tile ? 0.0f : ml_ptr[1];

    if (!__builtin_isfinite(m_tile)) {
        // No allowed keys in this tile: write P_h = 0, leave acc_row & stats untouched (init on first_tile).
        for (int t = tid; t < T; t += 256) {
            p_row[t] = __float2half_rn(0.0f);
        }
        if (first_tile && tid == 0) {
            ml_ptr[0] = -INFINITY;
            ml_ptr[1] = 0.0f;
        }
        return;
    }

    const float m_new = fmaxf(m_old, m_tile);
    const float alpha = (!first_tile && __builtin_isfinite(m_old)) ? expf(m_old - m_new) : 0.0f;

    float local_sum = 0.0f;
    for (int t = tid; t < T; t += 256) {
        const uint64_t k_pos = uint64_t(t0) + uint64_t(t);
        float w = 0.0f;
        if (k_pos >= allow_begin && k_pos < allow_end) {
            w = expf(s_row[t] - m_new);
            local_sum += w;
        }
        p_row[t] = __float2half_rn(w);
    }
    const float sum_tile = block_sum_256(local_sum);

    if (!first_tile && alpha != 1.0f) {
        for (int d = tid; d < head_dim; d += 256) {
            acc_row[d] *= alpha;
        }
    }

    if (tid == 0) {
        ml_ptr[0] = m_new;
        ml_ptr[1] = l_old * alpha + sum_tile;
    }
}

__global__ __launch_bounds__(256)
void prefill_finalize_out_kernel(const float* __restrict__ acc_f32,
                                 const float* __restrict__ stats_ml,
                                 float* __restrict__ out,
                                 int N, int kv_heads, int group_size, int head_dim) {
    const int n = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / group_size;
    const int g = qh % group_size;
    const int qh_total = kv_heads * group_size;

    const size_t row_idx = size_t(kvh) * size_t(N * group_size) + size_t(n * group_size + g);
    const float* acc_row = acc_f32 + row_idx * head_dim;
    const float l = stats_ml[row_idx * 2 + 1];
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;

    float* dst = out + (size_t(n) * qh_total + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += 256) {
        dst[d] = acc_row[d] * inv_l;
    }
}

} // namespace

// ============================================================================
// Public Entry Points
// ============================================================================

void qkv_norm_rope_kvstore_local_31b(float* q, const float* k_raw, const float* v_raw,
                                     const float* q_norm_w, const float* k_norm_w,
                                     void* cache_k, void* cache_v,
                                     const uint32_t* d_positions,
                                     const KvStore31BParams& p, hipStream_t stream) {
    require(k_raw && v_raw && cache_k && cache_v, "qkv_norm_rope_kvstore_local_31b: null pointer");
    require(p.batch >= 1, "qkv_norm_rope_kvstore_local_31b: batch must be >= 1");
    require(p.head_dim == 256 || p.head_dim == 512, "qkv_norm_rope_kvstore_local_31b: head_dim must be 256 or 512");
    require(p.capacity > 0, "qkv_norm_rope_kvstore_local_31b: capacity must be > 0");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "qkv_norm_rope_kvstore_local_31b: separate_caches requires batch <= 8");

    const dim3 grid(static_cast<unsigned>(p.batch),
                    static_cast<unsigned>(p.query_heads + 2 * p.kv_heads));
    hipLaunchKernelGGL(qkv_norm_rope_kvstore_local_kernel, grid, dim3(256), 0, stream,
                       q, k_raw, v_raw, q_norm_w, k_norm_w,
                       static_cast<unsigned char*>(cache_k),
                       static_cast<unsigned char*>(cache_v),
                       d_positions, p.start_position,
                       p.query_heads, p.kv_heads, p.head_dim,
                       p.capacity, p.ring, p.separate_caches, p.stage_write,
                       p.k_fmt, p.v_fmt, p.eps, p.rope_base,
                       pack_offsets(p.cache_k_byte_offsets),
                       pack_offsets(p.cache_v_byte_offsets));
    check_hip(hipGetLastError());
}

void qkv_norm_rope_kvstore_global_keqv_31b(float* q, const float* k_raw,
                                           const float* q_norm_w, const float* k_norm_w,
                                           const float* rope_freqs,
                                           void* cache_s, void* cache_v_dual,
                                           const uint32_t* d_positions,
                                           const KvStore31BParams& p, hipStream_t stream) {
    require(k_raw && cache_s, "qkv_norm_rope_kvstore_global_keqv_31b: null pointer");
    require(p.keqv || cache_v_dual != nullptr,
            "qkv_norm_rope_kvstore_global_keqv_31b: dual-KV mode requires cache_v_dual");
    require(p.batch >= 1, "qkv_norm_rope_kvstore_global_keqv_31b: batch must be >= 1");
    require(p.head_dim == 512, "qkv_norm_rope_kvstore_global_keqv_31b: head_dim must be 512");
    require(p.page_table != nullptr || p.capacity > 0,
            "qkv_norm_rope_kvstore_global_keqv_31b: linear mode requires capacity > 0");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "qkv_norm_rope_kvstore_global_keqv_31b: separate_caches requires batch <= 8");

    const dim3 grid(static_cast<unsigned>(p.batch),
                    static_cast<unsigned>(p.query_heads + p.kv_heads));
    hipLaunchKernelGGL(qkv_norm_rope_kvstore_global_kernel, grid, dim3(256), 0, stream,
                       q, k_raw, q_norm_w, k_norm_w, rope_freqs,
                       static_cast<unsigned char*>(cache_s),
                       static_cast<unsigned char*>(cache_v_dual),
                       d_positions, p.start_position,
                       p.query_heads, p.kv_heads, p.head_dim,
                       p.capacity, p.separate_caches, p.keqv,
                       p.k_fmt, p.v_fmt, p.eps, p.rope_base,
                       pack_offsets(p.cache_k_byte_offsets),
                       pack_offsets(p.cache_v_byte_offsets),
                       p.page_table, p.page_table_stride,
                       pack_sessions(p.sessions));
    check_hip(hipGetLastError());
}

void q_norm_rope_mtp_31b(float* q, const float* q_norm_w, const float* rope_freqs,
                         const uint32_t* d_pos, int batch, int query_heads, int head_dim,
                         float eps, double rope_base, hipStream_t stream) {
    require(q && d_pos, "q_norm_rope_mtp_31b: null pointer");
    require(batch >= 1 && query_heads >= 1, "q_norm_rope_mtp_31b: non-positive batch/heads");
    require(head_dim == 256 || head_dim == 512, "q_norm_rope_mtp_31b: head_dim must be 256 or 512");
    const dim3 grid(static_cast<unsigned>(batch), static_cast<unsigned>(query_heads));
    hipLaunchKernelGGL(q_norm_rope_mtp_kernel, grid, dim3(256), 0, stream,
                       q, q_norm_w, rope_freqs, d_pos, query_heads, head_dim, eps, rope_base);
    check_hip(hipGetLastError());
}

int decode_attn_31b_splits(const Attn31BParams& p) {
    if (p.splits > 0) {
        require(p.splits <= 64, "decode_attn_31b_splits: splits must be in 1..64");
        return p.splits;
    }
    const uint32_t bound = (p.window > 0)
        ? p.window
        : ((p.position_upper_bound > 0) ? p.position_upper_bound : p.capacity);
    if (p.window > 0) {
        if (bound <= 128) return 1;
        return std::min(16, std::max(1, int((bound + 63u) / 64u)));
    }
    if (bound <= 128) return 1;
    return std::min(64, std::max(1, int((bound + 127u) / 128u)));
}

size_t decode_attn_31b_workspace_bytes(const Attn31BParams& p) {
    const int splits = decode_attn_31b_splits(p);
    if (splits <= 1) return 0;
    return size_t(p.batch) * size_t(p.query_heads) * size_t(splits) * size_t(p.head_dim + 2) * sizeof(float);
}

void decode_attn_local_31b(const float* q, const void* ck, const void* cv,
                           KvFormat kf, KvFormat vf, const uint32_t* d_pos,
                           float* out, void* ws, size_t ws_b,
                           const Attn31BParams& p, hipStream_t stream) {
    require(q && ck && cv && d_pos && out, "decode_attn_local_31b: null pointer");
    require(p.batch >= 1, "decode_attn_local_31b: batch must be >= 1");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "decode_attn_local_31b: separate_caches requires batch <= 8");
    require(p.head_dim == 256, "decode_attn_local_31b: head_dim must be 256");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 2,
            "decode_attn_local_31b: invalid head geometry (expected G <= 2)");
    require(p.capacity > 0, "decode_attn_local_31b: capacity must be > 0");

    const int splits = decode_attn_31b_splits(p);
    const size_t need = decode_attn_31b_workspace_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_b >= need, "decode_attn_local_31b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const dim3 grid(static_cast<unsigned>(splits),
                    static_cast<unsigned>(p.kv_heads),
                    static_cast<unsigned>(p.batch));
    const auto* ckb = static_cast<const unsigned char*>(ck);
    const auto* cvb = static_cast<const unsigned char*>(cv);
    const Offsets8 ko = pack_offsets(p.cache_k_byte_offsets);
    const Offsets8 vo = pack_offsets(p.cache_v_byte_offsets);

    switch (kf) {
        case KvFormat::f16:  launch_local_v_dispatch<KvFormat::f16>(vf, grid, q, ckb, cvb, d_pos, dst, p, splits, ko, vo, stream); break;
        case KvFormat::f32:  launch_local_v_dispatch<KvFormat::f32>(vf, grid, q, ckb, cvb, d_pos, dst, p, splits, ko, vo, stream); break;
        case KvFormat::q8_0: launch_local_v_dispatch<KvFormat::q8_0>(vf, grid, q, ckb, cvb, d_pos, dst, p, splits, ko, vo, stream); break;
        case KvFormat::q4_0: launch_local_v_dispatch<KvFormat::q4_0>(vf, grid, q, ckb, cvb, d_pos, dst, p, splits, ko, vo, stream); break;
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_kernel<256>,
                           dim3(static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(256), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

void decode_attn_global_keqv_31b(const float* q, const void* c_s,
                                 const float* w_k_norm, KvFormat sf,
                                 const uint32_t* d_pos, float* out,
                                 void* ws, size_t ws_b,
                                 const Attn31BParams& p, hipStream_t stream,
                                 const void* c_v_dual, KvFormat vf_dual) {
    require(q && c_s && d_pos && out, "decode_attn_global_keqv_31b: null pointer");
    require(p.keqv || c_v_dual != nullptr,
            "decode_attn_global_keqv_31b: dual-KV fallback requires c_v_dual");
    require(p.batch >= 1, "decode_attn_global_keqv_31b: batch must be >= 1");
    require(!p.separate_caches || p.batch <= kGemma4_31B_MaxBatch,
            "decode_attn_global_keqv_31b: separate_caches requires batch <= 8");
    require(p.head_dim == 512, "decode_attn_global_keqv_31b: head_dim must be 512");
    require(p.kv_heads > 0 && p.query_heads > 0 && (p.query_heads % p.kv_heads) == 0 &&
            (p.query_heads / p.kv_heads) <= 8,
            "decode_attn_global_keqv_31b: invalid head geometry (expected G <= 8)");
    require(p.page_table != nullptr || p.capacity > 0,
            "decode_attn_global_keqv_31b: linear mode requires capacity > 0");

    const int splits = decode_attn_31b_splits(p);
    const size_t need = decode_attn_31b_workspace_bytes(p);
    if (splits > 1) {
        require(ws != nullptr && ws_b >= need, "decode_attn_global_keqv_31b: workspace too small");
    }

    float* dst = (splits == 1) ? out : static_cast<float*>(ws);
    const dim3 grid(static_cast<unsigned>(splits),
                    static_cast<unsigned>(p.kv_heads),
                    static_cast<unsigned>(p.batch));
    const auto* csb = static_cast<const unsigned char*>(c_s);
    const Offsets8 ko = pack_offsets(p.cache_k_byte_offsets);
    const Offsets8 vo = pack_offsets(p.cache_v_byte_offsets);
    const Sessions8 sess = pack_sessions(p.sessions);

    if (p.keqv) {
        switch (sf) {
            case KvFormat::f16:
                hipLaunchKernelGGL(decode_attn_global_keqv_split_kernel<KvFormat::f16>, grid, dim3(256), 0, stream,
                                   q, csb, w_k_norm, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                                   p.rope_base, ko, p.page_table, p.page_table_stride, sess);
                break;
            case KvFormat::f32:
                hipLaunchKernelGGL(decode_attn_global_keqv_split_kernel<KvFormat::f32>, grid, dim3(256), 0, stream,
                                   q, csb, w_k_norm, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                                   p.rope_base, ko, p.page_table, p.page_table_stride, sess);
                break;
            case KvFormat::q8_0:
                hipLaunchKernelGGL(decode_attn_global_keqv_split_kernel<KvFormat::q8_0>, grid, dim3(256), 0, stream,
                                   q, csb, w_k_norm, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                                   p.rope_base, ko, p.page_table, p.page_table_stride, sess);
                break;
            case KvFormat::q4_0:
                hipLaunchKernelGGL(decode_attn_global_keqv_split_kernel<KvFormat::q4_0>, grid, dim3(256), 0, stream,
                                   q, csb, w_k_norm, d_pos, dst, p.query_heads, p.kv_heads, p.capacity,
                                   p.kv_begin, p.separate_caches, p.exclusive_kv_end, splits,
                                   p.rope_base, ko, p.page_table, p.page_table_stride, sess);
                break;
        }
    } else {
        const auto* cvb = static_cast<const unsigned char*>(c_v_dual);
        switch (sf) {
            case KvFormat::f16:  launch_global_dual_v_dispatch<KvFormat::f16>(vf_dual, grid, q, csb, cvb, d_pos, dst, p, splits, ko, vo, sess, stream); break;
            case KvFormat::f32:  launch_global_dual_v_dispatch<KvFormat::f32>(vf_dual, grid, q, csb, cvb, d_pos, dst, p, splits, ko, vo, sess, stream); break;
            case KvFormat::q8_0: launch_global_dual_v_dispatch<KvFormat::q8_0>(vf_dual, grid, q, csb, cvb, d_pos, dst, p, splits, ko, vo, sess, stream); break;
            case KvFormat::q4_0: launch_global_dual_v_dispatch<KvFormat::q4_0>(vf_dual, grid, q, csb, cvb, d_pos, dst, p, splits, ko, vo, sess, stream); break;
        }
    }

    if (splits > 1) {
        hipLaunchKernelGGL(merge_attn_splits_kernel<512>,
                           dim3(static_cast<unsigned>(p.query_heads), static_cast<unsigned>(p.batch)),
                           dim3(256), 0, stream, dst, out, p.query_heads, splits);
    }
    check_hip(hipGetLastError());
}

// ============================================================================
// Internal detail31b Launchers (called by gemma4_31b_blas.cpp)
// ============================================================================
namespace detail31b {

void pack_prefill_q_half_31b(const float* q, __half* q_h,
                             int N, int kv_heads, int group_size, int head_dim,
                             hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(pack_prefill_q_half_kernel, grid, dim3(256), 0, stream,
                       q, q_h, N, kv_heads, group_size, head_dim);
    check_hip(hipGetLastError());
}

void unpack_prefill_local_kv_tile_31b(const void* cache_k, const void* cache_v,
                                      const void* stage_k, const void* stage_v,
                                      uint32_t stage_begin, uint32_t stage_count,
                                      __half* k_h, __half* v_h,
                                      uint32_t t0, int T, uint32_t capacity, bool ring,
                                      KvFormat k_fmt, KvFormat v_fmt,
                                      int kv_heads, int head_dim, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kv_heads));
    hipLaunchKernelGGL(unpack_prefill_local_kv_tile_kernel, grid, dim3(256), 0, stream,
                       static_cast<const unsigned char*>(cache_k),
                       static_cast<const unsigned char*>(cache_v),
                       static_cast<const unsigned char*>(stage_k),
                       static_cast<const unsigned char*>(stage_v),
                       stage_begin, stage_count, k_h, v_h,
                       t0, T, capacity, ring, k_fmt, v_fmt, kv_heads, head_dim);
    check_hip(hipGetLastError());
}

void unpack_prefill_global_kv_tile_31b(const void* cache_s, const void* cache_v_dual,
                                       const float* w_k_norm, const float* rope_freqs,
                                       const int32_t* page_table,
                                       __half* k_h, __half* v_h,
                                       uint32_t t0, int T,
                                       KvFormat k_fmt, KvFormat v_fmt,
                                       bool keqv, double rope_base,
                                       int kv_heads, int head_dim, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(kv_heads));
    hipLaunchKernelGGL(unpack_prefill_global_kv_tile_kernel, grid, dim3(256), 0, stream,
                       static_cast<const unsigned char*>(cache_s),
                       static_cast<const unsigned char*>(cache_v_dual),
                       w_k_norm, rope_freqs, page_table, k_h, v_h,
                       t0, T, k_fmt, v_fmt, keqv, rope_base, kv_heads, head_dim);
    check_hip(hipGetLastError());
}

void prefill_online_softmax_rescale_31b(const float* scores_f32, __half* p_h,
                                        float* acc_f32, float* stats_ml,
                                        int N, int kv_heads, int group_size, int head_dim,
                                        uint32_t start_position, uint32_t t0, int T,
                                        uint32_t window,
                                        uint32_t bidir_span_count, const BidirSpan* bidir_spans_host,
                                        bool first_tile, hipStream_t stream) {
    BidirTable31B bm{};
    if (bidir_span_count > 0 && bidir_spans_host != nullptr) {
        require(bidir_span_count <= uint32_t(kMaxBidirSpans), "prefill_online_softmax_rescale_31b: too many bidir spans");
        bm.count = int(bidir_span_count);
        for (uint32_t i = 0; i < bidir_span_count; ++i) {
            bm.begin[i] = bidir_spans_host[i].begin;
            bm.end[i] = bidir_spans_host[i].end;
        }
    }
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(prefill_online_softmax_rescale_kernel, grid, dim3(256), 0, stream,
                       scores_f32, p_h, acc_f32, stats_ml,
                       N, group_size, head_dim, start_position, t0, T, window, bm, first_tile);
    check_hip(hipGetLastError());
}

void prefill_finalize_out_31b(const float* acc_f32, const float* stats_ml,
                              float* out, int N, int kv_heads, int group_size, int head_dim,
                              hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(kv_heads * group_size));
    hipLaunchKernelGGL(prefill_finalize_out_kernel, grid, dim3(256), 0, stream,
                       acc_f32, stats_ml, out, N, kv_heads, group_size, head_dim);
    check_hip(hipGetLastError());
}

} // namespace detail31b
} // namespace g4::gpu
