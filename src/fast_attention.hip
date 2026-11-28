#include "g4/fast_attention.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace g4::gpu {
namespace {
// Project-owned HIP implementation; no external kernel source copied.
// Split/merge algorithm: Dao et al., Flash-Decoding, 2023-10-13,
// https://pytorch.org/blog/flash-decoding/ (retrieved 2026-11-17).
// Online softmax: FlashAttention-2, https://arxiv.org/abs/2307.08691v1.
constexpr int threads = 128, tile = 64, max_splits = 128;
constexpr int automatic_max_splits = 32;

void require(bool ok, const char *message) {
  if (!ok) throw std::invalid_argument(message);
}
void launch_check() {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
bool dimension(int d) { return d == 256 || d == 512; }
uint32_t bound(const FastAttention &a) {
  return a.position_upper_bound ? a.position_upper_bound :
      (a.ring ? (1u << 30) : a.capacity);
}
uint32_t validate(const FastAttention &a) {
  require(a.query_heads > 0 && a.query_heads <= 64 && a.kv_heads > 0 &&
              a.kv_heads <= a.query_heads && a.query_heads % a.kv_heads == 0,
          "fast_attention: invalid GQA heads");
  require(dimension(a.key_dim) && dimension(a.value_dim),
          "fast_attention: dimensions must be 256 or 512");
  require(a.queries > 0 && a.queries <= 512 && a.capacity > 0 &&
              bound(a) > 0 && bound(a) <= (1u << 30) &&
              a.kv_begin < bound(a),
          "fast_attention: invalid range or query count");
  require(a.window == 0 || a.window == 1024, "fast_attention: invalid window");
  require(!a.separate_caches || a.queries <= 4,
          "fast_attention: separate caches require 1..4 queries");
  require(a.splits >= 0 && a.splits <= max_splits,
          "fast_attention: invalid split count");
  if (a.ring) {
    require(a.window == 1024 && a.capacity >=
                std::min(bound(a), a.window + (a.separate_caches ? 0u : uint32_t(a.queries) - 1)),
            "fast_attention: ring does not preserve all query windows");
  } else {
    require(a.capacity >= bound(a),
            "fast_attention: linear capacity below position bucket");
  }
  const uint32_t span = bound(a) - a.kv_begin;
  return a.window ? std::min(span, a.window) : span;
}

__device__ __forceinline__ float sum32(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_down(x, d, 32);
  return __shfl(x, 0, 32);
}
__device__ __forceinline__ float max32(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_down(x, d, 32));
  return __shfl(x, 0, 32);
}
template<class S> __device__ __forceinline__ float load(S x) { return float(x); }
template<> __device__ __forceinline__ float load(__half x) { return __half2float(x); }
__device__ __forceinline__ uint32_t slot(uint32_t p, const FastAttention &a) {
  return a.ring ? p % a.capacity : p;
}
__device__ __forceinline__ bool range(const uint32_t *positions, int row,
                                    const FastAttention &a, uint32_t &begin,
                                    uint32_t &end) {
  const uint32_t p = positions[row];
  const uint32_t limit = a.position_upper_bound ? a.position_upper_bound :
      (a.ring ? (1u << 30) : a.capacity);
  if (p >= limit || (!a.ring && p >= a.capacity)) return false;
  end = p + 1;
  begin = a.kv_begin;
  if (a.window && end > a.window) begin = max(begin, end - a.window);
  begin = min(begin, end);
  return true;
}

template<class S, int KD, int VD>
__global__ __launch_bounds__(128) void short_attention(
    const float *__restrict__ q, const S *__restrict__ k, const S *__restrict__ v,
    const uint32_t *__restrict__ positions, float *__restrict__ out,
    FastAttention a) {
  const int lane = threadIdx.x & 31;
  const int row_head = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  if (row_head >= a.queries * a.query_heads) return;
  const int row = row_head / a.query_heads, head = row_head % a.query_heads;
  if (a.separate_caches) {
    k += a.cache_row_offsets[row];
    v += a.cache_row_offsets[row];
  }
  const int kh = head / (a.query_heads / a.kv_heads);
  uint32_t begin = 0, end = 0;
  if (!range(positions, row, a, begin, end)) {
    for (int d = lane; d < VD; d += 32) out[size_t(row_head) * VD + d] = NAN;
    return;
  }
  float qr[KD / 32], acc[VD / 32] = {};
#pragma unroll
  for (int d = 0; d < KD / 32; ++d)
    qr[d] = q[size_t(row_head) * KD + lane + d * 32];
  float m = -INFINITY, den = 0;
  for (uint32_t p = begin; p < end; p += 4) {
    float score[4] = {};
    uint32_t slots[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      slots[j] = slot(p + j, a);
      if (p + j < end) {
        const size_t base = (size_t(slots[j]) * a.kv_heads + kh) * KD;
#pragma unroll
        for (int d = 0; d < KD / 32; ++d)
          score[j] = fmaf(qr[d], load(k[base + lane + d * 32]), score[j]);
      }
      score[j] = sum32(score[j]);
      if (p + j >= end) score[j] = -INFINITY;
    }
    const float nm = fmaxf(m, fmaxf(fmaxf(score[0], score[1]),
                                  fmaxf(score[2], score[3])));
    const float alpha = m == -INFINITY ? 0.f : expf(m - nm);
    float prob[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      prob[j] = p + j < end ? expf(score[j] - nm) : 0.f;
    den = den * alpha + ((prob[0] + prob[1]) + (prob[2] + prob[3]));
    m = nm;
#pragma unroll
    for (int d = 0; d < VD / 32; ++d) acc[d] *= alpha;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (p + j < end) {
        const size_t base = (size_t(slots[j]) * a.kv_heads + kh) * VD;
#pragma unroll
        for (int d = 0; d < VD / 32; ++d)
          acc[d] = fmaf(prob[j], load(v[base + lane + d * 32]), acc[d]);
      }
    }
  }
#pragma unroll
  for (int d = 0; d < VD / 32; ++d)
    out[size_t(row_head) * VD + lane + d * 32] = den ? acc[d] / den : 0.f;
}

template<int VD, bool Volatile = false>
__device__ __forceinline__ void merge_body(
    const float *__restrict__ scratch, float *__restrict__ out, int splits, int head) {
  __shared__ float weights[max_splits], partial[4], common_max, common_den;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  using Read = std::conditional_t<Volatile, volatile const float, const float>;
  Read *records = scratch + size_t(head) * splits * (VD + 2);
  if (splits <= 32) {
    if (wave == 0) {
      const float sm = lane < splits ? records[size_t(lane) * (VD + 2)] : -INFINITY;
      const float sd = lane < splits ? records[size_t(lane) * (VD + 2) + 1] : 0.f;
      const float cm = max32(sm);
      const float w = (lane < splits && sd > 0.f) ? expf(sm - cm) : 0.f;
      if (lane < splits) weights[lane] = w;
      const float cd = sum32(fmaf(w, sd, 0.f));
      if (lane == 0) { common_max = cm; common_den = cd; }
    }
    __syncthreads();
  } else {
    float m = -INFINITY;
    for (int s = tid; s < splits; s += threads) m = fmaxf(m, records[size_t(s) * (VD + 2)]);
    m = max32(m);
    if (lane == 0) partial[wave] = m;
    __syncthreads();
    if (tid == 0) common_max = fmaxf(fmaxf(partial[0], partial[1]),
                                   fmaxf(partial[2], partial[3]));
    __syncthreads();
    float den = 0;
    for (int s = tid; s < splits; s += threads) {
      const float sm = records[size_t(s) * (VD + 2)], sd = records[size_t(s) * (VD + 2) + 1];
      const float w = sd > 0 ? expf(sm - common_max) : 0.f;
      weights[s] = w;
      den = fmaf(w, sd, den);
    }
    den = sum32(den);
    if (lane == 0) partial[wave] = den;
    __syncthreads();
    if (tid == 0) common_den = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    __syncthreads();
  }
  constexpr int Elems = VD / threads;
  float acc[Elems] = {};
  int s = 0;
  for (; s + 3 < splits; s += 4) {
    const float w0 = weights[s], w1 = weights[s + 1],
                w2 = weights[s + 2], w3 = weights[s + 3];
    Read *r0 = records + size_t(s) * (VD + 2) + 2 + tid;
    Read *r1 = r0 + (VD + 2);
    Read *r2 = r1 + (VD + 2);
    Read *r3 = r2 + (VD + 2);
    float v0[Elems], v1[Elems], v2[Elems], v3[Elems];
#pragma unroll
    for (int d = 0; d < Elems; ++d) {
      v0[d] = r0[d * threads];
      v1[d] = r1[d * threads];
      v2[d] = r2[d * threads];
      v3[d] = r3[d * threads];
    }
#pragma unroll
    for (int d = 0; d < Elems; ++d) {
      acc[d] = fmaf(w0, v0[d], acc[d]);
      acc[d] = fmaf(w1, v1[d], acc[d]);
      acc[d] = fmaf(w2, v2[d], acc[d]);
      acc[d] = fmaf(w3, v3[d], acc[d]);
    }
  }
  for (; s < splits; ++s) {
    const float w = weights[s];
    Read *r = records + size_t(s) * (VD + 2) + 2 + tid;
#pragma unroll
    for (int d = 0; d < Elems; ++d)
      acc[d] = fmaf(w, r[d * threads], acc[d]);
  }
  const float cd = common_den;
  float *__restrict__ dst = out + size_t(head) * VD + tid;
#pragma unroll
  for (int d = 0; d < Elems; ++d)
    dst[d * threads] = cd ? acc[d] / cd : acc[d];
}

template<int VD>
__device__ __forceinline__ void last_block_merge(const float *scratch, float *out,
                                                uint32_t *counters, int head, int splits) {
  __shared__ bool last;
  // Each writer publishes its own partial before the CTA leader signals.
  // Agent-scope acq_rel RMWs chain all completed CTAs; consumer threads each
  // acquire that chain before reading volatile global records. No spinning.
  // HIP memory fences/atomics, read 2026-11-17:
  // https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_cpp_language_extensions.html
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t previous = __hip_atomic_fetch_add(counters + head, 1u,
        __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    last = previous == uint32_t(splits - 1);
  }
  __syncthreads();
  if (!last) return;
  (void)__hip_atomic_load(counters + head, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  merge_body<VD, true>(scratch, out, splits, head);
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_store(counters + head, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

template<class S, int KD, int VD, bool LastBlock = false, int Prefetch = 1>
__global__ __launch_bounds__(128) void tiled_attention(
    const float *__restrict__ q, const S *__restrict__ k, const S *__restrict__ v,
    const uint32_t *__restrict__ positions, float *__restrict__ out,
    float *__restrict__ scratch, FastAttention a, int splits, uint32_t *counters = nullptr) {
  const int head = int(blockIdx.x) % a.query_heads;
  const int split = (int(blockIdx.x) / a.query_heads) % splits;
  const int row = int(blockIdx.x) / (a.query_heads * splits);
  if (a.separate_caches) {
    k += a.cache_row_offsets[row];
    v += a.cache_row_offsets[row];
  }
  const int row_head = row * a.query_heads + head;
  const int kh = head / (a.query_heads / a.kv_heads);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
  using Record = std::conditional_t<LastBlock, volatile float, float>;
  Record *record = splits == 1 ? nullptr :
      scratch + (size_t(row_head) * splits + split) * (VD + 2);
  uint32_t begin = 0, end = 0;
  const bool valid = range(positions, row, a, begin, end);
  const uint32_t length = (end - begin + splits - 1) / splits;
  const uint32_t first = min(end, begin + uint32_t(split) * length);
  const uint32_t last = min(end, first + length);
  if (!valid || first == last) {
    if (tid == 0 && record) { record[0] = -INFINITY; record[1] = 0; }
    for (int d = tid; d < VD; d += threads) {
      if (record) record[d + 2] = valid ? 0.f : NAN;
      else out[size_t(row_head) * VD + d] = valid ? 0.f : NAN;
    }
    if constexpr (LastBlock) last_block_merge<VD>(scratch, out, counters, head, splits);
    return;
  }
  __shared__ float scores[tile], probabilities[tile], alpha_shared, den_shared;
  float qr[KD / 32], acc[VD / threads] = {};
#pragma unroll
  for (int d = 0; d < KD / 32; ++d)
    qr[d] = q[size_t(row_head) * KD + lane + d * 32];
  float m = -INFINITY, den = 0;
  for (uint32_t p = first; p < last; p += tile) {
    for (int j = wave; j < tile; j += 4) {
      float dot = 0;
      if (p + j < last) {
        const size_t base = (size_t(slot(p + j, a)) * a.kv_heads + kh) * KD;
#pragma unroll
        for (int d = 0; d < KD / 32; ++d)
          dot = fmaf(qr[d], load(k[base + lane + d * 32]), dot);
      }
      dot = sum32(dot);
      if (lane == 0) scores[j] = p + j < last ? dot : -INFINITY;
    }
    __syncthreads();
    if (wave == 0) {
      const float x = scores[lane], y = scores[lane + 32];
      const float nm = fmaxf(m, max32(fmaxf(x, y)));
      const float alpha = m == -INFINITY ? 0.f : expf(m - nm);
      const float px = x == -INFINITY ? 0.f : expf(x - nm);
      const float py = y == -INFINITY ? 0.f : expf(y - nm);
      probabilities[lane] = px;
      probabilities[lane + 32] = py;
      den = den * alpha + sum32(px + py);
      m = nm;
      if (lane == 0) { alpha_shared = alpha; den_shared = den; }
    }
    __syncthreads();
#pragma unroll
    for (int d = 0; d < VD / threads; ++d) acc[d] *= alpha_shared;
    const int count = int(min(uint32_t(tile), last - p));
    if constexpr (Prefetch == 1) {
      for (int j = 0; j < count; ++j) {
        const float prob = probabilities[j];
        const size_t base = (size_t(slot(p + j, a)) * a.kv_heads + kh) * VD;
#pragma unroll
        for (int d = 0; d < VD / threads; ++d)
          acc[d] = fmaf(prob, load(v[base + tid + d * threads]), acc[d]);
      }
    } else {
      for (int j = 0; j < count; j += Prefetch) {
        float prob[Prefetch], values[Prefetch][VD / threads];
#pragma unroll
        for (int r = 0; r < Prefetch; ++r) {
          prob[r] = j + r < count ? probabilities[j + r] : 0.f;
          if (j + r < count) {
            const size_t base = (size_t(slot(p + j + r, a)) * a.kv_heads + kh) * VD;
#pragma unroll
            for (int d = 0; d < VD / threads; ++d) values[r][d] = load(v[base + tid + d * threads]);
          }
        }
#if defined(__HIP_DEVICE_COMPILE__)
        // Keep the independent loads ahead of the dependent FMA chain.
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int r = 0; r < Prefetch; ++r) {
          if (j + r < count) {
#pragma unroll
            for (int d = 0; d < VD / threads; ++d) acc[d] = fmaf(prob[r], values[r][d], acc[d]);
          }
        }
      }
    }
    __syncthreads();
  }
  if (record) {
    if (tid == 0) { record[0] = m; record[1] = den; }
#pragma unroll
    for (int d = 0; d < VD / threads; ++d) record[2 + tid + d * threads] = acc[d];
  } else {
#pragma unroll
    for (int d = 0; d < VD / threads; ++d)
      out[size_t(row_head) * VD + tid + d * threads] = acc[d] / den_shared;
  }
  if constexpr (LastBlock) last_block_merge<VD>(scratch, out, counters, head, splits);
}

template<int VD>
__global__ __launch_bounds__(128) void merge_attention(
    const float *__restrict__ scratch, float *__restrict__ out, int splits) {
  merge_body<VD>(scratch, out, splits, int(blockIdx.x));
}

// Zero-LDS, zero-barrier, 4-CTAs-per-head single-wave merge for D=256, splits<=32.
// Launches 64/128/256 CTAs for B=1/2/4 (4x more active CUs than 16/32/64), keeps
// split weights in registers via __shfl, and preserves 100% bitwise parity with
// merge_body<256> in ascending split order.
template<bool Aligned8>
__global__ __launch_bounds__(32) void merge_local256_fast(
    const float *__restrict__ scratch, float *__restrict__ out, int splits) {
  const int lane = threadIdx.x;
  const int chunk = blockIdx.x;
  const int head = blockIdx.y;
  const float *__restrict__ records = scratch + size_t(head) * splits * 258;
  const float sm = lane < splits ? records[size_t(lane) * 258] : -INFINITY;
  const float sd = lane < splits ? records[size_t(lane) * 258 + 1] : 0.f;
  const float cm = max32(sm);
  const float w_lane = (lane < splits && sd > 0.f) ? expf(sm - cm) : 0.f;
  const float cd = sum32(fmaf(w_lane, sd, 0.f));
  const int col2 = chunk * 64 + lane * 2;
  float a0 = 0.f, a1 = 0.f;
  int s = 0;
  for (; s + 3 < splits; s += 4) {
    const float w0 = __shfl(w_lane, s, 32);
    const float w1 = __shfl(w_lane, s + 1, 32);
    const float w2 = __shfl(w_lane, s + 2, 32);
    const float w3 = __shfl(w_lane, s + 3, 32);
    const float *__restrict__ r0 = records + size_t(s) * 258 + 2 + col2;
    const float *__restrict__ r1 = r0 + 258;
    const float *__restrict__ r2 = r1 + 258;
    const float *__restrict__ r3 = r2 + 258;
    float2 v0, v1, v2, v3;
    if constexpr (Aligned8) {
      v0 = *reinterpret_cast<const float2 *>(r0);
      v1 = *reinterpret_cast<const float2 *>(r1);
      v2 = *reinterpret_cast<const float2 *>(r2);
      v3 = *reinterpret_cast<const float2 *>(r3);
    } else {
      v0 = make_float2(r0[0], r0[1]);
      v1 = make_float2(r1[0], r1[1]);
      v2 = make_float2(r2[0], r2[1]);
      v3 = make_float2(r3[0], r3[1]);
    }
    a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v0.y, a1);
    a0 = fmaf(w1, v1.x, a0); a1 = fmaf(w1, v1.y, a1);
    a0 = fmaf(w2, v2.x, a0); a1 = fmaf(w2, v2.y, a1);
    a0 = fmaf(w3, v3.x, a0); a1 = fmaf(w3, v3.y, a1);
  }
  for (; s < splits; ++s) {
    const float w = __shfl(w_lane, s, 32);
    const float *__restrict__ r = records + size_t(s) * 258 + 2 + col2;
    float2 v;
    if constexpr (Aligned8) v = *reinterpret_cast<const float2 *>(r);
    else v = make_float2(r[0], r[1]);
    a0 = fmaf(w, v.x, a0);
    a1 = fmaf(w, v.y, a1);
  }
  float *__restrict__ dst = out + size_t(head) * 256 + col2;
  const float o0 = cd ? a0 / cd : a0;
  const float o1 = cd ? a1 / cd : a1;
  if constexpr (Aligned8) {
    *reinterpret_cast<float2 *>(dst) = make_float2(o0, o1);
  } else {
    dst[0] = o0;
    dst[1] = o1;
  }
}

void launch_merge_256(const float *scratch, float *out, int heads, int splits, hipStream_t stream) {
  if (splits <= 32) {
    const bool aligned8 = (uintptr_t(scratch) % 8 == 0) && (uintptr_t(out) % 8 == 0);
    if (aligned8)
      merge_local256_fast<true><<<dim3(4, heads), 32, 0, stream>>>(scratch, out, splits);
    else
      merge_local256_fast<false><<<dim3(4, heads), 32, 0, stream>>>(scratch, out, splits);
  } else {
    merge_attention<256><<<heads, threads, 0, stream>>>(scratch, out, splits);
  }
  launch_check();
}

template<class S, int KD, int VD>
__global__ __launch_bounds__(128) void split_short_kernel(
    const float *__restrict__ q, const S *__restrict__ k, const S *__restrict__ v,
    const uint32_t *__restrict__ positions, float *__restrict__ scratch,
    FastAttention a) {
  const int lane = threadIdx.x & 31;
  const int task = int(blockIdx.x) * 4 + int(threadIdx.x) / 32;
  if (task >= a.query_heads * a.splits) return;
  const int head = task % a.query_heads, split = task / a.query_heads;
  const int kh = head / (a.query_heads / a.kv_heads);
  float *record = scratch + (size_t(head) * a.splits + split) * (VD + 2);
  uint32_t begin = 0, end = 0;
  if (!range(positions, 0, a, begin, end)) {
    if (lane == 0) { record[0] = -INFINITY; record[1] = 0; }
    for (int d = lane; d < VD; d += 32) record[d + 2] = NAN;
    return;
  }
  const uint32_t chunk = (end - begin + a.splits - 1) / a.splits;
  begin = min(end, begin + uint32_t(split) * chunk);
  end = min(end, begin + chunk);
  float qr[KD / 32], acc[VD / 32] = {};
#pragma unroll
  for (int d = 0; d < KD / 32; ++d) qr[d] = q[size_t(head) * KD + lane + d * 32];
  float m = -INFINITY, den = 0;
  for (uint32_t p = begin; p < end; p += 4) {
    float score[4] = {};
    uint32_t slots[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      slots[j] = slot(p + j, a);
      if (p + j < end) {
        const size_t base = (size_t(slots[j]) * a.kv_heads + kh) * KD;
#pragma unroll
        for (int d = 0; d < KD / 32; ++d)
          score[j] = fmaf(qr[d], load(k[base + lane + d * 32]), score[j]);
      }
      score[j] = sum32(score[j]);
      if (p + j >= end) score[j] = -INFINITY;
    }
    const float nm = fmaxf(m, fmaxf(fmaxf(score[0], score[1]), fmaxf(score[2], score[3])));
    const float alpha = m == -INFINITY ? 0.f : expf(m - nm);
    float prob[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) prob[j] = p + j < end ? expf(score[j] - nm) : 0.f;
    den = den * alpha + ((prob[0] + prob[1]) + (prob[2] + prob[3]));
    m = nm;
#pragma unroll
    for (int d = 0; d < VD / 32; ++d) acc[d] *= alpha;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (p + j < end) {
        const size_t base = (size_t(slots[j]) * a.kv_heads + kh) * VD;
#pragma unroll
        for (int d = 0; d < VD / 32; ++d)
          acc[d] = fmaf(prob[j], load(v[base + lane + d * 32]), acc[d]);
      }
    }
  }
  if (lane == 0) { record[0] = m; record[1] = den; }
#pragma unroll
  for (int d = 0; d < VD / 32; ++d) record[2 + lane + d * 32] = acc[d];
}

template<class S, int KD, int VD>
void dispatch_split_short(const float *q, const S *k, const S *v,
                          const uint32_t *positions, float *out, void *scratch,
                          const FastAttention &a, hipStream_t stream) {
  split_short_kernel<S, KD, VD><<<(a.query_heads * a.splits + 3) / 4, threads, 0, stream>>>(
      q, k, v, positions, static_cast<float *>(scratch), a);
  launch_check();
  merge_attention<VD><<<a.query_heads, threads, 0, stream>>>(static_cast<const float *>(scratch), out, a.splits);
  launch_check();
}
template<class S>
void split_short(const float *q, const S *k, const S *v, const uint32_t *positions,
                 float *out, void *scratch, size_t bytes, const FastAttention &a,
                 hipStream_t stream) {
  require(!a.separate_caches, "split-short attention: separate caches unsupported");
  const size_t need = fast_attention_workspace_bytes(a);
  require(a.queries == 1 && a.splits >= 2 && a.splits <= 32,
          "split-short attention: one query and explicit 2..32 splits required");
  require(q && k && v && positions && out && scratch && bytes >= need &&
      reinterpret_cast<uintptr_t>(scratch) % 4 == 0,
      "split-short attention: invalid buffers or scratch");
  if (a.key_dim == 256 && a.value_dim == 256)
    dispatch_split_short<S, 256, 256>(q, k, v, positions, out, scratch, a, stream);
  else if (a.key_dim == 256)
    dispatch_split_short<S, 256, 512>(q, k, v, positions, out, scratch, a, stream);
  else if (a.value_dim == 256)
    dispatch_split_short<S, 512, 256>(q, k, v, positions, out, scratch, a, stream);
  else dispatch_split_short<S, 512, 512>(q, k, v, positions, out, scratch, a, stream);
}

template<class S, int KD, int VD>
void dispatch(const float *q, const S *k, const S *v, const uint32_t *positions,
              float *out, void *scratch, const FastAttention &a, int splits,
              uint32_t span, hipStream_t stream) {
  if (span <= 128 && splits == 1) {
    short_attention<S, KD, VD><<<(a.queries * a.query_heads + 3) / 4, threads, 0, stream>>>(
        q, k, v, positions, out, a);
  } else {
    tiled_attention<S, KD, VD><<<a.queries * a.query_heads * splits, threads, 0, stream>>>(
        q, k, v, positions, out, static_cast<float *>(scratch), a, splits);
    launch_check();
    if (splits > 1)
      merge_attention<VD><<<a.queries * a.query_heads, threads, 0, stream>>>(
          static_cast<const float *>(scratch), out, splits);
  }
  launch_check();
}
template<class S>
void attention(const float *q, const S *k, const S *v, const uint32_t *positions,
               float *out, void *scratch, size_t bytes, const FastAttention &a,
               hipStream_t stream) {
  const uint32_t span = validate(a);
  const int splits = fast_attention_splits(a);
  const size_t need = fast_attention_workspace_bytes(a);
  require(q && k && v && positions && out && (!need || (scratch && bytes >= need)),
          "fast_attention: null buffer or insufficient scratch");
  if (need) require(reinterpret_cast<uintptr_t>(scratch) % alignof(float) == 0,
                    "fast_attention: scratch alignment");
  if (a.key_dim == 256 && a.value_dim == 256)
    dispatch<S, 256, 256>(q, k, v, positions, out, scratch, a, splits, span, stream);
  else if (a.key_dim == 256)
    dispatch<S, 256, 512>(q, k, v, positions, out, scratch, a, splits, span, stream);
  else if (a.value_dim == 256)
    dispatch<S, 512, 256>(q, k, v, positions, out, scratch, a, splits, span, stream);
  else dispatch<S, 512, 512>(q, k, v, positions, out, scratch, a, splits, span, stream);
}


template<class S>
void last_block(const float *q, const S *k, const S *v, const uint32_t *p,
                float *out, void *scratch, size_t bytes, const FastAttention &a,
                uint32_t *counters, hipStream_t stream) {
  require(!a.separate_caches, "last-block attention: separate caches unsupported");
  const size_t need = fast_attention_workspace_bytes(a);
  require(a.queries == 1 && a.splits >= 2 && a.splits <= 32,
          "last-block attention: one query and explicit 2..32 splits required");
  require(q && k && v && p && out && scratch && bytes >= need && counters &&
      reinterpret_cast<uintptr_t>(scratch) % 4 == 0 && reinterpret_cast<uintptr_t>(counters) % 4 == 0,
      "last-block attention: invalid buffers or scratch");
  const int blocks = a.query_heads * a.splits;
  if (a.key_dim == 256 && a.value_dim == 256)
    tiled_attention<S, 256, 256, true><<<blocks, threads, 0, stream>>>(q, k, v, p, out,
        static_cast<float *>(scratch), a, a.splits, counters);
  else if (a.key_dim == 256)
    tiled_attention<S, 256, 512, true><<<blocks, threads, 0, stream>>>(q, k, v, p, out,
        static_cast<float *>(scratch), a, a.splits, counters);
  else if (a.value_dim == 256)
    tiled_attention<S, 512, 256, true><<<blocks, threads, 0, stream>>>(q, k, v, p, out,
        static_cast<float *>(scratch), a, a.splits, counters);
  else tiled_attention<S, 512, 512, true><<<blocks, threads, 0, stream>>>(q, k, v, p, out,
        static_cast<float *>(scratch), a, a.splits, counters);
  launch_check();
}

template<class S, int KD, int VD, int Rows>
void prefetch_dispatch(const float *q, const S *k, const S *v, const uint32_t *p,
                       float *out, void *scratch, const FastAttention &a, int splits,
                       hipStream_t stream) {
  tiled_attention<S, KD, VD, false, Rows><<<a.queries * a.query_heads * splits, threads, 0, stream>>>(
      q, k, v, p, out, static_cast<float *>(scratch), a, splits);
  launch_check();
  if (splits > 1)
    merge_attention<VD><<<a.queries * a.query_heads, threads, 0, stream>>>(static_cast<const float *>(scratch), out, splits);
  launch_check();
}
template<class S, int Rows>
void prefetch(const float *q, const S *k, const S *v, const uint32_t *p, float *out,
              void *scratch, size_t bytes, const FastAttention &a, hipStream_t stream) {
  const size_t need = fast_attention_workspace_bytes(a);
  const int splits = fast_attention_splits(a);
  require(q && k && v && p && out && (!need || (scratch && bytes >= need &&
      reinterpret_cast<uintptr_t>(scratch) % 4 == 0)), "attention V-prefetch: invalid buffers or scratch");
  if (splits == 1 && validate(a) <= 128) {
    attention(q, k, v, p, out, scratch, bytes, a, stream); return;
  }
  if (a.key_dim == 256 && a.value_dim == 256)
    prefetch_dispatch<S, 256, 256, Rows>(q, k, v, p, out, scratch, a, splits, stream);
  else if (a.key_dim == 256)
    prefetch_dispatch<S, 256, 512, Rows>(q, k, v, p, out, scratch, a, splits, stream);
  else if (a.value_dim == 256)
    prefetch_dispatch<S, 512, 256, Rows>(q, k, v, p, out, scratch, a, splits, stream);
  else prefetch_dispatch<S, 512, 512, Rows>(q, k, v, p, out, scratch, a, splits, stream);
}

template<class S>
__global__ void copy_kv(const float *__restrict__ k, const float *__restrict__ v,
                      S *__restrict__ ck, S *__restrict__ cv,
                      const uint32_t *__restrict__ positions, int nh, int kd,
                      int vd, uint32_t capacity, bool ring) {
  const uint32_t p = positions[blockIdx.y];
  if (!ring && p >= capacity) return;
  const uint32_t slot = ring ? p % capacity : p;
  const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
  if (i < nh * kd) ck[size_t(slot) * nh * kd + i] = S(k[size_t(blockIdx.y) * nh * kd + i]);
  if (i < nh * vd) cv[size_t(slot) * nh * vd + i] = S(v[size_t(blockIdx.y) * nh * vd + i]);
}
template<class S>
void copy(const float *k, const float *v, S *ck, S *cv, const uint32_t *positions,
          int n, int nh, int kd, int vd, uint32_t cap, bool ring, hipStream_t stream) {
  require(k && v && ck && cv && positions && n > 0 && n <= 512 && nh > 0 && nh <= 64 &&
              dimension(kd) && dimension(vd) && cap > 0 && (!ring || cap >= uint32_t(n)),
          "fast_kv_copy: invalid buffers or shape");
  copy_kv<S><<<dim3((nh * std::max(kd, vd) + 255) / 256, n), 256, 0, stream>>>(
      k, v, ck, cv, positions, nh, kd, vd, cap, ring);
  launch_check();
}
} // namespace

int fast_attention_splits(const FastAttention &a) {
  const uint32_t span = validate(a);
  if (a.splits) return a.splits;
  const int occupancy = std::max(1, 1024 / (a.queries * a.query_heads));
  return std::min({automatic_max_splits, occupancy, int((span + 255) / 256)});
}
size_t fast_attention_workspace_bytes(const FastAttention &a) {
  const int splits = fast_attention_splits(a);
  if (splits == 1) return 0;
  return size_t(a.queries) * a.query_heads * splits * (a.value_dim + 2) * sizeof(float);
}
size_t fast_attention_workspace_bytes(int queries, int heads, int dim,
                                      uint32_t capacity) {
  FastAttention a;
  a.queries = queries; a.query_heads = heads; a.kv_heads = 1;
  a.key_dim = a.value_dim = dim; a.capacity = capacity;
  return fast_attention_workspace_bytes(a);
}
int fast_attention_decode_candidate_splits(const FastAttention &a) {
  const uint32_t span = validate(a);
  require(a.queries == 1, "fast_attention: decode candidate requires one query");
  return a.key_dim == 256 || span <= 128 ? 16 : 32;
}
size_t fast_attention_workspace_bytes(int queries, int heads, int dim,
                                      uint32_t capacity, int splits) {
  FastAttention a;
  a.queries = queries; a.query_heads = heads; a.kv_heads = 1;
  a.key_dim = a.value_dim = dim; a.capacity = capacity; a.splits = splits;
  return fast_attention_workspace_bytes(a);
}
void fast_attention(const float *q, const __half *k, const __half *v,
                    const uint32_t *p, float *out, void *s, size_t bytes,
                    const FastAttention &a, hipStream_t stream) {
  attention(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention(const float *q, const float *k, const float *v,
                    const uint32_t *p, float *out, void *s, size_t bytes,
                    const FastAttention &a, hipStream_t stream) {
  attention(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention_v_prefetch(const float *q, const __half *k, const __half *v,
                               const uint32_t *p, float *out, void *s, size_t bytes,
                               const FastAttention &a, int rows, hipStream_t stream) {
  require(rows == 4 || rows == 8, "attention V-prefetch: rows must be 4 or 8");
  if (rows == 4) prefetch<__half, 4>(q, k, v, p, out, s, bytes, a, stream);
  else prefetch<__half, 8>(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention_v_prefetch(const float *q, const float *k, const float *v,
                               const uint32_t *p, float *out, void *s, size_t bytes,
                               const FastAttention &a, int rows, hipStream_t stream) {
  require(rows == 4 || rows == 8, "attention V-prefetch: rows must be 4 or 8");
  if (rows == 4) prefetch<float, 4>(q, k, v, p, out, s, bytes, a, stream);
  else prefetch<float, 8>(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention_split_short(const float *q, const __half *k, const __half *v,
                                const uint32_t *p, float *out, void *s, size_t bytes,
                                const FastAttention &a, hipStream_t stream) {
  split_short(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention_split_short(const float *q, const float *k, const float *v,
                                const uint32_t *p, float *out, void *s, size_t bytes,
                                const FastAttention &a, hipStream_t stream) {
  split_short(q, k, v, p, out, s, bytes, a, stream);
}
void fast_attention_last_block_init(uint32_t *counters, int heads, hipStream_t stream) {
  require(counters && heads > 0 && heads <= 64 && reinterpret_cast<uintptr_t>(counters) % 4 == 0,
          "last-block attention: invalid counters");
  const hipError_t e = hipMemsetAsync(counters, 0, size_t(heads) * sizeof(uint32_t), stream);
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
void fast_attention_last_block(const float *q, const __half *k, const __half *v,
                               const uint32_t *p, float *out, void *s, size_t bytes,
                               const FastAttention &a, uint32_t *counters, hipStream_t stream) {
  last_block(q, k, v, p, out, s, bytes, a, counters, stream);
}
void fast_attention_last_block(const float *q, const float *k, const float *v,
                               const uint32_t *p, float *out, void *s, size_t bytes,
                               const FastAttention &a, uint32_t *counters, hipStream_t stream) {
  last_block(q, k, v, p, out, s, bytes, a, counters, stream);
}
void fast_kv_copy(const float *k, const float *v, __half *ck, __half *cv,
                  const uint32_t *p, int n, int nh, int kd, int vd,
                  uint32_t cap, bool ring, hipStream_t stream) {
  copy(k, v, ck, cv, p, n, nh, kd, vd, cap, ring, stream);
}
void fast_kv_copy(const float *k, const float *v, float *ck, float *cv,
                  const uint32_t *p, int n, int nh, int kd, int vd,
                  uint32_t cap, bool ring, hipStream_t stream) {
  copy(k, v, ck, cv, p, n, nh, kd, vd, cap, ring, stream);
}
} // namespace g4::gpu

namespace g4::gpu {
namespace {
// Project-owned paired-head CTA. Each split is at most 32 keys; four waves
// retain native lane-strided QK reductions while sharing K/V between heads.
// Optimized with 2-key K prefetch, 4-key V prefetch, and hoisted ring-wrap check,
// preserving 100% bitwise scratch and output parity with fast_attention.
__global__ __launch_bounds__(128) void local32_partial(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ scratch, FastAttention a) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int kh = blockIdx.x & 7, split = (blockIdx.x >> 3) & 31,
            row = blockIdx.x >> 8, rh = row * 16 + kh * 2;
  float *__restrict__ r0 = scratch + (size_t(rh) * 32 + split) * 258;
  float *__restrict__ r1 = r0 + 32 * 258;
  uint32_t begin = 0, end = 0;
  const bool valid = range(positions, row, a, begin, end);
  const uint32_t length = (end - begin + 31) / 32,
                 first = min(end, begin + uint32_t(split) * length),
                 last = min(end, first + length);
  if (!valid || first == last) {
    if (!tid) {
      r0[0] = r1[0] = -INFINITY;
      r0[1] = r1[1] = 0.f;
    }
    for (int d = tid; d < 256; d += 128)
      r0[2 + d] = r1[2 + d] = valid ? 0.f : NAN;
    return;
  }
  const uint64_t offset = a.separate_caches ? a.cache_row_offsets[row] : 0;
  k += offset;
  v += offset;
  __shared__ float scores[2][32], probs[2][32], maxima[2], denoms[2];
  const uint32_t first_slot = slot(first, a);
  const int count = int(last - first);
  const bool wraps = first_slot + uint32_t(count) > a.capacity;
  float qr0[8], qr1[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    qr0[d] = q[size_t(rh) * 256 + lane + d * 32];
    qr1[d] = q[size_t(rh + 1) * 256 + lane + d * 32];
  }
  auto key_slot = [&](int j) -> uint32_t {
    uint32_t s = first_slot + uint32_t(j);
    if (wraps && s >= a.capacity) s -= a.capacity;
    return s;
  };
  // Prefetch 2 keys per wave iteration (8 keys per wave total: j = wave + 4*t).
  for (int j0 = wave; j0 < 32; j0 += 8) {
    const int j1 = j0 + 4;
    const bool ok0 = j0 < count, ok1 = j1 < count;
    __half k0[8], k1[8];
    if (ok0) {
      const uint32_t base0 = (key_slot(j0) * 8u + uint32_t(kh)) * 256u + uint32_t(lane);
#pragma unroll
      for (int d = 0; d < 8; ++d) k0[d] = k[base0 + uint32_t(d * 32)];
    }
    if (ok1) {
      const uint32_t base1 = (key_slot(j1) * 8u + uint32_t(kh)) * 256u + uint32_t(lane);
#pragma unroll
      for (int d = 0; d < 8; ++d) k1[d] = k[base1 + uint32_t(d * 32)];
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
    if (ok0) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const float kv = __half2float(k0[d]);
        x0 = fmaf(qr0[d], kv, x0);
        x1 = fmaf(qr1[d], kv, x1);
      }
    }
    if (ok1) {
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const float kv = __half2float(k1[d]);
        y0 = fmaf(qr0[d], kv, y0);
        y1 = fmaf(qr1[d], kv, y1);
      }
    }
    x0 = sum32(x0);
    x1 = sum32(x1);
    y0 = sum32(y0);
    y1 = sum32(y1);
    if (!lane) {
      scores[0][j0] = ok0 ? x0 : -INFINITY;
      scores[1][j0] = ok0 ? x1 : -INFINITY;
      scores[0][j1] = ok1 ? y0 : -INFINITY;
      scores[1][j1] = ok1 ? y1 : -INFINITY;
    }
  }
  __syncthreads();
  if (wave < 2) {
    const float x = scores[wave][lane],
                m = fmaxf(-INFINITY, max32(fmaxf(x, -INFINITY)));
    const float p = x == -INFINITY ? 0.f : expf(x - m);
    probs[wave][lane] = p;
    const float den = sum32(p + 0.f);
    if (!lane) {
      maxima[wave] = m;
      denoms[wave] = den;
    }
  }
  __syncthreads();
  float acc0[2]{}, acc1[2]{};
  const __half2 *__restrict__ vp = reinterpret_cast<const __half2 *>(v);
  int j = 0;
  for (; j + 3 < count; j += 4) {
    __half2 vh[4];
    float w0[4], w1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      vh[u] = vp[(key_slot(j + u) * 8u + uint32_t(kh)) * 128u + uint32_t(tid)];
      w0[u] = probs[0][j + u];
      w1[u] = probs[1][j + u];
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 val = __half22float2(vh[u]);
      acc0[0] = fmaf(w0[u], val.x, acc0[0]);
      acc0[1] = fmaf(w0[u], val.y, acc0[1]);
      acc1[0] = fmaf(w1[u], val.x, acc1[0]);
      acc1[1] = fmaf(w1[u], val.y, acc1[1]);
    }
  }
  for (; j < count; ++j) {
    const float2 val = __half22float2(vp[(key_slot(j) * 8u + uint32_t(kh)) * 128u + uint32_t(tid)]);
    const float w0 = probs[0][j], w1 = probs[1][j];
    acc0[0] = fmaf(w0, val.x, acc0[0]);
    acc0[1] = fmaf(w0, val.y, acc0[1]);
    acc1[0] = fmaf(w1, val.x, acc1[0]);
    acc1[1] = fmaf(w1, val.y, acc1[1]);
  }
  if (!tid) {
    r0[0] = maxima[0];
    r1[0] = maxima[1];
    r0[1] = denoms[0];
    r1[1] = denoms[1];
  }
  r0[2 + tid * 2] = acc0[0];
  r0[3 + tid * 2] = acc0[1];
  r1[2 + tid * 2] = acc1[0];
  r1[3 + tid * 2] = acc1[1];
}

union Pack8Half {
  uint4 u;
  __half2 h[4];
};

// Low-LDS single-pass local SWA decode kernel (D=256, QH=16, KVH=8, W=1024, B=1..4, S=1..32).
// Built on the proven local32_partial 4-wave architecture (~544 B LDS, 16 waves/SIMD,
// 1 expf()/key, 4-key V prefetch) upgraded with coalesced 128-bit uint4 K loads
// (8x fewer K load instructions) and lock-free agent-scope last-block merge across
// splits so all 25 separate merge_attention dispatches are eliminated.
__global__ __launch_bounds__(128) void local_single_kernel(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ out, float *__restrict__ scratch,
    FastAttention a, uint32_t *__restrict__ counters) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int kh = blockIdx.x, split = blockIdx.y, row = blockIdx.z;
  const int rh = row * 16 + kh * 2;
  const int splits = a.splits;
  volatile float *r0 = splits == 1 ? nullptr : scratch + (size_t(rh) * splits + split) * 258;
  volatile float *r1 = splits == 1 ? nullptr : r0 + size_t(splits) * 258;

  __shared__ union {
    struct {
      float scores[2][32], probs[2][32], alpha[2], maxima[2], denoms[2];
    } p;
    struct {
      float mw[2][32], mden[2];
    } m;
  } smem;
  __shared__ bool is_last;

  auto last_block_merge_pair = [&]() {
    if (splits == 1) return;
    const int counter_idx = row * 8 + kh;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const uint32_t prev = __hip_atomic_fetch_add(
          counters + counter_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      is_last = (prev == uint32_t(splits - 1));
    }
    __syncthreads();
    if (!is_last) return;
    (void)__hip_atomic_load(counters + counter_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    volatile const float *recs0 = scratch + size_t(rh) * splits * 258;
    volatile const float *recs1 = recs0 + size_t(splits) * 258;
    if (wave < 2) {
      volatile const float *recs = wave == 0 ? recs0 : recs1;
      const float sm = lane < splits ? recs[size_t(lane) * 258] : -INFINITY;
      const float sd = lane < splits ? recs[size_t(lane) * 258 + 1] : 0.f;
      const float cm = max32(sm);
      const float w = (lane < splits && sd > 0.f) ? expf(sm - cm) : 0.f;
      if (lane < splits) smem.m.mw[wave][lane] = w;
      const float cd = sum32(fmaf(w, sd, 0.f));
      if (lane == 0) smem.m.mden[wave] = cd;
    }
    __syncthreads();
    const int col2 = tid * 2;
    float a0_lo = 0.f, a0_hi = 0.f, a1_lo = 0.f, a1_hi = 0.f;
    int s = 0;
    for (; s + 3 < splits; s += 4) {
      const float w00 = smem.m.mw[0][s], w01 = smem.m.mw[0][s + 1],
                  w02 = smem.m.mw[0][s + 2], w03 = smem.m.mw[0][s + 3];
      const float w10 = smem.m.mw[1][s], w11 = smem.m.mw[1][s + 1],
                  w12 = smem.m.mw[1][s + 2], w13 = smem.m.mw[1][s + 3];
      volatile const float *p0 = recs0 + size_t(s) * 258 + 2 + col2;
      volatile const float *p1 = recs1 + size_t(s) * 258 + 2 + col2;
      const float u00 = p0[0], u01 = p0[258], u02 = p0[516], u03 = p0[774];
      const float v00 = p0[1], v01 = p0[259], v02 = p0[517], v03 = p0[775];
      const float u10 = p1[0], u11 = p1[258], u12 = p1[516], u13 = p1[774];
      const float v10 = p1[1], v11 = p1[259], v12 = p1[517], v13 = p1[775];
      a0_lo = fmaf(w03, u03, fmaf(w02, u02, fmaf(w01, u01, fmaf(w00, u00, a0_lo))));
      a0_hi = fmaf(w03, v03, fmaf(w02, v02, fmaf(w01, v01, fmaf(w00, v00, a0_hi))));
      a1_lo = fmaf(w13, u13, fmaf(w12, u12, fmaf(w11, u11, fmaf(w10, u10, a1_lo))));
      a1_hi = fmaf(w13, v13, fmaf(w12, v12, fmaf(w11, v11, fmaf(w10, v10, a1_hi))));
    }
    for (; s < splits; ++s) {
      const float w0 = smem.m.mw[0][s], w1 = smem.m.mw[1][s];
      volatile const float *p0 = recs0 + size_t(s) * 258 + 2 + col2;
      volatile const float *p1 = recs1 + size_t(s) * 258 + 2 + col2;
      a0_lo = fmaf(w0, p0[0], a0_lo);
      a0_hi = fmaf(w0, p0[1], a0_hi);
      a1_lo = fmaf(w1, p1[0], a1_lo);
      a1_hi = fmaf(w1, p1[1], a1_hi);
    }
    const float d0 = smem.m.mden[0], d1 = smem.m.mden[1];
    float *__restrict__ dst0 = out + size_t(rh) * 256 + col2;
    float *__restrict__ dst1 = dst0 + 256;
    dst0[0] = d0 ? a0_lo / d0 : a0_lo;
    dst0[1] = d0 ? a0_hi / d0 : a0_hi;
    dst1[0] = d1 ? a1_lo / d1 : a1_lo;
    dst1[1] = d1 ? a1_hi / d1 : a1_hi;
    __syncthreads();
    if (tid == 0)
      __hip_atomic_store(counters + counter_idx, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  };

  uint32_t begin = 0, end = 0;
  const bool valid = range(positions, row, a, begin, end);
  const uint32_t length = (end - begin + splits - 1) / splits;
  const uint32_t first = min(end, begin + uint32_t(split) * length);
  const uint32_t last = min(end, first + length);
  if (!valid || first == last) {
    const float fill = valid ? 0.f : NAN;
    const int col2 = tid * 2;
    if (r0) {
      if (!tid) {
        r0[0] = -INFINITY; r1[0] = -INFINITY;
        r0[1] = 0.f; r1[1] = 0.f;
      }
      r0[2 + col2] = fill; r0[3 + col2] = fill;
      r1[2 + col2] = fill; r1[3 + col2] = fill;
      last_block_merge_pair();
    } else {
      float *__restrict__ dst0 = out + size_t(rh) * 256 + col2;
      dst0[0] = fill; dst0[1] = fill;
      dst0[256] = fill; dst0[257] = fill;
    }
    return;
  }

  const uint64_t offset = a.separate_caches ? a.cache_row_offsets[row] : 0;
  const uint4 *__restrict__ k4 = reinterpret_cast<const uint4 *>(k + offset);
  const __half2 *__restrict__ vp = reinterpret_cast<const __half2 *>(v + offset);
  const uint32_t first_slot = slot(first, a);
  const uint32_t total_count = last - first;
  const bool wraps = a.ring && (first_slot + total_count > a.capacity);

  float qr0[8], qr1[8];
  const float *__restrict__ q0 = q + size_t(rh) * 256 + lane * 8;
  const float *__restrict__ q1 = q0 + 256;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    qr0[d] = q0[d];
    qr1[d] = q1[d];
  }
  float acc0[2]{}, acc1[2]{};
  float mw = -INFINITY, denw = 0.f;

  auto get_slot = [&](uint32_t rel) -> uint32_t {
    uint32_t s = first_slot + rel;
    if (wraps && s >= a.capacity) s -= a.capacity;
    return s;
  };

  for (uint32_t tile_base = 0; tile_base < total_count; tile_base += 32u) {
    const int count = int(min(32u, total_count - tile_base));
    // 2-key prefetched coalesced 128-bit uint4 K loads (1 load/key/wave).
    for (int j0 = wave; j0 < 32; j0 += 8) {
      const int j1 = j0 + 4;
      const bool ok0 = j0 < count, ok1 = j1 < count;
      Pack8Half kr0, kr1;
      if (ok0) kr0.u = k4[(size_t(get_slot(tile_base + uint32_t(j0))) * 8 + kh) * 32 + lane];
      if (ok1) kr1.u = k4[(size_t(get_slot(tile_base + uint32_t(j1))) * 8 + kh) * 32 + lane];
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
      if (ok0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 kf = __half22float2(kr0.h[c]);
          x0 = fmaf(qr0[c * 2], kf.x, x0);
          x0 = fmaf(qr0[c * 2 + 1], kf.y, x0);
          x1 = fmaf(qr1[c * 2], kf.x, x1);
          x1 = fmaf(qr1[c * 2 + 1], kf.y, x1);
        }
      }
      if (ok1) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 kf = __half22float2(kr1.h[c]);
          y0 = fmaf(qr0[c * 2], kf.x, y0);
          y0 = fmaf(qr0[c * 2 + 1], kf.y, y0);
          y1 = fmaf(qr1[c * 2], kf.x, y1);
          y1 = fmaf(qr1[c * 2 + 1], kf.y, y1);
        }
      }
      x0 = sum32(x0); x1 = sum32(x1);
      y0 = sum32(y0); y1 = sum32(y1);
      if (!lane) {
        smem.p.scores[0][j0] = ok0 ? x0 : -INFINITY;
        smem.p.scores[1][j0] = ok0 ? x1 : -INFINITY;
        smem.p.scores[0][j1] = ok1 ? y0 : -INFINITY;
        smem.p.scores[1][j1] = ok1 ? y1 : -INFINITY;
      }
    }
    __syncthreads();
    if (wave < 2) {
      const float x = smem.p.scores[wave][lane];
      const float nm = fmaxf(mw, max32(x));
      const float sc = mw == -INFINITY ? 0.f : expf(mw - nm);
      const float p = x == -INFINITY ? 0.f : expf(x - nm);
      smem.p.probs[wave][lane] = p;
      denw = denw * sc + sum32(p);
      mw = nm;
      if (!lane) {
        smem.p.alpha[wave] = sc;
        smem.p.maxima[wave] = nm;
        smem.p.denoms[wave] = denw;
      }
    }
    __syncthreads();
    if (tile_base > 0) {
      const float sc0 = smem.p.alpha[0], sc1 = smem.p.alpha[1];
      acc0[0] *= sc0; acc0[1] *= sc0;
      acc1[0] *= sc1; acc1[1] *= sc1;
    }
    int j = 0;
    for (; j + 3 < count; j += 4) {
      __half2 vh[4];
      float w0[4], w1[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        vh[u] = vp[(size_t(get_slot(tile_base + uint32_t(j + u))) * 8 + kh) * 128 + tid];
        w0[u] = smem.p.probs[0][j + u];
        w1[u] = smem.p.probs[1][j + u];
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float2 val = __half22float2(vh[u]);
        acc0[0] = fmaf(w0[u], val.x, acc0[0]);
        acc0[1] = fmaf(w0[u], val.y, acc0[1]);
        acc1[0] = fmaf(w1[u], val.x, acc1[0]);
        acc1[1] = fmaf(w1[u], val.y, acc1[1]);
      }
    }
    for (; j < count; ++j) {
      const float2 val = __half22float2(vp[(size_t(get_slot(tile_base + uint32_t(j))) * 8 + kh) * 128 + tid]);
      const float w0 = smem.p.probs[0][j], w1 = smem.p.probs[1][j];
      acc0[0] = fmaf(w0, val.x, acc0[0]);
      acc0[1] = fmaf(w0, val.y, acc0[1]);
      acc1[0] = fmaf(w1, val.x, acc1[0]);
      acc1[1] = fmaf(w1, val.y, acc1[1]);
    }
    if (tile_base + 32u < total_count) __syncthreads();
  }

  const int col2 = tid * 2;
  if (r0) {
    if (!tid) {
      r0[0] = smem.p.maxima[0]; r1[0] = smem.p.maxima[1];
      r0[1] = smem.p.denoms[0]; r1[1] = smem.p.denoms[1];
    }
    r0[2 + col2] = acc0[0]; r0[3 + col2] = acc0[1];
    r1[2 + col2] = acc1[0]; r1[3 + col2] = acc1[1];
    last_block_merge_pair();
  } else {
    const float d0 = smem.p.denoms[0], d1 = smem.p.denoms[1];
    float *__restrict__ dst0 = out + size_t(rh) * 256 + col2;
    float *__restrict__ dst1 = dst0 + 256;
    dst0[0] = d0 ? acc0[0] / d0 : acc0[0];
    dst0[1] = d0 ? acc0[1] / d0 : acc0[1];
    dst1[0] = d1 ? acc1[0] / d1 : acc1[0];
    dst1[1] = d1 ? acc1[1] / d1 : acc1[1];
  }
}

// Zero-LDS, zero-barrier 2-wave-per-KV-head local SWA decode (D=256, QH=16,
// KVH=8, W=1024, B=1..4, S=1..32). Each 64-thread CTA places both Q heads
// sharing a KV head on the same CU so L0 cache lines are reused naturally at
// 1.0x DRAM traffic with 0 B LDS, 0 barriers, ~48 VGPRs (16 waves/SIMD),
// coalesced 128-bit uint4 K/V loads, hoisted non-wrap fast path, and 4-key
// FP32 online softmax.
template<bool Aligned16>
__global__ __launch_bounds__(64) void local_wave2_partial(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ out, float *__restrict__ scratch, FastAttention a) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int kh = blockIdx.x, split = blockIdx.y, row = blockIdx.z;
  const int rh = row * 16 + kh * 2 + wave;
  const int splits = a.splits;

  uint32_t begin = 0, end = 0;
  const bool valid = range(positions, row, a, begin, end);
  const uint32_t length = (end - begin + uint32_t(splits) - 1u) / uint32_t(splits);
  const uint32_t first = min(end, begin + uint32_t(split) * length);
  const uint32_t last = min(end, first + length);
  if (!valid || first == last) {
    const float fill = valid ? 0.f : NAN;
    if (splits > 1) {
      float *__restrict__ r = scratch + (size_t(rh) * splits + split) * 258;
      if (!lane) { r[0] = -INFINITY; r[1] = 0.f; }
      float *__restrict__ d = r + 2 + lane * 8;
#pragma unroll
      for (int c = 0; c < 8; ++c) d[c] = fill;
    } else {
      float *__restrict__ d = out + size_t(rh) * 256 + lane * 8;
#pragma unroll
      for (int c = 0; c < 8; ++c) d[c] = fill;
    }
    return;
  }

  const uint64_t offset = a.separate_caches ? a.cache_row_offsets[row] : 0;
  const __half *__restrict__ k_base = k + offset;
  const __half *__restrict__ v_base = v + offset;
  const uint32_t first_slot = slot(first, a);
  const uint32_t total_count = last - first;
  const bool wraps = a.ring && (first_slot + total_count > a.capacity);

  float qr[8], acc[8]{};
  const float *__restrict__ qrow = q + size_t(rh) * 256 + lane * 8;
#pragma unroll
  for (int c = 0; c < 8; ++c) qr[c] = qrow[c];

  auto load_8half = [&](const __half *__restrict__ base) -> Pack8Half {
    Pack8Half pk;
    if constexpr (Aligned16) {
      pk.u = reinterpret_cast<const uint4 *>(base)[lane];
    } else {
      const __half *p = base + lane * 8;
#pragma unroll
      for (int c = 0; c < 4; ++c) pk.h[c] = __halves2half2(p[c * 2], p[c * 2 + 1]);
    }
    return pk;
  };

  auto dot_key = [&](const Pack8Half &pk) -> float {
    float d0 = 0.f, d1 = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float2 f = __half22float2(pk.h[c]);
      d0 = fmaf(qr[c * 2], f.x, d0);
      d1 = fmaf(qr[c * 2 + 1], f.y, d1);
    }
    return sum32(d0 + d1);
  };

  auto fma_val = [&](float prob, const Pack8Half &pk) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float2 f = __half22float2(pk.h[c]);
      acc[c * 2] = fmaf(prob, f.x, acc[c * 2]);
      acc[c * 2 + 1] = fmaf(prob, f.y, acc[c * 2 + 1]);
    }
  };

  float m = -INFINITY, den = 0.f;
  uint32_t rel = 0;
  if (!wraps) {
    // Contiguous ring span (~94% of splits): constant +2048 half stride/key.
    const __half *__restrict__ kp = k_base + (size_t(first_slot) * 8 + kh) * 256;
    const __half *__restrict__ vp = v_base + (size_t(first_slot) * 8 + kh) * 256;
    for (; rel + 3u < total_count; rel += 4u) {
      const Pack8Half kr0 = load_8half(kp);
      const Pack8Half kr1 = load_8half(kp + 2048);
      const Pack8Half kr2 = load_8half(kp + 4096);
      const Pack8Half kr3 = load_8half(kp + 6144);
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      const float s0 = dot_key(kr0);
      const float s1 = dot_key(kr1);
      const float s2 = dot_key(kr2);
      const float s3 = dot_key(kr3);

      const float nm = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
      const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
      const float p0 = (s0 == -INFINITY) ? 0.f : expf(s0 - nm);
      const float p1 = (s1 == -INFINITY) ? 0.f : expf(s1 - nm);
      const float p2 = (s2 == -INFINITY) ? 0.f : expf(s2 - nm);
      const float p3 = (s3 == -INFINITY) ? 0.f : expf(s3 - nm);
      den = den * alpha + ((p0 + p1) + (p2 + p3));
      m = nm;
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] *= alpha;

      const Pack8Half vr0 = load_8half(vp);
      const Pack8Half vr1 = load_8half(vp + 2048);
      const Pack8Half vr2 = load_8half(vp + 4096);
      const Pack8Half vr3 = load_8half(vp + 6144);
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      fma_val(p0, vr0);
      fma_val(p1, vr1);
      fma_val(p2, vr2);
      fma_val(p3, vr3);
      kp += 8192;
      vp += 8192;
    }
    for (; rel < total_count; ++rel) {
      const Pack8Half kr = load_8half(kp);
      const float s = dot_key(kr);
      const float nm = fmaxf(m, s);
      const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
      const float prob = (s == -INFINITY) ? 0.f : expf(s - nm);
      den = den * alpha + prob;
      m = nm;
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] *= alpha;
      const Pack8Half vr = load_8half(vp);
      fma_val(prob, vr);
      kp += 2048;
      vp += 2048;
    }
  } else {
    auto get_slot = [&](uint32_t r) -> uint32_t {
      uint32_t s = first_slot + r;
      if (s >= a.capacity) s -= a.capacity;
      return s;
    };
    for (; rel + 3u < total_count; rel += 4u) {
      const uint32_t sl0 = get_slot(rel), sl1 = get_slot(rel + 1u),
                     sl2 = get_slot(rel + 2u), sl3 = get_slot(rel + 3u);
      const Pack8Half kr0 = load_8half(k_base + (size_t(sl0) * 8 + kh) * 256);
      const Pack8Half kr1 = load_8half(k_base + (size_t(sl1) * 8 + kh) * 256);
      const Pack8Half kr2 = load_8half(k_base + (size_t(sl2) * 8 + kh) * 256);
      const Pack8Half kr3 = load_8half(k_base + (size_t(sl3) * 8 + kh) * 256);
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      const float s0 = dot_key(kr0);
      const float s1 = dot_key(kr1);
      const float s2 = dot_key(kr2);
      const float s3 = dot_key(kr3);

      const float nm = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
      const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
      const float p0 = (s0 == -INFINITY) ? 0.f : expf(s0 - nm);
      const float p1 = (s1 == -INFINITY) ? 0.f : expf(s1 - nm);
      const float p2 = (s2 == -INFINITY) ? 0.f : expf(s2 - nm);
      const float p3 = (s3 == -INFINITY) ? 0.f : expf(s3 - nm);
      den = den * alpha + ((p0 + p1) + (p2 + p3));
      m = nm;
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] *= alpha;

      const Pack8Half vr0 = load_8half(v_base + (size_t(sl0) * 8 + kh) * 256);
      const Pack8Half vr1 = load_8half(v_base + (size_t(sl1) * 8 + kh) * 256);
      const Pack8Half vr2 = load_8half(v_base + (size_t(sl2) * 8 + kh) * 256);
      const Pack8Half vr3 = load_8half(v_base + (size_t(sl3) * 8 + kh) * 256);
#if defined(__HIP_DEVICE_COMPILE__)
      __builtin_amdgcn_sched_barrier(0);
#endif
      fma_val(p0, vr0);
      fma_val(p1, vr1);
      fma_val(p2, vr2);
      fma_val(p3, vr3);
    }
    for (; rel < total_count; ++rel) {
      const uint32_t sl = get_slot(rel);
      const Pack8Half kr = load_8half(k_base + (size_t(sl) * 8 + kh) * 256);
      const float s = dot_key(kr);
      const float nm = fmaxf(m, s);
      const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
      const float prob = (s == -INFINITY) ? 0.f : expf(s - nm);
      den = den * alpha + prob;
      m = nm;
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[c] *= alpha;
      const Pack8Half vr = load_8half(v_base + (size_t(sl) * 8 + kh) * 256);
      fma_val(prob, vr);
    }
  }

  if (splits > 1) {
    float *__restrict__ r = scratch + (size_t(rh) * splits + split) * 258;
    if (!lane) { r[0] = m; r[1] = den; }
    float *__restrict__ d = r + 2 + lane * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) d[c] = acc[c];
  } else {
    float *__restrict__ d = out + size_t(rh) * 256 + lane * 8;
#pragma unroll
    for (int c = 0; c < 8; ++c) d[c] = den ? acc[c] / den : acc[c];
  }
}

// Proven local32_partial lean 2-key K prefetch + 4-key V prefetch structure
// upgraded with coalesced 128-bit uint4 K loads (8x fewer K load instructions,
// dual-issue FMAs, 32-bit slot offsets, zero loop duplication).
template<bool Aligned16>
__global__ __launch_bounds__(128) void local32_u4_partial(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ scratch, FastAttention a) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int kh = blockIdx.x & 7, split = (blockIdx.x >> 3) & 31,
            row = blockIdx.x >> 8, rh = row * 16 + kh * 2;
  float *__restrict__ r0 = scratch + (size_t(rh) * 32 + split) * 258;
  float *__restrict__ r1 = r0 + 32 * 258;
  uint32_t begin = 0, end = 0;
  const bool valid = range(positions, row, a, begin, end);
  const uint32_t length = (end - begin + 31u) / 32u,
                 first = min(end, begin + uint32_t(split) * length),
                 last = min(end, first + length);
  if (!valid || first == last) {
    const float fill = valid ? 0.f : NAN;
    if (!tid) {
      r0[0] = -INFINITY; r1[0] = -INFINITY;
      r0[1] = 0.f; r1[1] = 0.f;
    }
    r0[2 + tid * 2] = fill; r0[3 + tid * 2] = fill;
    r1[2 + tid * 2] = fill; r1[3 + tid * 2] = fill;
    return;
  }
  const uint64_t offset = a.separate_caches ? a.cache_row_offsets[row] : 0;
  const __half *__restrict__ k_base = k + offset;
  const __half *__restrict__ v_base = v + offset;
  __shared__ float scores[2][32], probs[2][32], maxima[2], denoms[2];
  const uint32_t first_slot = slot(first, a);
  const int count = int(last - first);
  const bool wraps = a.ring && (first_slot + uint32_t(count) > a.capacity);

  float qr0[8], qr1[8];
  const float *__restrict__ q0 = q + size_t(rh) * 256 + lane * 8;
  const float *__restrict__ q1 = q0 + 256;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    qr0[d] = q0[d];
    qr1[d] = q1[d];
  }

  auto load_k8 = [&](uint32_t sl) -> Pack8Half {
    const __half *__restrict__ base = k_base + (sl * 8u + uint32_t(kh)) * 256u;
    Pack8Half pk;
    if constexpr (Aligned16) {
      pk.u = reinterpret_cast<const uint4 *>(base)[lane];
    } else {
      const __half *p = base + lane * 8;
#pragma unroll
      for (int c = 0; c < 4; ++c) pk.h[c] = __halves2half2(p[c * 2], p[c * 2 + 1]);
    }
    return pk;
  };

  auto key_slot = [&](int j) -> uint32_t {
    uint32_t s = first_slot + uint32_t(j);
    if (wraps && s >= a.capacity) s -= a.capacity;
    return s;
  };

  // Lean 2-key prefetched coalesced 128-bit uint4 K loads (matches local32_partial schedule).
  for (int j0 = wave; j0 < 32; j0 += 8) {
    const int j1 = j0 + 4;
    const bool ok0 = j0 < count, ok1 = j1 < count;
    Pack8Half kr0, kr1;
    if (ok0) kr0 = load_k8(key_slot(j0));
    if (ok1) kr1 = load_k8(key_slot(j1));
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
    float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
    float c0 = 0.f, c1 = 0.f, d0 = 0.f, d1 = 0.f;
    if (ok0) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 kf = __half22float2(kr0.h[c]);
        a0 = fmaf(qr0[c * 2], kf.x, a0);
        a1 = fmaf(qr0[c * 2 + 1], kf.y, a1);
        b0 = fmaf(qr1[c * 2], kf.x, b0);
        b1 = fmaf(qr1[c * 2 + 1], kf.y, b1);
      }
    }
    if (ok1) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 kf = __half22float2(kr1.h[c]);
        c0 = fmaf(qr0[c * 2], kf.x, c0);
        c1 = fmaf(qr0[c * 2 + 1], kf.y, c1);
        d0 = fmaf(qr1[c * 2], kf.x, d0);
        d1 = fmaf(qr1[c * 2 + 1], kf.y, d1);
      }
    }
    const float x0 = sum32(a0 + a1);
    const float x1 = sum32(b0 + b1);
    const float y0 = sum32(c0 + c1);
    const float y1 = sum32(d0 + d1);
    if (!lane) {
      scores[0][j0] = ok0 ? x0 : -INFINITY;
      scores[1][j0] = ok0 ? x1 : -INFINITY;
      scores[0][j1] = ok1 ? y0 : -INFINITY;
      scores[1][j1] = ok1 ? y1 : -INFINITY;
    }
  }
  __syncthreads();
  if (wave < 2) {
    const float x = scores[wave][lane];
    const float m = max32(x);
    const float p = x == -INFINITY ? 0.f : expf(x - m);
    probs[wave][lane] = p;
    const float den = sum32(p);
    if (!lane) {
      maxima[wave] = m;
      denoms[wave] = den;
    }
  }
  __syncthreads();

  float acc0[2]{}, acc1[2]{};
  const __half2 *__restrict__ vp = reinterpret_cast<const __half2 *>(v_base);
  int j = 0;
  for (; j + 3 < count; j += 4) {
    __half2 vh[4];
    float w0[4], w1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      vh[u] = vp[(key_slot(j + u) * 8u + uint32_t(kh)) * 128u + uint32_t(tid)];
      w0[u] = probs[0][j + u];
      w1[u] = probs[1][j + u];
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 val = __half22float2(vh[u]);
      acc0[0] = fmaf(w0[u], val.x, acc0[0]);
      acc0[1] = fmaf(w0[u], val.y, acc0[1]);
      acc1[0] = fmaf(w1[u], val.x, acc1[0]);
      acc1[1] = fmaf(w1[u], val.y, acc1[1]);
    }
  }
  for (; j < count; ++j) {
    const float2 val = __half22float2(vp[(key_slot(j) * 8u + uint32_t(kh)) * 128u + uint32_t(tid)]);
    const float w0 = probs[0][j], w1 = probs[1][j];
    acc0[0] = fmaf(w0, val.x, acc0[0]);
    acc0[1] = fmaf(w0, val.y, acc0[1]);
    acc1[0] = fmaf(w1, val.x, acc1[0]);
    acc1[1] = fmaf(w1, val.y, acc1[1]);
  }
  if (!tid) {
    r0[0] = maxima[0]; r1[0] = maxima[1];
    r0[1] = denoms[0]; r1[1] = denoms[1];
  }
  r0[2 + tid * 2] = acc0[0];
  r0[3 + tid * 2] = acc0[1];
  r1[2 + tid * 2] = acc1[0];
  r1[3 + tid * 2] = acc1[1];
}
} // namespace
void fast_attention_local32(const float *q, const __half *k, const __half *v,
                            const uint32_t *p, float *out, void *scratch,
                            size_t bytes, const FastAttention &a,
                            hipStream_t stream) {
  require(
      a.key_dim == 256 && a.value_dim == 256 && a.query_heads == 16 &&
          a.kv_heads == 8 && a.window == 1024 && a.splits == 32 &&
          (a.queries == 1 || a.queries == 2 || a.queries == 4) && a.ring &&
          a.capacity == 1535 && (a.queries == 1 || a.separate_caches),
      "local32 requires independent local D256 QH16 KVH8 C1/2/4 S32 ring1535");
  const size_t need = fast_attention_workspace_bytes(a);
  require(q && k && v && p && out && scratch && bytes >= need &&
              uintptr_t(q) % 4 == 0 && uintptr_t(k) % 2 == 0 &&
              uintptr_t(v) % 4 == 0 && uintptr_t(p) % 4 == 0 &&
              uintptr_t(out) % 4 == 0 && uintptr_t(scratch) % 4 == 0,
          "local32 invalid buffers or scratch");
  if (a.separate_caches)
    for (int r = 0; r < a.queries; ++r)
      require(a.cache_row_offsets[r] % 2 == 0,
              "local32 requires half2 aligned offsets");
  local32_partial<<<a.queries * 256, 128, 0, stream>>>(
      q, k, v, p, static_cast<float *>(scratch), a);
  launch_check();
  launch_merge_256(static_cast<const float *>(scratch), out, a.queries * 16, 32, stream);
}

void fast_attention_local_single(const float *q, const __half *k, const __half *v,
                                 const uint32_t *p, float *out, void *scratch,
                                 size_t bytes, const FastAttention &a,
                                 uint32_t *counters, hipStream_t stream) {
  (void)validate(a);
  require(a.key_dim == 256 && a.value_dim == 256 && a.query_heads == 16 &&
              a.kv_heads == 8 && a.window == 1024 && a.queries >= 1 &&
              a.queries <= 4 && a.splits >= 1 && a.splits <= 32,
          "local_single requires local D256 QH16 KVH8 W1024 B1..4 S1..32");
  const size_t need = fast_attention_workspace_bytes(a);
  require(q && k && v && p && out &&
              (!need || (scratch && bytes >= need && uintptr_t(scratch) % 4 == 0)) &&
              (a.splits == 1 || (counters && uintptr_t(counters) % 4 == 0)) &&
              uintptr_t(q) % 4 == 0 && uintptr_t(k) % 16 == 0 &&
              uintptr_t(v) % 16 == 0 && uintptr_t(p) % 4 == 0 &&
              uintptr_t(out) % 4 == 0,
          "local_single invalid buffers, alignment, scratch, or counters");
  if (a.separate_caches)
    for (int r = 0; r < a.queries; ++r)
      require(a.cache_row_offsets[r] % 8 == 0,
              "local_single requires 16-byte aligned session offsets");
  local_single_kernel<<<dim3(8, a.splits, a.queries), 128, 0, stream>>>(
      q, k, v, p, out, static_cast<float *>(scratch), a, counters);
  launch_check();
}

void fast_attention_local_wave2(const float *q, const __half *k, const __half *v,
                                const uint32_t *p, float *out, void *scratch,
                                size_t bytes, const FastAttention &a,
                                hipStream_t stream) {
  (void)validate(a);
  require(a.key_dim == 256 && a.value_dim == 256 && a.query_heads == 16 &&
              a.kv_heads == 8 && a.window == 1024 && a.queries >= 1 &&
              a.queries <= 4 && a.splits >= 1 && a.splits <= 32,
          "local_wave2 requires local D256 QH16 KVH8 W1024 B1..4 S1..32");
  const size_t need = fast_attention_workspace_bytes(a);
  require(q && k && v && p && out &&
              (!need || (scratch && bytes >= need && uintptr_t(scratch) % 4 == 0)) &&
              uintptr_t(q) % 4 == 0 && uintptr_t(k) % 2 == 0 &&
              uintptr_t(v) % 2 == 0 && uintptr_t(p) % 4 == 0 &&
              uintptr_t(out) % 4 == 0,
          "local_wave2 invalid buffers or scratch");
  bool a16 = uintptr_t(k) % 16 == 0 && uintptr_t(v) % 16 == 0;
  if (a.separate_caches)
    for (int r = 0; r < a.queries; ++r)
      a16 = a16 && (a.cache_row_offsets[r] % 8 == 0);
  if (a16) {
    local_wave2_partial<true><<<dim3(8, a.splits, a.queries), 64, 0, stream>>>(
        q, k, v, p, out, static_cast<float *>(scratch), a);
  } else {
    local_wave2_partial<false><<<dim3(8, a.splits, a.queries), 64, 0, stream>>>(
        q, k, v, p, out, static_cast<float *>(scratch), a);
  }
  launch_check();
  if (a.splits > 1) {
    launch_merge_256(static_cast<const float *>(scratch), out, a.queries * 16, a.splits, stream);
  }
}

void fast_attention_local32_u4(const float *q, const __half *k, const __half *v,
                               const uint32_t *p, float *out, void *scratch,
                               size_t bytes, const FastAttention &a,
                               hipStream_t stream) {
  (void)validate(a);
  require(a.key_dim == 256 && a.value_dim == 256 && a.query_heads == 16 &&
              a.kv_heads == 8 && a.window == 1024 && a.splits == 32 &&
              a.queries >= 1 && a.queries <= 4,
          "local32_u4 requires local D256 QH16 KVH8 W1024 S32 B1..4");
  const size_t need = fast_attention_workspace_bytes(a);
  require(q && k && v && p && out && scratch && bytes >= need &&
              uintptr_t(q) % 4 == 0 && uintptr_t(k) % 2 == 0 &&
              uintptr_t(v) % 4 == 0 && uintptr_t(p) % 4 == 0 &&
              uintptr_t(out) % 4 == 0 && uintptr_t(scratch) % 4 == 0,
          "local32_u4 invalid buffers or scratch");
  bool a16 = uintptr_t(k) % 16 == 0 && uintptr_t(v) % 16 == 0;
  if (a.separate_caches)
    for (int r = 0; r < a.queries; ++r) {
      require(a.cache_row_offsets[r] % 2 == 0,
              "local32_u4 requires half2 aligned offsets");
      a16 = a16 && (a.cache_row_offsets[r] % 8 == 0);
    }
  if (a16) {
    local32_u4_partial<true><<<a.queries * 256, 128, 0, stream>>>(
        q, k, v, p, static_cast<float *>(scratch), a);
  } else {
    local32_u4_partial<false><<<a.queries * 256, 128, 0, stream>>>(
        q, k, v, p, static_cast<float *>(scratch), a);
  }
  launch_check();
  launch_merge_256(static_cast<const float *>(scratch), out, a.queries * 16, 32, stream);
}

namespace {
__device__ __forceinline__ uint32_t pattn_load_packed4(const unsigned char *p) {
  uint32_t v;
  __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
  return v;
}
__device__ __forceinline__ float pattn_load_scale(const unsigned char *p) {
  uint16_t bits;
  __builtin_memcpy(&bits, __builtin_assume_aligned(p, 2), sizeof(bits));
  __half_raw raw;
  raw.x = bits;
  const __half h = raw;
  return __half2float(h);
}
__device__ __forceinline__ float4 pattn_load_x4(const float *p) {
  float4 v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}
__device__ __forceinline__ void pattn_dequant8(float d, uint32_t q, float a[8]) {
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
__device__ __forceinline__ void pattn_fma8(const float a[8], float4 lo, float4 hi,
                                           float acc[4]) {
  acc[0] = __builtin_fmaf(a[0], lo.x, acc[0]);
  acc[1] = __builtin_fmaf(a[1], lo.y, acc[1]);
  acc[2] = __builtin_fmaf(a[2], lo.z, acc[2]);
  acc[3] = __builtin_fmaf(a[3], lo.w, acc[3]);
  acc[0] = __builtin_fmaf(a[4], hi.x, acc[0]);
  acc[1] = __builtin_fmaf(a[5], hi.y, acc[1]);
  acc[2] = __builtin_fmaf(a[6], hi.z, acc[2]);
  acc[3] = __builtin_fmaf(a[7], hi.w, acc[3]);
}
__device__ __forceinline__ __half pattn_mul_to_half(float v, float inv) {
  float scaled = v * inv;
#if defined(__HIP_DEVICE_COMPILE__)
  asm("" : "+v"(scaled));
#endif
  return __float2half_rn(scaled);
}
__device__ __forceinline__ float pattn_ordered_inv(float sum, int dim, float eps,
                                                   float *partial, float *inv_out) {
  const int t = threadIdx.x;
  partial[t] = sum;
  __syncthreads();
  if (t < 32) {
    const float a = partial[t] + partial[t + 128];
    const float b = partial[t + 64] + partial[t + 192];
    const float c = partial[t + 32] + partial[t + 160];
    const float d = partial[t + 96] + partial[t + 224];
    sum = (a + b) + (c + d);
#pragma unroll
    for (int stride = 16; stride; stride >>= 1) sum += __shfl_down(sum, stride, 32);
    if (!t) *inv_out = rsqrtf(sum / dim + eps);
  }
  __syncthreads();
  return *inv_out;
}
__device__ __forceinline__ void pattn_grid_barrier(uint32_t *sync, uint32_t &epoch,
                                                   int tid) {
  const uint32_t target = epoch + 1u;
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t prev = __hip_atomic_fetch_add(
        sync, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev == gridDim.x - 1u) {
      (void)__hip_atomic_exchange(sync, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      (void)__hip_atomic_exchange(sync + 1, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(sync + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_s_sleep(1);
#endif
      }
    }
  }
  __syncthreads();
  // One agent-acquire load on all 8 waves after release invalidates L0/L1 once.
  (void)__hip_atomic_load(sync + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  asm volatile("" ::: "memory");
  epoch = target;
}

template<int Batch, bool Full, bool Aligned16>
__global__ __launch_bounds__(256)
void persistent_attn_layer_kernel(
    PersistentAttnParams p) {
  constexpr int D = Full ? 512 : 256;
  constexpr int KVH = Full ? 2 : 8;
  constexpr int QH = 16;
  constexpr int H = 2816;
  constexpr int Q_ROWS = QH * D;
  constexpr int KV_ROWS = KVH * D;
  constexpr int Q_TILES = Q_ROWS / 8;
  constexpr int KV_TILES = KV_ROWS / 8;
  constexpr int TOTAL_QKV_TILES = Full ? (Q_TILES + KV_TILES) : (Q_TILES + 2 * KV_TILES);
  constexpr int OUT_TILES = H / 8;

  __shared__ union {
    struct {
      float partial[256];
      float normalized[D];
      float inv_out;
      uint32_t start_epoch;
    } norm;
    struct {
      float scores[2][2][32];
      float probs[2][2][32];
      float maxima[2][2];
      float denoms[2][2];
    } loc;
    struct {
      float weights[128];
      float wmax[2];
      float wden[2];
    } gmerge;
  } smem;

  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int offset = (lane & 3) * 4;
  const uint32_t bid = blockIdx.x, G = gridDim.x;
  if (tid == 0)
    smem.norm.start_epoch = __hip_atomic_load(p.grid_sync + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
  __syncthreads();
  uint32_t epoch = smem.norm.start_epoch;

  // ------------------------------------------------------------------
  // Stage 1: QKV Q4_0 projections (8 rows/CTA, bitwise packed4 order)
  // ------------------------------------------------------------------
  {
    const auto *qw = static_cast<const unsigned char *>(p.q_w);
    const auto *kw = static_cast<const unsigned char *>(p.k_w);
    const auto *vw = static_cast<const unsigned char *>(p.v_w);
    constexpr int blocks = H / 32;
    constexpr size_t row_bytes = size_t(blocks) * 18;
    for (uint32_t tile = bid; tile < uint32_t(TOTAL_QKV_TILES); tile += G) {
      const unsigned char *w_base = qw;
      float *dst_base = p.q_buf;
      int proj_rows = Q_ROWS;
      uint32_t local_tile = tile;
      if (local_tile >= uint32_t(Q_TILES)) {
        local_tile -= uint32_t(Q_TILES);
        if constexpr (!Full) {
          if (local_tile >= uint32_t(KV_TILES)) {
            local_tile -= uint32_t(KV_TILES);
            w_base = vw;
            dst_base = p.v_buf;
          } else {
            w_base = kw;
            dst_base = p.k_buf;
          }
        } else {
          w_base = kw;
          dst_base = p.k_buf;
        }
        proj_rows = KV_ROWS;
      }
      const size_t row = size_t(local_tile) * 8 + size_t(wave);
      const unsigned char *ww = w_base + row * row_bytes;
      float acc[Batch][4]{};
      auto qkv_step = [&](int qb) {
        const unsigned char *blk = ww + size_t(qb) * 18;
        float a[8];
        pattn_dequant8(pattn_load_scale(blk), pattn_load_packed4(blk + 2 + offset), a);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
          const float *xx = p.norm_in + size_t(b) * H + col;
          pattn_fma8(a, pattn_load_x4(xx), pattn_load_x4(xx + 16), acc[b]);
        }
      };
      if constexpr (Batch <= 2) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) qkv_step(qb);
      } else {
#pragma unroll 1
        for (int qb = lane >> 2; qb < blocks; qb += 8) qkv_step(qb);
      }
#pragma unroll
      for (int b = 0; b < Batch; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) v += __shfl_down(v, delta, 32);
        if (!lane) dst_base[size_t(b) * proj_rows + row] = v;
      }
    }
  }
  pattn_grid_barrier(p.grid_sync, epoch, tid);

  // ------------------------------------------------------------------
  // Stage 2: QK-RMSNorm + NeoX RoPE + FP16 KV Cache Scatter
  // ------------------------------------------------------------------
  {
    constexpr int groups = Full ? (QH + KVH) : (QH + 2 * KVH);
    constexpr uint32_t total_heads = uint32_t(groups * Batch);
    for (uint32_t task = bid; task < total_heads; task += G) {
      const int row = int(task / uint32_t(groups));
      const int group = int(task % uint32_t(groups));
      const bool is_q = group < QH;
      const bool is_k = !is_q && group < QH + KVH;
      const int head = is_q ? group : is_k ? (group - QH) : (group - QH - KVH);
      const int heads = is_q ? QH : KVH;
      const float *in_ptr = is_q ? p.q_buf : is_k ? p.k_buf : p.v_buf;
      float *out_ptr = is_q ? p.q_buf : nullptr;
      const float *w_ptr = is_q ? p.q_norm_w : is_k ? p.k_norm_w : nullptr;
      const size_t base = (size_t(row) * heads + head) * D;
      float values[D / 256], sum = 0.f;
#pragma unroll
      for (int j = 0; j < D / 256; ++j) {
        values[j] = in_ptr[base + tid + j * 256];
        sum = fmaf(values[j], values[j], sum);
      }
      const float inv = pattn_ordered_inv(sum, D, p.eps, smem.norm.partial, &smem.norm.inv_out);
      size_t cbase = 0;
      bool resident = false;
      if (!is_q) {
        const uint32_t pos = p.positions[row];
        resident = (!Full) || pos < p.capacity;
        const uint32_t sl = (!Full) ? (pos % p.capacity) : pos;
        const size_t off = p.separate_caches ? size_t(p.cache_row_offsets[row]) : 0;
        cbase = off + (size_t(sl) * KVH + head) * D;
      }
      if (!is_q && !is_k) {
#pragma unroll
        for (int j = 0; j < D / 256; ++j) {
          const int d = tid + j * 256;
          if (resident) p.cache_v[cbase + d] = pattn_mul_to_half(values[j], inv);
        }
        __syncthreads();
        continue;
      }
      if constexpr (Full) {
        if (is_k && resident) {
#pragma unroll
          for (int j = 0; j < D / 256; ++j) {
            const int d = tid + j * 256;
            p.cache_v[cbase + d] = pattn_mul_to_half(values[j], inv);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < D / 256; ++j) {
        const int d = tid + j * 256;
        smem.norm.normalized[d] = values[j] * inv * (w_ptr ? w_ptr[d] : 1.f);
      }
      __syncthreads();
      if (tid < D / 2) {
        const size_t tab = size_t(row) * 768 + (Full ? 256 : 0) + size_t(tid) * 2;
        const float sn = p.rope_tables[tab], cs = p.rope_tables[tab + 1];
        const float a = smem.norm.normalized[tid], b = smem.norm.normalized[tid + D / 2];
        const float lo = a * cs - b * sn;
        const float hi = a * sn + b * cs;
        if (out_ptr) {
          out_ptr[base + tid] = lo;
          out_ptr[base + tid + D / 2] = hi;
        }
        if (is_k && resident) {
          p.cache_k[cbase + tid] = __float2half_rn(lo);
          p.cache_k[cbase + tid + D / 2] = __float2half_rn(hi);
        }
      }
      __syncthreads();
    }
  }
  pattn_grid_barrier(p.grid_sync, epoch, tid);

  // ------------------------------------------------------------------
  // Stage 3: Attention Partial (Local32 2-half OR Global gqa_wave<8>)
  // ------------------------------------------------------------------
  const int splits = p.splits;
  if constexpr (!Full) {
    // 2 independent 128-thread halves per 256-thread CTA (2 sibling KV heads, same row & split).
    const int half = tid >> 7;
    const int htid = tid & 127, hlane = htid & 31, hwave = htid >> 5;
    constexpr uint32_t total_tasks = uint32_t(4 * 32 * Batch);
    for (uint32_t task = bid; task < total_tasks; task += G) {
      const int kh = int((task & 3u) * 2u) + half;
      const int split = int((task >> 2) & 31u);
      const int row = int(task >> 7);
      const int rh = row * 16 + kh * 2;
      float *__restrict__ r0 = p.scratch + (size_t(rh) * 32 + split) * 258;
      float *__restrict__ r1 = r0 + 32 * 258;
      const uint32_t pos = p.positions[row];
      const uint32_t limit = p.position_upper_bound ? p.position_upper_bound : (1u << 30);
      const bool valid = pos < limit;
      const uint32_t end = valid ? (pos + 1u) : 0u;
      uint32_t begin = p.kv_begin;
      if (end > 1024u) begin = max(begin, end - 1024u);
      begin = min(begin, end);
      const uint32_t length = (end - begin + 31u) / 32u;
      const uint32_t first = min(end, begin + uint32_t(split) * length);
      const uint32_t last = min(end, first + length);
      if (!valid || first == last) {
        if (!htid) {
          r0[0] = r1[0] = -INFINITY;
          r0[1] = r1[1] = 0.f;
        }
        const float fill = valid ? 0.f : NAN;
        r0[2 + htid * 2] = fill; r0[3 + htid * 2] = fill;
        r1[2 + htid * 2] = fill; r1[3 + htid * 2] = fill;
        continue;
      }
      const uint64_t off = p.separate_caches ? p.cache_row_offsets[row] : 0;
      const __half *__restrict__ k_base = p.cache_k + off;
      const __half *__restrict__ v_base = p.cache_v + off;
      const uint32_t first_slot = first % p.capacity;
      const int count = int(last - first);
      const bool wraps = first_slot + uint32_t(count) > p.capacity;
      float qr0[8], qr1[8];
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        qr0[d] = p.q_buf[size_t(rh) * 256 + hlane + d * 32];
        qr1[d] = p.q_buf[size_t(rh + 1) * 256 + hlane + d * 32];
      }
      auto key_slot = [&](int j) -> uint32_t {
        uint32_t s = first_slot + uint32_t(j);
        if (wraps && s >= p.capacity) s -= p.capacity;
        return s;
      };
      for (int j0 = hwave; j0 < 32; j0 += 8) {
        const int j1 = j0 + 4;
        const bool ok0 = j0 < count, ok1 = j1 < count;
        __half k0[8], k1[8];
        if (ok0) {
          const uint32_t base0 = (key_slot(j0) * 8u + uint32_t(kh)) * 256u + uint32_t(hlane);
#pragma unroll
          for (int d = 0; d < 8; ++d) k0[d] = k_base[base0 + uint32_t(d * 32)];
        }
        if (ok1) {
          const uint32_t base1 = (key_slot(j1) * 8u + uint32_t(kh)) * 256u + uint32_t(hlane);
#pragma unroll
          for (int d = 0; d < 8; ++d) k1[d] = k_base[base1 + uint32_t(d * 32)];
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
        if (ok0) {
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const float kv = __half2float(k0[d]);
            x0 = fmaf(qr0[d], kv, x0);
            x1 = fmaf(qr1[d], kv, x1);
          }
        }
        if (ok1) {
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const float kv = __half2float(k1[d]);
            y0 = fmaf(qr0[d], kv, y0);
            y1 = fmaf(qr1[d], kv, y1);
          }
        }
        x0 = sum32(x0); x1 = sum32(x1);
        y0 = sum32(y0); y1 = sum32(y1);
        if (!hlane) {
          smem.loc.scores[half][0][j0] = ok0 ? x0 : -INFINITY;
          smem.loc.scores[half][1][j0] = ok0 ? x1 : -INFINITY;
          smem.loc.scores[half][0][j1] = ok1 ? y0 : -INFINITY;
          smem.loc.scores[half][1][j1] = ok1 ? y1 : -INFINITY;
        }
      }
      __syncthreads();
      if (hwave < 2) {
        const float x = smem.loc.scores[half][hwave][hlane];
        const float m = fmaxf(-INFINITY, max32(fmaxf(x, -INFINITY)));
        const float pr = x == -INFINITY ? 0.f : expf(x - m);
        smem.loc.probs[half][hwave][hlane] = pr;
        const float den = sum32(pr + 0.f);
        if (!hlane) {
          smem.loc.maxima[half][hwave] = m;
          smem.loc.denoms[half][hwave] = den;
        }
      }
      __syncthreads();
      float acc0[2]{}, acc1[2]{};
      const __half2 *__restrict__ vp = reinterpret_cast<const __half2 *>(v_base);
      int j = 0;
      for (; j + 3 < count; j += 4) {
        __half2 vh[4];
        float w0[4], w1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          vh[u] = vp[(key_slot(j + u) * 8u + uint32_t(kh)) * 128u + uint32_t(htid)];
          w0[u] = smem.loc.probs[half][0][j + u];
          w1[u] = smem.loc.probs[half][1][j + u];
        }
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 val = __half22float2(vh[u]);
          acc0[0] = fmaf(w0[u], val.x, acc0[0]);
          acc0[1] = fmaf(w0[u], val.y, acc0[1]);
          acc1[0] = fmaf(w1[u], val.x, acc1[0]);
          acc1[1] = fmaf(w1[u], val.y, acc1[1]);
        }
      }
      for (; j < count; ++j) {
        const float2 val = __half22float2(vp[(key_slot(j) * 8u + uint32_t(kh)) * 128u + uint32_t(htid)]);
        const float w0 = smem.loc.probs[half][0][j], w1 = smem.loc.probs[half][1][j];
        acc0[0] = fmaf(w0, val.x, acc0[0]);
        acc0[1] = fmaf(w0, val.y, acc0[1]);
        acc1[0] = fmaf(w1, val.x, acc1[0]);
        acc1[1] = fmaf(w1, val.y, acc1[1]);
      }
      if (!htid) {
        r0[0] = smem.loc.maxima[half][0]; r1[0] = smem.loc.maxima[half][1];
        r0[1] = smem.loc.denoms[half][0]; r1[1] = smem.loc.denoms[half][1];
      }
      r0[2 + htid * 2] = acc0[0]; r0[3 + htid * 2] = acc0[1];
      r1[2 + htid * 2] = acc1[0]; r1[3 + htid * 2] = acc1[1];
      __syncthreads();
    }
  } else {
    // Global GQA: zero-LDS, zero-barrier 8-wave per KV head (matches gqa_wave_partial<8>).
    const uint32_t total_tasks = uint32_t(2 * splits * Batch);
    auto load_8half = [&](const __half *__restrict__ base) -> Pack8Half {
      Pack8Half pk;
      if constexpr (Aligned16) {
        pk.u = reinterpret_cast<const uint4 *>(base)[lane];
      } else {
        const __half *ptr = base + lane * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) pk.h[c] = __halves2half2(ptr[c * 2], ptr[c * 2 + 1]);
      }
      return pk;
    };
    for (uint32_t task = bid; task < total_tasks; task += G) {
      const int kh = int(task & 1u);
      const int tmp_idx = int(task >> 1);
      const int split = tmp_idx % splits;
      const int row = tmp_idx / splits;
      const int head = kh * 8 + wave;
      const uint32_t pos = p.positions[row];
      const uint32_t limit = p.position_upper_bound ? p.position_upper_bound : p.capacity;
      const bool valid = pos < limit && pos < p.capacity;
      const uint32_t end = valid ? (pos + 1u) : 0u;
      const uint32_t begin = valid ? min(p.kv_begin, end) : 0u;
      const uint32_t length = (end - begin + uint32_t(splits) - 1u) / uint32_t(splits);
      const uint32_t first = min(end, begin + uint32_t(split) * length);
      const uint32_t last = min(end, first + length);
      if (!valid || first == last) {
        const float fill = valid ? 0.f : NAN;
        if (splits > 1) {
          float *__restrict__ r = p.scratch + (size_t(row * 16 + head) * splits + split) * 514;
          if (!lane) { r[0] = -INFINITY; r[1] = 0.f; }
          float *__restrict__ d0 = r + 2 + lane * 8;
          float *__restrict__ d1 = d0 + 256;
#pragma unroll
          for (int c = 0; c < 8; ++c) { d0[c] = fill; d1[c] = fill; }
        } else {
          float *__restrict__ d0 = p.att_buf + size_t(row * 16 + head) * 512 + lane * 8;
          float *__restrict__ d1 = d0 + 256;
#pragma unroll
          for (int c = 0; c < 8; ++c) { d0[c] = fill; d1[c] = fill; }
        }
        continue;
      }
      const uint64_t off = p.separate_caches ? p.cache_row_offsets[row] : 0;
      const __half *__restrict__ k_ptr = p.cache_k + off + (size_t(first) * 2 + kh) * 512;
      const __half *__restrict__ v_ptr = p.cache_v + off + (size_t(first) * 2 + kh) * 512;
      float qr[16], acc[16]{};
      const float *__restrict__ qrow = p.q_buf + size_t(row * 16 + head) * 512;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        qr[c] = qrow[lane * 8 + c];
        qr[8 + c] = qrow[256 + lane * 8 + c];
      }
      auto dot_key = [&](const Pack8Half &lo, const Pack8Half &hi) -> float {
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 f0 = __half22float2(lo.h[c]);
          d0 = fmaf(qr[c * 2], f0.x, d0);
          d1 = fmaf(qr[c * 2 + 1], f0.y, d1);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 f1 = __half22float2(hi.h[c]);
          d0 = fmaf(qr[8 + c * 2], f1.x, d0);
          d1 = fmaf(qr[8 + c * 2 + 1], f1.y, d1);
        }
        return sum32(d0 + d1);
      };
      auto fma_val = [&](float prob, const Pack8Half &lo, const Pack8Half &hi) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 f0 = __half22float2(lo.h[c]);
          acc[c * 2] = fmaf(prob, f0.x, acc[c * 2]);
          acc[c * 2 + 1] = fmaf(prob, f0.y, acc[c * 2 + 1]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float2 f1 = __half22float2(hi.h[c]);
          acc[8 + c * 2] = fmaf(prob, f1.x, acc[8 + c * 2]);
          acc[8 + c * 2 + 1] = fmaf(prob, f1.y, acc[8 + c * 2 + 1]);
        }
      };
      float m = -INFINITY, den = 0.f;
      uint32_t kp = first;
      for (; kp + 3u < last; kp += 4u) {
        const Pack8Half k0_lo = load_8half(k_ptr), k0_hi = load_8half(k_ptr + 256);
        const Pack8Half k1_lo = load_8half(k_ptr + 1024), k1_hi = load_8half(k_ptr + 1280);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        const float s0 = dot_key(k0_lo, k0_hi);
        const Pack8Half k2_lo = load_8half(k_ptr + 2048), k2_hi = load_8half(k_ptr + 2304);
        const float s1 = dot_key(k1_lo, k1_hi);
        const Pack8Half k3_lo = load_8half(k_ptr + 3072), k3_hi = load_8half(k_ptr + 3328);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        const float s2 = dot_key(k2_lo, k2_hi);
        const Pack8Half v0_lo = load_8half(v_ptr), v0_hi = load_8half(v_ptr + 256);
        const float s3 = dot_key(k3_lo, k3_hi);
        const Pack8Half v1_lo = load_8half(v_ptr + 1024), v1_hi = load_8half(v_ptr + 1280);
        const float nm = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
        const float p0 = (s0 == -INFINITY) ? 0.f : expf(s0 - nm);
        const float p1 = (s1 == -INFINITY) ? 0.f : expf(s1 - nm);
        const float p2 = (s2 == -INFINITY) ? 0.f : expf(s2 - nm);
        const float p3 = (s3 == -INFINITY) ? 0.f : expf(s3 - nm);
        den = den * alpha + ((p0 + p1) + (p2 + p3));
        m = nm;
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[c] *= alpha;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        fma_val(p0, v0_lo, v0_hi);
        const Pack8Half v2_lo = load_8half(v_ptr + 2048), v2_hi = load_8half(v_ptr + 2304);
        fma_val(p1, v1_lo, v1_hi);
        const Pack8Half v3_lo = load_8half(v_ptr + 3072), v3_hi = load_8half(v_ptr + 3328);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        fma_val(p2, v2_lo, v2_hi);
        fma_val(p3, v3_lo, v3_hi);
        k_ptr += 4096;
        v_ptr += 4096;
      }
      for (; kp < last; ++kp) {
        const Pack8Half k_lo = load_8half(k_ptr), k_hi = load_8half(k_ptr + 256);
        const float s = dot_key(k_lo, k_hi);
        const Pack8Half v_lo = load_8half(v_ptr), v_hi = load_8half(v_ptr + 256);
        const float nm = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.f : expf(m - nm);
        const float prob = (s == -INFINITY) ? 0.f : expf(s - nm);
        den = den * alpha + prob;
        m = nm;
#pragma unroll
        for (int c = 0; c < 16; ++c) acc[c] *= alpha;
        fma_val(prob, v_lo, v_hi);
        k_ptr += 1024;
        v_ptr += 1024;
      }
      if (splits > 1) {
        float *__restrict__ r = p.scratch + (size_t(row * 16 + head) * splits + split) * 514;
        if (!lane) { r[0] = m; r[1] = den; }
        float *__restrict__ d0 = r + 2 + lane * 8;
        float *__restrict__ d1 = d0 + 256;
#pragma unroll
        for (int c = 0; c < 8; ++c) { d0[c] = acc[c]; d1[c] = acc[8 + c]; }
      } else {
        float *__restrict__ d0 = p.att_buf + size_t(row * 16 + head) * 512 + lane * 8;
        float *__restrict__ d1 = d0 + 256;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          d0[c] = den ? acc[c] / den : acc[c];
          d1[c] = den ? acc[8 + c] / den : acc[8 + c];
        }
      }
    }
  }
  pattn_grid_barrier(p.grid_sync, epoch, tid);

  // ------------------------------------------------------------------
  // Stage 4: Split Merge -> p.att_buf[B, 16, D]
  // ------------------------------------------------------------------
  if constexpr (!Full) {
    // 1 wave per (chunk=0..3, head): matches merge_local256_fast bitwise!
    constexpr uint32_t total_wtasks = uint32_t(4 * QH * Batch);
    for (uint32_t wtask = bid * 8u + uint32_t(wave); wtask < total_wtasks; wtask += G * 8u) {
      const int chunk = int(wtask & 3u);
      const int head = int(wtask >> 2);
      const float *__restrict__ records = p.scratch + size_t(head) * 32 * 258;
      const float sm = records[size_t(lane) * 258];
      const float sd = records[size_t(lane) * 258 + 1];
      const float cm = max32(sm);
      const float w_lane = sd > 0.f ? expf(sm - cm) : 0.f;
      const float cd = sum32(fmaf(w_lane, sd, 0.f));
      const int col2 = chunk * 64 + lane * 2;
      float a0 = 0.f, a1 = 0.f;
      for (int s = 0; s < 32; s += 4) {
        const float w0 = __shfl(w_lane, s, 32);
        const float w1 = __shfl(w_lane, s + 1, 32);
        const float w2 = __shfl(w_lane, s + 2, 32);
        const float w3 = __shfl(w_lane, s + 3, 32);
        const float *__restrict__ r0 = records + size_t(s) * 258 + 2 + col2;
        const float *__restrict__ r1 = r0 + 258;
        const float *__restrict__ r2 = r1 + 258;
        const float *__restrict__ r3 = r2 + 258;
        float2 v0, v1, v2, v3;
        if constexpr (Aligned16) {
          v0 = *reinterpret_cast<const float2 *>(r0);
          v1 = *reinterpret_cast<const float2 *>(r1);
          v2 = *reinterpret_cast<const float2 *>(r2);
          v3 = *reinterpret_cast<const float2 *>(r3);
        } else {
          v0 = make_float2(r0[0], r0[1]);
          v1 = make_float2(r1[0], r1[1]);
          v2 = make_float2(r2[0], r2[1]);
          v3 = make_float2(r3[0], r3[1]);
        }
        a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v0.y, a1);
        a0 = fmaf(w1, v1.x, a0); a1 = fmaf(w1, v1.y, a1);
        a0 = fmaf(w2, v2.x, a0); a1 = fmaf(w2, v2.y, a1);
        a0 = fmaf(w3, v3.x, a0); a1 = fmaf(w3, v3.y, a1);
      }
      float *__restrict__ dst = p.att_buf + size_t(head) * 256 + col2;
      const float o0 = cd ? a0 / cd : a0;
      const float o1 = cd ? a1 / cd : a1;
      if constexpr (Aligned16) {
        *reinterpret_cast<float2 *>(dst) = make_float2(o0, o1);
      } else {
        dst[0] = o0; dst[1] = o1;
      }
    }
  } else if (splits > 1) {
    // 2 CTAs per head (256 threads each -> 256 dims/CTA); wave 0..1 compute
    // cm/weights/cd in the exact same 2-wave order as gqa_wave_merge (bitwise!).
    constexpr uint32_t total_mtasks = uint32_t(2 * QH * Batch);
    for (uint32_t mtask = bid; mtask < total_mtasks; mtask += G) {
      const int chunk = int(mtask & 1u);
      const int head = int(mtask >> 1);
      const float *__restrict__ records = p.scratch + size_t(head) * splits * 514;
      float sm0 = -INFINITY, sd0 = 0.f, sm1 = -INFINITY, sd1 = 0.f;
      if (tid < 64) {
        const int s0 = tid, s1 = tid + 64;
        sm0 = s0 < splits ? records[size_t(s0) * 514] : -INFINITY;
        sd0 = s0 < splits ? records[size_t(s0) * 514 + 1] : 0.f;
        sm1 = s1 < splits ? records[size_t(s1) * 514] : -INFINITY;
        sd1 = s1 < splits ? records[size_t(s1) * 514 + 1] : 0.f;
        const float mx = max32(fmaxf(sm0, sm1));
        if (!lane) smem.gmerge.wmax[wave] = mx;
      }
      __syncthreads();
      if (tid < 64) {
        const int s0 = tid, s1 = tid + 64;
        const float cm = fmaxf(smem.gmerge.wmax[0], smem.gmerge.wmax[1]);
        const float w0 = (s0 < splits && sd0 > 0.f) ? expf(sm0 - cm) : 0.f;
        const float w1 = (s1 < splits && sd1 > 0.f) ? expf(sm1 - cm) : 0.f;
        if (s0 < splits) smem.gmerge.weights[s0] = w0;
        if (s1 < splits) smem.gmerge.weights[s1] = w1;
        const float dn = sum32(fmaf(w0, sd0, 0.f) + fmaf(w1, sd1, 0.f));
        if (!lane) smem.gmerge.wden[wave] = dn;
      }
      __syncthreads();
      const float cd = smem.gmerge.wden[0] + smem.gmerge.wden[1];
      const int col = chunk * 256 + tid;
      float acc = 0.f;
      int s = 0;
      for (; s + 3 < splits; s += 4) {
        const float w0 = smem.gmerge.weights[s], w1 = smem.gmerge.weights[s + 1];
        const float w2 = smem.gmerge.weights[s + 2], w3 = smem.gmerge.weights[s + 3];
        const float *__restrict__ r0 = records + size_t(s) * 514 + 2 + col;
        const float v0 = r0[0], v1 = r0[514], v2 = r0[1028], v3 = r0[1542];
        acc = fmaf(w0, v0, acc);
        acc = fmaf(w1, v1, acc);
        acc = fmaf(w2, v2, acc);
        acc = fmaf(w3, v3, acc);
      }
      for (; s < splits; ++s)
        acc = fmaf(smem.gmerge.weights[s], records[size_t(s) * 514 + 2 + col], acc);
      p.att_buf[size_t(head) * 512 + col] = cd ? acc / cd : acc;
      __syncthreads();
    }
  }
  pattn_grid_barrier(p.grid_sync, epoch, tid);

  // ------------------------------------------------------------------
  // Stage 5: Attention Output Q4_0 Projection (8 rows/CTA, bitwise packed4)
  // ------------------------------------------------------------------
  {
    const auto *ow = static_cast<const unsigned char *>(p.out_w);
    constexpr int blocks = Q_ROWS / 32;
    constexpr size_t row_bytes = size_t(blocks) * 18;
    for (uint32_t tile = bid; tile < uint32_t(OUT_TILES); tile += G) {
      const size_t row = size_t(tile) * 8 + size_t(wave);
      const unsigned char *ww = ow + row * row_bytes;
      float acc[Batch][4]{};
      auto out_step = [&](int qb) {
        const unsigned char *blk = ww + size_t(qb) * 18;
        float a[8];
        pattn_dequant8(pattn_load_scale(blk), pattn_load_packed4(blk + 2 + offset), a);
        const int col = qb * 32 + offset;
#pragma unroll
        for (int b = 0; b < Batch; ++b) {
          const float *xx = p.att_buf + size_t(b) * Q_ROWS + col;
          pattn_fma8(a, pattn_load_x4(xx), pattn_load_x4(xx + 16), acc[b]);
        }
      };
      if constexpr (Batch <= 2) {
#pragma unroll 2
        for (int qb = lane >> 2; qb < blocks; qb += 8) out_step(qb);
      } else {
#pragma unroll 1
        for (int qb = lane >> 2; qb < blocks; qb += 8) out_step(qb);
      }
#pragma unroll
      for (int b = 0; b < Batch; ++b) {
        float v = (acc[b][0] + acc[b][1]) + (acc[b][2] + acc[b][3]);
#pragma unroll
        for (int delta = 16; delta; delta >>= 1) v += __shfl_down(v, delta, 32);
        if (!lane) p.out[size_t(b) * H + row] = v;
      }
    }
  }
}

template<int Batch, bool Full, bool Aligned16>
uint32_t persistent_attn_resident_ctas() {
  static uint32_t cached = 0;
  if (cached) return cached;
  int dev = 0, cu_count = 0, max_blocks = 0;
  if (hipGetDevice(&dev) != hipSuccess ||
      hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
      hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks, persistent_attn_layer_kernel<Batch, Full, Aligned16>, 256, 0) != hipSuccess ||
      cu_count < 1 || max_blocks < 1)
    throw std::runtime_error("decode_persistent_attn_layer occupancy query failed");
  // Cap to <=2 CTAs/CU (192 resident CTAs on 96-CU 7900 XTX, leaving >=1-2 full
  // spare CTA slots on EVERY CU) so 30-layer HIP Graph replay on a desktop GPU
  // never deadlocks the grid barrier under WGP/SE skew or compositor waves.
  const int safe_blocks = max_blocks >= 3 ? 2 : 1;
  uint32_t ctas = uint32_t(cu_count * safe_blocks);
  if (const char *env = std::getenv("G4_PERSISTENT_CTAS"); env && *env) {
    const int req = std::atoi(env);
    if (req >= 1 && req <= cu_count * max_blocks) ctas = uint32_t(req);
  }
  cached = ctas;
  return cached;
}

template<int Batch, bool Full>
void launch_persistent_attn(const PersistentAttnParams &p, bool a16, hipStream_t stream) {
  if (a16) {
    persistent_attn_layer_kernel<Batch, Full, true>
        <<<persistent_attn_resident_ctas<Batch, Full, true>(), 256, 0, stream>>>(p);
  } else {
    persistent_attn_layer_kernel<Batch, Full, false>
        <<<persistent_attn_resident_ctas<Batch, Full, false>(), 256, 0, stream>>>(p);
  }
  launch_check();
}
} // namespace

void decode_persistent_attn_layer(const PersistentAttnParams &params, hipStream_t stream) {
  PersistentAttnParams p = params;
  if (p.splits == 0) p.splits = p.full ? 96 : 32;
  require(p.batch >= 1 && p.batch <= 4 && p.norm_in && p.q_w && p.k_w &&
              (p.full || p.v_w) && p.out_w && p.positions && p.rope_tables &&
              p.q_buf && p.k_buf && (p.full || p.v_buf) && p.cache_k && p.cache_v &&
              p.att_buf && p.out && p.grid_sync && p.capacity > 0 &&
              std::isfinite(p.eps) && p.eps > 0.f &&
              uintptr_t(p.q_w) % 2 == 0 && uintptr_t(p.k_w) % 2 == 0 &&
              (p.full || uintptr_t(p.v_w) % 2 == 0) && uintptr_t(p.out_w) % 2 == 0 &&
              uintptr_t(p.grid_sync) % 4 == 0,
          "decode_persistent_attn_layer: invalid arguments");
  if (!p.full) {
    require(p.splits == 32 && uintptr_t(p.cache_v) % 4 == 0,
            "decode_persistent_attn_layer: local requires splits=32 and half2 aligned V cache");
  } else {
    require(p.splits >= 1 && p.splits <= 128,
            "decode_persistent_attn_layer: global requires splits 1..128");
  }
  const int dim = p.full ? 512 : 256;
  const size_t need = p.splits > 1
      ? size_t(p.batch) * 16 * size_t(p.splits) * size_t(dim + 2) * sizeof(float)
      : 0;
  require(!need || (p.scratch && p.scratch_bytes >= need && uintptr_t(p.scratch) % 4 == 0),
          "decode_persistent_attn_layer: insufficient scratch");
  bool a16 = (uintptr_t(p.cache_k) % 16 == 0) && (uintptr_t(p.cache_v) % 16 == 0) &&
             (uintptr_t(p.scratch) % 8 == 0) && (uintptr_t(p.att_buf) % 8 == 0);
  if (p.separate_caches) {
    for (int r = 0; r < p.batch; ++r) {
      if (!p.full) require(p.cache_row_offsets[r] % 2 == 0, "local requires half2 offsets");
      a16 = a16 && (p.cache_row_offsets[r] % 8 == 0);
    }
  }
  if (!p.full) {
    if (p.batch == 4) launch_persistent_attn<4, false>(p, a16, stream);
    else if (p.batch == 3) launch_persistent_attn<3, false>(p, a16, stream);
    else if (p.batch == 2) launch_persistent_attn<2, false>(p, a16, stream);
    else launch_persistent_attn<1, false>(p, a16, stream);
  } else {
    if (p.batch == 4) launch_persistent_attn<4, true>(p, a16, stream);
    else if (p.batch == 3) launch_persistent_attn<3, true>(p, a16, stream);
    else if (p.batch == 2) launch_persistent_attn<2, true>(p, a16, stream);
    else launch_persistent_attn<1, true>(p, a16, stream);
  }
}
} // namespace g4::gpu
