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
  const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
  using Read = std::conditional_t<Volatile, volatile const float, const float>;
  Read *records = scratch + size_t(head) * splits * (VD + 2);
  float m = -INFINITY;
  for (int s = tid; s < splits; s += threads) m = fmaxf(m, records[s * (VD + 2)]);
  m = max32(m);
  if (lane == 0) partial[wave] = m;
  __syncthreads();
  if (tid == 0) common_max = fmaxf(fmaxf(partial[0], partial[1]),
                                 fmaxf(partial[2], partial[3]));
  __syncthreads();
  float den = 0;
  for (int s = tid; s < splits; s += threads) {
    const float sm = records[s * (VD + 2)], sd = records[s * (VD + 2) + 1];
    const float w = sd > 0 ? expf(sm - common_max) : 0.f;
    weights[s] = w;
    den = fmaf(w, sd, den);
  }
  den = sum32(den);
  if (lane == 0) partial[wave] = den;
  __syncthreads();
  if (tid == 0) common_den = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  __syncthreads();
  float acc[VD / threads] = {};
  for (int s = 0; s < splits; ++s) {
    const float w = weights[s];
#pragma unroll
    for (int d = 0; d < VD / threads; ++d)
      acc[d] = fmaf(w, records[s * (VD + 2) + 2 + tid + d * threads], acc[d]);
  }
#pragma unroll
  for (int d = 0; d < VD / threads; ++d)
    out[size_t(head) * VD + tid + d * threads] = common_den ? acc[d] / common_den : acc[d];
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
