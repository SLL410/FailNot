#include "g4/decode_qkv.hpp"
#include <cmath>
#include <stdexcept>

namespace g4::gpu {
namespace {
constexpr int threads = 256;
void require(bool ok, const char *message) {
  if (!ok) throw std::invalid_argument(message);
}
__device__ __forceinline__ float ordered_inverse(float sum, int dim, float eps,
                                                float *partial) {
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
    if (t == 0) partial[0] = rsqrtf(sum / dim + eps);
  }
  __syncthreads();
  return partial[0];
}
template<class S> __device__ __forceinline__ S storage(float x) { return S(x); }
template<> __device__ __forceinline__ __half storage(float x) { return __float2half_rn(x); }

__device__ __forceinline__ size_t cache_offset(const uint64_t *offsets, int row, size_t stride) {
  return offsets ? size_t(offsets[row]) : size_t(row) * stride;
}
__device__ __forceinline__ size_t cache_offset(const DecodeCacheRows &rows, int row, size_t) {
  return rows.offsets[row];
}
template<class S, int D, bool SharedValue, class Offsets>
__global__ __launch_bounds__(256) void transform(
    const float *q, const float *k, const float *v, float *out_q, float *out_k,
    float *out_v, S *__restrict__ cache_k, S *__restrict__ cache_v,
    const uint32_t *__restrict__ positions, const float *__restrict__ tables,
    const float *__restrict__ qw, const float *__restrict__ kw,
    Offsets offsets, int query_heads, int kv_heads,
    int dim, uint32_t capacity, bool ring, float eps) {
  __shared__ float partial[threads], normalized[D];
  const int t = threadIdx.x, group = blockIdx.x, row = blockIdx.y;
  const bool query = group < query_heads;
  const bool key = !query && group < query_heads + kv_heads;
  const int head = query ? group : key ? group - query_heads : group - query_heads - kv_heads;
  const int heads = query ? query_heads : kv_heads;
  const float *input = query ? q : key ? k : v;
  float *output = query ? out_q : key ? out_k : out_v;
  const float *weight = query ? qw : key ? kw : nullptr;
  const size_t base = (size_t(row) * heads + head) * D;
  float values[D / threads], sum = 0;
#pragma unroll
  for (int j = 0; j < D / threads; ++j) {
    values[j] = input[base + t + j * threads];
    sum = fmaf(values[j], values[j], sum);
  }
  const float inv = ordered_inverse(sum, dim, eps, partial);
  uint32_t p = 0;
  size_t cache_base = 0;
  bool resident = false;
  if (!query) {
    p = positions[row]; resident = ring || p < capacity;
    const uint32_t slot = ring ? p % capacity : p;
    const size_t offset = cache_offset(offsets, row, size_t(capacity) * kv_heads * D);
    cache_base = offset + (size_t(slot) * kv_heads + head) * D;
  }
  if (!query && !key) {
#pragma unroll
    for (int j = 0; j < D / threads; ++j) {
      const int d = t + j * threads;
      const float value = values[j] * inv;
      if (output) output[base + d] = value;
      if (resident) cache_v[cache_base + d] = storage<S>(value);
    }
    return;
  }
  if constexpr (SharedValue) {
    if (key) {
#pragma unroll
      for (int j = 0; j < D / threads; ++j) {
        const int d = t + j * threads;
        const float value = values[j] * inv;
        if (out_v) out_v[base + d] = value;
        if (resident) cache_v[cache_base + d] = storage<S>(value);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < D / threads; ++j) {
    const int d = t + j * threads;
    normalized[d] = values[j] * inv * (weight ? weight[d] : 1.f);
  }
  __syncthreads();
  if (t < D / 2) {
    const size_t tab = size_t(row) * 768 + (D == 512 ? 256 : 0) + t * 2;
    const float sn = tables[tab], cs = tables[tab + 1];
    const float a = normalized[t], b = normalized[t + D / 2];
    const float lo = a * cs - b * sn;
    const float hi = a * sn + b * cs;
    if (output) { output[base + t] = lo; output[base + t + D / 2] = hi; }
    if (key && resident) {
      cache_k[cache_base + t] = storage<S>(lo);
      cache_k[cache_base + t + D / 2] = storage<S>(hi);
    }
  }
}
template<class S, int D, class Offsets>
void dispatch(const float *q, const float *k, const float *v, float *oq, float *ok,
              float *ov, S *ck, S *cv, const uint32_t *p, const float *tables,
              const float *qw, const float *kw, const DecodeQkv &a,
              Offsets offsets, hipStream_t stream) {
  const dim3 grid(a.query_heads + a.kv_heads * (a.value_from_key ? 1 : 2), a.batch);
  if (a.value_from_key)
    transform<S, D, true><<<grid, threads, 0, stream>>>(q, k, v, oq, ok, ov, ck, cv, p,
        tables, qw, kw, offsets, a.query_heads, a.kv_heads, a.head_dim, a.capacity, a.ring, a.eps);
  else transform<S, D, false><<<grid, threads, 0, stream>>>(q, k, v, oq, ok, ov, ck, cv, p,
        tables, qw, kw, offsets, a.query_heads, a.kv_heads, a.head_dim, a.capacity, a.ring, a.eps);
}
template<class S, class Offsets>
void run(const float *q, const float *k, const float *v, float *oq, float *ok,
         float *ov, S *ck, S *cv, const uint32_t *p, const float *tables,
         const float *qw, const float *kw, const DecodeQkv &a,
         Offsets offsets, hipStream_t stream) {
  require(a.batch > 0 && a.batch <= 512 && a.query_heads > 0 && a.query_heads <= 64 &&
      a.kv_heads > 0 && a.kv_heads <= a.query_heads && a.query_heads % a.kv_heads == 0 &&
      (a.head_dim == 256 || a.head_dim == 512) && a.capacity &&
      std::isfinite(a.eps) && a.eps > 0, "QKV transform: invalid shape");
  require(q && k && (a.value_from_key || v) && oq && ck && cv && p && tables,
          "QKV transform: null buffer");
  require(oq != ok && oq != ov && (!ok || !ov || ok != ov) && ck != cv,
          "QKV transform: overlapping outputs");
  if (a.head_dim == 256) dispatch<S, 256>(q, k, v, oq, ok, ov, ck, cv, p, tables, qw, kw, a, offsets, stream);
  else dispatch<S, 512>(q, k, v, oq, ok, ov, ck, cv, p, tables, qw, kw, a, offsets, stream);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
} // namespace
void fast_qkv_transform(const float *q, const float *k, const float *v,
                         float *oq, float *ok, float *ov, __half *ck, __half *cv,
                         const uint32_t *p, const float *tables, const float *qw,
                         const float *kw, const DecodeQkv &a, const uint64_t *offsets,
                         hipStream_t stream) {
  run(q, k, v, oq, ok, ov, ck, cv, p, tables, qw, kw, a, offsets, stream);
}
void fast_qkv_transform(const float *q, const float *k, const float *v,
                         float *oq, float *ok, float *ov, float *ck, float *cv,
                         const uint32_t *p, const float *tables, const float *qw,
                         const float *kw, const DecodeQkv &a, const uint64_t *offsets,
                         hipStream_t stream) {
  run(q, k, v, oq, ok, ov, ck, cv, p, tables, qw, kw, a, offsets, stream);
}
void fast_qkv_transform(float *q, float *k, float *v, void *ck, void *cv,
                         const uint32_t *p, const float *tables, const float *qw,
                         const float *kw, int batch, int qh, int kh, int dim,
                         uint32_t capacity, bool ring, bool fp32,
                         bool shared, hipStream_t stream) {
  DecodeQkv a; a.batch = batch; a.query_heads = qh; a.kv_heads = kh;
  a.head_dim = dim; a.capacity = capacity; a.ring = ring; a.value_from_key = shared;
  if (fp32) run(q, k, v, q, k, v, static_cast<float *>(ck), static_cast<float *>(cv),
                p, tables, qw, kw, a, static_cast<const uint64_t*>(nullptr), stream);
  else run(q, k, v, q, k, v, static_cast<__half *>(ck), static_cast<__half *>(cv),
           p, tables, qw, kw, a, static_cast<const uint64_t*>(nullptr), stream);
}
void fast_qkv_cache_batch(float *q, const float *k, const float *v, void *cache_k, void *cache_v,
                          const uint32_t *positions, const float *tables,
                          const float *q_weight, const float *k_weight,
                          const DecodeQkv &shape, const DecodeCacheRows &rows,
                          bool fp32, hipStream_t stream) {
  require(shape.batch >= 1 && shape.batch <= 4, "QKV cache: expected one to four sessions");
  if (fp32)
    run(q, k, v, q, nullptr, nullptr, static_cast<float *>(cache_k), static_cast<float *>(cache_v),
        positions, tables, q_weight, k_weight, shape, rows, stream);
  else
    run(q, k, v, q, nullptr, nullptr, static_cast<__half *>(cache_k), static_cast<__half *>(cache_v),
        positions, tables, q_weight, k_weight, shape, rows, stream);
}
} // namespace g4::gpu
