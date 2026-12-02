#include "g4/fast_attention.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx12/fast_attention_wmma_gfx12.hpp"
#include <cmath>
#include <stdexcept>

namespace g4::gpu {
namespace {
// Project-owned implementation. Lane mapping follows AMD GPUOpen,
// https://gpuopen.com/learn/wmma_on_rdna3/ (revision 2024-02-06), and
// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/
// compiler-builtins/rdna/rdna3-dense-wmma-builtins.html (read 2026-11-17).
// Corroborated against src/prefill_wmma.hip SHA256
// ffba7d6206623f5419bd87117ff1978842c016f4f45a102e5534da81dd4e86bb.
// Tiled online softmax: https://arxiv.org/abs/2307.08691v1.
constexpr int M = 16, threads = 128;
[[maybe_unused]] constexpr int N = 64, PS = 66;
[[maybe_unused]] constexpr float q_residual_scale = 2048.f, p_residual_scale = 65536.f;

void validate_wmma(const FastAttention &a) {
  if (a.separate_caches) throw std::invalid_argument("attention WMMA: separate caches unsupported");
  (void)fast_attention_splits(a);
  if (a.splits > 1) throw std::invalid_argument("attention WMMA: splits must be 0 or 1");
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float sum32_wmma(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) x += __shfl_down(x, delta, 32);
  return __shfl(x, 0, 32);
}
__device__ __forceinline__ float max32_wmma(float x) {
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) x = fmaxf(x, __shfl_down(x, delta, 32));
  return __shfl(x, 0, 32);
}
#endif

__global__ void prepare_queries(const float *__restrict__ q, __half *__restrict__ hi,
                                __half *__restrict__ lo, uint32_t *__restrict__ bad,
                                int dim, uint32_t *__restrict__ status) {
  __shared__ uint32_t flags;
  if (threadIdx.x == 0) flags = 0;
  __syncthreads();
  const size_t base = size_t(blockIdx.x) * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float x = q[base + d];
    uint32_t flag = 0;
    if (!isfinite(x)) flag = fast_attention_wmma_nonfinite;
    else if (fabsf(x) > 65504.f) flag = fast_attention_wmma_query_overflow;
    if (flag) { atomicOr(&flags, flag); x = 0; }
    const __half h = __float2half_rn(x);
    hi[base + d] = h;
    lo[base + d] = __float2half_rn((x - __half2float(h)) * q_residual_scale);
  }
  __syncthreads();
  if (threadIdx.x == 0) { bad[blockIdx.x] = flags; if (flags) atomicOr(status, flags); }
}

template<int KD, int VD, bool Cached = false>
__global__ __launch_bounds__(VD == 512 ? 256 : 128) void attention_wmma_tile(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ out, FastAttention a, uint32_t *__restrict__ status,
    const __half *__restrict__ cached_hi = nullptr, const __half *__restrict__ cached_lo = nullptr,
    const uint32_t *__restrict__ cached_bad = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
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
      const int key_index = wave * 16 + lane % 16;
      const bool resident = p + key_index < last;
      const size_t base = (size_t(slots[key_index]) * a.kv_heads + kh) * KD;
#pragma nounroll
      for (int kk = 0; kk < KD; kk += 16) {
        Half16 ah, al;
        if constexpr (Cached) {
          const int row = row0 + lane % 16;
          const size_t qb = (size_t(row) * a.query_heads + head) * KD + kk;
          ah = row < a.queries ? *reinterpret_cast<const Half16 *>(cached_hi + qb) : Half16{};
          al = row < a.queries ? *reinterpret_cast<const Half16 *>(cached_lo + qb) : Half16{};
        } else {
#pragma unroll
          for (int d = 0; d < 16; ++d) {
            ah[d] = qhi[(lane % 16) * QS + kk + d];
            al[d] = qlo[(lane % 16) * QS + kk + d];
          }
        }
        const Half16 b = resident ? *reinterpret_cast<const Half16 *>(keys + base + kk) : Half16{};
        hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, hi);
        lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, lo);
      }
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int row = 2 * g + lane / 16;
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
      const float nm = fmaxf(old_max, max32_wmma(fmaxf(x, y)));
      const float scale = old_max == -INFINITY ? 0.f : expf(old_max - nm);
      const float px = x == -INFINITY ? 0.f : expf(x - nm);
      const float py = y == -INFINITY ? 0.f : expf(y - nm);
      const _Float16 hx = _Float16(px), hy = _Float16(py);
      phi[row * PS + lane] = hx; phi[row * PS + lane + 32] = hy;
      plo[row * PS + lane] = _Float16((px - float(hx)) * p_residual_scale);
      plo[row * PS + lane + 32] = _Float16((py - float(hy)) * p_residual_scale);
      const float sum = sum32_wmma(px + py);
      if (lane == 0) {
        maxima[row] = nm; denominator[row] = denominator[row] * scale + sum; alpha[row] = scale;
      }
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < VD / value_stride; ++part) {
      Float8 hi{}, lo{};
      const int column = part * value_stride + wave * 16 + lane % 16;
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
        Half16 ah, al, b;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          ah[d] = phi[(lane % 16) * PS + kk + d];
          al[d] = plo[(lane % 16) * PS + kk + d];
          if constexpr (Cached) b[d] = value_panel[(wave * 16 + lane % 16) * PS + kk + d];
          else {
            const size_t base = (size_t(slots[kk + d]) * a.kv_heads + kh) * VD;
            b[d] = p + kk + d < last ? values[base + column] : _Float16(0);
          }
        }
        hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b, hi);
        lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, b, lo);
      }
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int row = 2 * g + lane / 16;
        output[part][g] = output[part][g] * alpha[row] +
            (hi[g] + lo[g] * (1.f / p_residual_scale));
      }
      if constexpr (Cached) __syncthreads();
    }
    __syncthreads();
  }
#pragma unroll
  for (int part = 0; part < VD / value_stride; ++part) {
    const int column = part * value_stride + wave * 16 + lane % 16;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int row = 2 * g + lane / 16;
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
#endif
}
} // namespace

size_t fast_attention_wmma_workspace_bytes(const FastAttention &a) {
  validate_wmma(a); return 0;
}
void fast_attention_wmma(const float *q, const __half *k, const __half *v,
                         const uint32_t *positions, float *out,
                         const FastAttention &a, uint32_t *status, hipStream_t stream) {
  validate_wmma(a);
  if (!q || !k || !v || !positions || !out || !status ||
      reinterpret_cast<uintptr_t>(status) % alignof(uint32_t))
    throw std::invalid_argument("attention WMMA: null buffer or misaligned status");
  const dim3 grid(a.query_heads, (a.queries + M - 1) / M);
  const int block_threads = a.value_dim == 512 ? 256 : threads;
  if (g4::gpu_arch::current_device_is_rdna4()) {
    if (a.key_dim == 256 && a.value_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<256, 256><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else if (a.key_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<256, 512><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else if (a.value_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<512, 256><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else arch_gfx12::attention_wmma_tile_gfx12<512, 512><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
  } else {
    if (a.key_dim == 256 && a.value_dim == 256)
      attention_wmma_tile<256, 256><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else if (a.key_dim == 256)
      attention_wmma_tile<256, 512><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else if (a.value_dim == 256)
      attention_wmma_tile<512, 256><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
    else attention_wmma_tile<512, 512><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status);
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
size_t fast_attention_wmma_cached_workspace_bytes(const FastAttention &a) {
  validate_wmma(a);
  const size_t elements = size_t(a.queries) * a.query_heads;
  return (elements * (size_t(a.key_dim) * 4 + 4) + 255) / 256 * 256;
}
void fast_attention_wmma(const float *q, const __half *k, const __half *v,
                         const uint32_t *positions, float *out, void *workspace,
                         size_t bytes, const FastAttention &a, uint32_t *status,
                         hipStream_t stream) {
  const size_t need = fast_attention_wmma_cached_workspace_bytes(a);
  if (!q || !k || !v || !positions || !out || !status || !workspace || bytes < need ||
      reinterpret_cast<uintptr_t>(workspace) % 256 || reinterpret_cast<uintptr_t>(status) % 4)
    throw std::invalid_argument("attention WMMA: invalid cached workspace or buffer");
  const size_t elements = size_t(a.queries) * a.query_heads * a.key_dim;
  auto *hi = static_cast<__half *>(workspace), *lo = hi + elements;
  auto *bad = reinterpret_cast<uint32_t *>(lo + elements);
  prepare_queries<<<a.queries * a.query_heads, 128, 0, stream>>>(q, hi, lo, bad, a.key_dim, status);
  hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
  const dim3 grid(a.query_heads, (a.queries + M - 1) / M);
  const int block_threads = a.value_dim == 512 ? 256 : threads;
  if (g4::gpu_arch::current_device_is_rdna4()) {
    if (a.key_dim == 256 && a.value_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<256, 256, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else if (a.key_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<256, 512, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else if (a.value_dim == 256)
      arch_gfx12::attention_wmma_tile_gfx12<512, 256, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else arch_gfx12::attention_wmma_tile_gfx12<512, 512, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
  } else {
    if (a.key_dim == 256 && a.value_dim == 256)
      attention_wmma_tile<256, 256, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else if (a.key_dim == 256)
      attention_wmma_tile<256, 512, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else if (a.value_dim == 256)
      attention_wmma_tile<512, 256, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
    else attention_wmma_tile<512, 512, true><<<grid, block_threads, 0, stream>>>(q, k, v, positions, out, a, status, hi, lo, bad);
  }
  e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
} // namespace g4::gpu
