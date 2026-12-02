#include "g4/decode_attention_wmma.hpp"
#include "g4/gpu_arch.hpp"
#include "arch/gfx12/decode_attention_wmma_gfx12.hpp"
#include <cmath>
#include <stdexcept>

namespace g4::gpu {
namespace {
// Project-owned adaptation of src/fast_attention_wmma.hip (lane mapping) and
// src/decode_gqa.hip (split layout and exact merge). Source SHA256 respectively:
// 88b79a3eee2afe7c336c787e0a924cfe9555357cb5140ca116b07d78520794a2
// 5c64e16d9aae3ac4c00dd5adafe0b9e1f70c4568493b74e963a7c449e0c7e0de
// The former records AMD GPUOpen WMMA mapping revision 2024-02-06.
constexpr int D = 512, R = 8, N = 64;
constexpr float residual_scale = 256.f;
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using Float8 = float __attribute__((ext_vector_type(8)));
#endif

__global__ __launch_bounds__(128) void wmma_partial(
    const float *__restrict__ q, const __half *__restrict__ k,
    const __half *__restrict__ v, const uint32_t *__restrict__ positions,
    float *__restrict__ scratch, FastAttention a, uint32_t *__restrict__ status) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1100__)
  // No D512 K panel is live: each lane loads one contiguous 16-half fragment.
  alignas(32) __shared__ _Float16 qhi[R * D], qlo[R * D];
  __shared__ float scores[R * N];
  __shared__ _Float16 phi[R * N], plo[R * N];
  __shared__ float maxima[R], denominator[R], alpha[R];
  __shared__ uint32_t bad[R], first, last;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32;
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
    const int key_index = wave * 16 + lane % 16;
    const bool resident = p + key_index < last;
    const size_t kb = (size_t(p + key_index) * 2 + kh) * D;
#pragma nounroll
    for (int kk = 0; kk < D; kk += 16) {
      // High and residual heads occupy the two halves of the WMMA M tile.
      const int row = lane % R;
      const auto *query_half = lane % 16 < R ? qhi : qlo;
      const Half16 a_fragment = *reinterpret_cast<const Half16 *>(query_half + row * D + kk);
      Half16 b{};
      // memcpy preserves native half alignment, including odd cache offsets.
      if (resident) __builtin_memcpy(&b, keys + kb + kk, sizeof(b));
      dots = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_fragment, b, dots);
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int row = 2 * g + lane / 16;
      float x = dots[g] + dots[g + 4] / residual_scale;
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
      const float old = maxima[row], nm = fmaxf(old, max32(fmaxf(x, y)));
      const float scale = old == -INFINITY ? 0.f : expf(old - nm);
      const float px = x == -INFINITY ? 0.f : expf(x - nm);
      const float py = y == -INFINITY ? 0.f : expf(y - nm);
      const _Float16 hx = _Float16(px), hy = _Float16(py);
      phi[row * N + lane] = hx; phi[row * N + lane + 32] = hy;
      plo[row * N + lane] = _Float16((px - float(hx)) * residual_scale);
      plo[row * N + lane + 32] = _Float16((py - float(hy)) * residual_scale);
      const float den = sum32(px + py);
      if (lane == 0) {
        maxima[row] = nm; denominator[row] = denominator[row] * scale + den; alpha[row] = scale;
      }
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 8; ++part) {
      Float8 values_acc{};
      const int column = part * 64 + wave * 16 + lane % 16;
#pragma nounroll
      for (int kk = 0; kk < N; kk += 16) {
        Half16 a_fragment{}, b;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
          a_fragment[d] = lane % 16 < R ? phi[(lane % R) * N + kk + d]
                                        : plo[(lane % R) * N + kk + d];
          const size_t vb = (size_t(p + kk + d) * 2 + kh) * D;
          b[d] = p + kk + d < last ? values[vb + column] : _Float16(0);
        }
        values_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_fragment, b, values_acc);
      }
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int row = 2 * g + lane / 16;
        output[part][g] = output[part][g] * alpha[row] + values_acc[g] + values_acc[g + 4] / residual_scale;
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
    const int column = part * 64 + wave * 16 + lane % 16;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const int row = 2 * g + lane / 16;
      float *record = scratch + ((size_t(query) * 16 + kh * R + row) * a.splits + split) * 514;
      record[2 + column] = bad[row] ? NAN : output[part][g];
    }
  }
#else
  // An accidentally compiled non-gfx1100 image must fail visibly.
  if (threadIdx.x == 0) atomicOr(status, uint32_t(fast_attention_wmma_nonfinite));
  for (int i = threadIdx.x; i < R * 514; i += 128) {
    const int row = i / 514, d = i % 514;
    const size_t rh = size_t(blockIdx.z) * 16 + blockIdx.x * R + row;
    scratch[(rh * a.splits + blockIdx.y) * 514 + d] = d == 0 ? -INFINITY : (d == 1 ? 0.f : NAN);
  }
#endif
}

// Exact copy of decode_gqa.hip gqa_merge: native 128-thread arithmetic order.
__global__ __launch_bounds__(128) void gqa_merge(
        const float* __restrict__ scratch,float* __restrict__ out,int splits) {
    __shared__ float weights[128],partial[4],common_max,common_den;
    const int tid=threadIdx.x,lane=tid&31,wave=tid/32,head=blockIdx.x;
    const float* records=scratch+size_t(head)*splits*514;
    float m=-INFINITY;
    for(int s=tid;s<splits;s+=128)m=fmaxf(m,records[s*514]);
    m=max32(m);
    if(lane==0)partial[wave]=m;
    __syncthreads();
    if(tid==0)common_max=fmaxf(fmaxf(partial[0],partial[1]),fmaxf(partial[2],partial[3]));
    __syncthreads();
    float den=0;
    for(int s=tid;s<splits;s+=128) {
        const float sm=records[s*514],sd=records[s*514+1];
        const float w=sd>0?expf(sm-common_max):0.f;
        weights[s]=w;den=fmaf(w,sd,den);
    }
    den=sum32(den);
    if(lane==0)partial[wave]=den;
    __syncthreads();
    if(tid==0)common_den=(partial[0]+partial[1])+(partial[2]+partial[3]);
    __syncthreads();
    float acc[4]{};
    for(int s=0;s<splits;++s) {
        const float w=weights[s];
#pragma unroll
        for(int d=0;d<4;++d)acc[d]=fmaf(w,records[s*514+2+tid+d*128],acc[d]);
    }
#pragma unroll
    for(int d=0;d<4;++d)out[size_t(head)*512+tid+d*128]=common_den?acc[d]/common_den:acc[d];
}
void checked() {
  const auto e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}
} // namespace
size_t decode_attention_wmma_workspace_bytes(const FastAttention &a) {
  if (a.query_heads != 16 || a.kv_heads != 2 || a.key_dim != D || a.value_dim != D ||
      a.queries < 1 || a.queries > 4 || a.ring || a.window ||
      (a.splits != 32 && a.splits != 64 && a.splits != 128))
    throw std::invalid_argument("decode WMMA requires full QH16/KVH2/D512 C1..4 splits32/64/128");
  if (a.separate_caches) for (int row = 0; row < a.queries; ++row)
    if (a.cache_row_offsets[row] >
        uint64_t(PTRDIFF_MAX) / sizeof(__half) - uint64_t(a.capacity) * 2 * D)
      throw std::invalid_argument("decode WMMA cache offset overflow");
  return fast_attention_workspace_bytes(a);
}
void decode_attention_wmma(const float *q, const __half *k, const __half *v,
    const uint32_t *positions, float *out, void *scratch, size_t bytes,
    const FastAttention &a, uint32_t *status, hipStream_t stream) {
  const size_t need = decode_attention_wmma_workspace_bytes(a);
  if (!q || !k || !v || !positions || !out || !scratch || !status || bytes < need ||
      uintptr_t(q) % 4 || uintptr_t(k) % 2 || uintptr_t(v) % 2 ||
      uintptr_t(positions) % 4 || uintptr_t(out) % 4 || uintptr_t(scratch) % 4 || uintptr_t(status) % 4)
    throw std::invalid_argument("decode WMMA invalid buffers or scratch");
  if (g4::gpu_arch::current_device_is_rdna4()) {
    arch_gfx12::wmma_partial_gfx12<<<dim3(2, a.splits, a.queries), 128, 0, stream>>>(
        q, k, v, positions, static_cast<float *>(scratch), a, status);
  } else {
    wmma_partial<<<dim3(2, a.splits, a.queries), 128, 0, stream>>>(q, k, v, positions,
        static_cast<float *>(scratch), a, status);
  }
  checked();
  gqa_merge<<<a.queries * 16, 128, 0, stream>>>(static_cast<const float *>(scratch), out, a.splits);
  checked();
}
} // namespace g4::gpu
