#include "g4/prefill_kernels.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
// Adapted from this repository's src/kernels.hip att_partial/att_merge/copykv.
// Source snapshot SHA256: b3e7c7cdcffc1e7a07700eee8b8fbbebded9373a8c3a3ea57f3b092aef07fd7c.
// Preserves FP32 reduction order and stable online softmax without fast math.
namespace g4::gpu {
namespace {
constexpr int T = 256;
void require(bool ok) { if (!ok) throw std::invalid_argument("g4::gpu: invalid prefill argument"); }
void checked() { auto e=hipGetLastError(); if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
__device__ float sum(float x) {
  __shared__ float s[T]; int t=threadIdx.x; s[t]=x; __syncthreads();
  for(int n=T/2;n;n/=2) { if(t<n) s[t]+=s[t+n]; __syncthreads(); } return s[0];
}
void layout(int nh,int kd,int vd,uint32_t cap,int n) {
  require(n>=1 && n<=512 && nh>0 && (kd==256 || kd==512) &&
          (vd==256 || vd==512) && cap>0);
  require(size_t(cap)<=SIZE_MAX/sizeof(float)/size_t(nh)/size_t(std::max(kd,vd)));
  require(size_t(n)<=SIZE_MAX/sizeof(float)/size_t(nh)/size_t(std::max(kd,vd)));
}
struct BidirMaskTable {
  int count = 0;
  uint32_t begin[kMaxBidirSpans]{};
  uint32_t end[kMaxBidirSpans]{};
};

__device__ __forceinline__ uint64_t bidir_query_end(const BidirMaskTable& bm, uint64_t q_pos) {
  uint64_t end = q_pos + 1;
#pragma unroll
  for (int i = 0; i < kMaxBidirSpans; ++i) {
    if (i >= bm.count) break;
    if (q_pos >= uint64_t(bm.begin[i]) && q_pos < uint64_t(bm.end[i])) {
      end = max(end, uint64_t(bm.end[i]));
      break;
    }
  }
  return end;
}

template<class Attn>
BidirMaskTable build_bidir_mask(const Attn& a) {
  BidirMaskTable bm{};
  if (a.bidir_span_count > 0) {
    require(a.bidir_span_count <= uint32_t(kMaxBidirSpans));
    uint32_t prev_end = 0;
    for (uint32_t i = 0; i < a.bidir_span_count; ++i) {
      const auto& sp = a.bidir_spans[i];
      require(sp.begin < sp.end && sp.begin >= prev_end && sp.end <= a.kv_end);
      bm.begin[i] = sp.begin;
      bm.end[i] = sp.end;
      prev_end = sp.end;
    }
    bm.count = int(a.bidir_span_count);
  } else if (a.bidir_begin < a.bidir_end) {
    require(a.bidir_end <= a.kv_end);
    bm.count = 1;
    bm.begin[0] = a.bidir_begin;
    bm.end[0] = a.bidir_end;
  }
  return bm;
}

void validate(const PrefillAttention& a) {
  layout(a.kv_heads,a.key_dim,a.value_dim,a.capacity,a.N);
  require(a.query_heads>0 && a.query_heads<=65535 && a.query_heads%a.kv_heads==0 &&
          a.max_splits>=1 && a.max_splits<=64 && (a.window==0 || a.window==1024));
  const BidirMaskTable bm = build_bidir_mask(a);
  const bool has_bidir = bm.count > 0;
  if (has_bidir) {
    require(a.window == 1024);
    require(uint64_t(a.start_position) + a.N <= a.kv_end);
  } else {
    require(uint64_t(a.start_position) + a.N <= UINT32_MAX &&
            uint64_t(a.start_position) + a.N == a.kv_end);
  }
  require(a.kv_begin<=a.start_position && uint64_t(a.kv_end)-a.kv_begin<=a.capacity);
  uint64_t first=a.window && uint64_t(a.start_position)+1>a.window ? uint64_t(a.start_position)+1-a.window : 0;
  require(a.kv_begin<=first);
  if(a.ring) require(a.window && a.capacity>=uint64_t(a.kv_end)-first);
  else require(a.capacity>=a.kv_end);
}
int splits(const PrefillAttention& a) { return int(std::min<uint64_t>(a.max_splits,(uint64_t(a.kv_end)-a.kv_begin+255)/256)); }
uint64_t chunk(const PrefillAttention& a) { return (uint64_t(a.kv_end)-a.kv_begin+splits(a)-1)/splits(a); }
template<class Storage>
__global__ void att_partial(const float *q, const Storage *k, const Storage *v,
                            float *scratch, PrefillAttention a, BidirMaskTable bm, int nc, uint64_t chunk_size) {
  int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x,
      kh = h / (a.query_heads / a.kv_heads);
  q += size_t(blockIdx.z) * a.query_heads * a.key_dim;
  uint64_t query_position = uint64_t(a.start_position) + blockIdx.z;
  uint64_t lo = uint64_t(a.kv_begin) + uint64_t(c) * chunk_size,
           hi = min(uint64_t(a.kv_end), lo + chunk_size);
  uint64_t q_end = bidir_query_end(bm, query_position);
  uint64_t end = min(hi, q_end);
  if (a.window)
    lo = max(lo, uint64_t(query_position) + 1 > a.window
                     ? uint64_t(query_position) + 1 - a.window
                     : uint64_t(0));
  float acc0 = 0, acc1 = 0, m = -INFINITY, l = 0;
  __shared__ float coeff[2];
  for (uint64_t p = lo; p < end; p++) {
    size_t slot = a.ring ? p % a.capacity : p;
    size_t ko = (slot * a.kv_heads + kh) * a.key_dim;
    float dot = 0;
    for (int d = t; d < a.key_dim; d += T)
      dot += q[size_t(h) * a.key_dim + d] * float(k[ko + d]);
    dot = sum(dot);
    if (!t) {
      // Rescale the running denominator and value numerator to the new maximum.
      float nm = fmaxf(m, dot), alpha = expf(m - nm), beta = expf(dot - nm);
      l = l * alpha + beta;
      m = nm;
      coeff[0] = alpha;
      coeff[1] = beta;
    }
    __syncthreads();
    size_t vo = (slot * a.kv_heads + kh) * a.value_dim;
    acc0 = acc0 * coeff[0] + coeff[1] * float(v[vo + t]);
    if (a.value_dim == 512)
      acc1 = acc1 * coeff[0] + coeff[1] * float(v[vo + t + T]);
    __syncthreads();
  }
  size_t off = ((size_t(blockIdx.z) * a.query_heads + h) * nc + c) * (a.value_dim + 2);
  if (!t) {
    scratch[off] = m;
    scratch[off + 1] = l;
  }
  scratch[off + 2 + t] = acc0;
  if (a.value_dim == 512)
    scratch[off + 2 + t + T] = acc1;
}
// Merge chunk numerators and denominators in a common exponential scale.
__global__ void att_merge(const float *s, float *y, int vd, int nc) {
  size_t h = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  for (int d = threadIdx.x; d < vd; d += T) {
    float m = -INFINITY;
    for (int c = 0; c < nc; c++)
      m = fmaxf(m, s[(h * nc + c) * (vd + 2)]);
    float num = 0, den = 0;
    if (m != -INFINITY)
      for (int c = 0; c < nc; c++) {
        size_t b = (h * nc + c) * (vd + 2);
        if (s[b + 1] > 0) {
          float f = expf(s[b] - m);
          num += f * s[b + 2 + d];
          den += f * s[b + 1];
        }
      }
    y[size_t(h) * vd + d] = den ? num / den : 0;
  }
}
template<class Storage>
__global__ void copykv(const float *k, const float *v, Storage *ck, Storage *cv,
                       int nh, int kd, int vd, uint32_t start, uint32_t cap, bool ring) {
  uint64_t position = uint64_t(start) + blockIdx.y;
  size_t slot = ring ? position % cap : position;
  k += size_t(blockIdx.y) * nh * kd;
  v += size_t(blockIdx.y) * nh * vd;
  size_t i = size_t(blockIdx.x) * T + threadIdx.x;
  if (i < size_t(nh) * kd)
    ck[size_t(slot) * nh * kd + i] = Storage(k[i]);
  if (i < size_t(nh) * vd)
    cv[size_t(slot) * nh * vd + i] = Storage(v[i]);
}

template<class S> void attention(const float*q,const S*k,const S*v,float*out,void*ws,size_t bytes,const PrefillAttention&a,hipStream_t stream) {
  size_t need=attention_prefill_workspace_bytes(a);
  require(q && k && v && out && ws && bytes>=need && reinterpret_cast<uintptr_t>(ws)%alignof(float)==0);
  const BidirMaskTable bm = build_bidir_mask(a);
  int nc=splits(a);
  att_partial<<<dim3(a.query_heads,nc,a.N),T,0,stream>>>(q,k,v,static_cast<float*>(ws),a,bm,nc,chunk(a)); checked();
  att_merge<<<dim3(a.query_heads,a.N),T,0,stream>>>(static_cast<float*>(ws),out,a.value_dim,nc); checked();
}
template<class S> void copy(const float*k,const float*v,S*ck,S*cv,int nh,int kd,int vd,uint32_t start,int n,uint32_t cap,bool ring,hipStream_t stream) {
  layout(nh,kd,vd,cap,n);
  require(k && v && ck && cv && uint64_t(start)+n<=UINT32_MAX && (ring ? cap>=uint32_t(n) : uint64_t(start)+n<=cap));
  size_t count=size_t(nh)*std::max(kd,vd);
  require((count+T-1)/T<=INT32_MAX);
  copykv<<<dim3((count+T-1)/T,n),T,0,stream>>>(k,v,ck,cv,nh,kd,vd,start,cap,ring); checked();
}

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor(v, off, 32);
  return v;
}

template<KvFormat Fmt>
__device__ __forceinline__ float load_local_bidir_elem(const unsigned char* __restrict__ row, int d) {
  constexpr int Dim = 256;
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

template<KvFormat KFmt, KvFormat VFmt, bool SinglePass>
__global__ __launch_bounds__(32)
void local_bidir_attn_kernel(const float* __restrict__ q,
                             const unsigned char* __restrict__ hist_k,
                             const unsigned char* __restrict__ hist_v,
                             const unsigned char* __restrict__ stage_k,
                             const unsigned char* __restrict__ stage_v,
                             float* __restrict__ out,
                             float* __restrict__ partials,
                             LocalBidirAttention a,
                             BidirMaskTable bm,
                             int splits) {
  constexpr int Dim = 256;
  constexpr int Blocks = Dim / 32; // 8
  constexpr int KVH = 8;
  constexpr int QH = 16;

  const int split = int(blockIdx.x);
  const int kh = int(blockIdx.y);
  const int qi = int(blockIdx.z);
  const int lane = int(threadIdx.x) & 31;
  const int qh0 = kh * 2;
  const int qh1 = qh0 + 1;

  const uint64_t q_pos = uint64_t(a.start_position) + uint64_t(qi);
  uint64_t lo = (q_pos + 1 > a.window) ? (q_pos + 1 - a.window) : uint64_t(0);
  if (lo < uint64_t(a.kv_begin)) lo = uint64_t(a.kv_begin);
  uint64_t hi = bidir_query_end(bm, q_pos);
  if (hi > uint64_t(a.kv_end)) hi = uint64_t(a.kv_end);

  const uint64_t total = (hi > lo) ? (hi - lo) : uint64_t(0);
  const uint64_t s_chunk = (total + uint64_t(splits) - 1u) / uint64_t(splits);
  const uint64_t s_begin = lo + uint64_t(split) * s_chunk;
  const uint64_t s_end = min(hi, s_begin + s_chunk);

  const size_t part_stride = size_t(Dim + 2);
  if (s_begin >= s_end) {
    if constexpr (SinglePass) {
      float* dst0 = out + (size_t(qi) * QH + qh0) * Dim;
      float* dst1 = dst0 + Dim;
#pragma unroll
      for (int b = 0; b < Blocks; ++b) {
        const int d = (b << 5) + lane;
        dst0[d] = 0.f;
        dst1[d] = 0.f;
      }
    } else if (lane == 0) {
      float* p0 = partials + ((size_t(qi) * QH + qh0) * splits + split) * part_stride;
      float* p1 = partials + ((size_t(qi) * QH + qh1) * splits + split) * part_stride;
      p0[0] = -INFINITY; p0[1] = 0.f;
      p1[0] = -INFINITY; p1[1] = 0.f;
    }
    return;
  }

  float q0[Blocks], q1[Blocks], acc0[Blocks], acc1[Blocks];
  const float* qrow0 = q + (size_t(qi) * QH + qh0) * Dim;
  const float* qrow1 = qrow0 + Dim;
#pragma unroll
  for (int b = 0; b < Blocks; ++b) {
    const int d = (b << 5) + lane;
    q0[b] = qrow0[d];
    q1[b] = qrow1[d];
    acc0[b] = 0.f;
    acc1[b] = 0.f;
  }

  const size_t k_rb = kv_head_row_bytes(KFmt, Dim);
  const size_t v_rb = kv_head_row_bytes(VFmt, Dim);
  const size_t k_tb = size_t(KVH) * k_rb;
  const size_t v_tb = size_t(KVH) * v_rb;
  const unsigned char* hist_k_head = hist_k ? (hist_k + size_t(kh) * k_rb) : nullptr;
  const unsigned char* hist_v_head = hist_v ? (hist_v + size_t(kh) * v_rb) : nullptr;
  const unsigned char* stage_k_head = stage_k ? (stage_k + size_t(kh) * k_rb) : nullptr;
  const unsigned char* stage_v_head = stage_v ? (stage_v + size_t(kh) * v_rb) : nullptr;
  const uint64_t stage_end = uint64_t(a.stage_begin) + uint64_t(a.stage_count);

  float m0 = -INFINITY, l0 = 0.f;
  float m1 = -INFINITY, l1 = 0.f;

  for (uint64_t t = s_begin; t < s_end; ++t) {
    const unsigned char* krow;
    const unsigned char* vrow;
    if (a.stage_count > 0 && t >= uint64_t(a.stage_begin) && t < stage_end) {
      const size_t idx = size_t(t - uint64_t(a.stage_begin));
      krow = stage_k_head + idx * k_tb;
      vrow = stage_v_head + idx * v_tb;
    } else {
      const size_t slot = a.hist_ring ? size_t(t % a.hist_capacity) : size_t(t);
      krow = hist_k_head + slot * k_tb;
      vrow = hist_v_head + slot * v_tb;
    }

    float dot0 = 0.f, dot1 = 0.f;
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
      const float kv = load_local_bidir_elem<KFmt>(krow, (b << 5) + lane);
      dot0 = fmaf(q0[b], kv, dot0);
      dot1 = fmaf(q1[b], kv, dot1);
    }
    dot0 = wave_sum32(dot0);
    dot1 = wave_sum32(dot1);

    const float m0_new = fmaxf(m0, dot0);
    const float a0 = (m0 == -INFINITY) ? 0.f : expf(m0 - m0_new);
    const float p0 = expf(dot0 - m0_new);
    m0 = m0_new;
    l0 = fmaf(l0, a0, p0);

    const float m1_new = fmaxf(m1, dot1);
    const float a1 = (m1 == -INFINITY) ? 0.f : expf(m1 - m1_new);
    const float p1 = expf(dot1 - m1_new);
    m1 = m1_new;
    l1 = fmaf(l1, a1, p1);

#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
      const float vv = load_local_bidir_elem<VFmt>(vrow, (b << 5) + lane);
      acc0[b] = fmaf(acc0[b], a0, p0 * vv);
      acc1[b] = fmaf(acc1[b], a1, p1 * vv);
    }
  }

  if constexpr (SinglePass) {
    float* dst0 = out + (size_t(qi) * QH + qh0) * Dim;
    float* dst1 = dst0 + Dim;
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
      const int d = (b << 5) + lane;
      dst0[d] = (l0 > 0.f) ? __fdiv_rn(acc0[b], l0) : 0.f;
      dst1[d] = (l1 > 0.f) ? __fdiv_rn(acc1[b], l1) : 0.f;
    }
  } else {
    float* dst0 = partials + ((size_t(qi) * QH + qh0) * splits + split) * part_stride;
    float* dst1 = partials + ((size_t(qi) * QH + qh1) * splits + split) * part_stride;
    if (lane == 0) {
      dst0[0] = m0; dst0[1] = l0;
      dst1[0] = m1; dst1[1] = l1;
    }
#pragma unroll
    for (int b = 0; b < Blocks; ++b) {
      const int d = (b << 5) + lane;
      dst0[2 + d] = acc0[b];
      dst1[2 + d] = acc1[b];
    }
  }
}

__global__ __launch_bounds__(256)
void local_bidir_reduce_kernel(const float* __restrict__ partials,
                               float* __restrict__ out,
                               int splits) {
  constexpr int Dim = 256;
  constexpr int QH = 16;
  const int qh = int(blockIdx.x);
  const int qi = int(blockIdx.y);
  const int d = int(threadIdx.x);
  const size_t part_stride = size_t(Dim + 2);
  const float* base = partials + (size_t(qi) * QH + qh) * splits * part_stride;

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const float ms = base[size_t(s) * part_stride];
    if (ms > m_max) m_max = ms;
  }
  float acc = 0.f, l_sum = 0.f;
  if (m_max != -INFINITY) {
    for (int s = 0; s < splits; ++s) {
      const float* ps = base + size_t(s) * part_stride;
      const float ms = ps[0];
      const float ls = ps[1];
      if (ls > 0.f) {
        const float w = expf(ms - m_max);
        l_sum += ls * w;
        acc = fmaf(ps[2 + d], w, acc);
      }
    }
  }
  out[(size_t(qi) * QH + qh) * Dim + d] = (l_sum > 0.f) ? __fdiv_rn(acc, l_sum) : 0.f;
}

template<KvFormat KFmt, KvFormat VFmt>
void launch_local_bidir_typed(const float* q,
                              const unsigned char* hist_k, const unsigned char* hist_v,
                              const unsigned char* stage_k, const unsigned char* stage_v,
                              float* out, float* partials, int splits,
                              const LocalBidirAttention& a, const BidirMaskTable& bm, hipStream_t stream) {
  if (splits == 1) {
    local_bidir_attn_kernel<KFmt, VFmt, true><<<dim3(1, 8, a.N), 32, 0, stream>>>(
        q, hist_k, hist_v, stage_k, stage_v, out, nullptr, a, bm, 1);
    checked();
  } else {
    local_bidir_attn_kernel<KFmt, VFmt, false><<<dim3(splits, 8, a.N), 32, 0, stream>>>(
        q, hist_k, hist_v, stage_k, stage_v, out, partials, a, bm, splits);
    checked();
    local_bidir_reduce_kernel<<<dim3(16, a.N), 256, 0, stream>>>(partials, out, splits);
    checked();
  }
}

template<KvFormat KFmt>
void dispatch_local_bidir_v(const float* q,
                            const unsigned char* hist_k, const unsigned char* hist_v,
                            const unsigned char* stage_k, const unsigned char* stage_v,
                            float* out, float* partials, int splits,
                            const LocalBidirAttention& a, const BidirMaskTable& bm, hipStream_t stream) {
  switch (a.v_fmt) {
    case KvFormat::f16:  launch_local_bidir_typed<KFmt, KvFormat::f16>(q, hist_k, hist_v, stage_k, stage_v, out, partials, splits, a, bm, stream); return;
    case KvFormat::f32:  launch_local_bidir_typed<KFmt, KvFormat::f32>(q, hist_k, hist_v, stage_k, stage_v, out, partials, splits, a, bm, stream); return;
    case KvFormat::q8_0: launch_local_bidir_typed<KFmt, KvFormat::q8_0>(q, hist_k, hist_v, stage_k, stage_v, out, partials, splits, a, bm, stream); return;
    case KvFormat::q4_0: launch_local_bidir_typed<KFmt, KvFormat::q4_0>(q, hist_k, hist_v, stage_k, stage_v, out, partials, splits, a, bm, stream); return;
  }
  require(false);
}

__global__ __launch_bounds__(256)
void kv_commit_staged_kernel(const unsigned char* __restrict__ stage_k,
                             const unsigned char* __restrict__ stage_v,
                             unsigned char* __restrict__ cache_k,
                             unsigned char* __restrict__ cache_v,
                             int kv_heads, size_t k_rb, size_t v_rb,
                             uint32_t src_offset, uint32_t dst_start_pos,
                             uint32_t capacity, bool ring) {
  const uint32_t tok = blockIdx.x;
  const int kh = int(blockIdx.y);
  const uint32_t pos = dst_start_pos + tok;
  const uint32_t slot = ring ? (pos % capacity) : pos;
  const size_t src_idx = size_t(src_offset + tok) * kv_heads + kh;
  const size_t dst_idx = size_t(slot) * kv_heads + kh;
  const unsigned char* sk = stage_k + src_idx * k_rb;
  unsigned char* dk = cache_k + dst_idx * k_rb;
  const unsigned char* sv = stage_v + src_idx * v_rb;
  unsigned char* dv = cache_v + dst_idx * v_rb;
  const size_t k_vec = k_rb >> 4;
  const size_t v_vec = v_rb >> 4;
  if (((reinterpret_cast<uintptr_t>(sk) | reinterpret_cast<uintptr_t>(dk)) & 15) == 0 && (k_rb & 15) == 0) {
    for (size_t i = threadIdx.x; i < k_vec; i += blockDim.x)
      reinterpret_cast<uint4*>(dk)[i] = reinterpret_cast<const uint4*>(sk)[i];
  } else {
    for (size_t i = threadIdx.x; i < k_rb; i += blockDim.x) dk[i] = sk[i];
  }
  if (((reinterpret_cast<uintptr_t>(sv) | reinterpret_cast<uintptr_t>(dv)) & 15) == 0 && (v_rb & 15) == 0) {
    for (size_t i = threadIdx.x; i < v_vec; i += blockDim.x)
      reinterpret_cast<uint4*>(dv)[i] = reinterpret_cast<const uint4*>(sv)[i];
  } else {
    for (size_t i = threadIdx.x; i < v_rb; i += blockDim.x) dv[i] = sv[i];
  }
}
} // namespace
size_t attention_prefill_workspace_bytes(const PrefillAttention&a) {
  validate(a);
  size_t stride=size_t(splits(a))*(a.value_dim+2)*sizeof(float);
  require(size_t(a.query_heads)<=SIZE_MAX/stride/size_t(a.N));
  return size_t(a.N)*a.query_heads*stride;
}
void attention_prefill(const float*q,const __half*k,const __half*v,float*out,void*ws,size_t bytes,const PrefillAttention&a,hipStream_t stream) { attention(q,k,v,out,ws,bytes,a,stream); }
void kv_copy_prefill(const float*k,const float*v,__half*ck,__half*cv,int nh,int kd,int vd,uint32_t start,int n,uint32_t cap,bool ring,hipStream_t stream) { copy(k,v,ck,cv,nh,kd,vd,start,n,cap,ring,stream); }
void attention_prefill(const float*q,const float*k,const float*v,float*out,void*ws,size_t bytes,const PrefillAttention&a,hipStream_t stream) { attention(q,k,v,out,ws,bytes,a,stream); }
void kv_copy_prefill(const float*k,const float*v,float*ck,float*cv,int nh,int kd,int vd,uint32_t start,int n,uint32_t cap,bool ring,hipStream_t stream) { copy(k,v,ck,cv,nh,kd,vd,start,n,cap,ring,stream); }

void attention_prefill_local_bidir(const float* q,
                                   const void* hist_k, const void* hist_v,
                                   const void* stage_k, const void* stage_v,
                                   float* out, void* scratch, size_t scratch_bytes,
                                   const LocalBidirAttention& a,
                                   hipStream_t stream) {
  require(q && out && a.N >= 1 && a.N <= 65535 && a.window == 1024);
  require(uint64_t(a.start_position) + uint64_t(a.N) <= UINT32_MAX);
  require(uint64_t(a.start_position) + uint64_t(a.N) <= a.kv_end);
  const uint64_t first = (uint64_t(a.start_position) + 1 > a.window)
                             ? (uint64_t(a.start_position) + 1 - a.window)
                             : uint64_t(0);
  require(a.kv_begin <= first);
  const BidirMaskTable bm = build_bidir_mask(a);
  const uint64_t stage_begin = uint64_t(a.stage_begin);
  const uint64_t stage_end = stage_begin + uint64_t(a.stage_count);
  require(stage_end <= UINT32_MAX);
  const bool uses_stage = a.stage_count > 0 && first < stage_end && uint64_t(a.kv_end) > stage_begin;
  const bool uses_hist = (a.stage_count == 0) || (first < stage_begin) || (uint64_t(a.kv_end) > stage_end);
  if (uses_stage) {
    require(stage_k && stage_v);
  }
  if (uses_hist) {
    require(hist_k && hist_v && a.hist_capacity > 0);
    const uint64_t hist_end = (a.stage_count > 0 && stage_end >= uint64_t(a.kv_end) && stage_begin <= uint64_t(a.kv_end))
                                  ? stage_begin
                                  : uint64_t(a.kv_end);
    if (a.hist_ring) {
      require(hist_end <= first || a.hist_capacity >= (hist_end - first));
    } else {
      require(a.hist_capacity >= hist_end);
    }
  }

  int chosen_splits = 1;
  if (scratch && scratch_bytes > 0 && (reinterpret_cast<uintptr_t>(scratch) % alignof(float) == 0)) {
    // Only split when query*kv_head parallelism does not already saturate 96 CUs.
    const int target_waves = 2048;
    const int base_waves = a.N * 8;
    if (base_waves < target_waves) {
      int want = std::min(16, (target_waves + base_waves - 1) / base_waves);
      const size_t per_split_bytes = size_t(a.N) * 16 * 258 * sizeof(float);
      while (want > 1 && size_t(want) * per_split_bytes > scratch_bytes) --want;
      chosen_splits = want;
    }
  }

  const auto* hk = static_cast<const unsigned char*>(hist_k);
  const auto* hv = static_cast<const unsigned char*>(hist_v);
  const auto* sk = static_cast<const unsigned char*>(stage_k);
  const auto* sv = static_cast<const unsigned char*>(stage_v);
  auto* partials = (chosen_splits > 1) ? static_cast<float*>(scratch) : nullptr;
  switch (a.k_fmt) {
    case KvFormat::f16:  dispatch_local_bidir_v<KvFormat::f16>(q, hk, hv, sk, sv, out, partials, chosen_splits, a, bm, stream); return;
    case KvFormat::f32:  dispatch_local_bidir_v<KvFormat::f32>(q, hk, hv, sk, sv, out, partials, chosen_splits, a, bm, stream); return;
    case KvFormat::q8_0: dispatch_local_bidir_v<KvFormat::q8_0>(q, hk, hv, sk, sv, out, partials, chosen_splits, a, bm, stream); return;
    case KvFormat::q4_0: dispatch_local_bidir_v<KvFormat::q4_0>(q, hk, hv, sk, sv, out, partials, chosen_splits, a, bm, stream); return;
  }
  require(false);
}

void kv_commit_staged_to_cache(const void* stage_k, const void* stage_v,
                               void* cache_k, void* cache_v,
                               KvFormat k_fmt, KvFormat v_fmt,
                               int kv_heads, int head_dim,
                               uint32_t src_offset, uint32_t dst_start_pos,
                               uint32_t count, uint32_t capacity, bool ring,
                               hipStream_t stream) {
  if (count == 0) return;
  require(stage_k && stage_v && cache_k && cache_v);
  require(kv_heads > 0 && (head_dim == 256 || head_dim == 512) && capacity > 0);
  require(uint64_t(dst_start_pos) + uint64_t(count) <= UINT32_MAX);
  require(ring ? (capacity >= count) : (uint64_t(dst_start_pos) + uint64_t(count) <= capacity));
  const size_t k_rb = kv_head_row_bytes(k_fmt, uint32_t(head_dim));
  const size_t v_rb = kv_head_row_bytes(v_fmt, uint32_t(head_dim));
  kv_commit_staged_kernel<<<dim3(count, kv_heads), 256, 0, stream>>>(
      static_cast<const unsigned char*>(stage_k),
      static_cast<const unsigned char*>(stage_v),
      static_cast<unsigned char*>(cache_k),
      static_cast<unsigned char*>(cache_v),
      kv_heads, k_rb, v_rb, src_offset, dst_start_pos, capacity, ring);
  checked();
}
} // namespace g4::gpu
