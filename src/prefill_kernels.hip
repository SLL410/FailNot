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
void validate(const PrefillAttention& a) {
  layout(a.kv_heads,a.key_dim,a.value_dim,a.capacity,a.N);
  require(a.query_heads>0 && a.query_heads<=65535 && a.query_heads%a.kv_heads==0 &&
          a.max_splits>=1 && a.max_splits<=64 && (a.window==0 || a.window==1024));
  require(uint64_t(a.start_position)+a.N<=UINT32_MAX &&
          uint64_t(a.start_position)+a.N==a.kv_end && a.kv_begin<=a.start_position &&
          uint64_t(a.kv_end)-a.kv_begin<=a.capacity);
  uint64_t first=a.window && uint64_t(a.start_position)+1>a.window ? uint64_t(a.start_position)+1-a.window : 0;
  require(a.kv_begin<=first);
  if(a.ring) require(a.window && a.capacity>=std::min<uint64_t>(a.kv_end,uint64_t(a.window)+a.N-1));
  else require(a.capacity>=a.kv_end);
}
int splits(const PrefillAttention& a) { return int(std::min<uint64_t>(a.max_splits,(uint64_t(a.kv_end)-a.kv_begin+255)/256)); }
uint64_t chunk(const PrefillAttention& a) { return (uint64_t(a.kv_end)-a.kv_begin+splits(a)-1)/splits(a); }
template<class Storage>
__global__ void att_partial(const float *q, const Storage *k, const Storage *v,
                            float *scratch, PrefillAttention a, int nc, uint64_t chunk_size) {
  int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x,
      kh = h / (a.query_heads / a.kv_heads);
  q += size_t(blockIdx.z) * a.query_heads * a.key_dim;
  uint64_t query_position = uint64_t(a.start_position) + blockIdx.z;
  uint64_t lo = uint64_t(a.kv_begin) + uint64_t(c) * chunk_size,
           hi = min(uint64_t(a.kv_end), lo + chunk_size);
  uint64_t end = min(hi, uint64_t(query_position) + 1);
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
  int nc=splits(a);
  att_partial<<<dim3(a.query_heads,nc,a.N),T,0,stream>>>(q,k,v,static_cast<float*>(ws),a,nc,chunk(a)); checked();
  att_merge<<<dim3(a.query_heads,a.N),T,0,stream>>>(static_cast<float*>(ws),out,a.value_dim,nc); checked();
}
template<class S> void copy(const float*k,const float*v,S*ck,S*cv,int nh,int kd,int vd,uint32_t start,int n,uint32_t cap,bool ring,hipStream_t stream) {
  layout(nh,kd,vd,cap,n);
  require(k && v && ck && cv && uint64_t(start)+n<=UINT32_MAX && (ring ? cap>=uint32_t(n) : uint64_t(start)+n<=cap));
  size_t count=size_t(nh)*std::max(kd,vd);
  require((count+T-1)/T<=INT32_MAX);
  copykv<<<dim3((count+T-1)/T,n),T,0,stream>>>(k,v,ck,cv,nh,kd,vd,start,cap,ring); checked();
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
} // namespace g4::gpu
