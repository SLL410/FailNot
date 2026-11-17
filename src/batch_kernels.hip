#include "g4/batch_kernels.hpp"
#include "g4/fast_linear.hpp"
#include <cmath>
#include <stdexcept>
#include <string>
// Original native implementation derived from this repository's kernels.hip.
// Reduction order, Q4_0 decoding, GELU and NeoX equations are preserved.
namespace g4::gpu {
namespace {
constexpr int T = 256;

void require(bool ok) {
  if (!ok)
    throw std::invalid_argument(
        "g4::gpu: invalid shape, pointer, or parameter");
}
void checked() {
  auto e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("g4::gpu: ") + hipGetErrorString(e));
}
void shape(int r, int c) { require(r > 0 && c > 0); }
__device__ float sum(float x) {
  __shared__ float s[T];
  int t = threadIdx.x;
  s[t] = x;
  __syncthreads();
  for (int n = T / 2; n; n /= 2) {
    if (t < n)
      s[t] += s[t + n];
    __syncthreads();
  }
  return s[0];
}
__device__ float deq(const unsigned char *w, size_t row, int col, int cols) {
  const unsigned char *b = w + (row * (cols / 32) + col / 32) * 18;
  unsigned short bits = unsigned(b[0]) | (unsigned(b[1]) << 8);
  __half_raw raw;
  raw.x = bits;
  __half d = raw;
  int j = col % 32;
  int z = b[2 + j % 16];
  return __half2float(d) * float(((j < 16 ? z : z >> 4) & 15) - 8);
}
__global__ void mv(const void *w, const float *x, float *y, int r, int c,
                   bool quant, const int32_t *ids, int ne, bool px) {
  int row = blockIdx.x, b = blockIdx.y;
  int e = ids ? ids[b] : 0;
  if (ids && (e < 0 || e >= ne)) {
    if (threadIdx.x == 0)
      y[size_t(b) * r + row] = NAN;
    return;
  }
  size_t wr = size_t(e) * r + row;
  const float *xx = x + (ids ? (px ? size_t(b) * c : size_t(b / 8) * c) : size_t(b) * c);
  float v = 0;
  for (int j = threadIdx.x; j < c; j += T)
    v += xx[j] * (quant ? deq((const unsigned char *)w, wr, j, c)
                        : ((const float *)w)[wr * c + j]);
  v = sum(v);
  if (threadIdx.x == 0)
    y[size_t(b) * r + row] = v;
}
// Each physical wave32 owns a row. Two groups of 16 lanes consume adjacent
// quant blocks; each lane reuses one packed byte and scale for both halves.
// Odd block counts (e.g. cols=704) are masked without a partial-wave reduction.
__global__ void mv_wave32(const unsigned char *w, const float *x, float *y,
                          int rows, int cols, const int32_t *ids, int experts,
                          bool per_expert_x) {
  constexpr int rows_per_block = 4;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * rows_per_block + threadIdx.x / 32;
  int batch = blockIdx.y;
  if (row >= rows)
    return;
  int expert = ids ? ids[batch] : 0;
  if (ids && (expert < 0 || expert >= experts)) {
    if (!lane)
      y[size_t(batch) * rows + row] = NAN;
    return;
  }
  const float *xx = x + (ids ? (per_expert_x ? size_t(batch) * cols : size_t(batch / 8) * cols)
                             : size_t(batch) * cols);
  const unsigned char *ww =
      w + (size_t(expert) * rows + row) * (cols / 32) * 18;
  float acc = 0;
  for (int block = lane / 16; block < cols / 32; block += 2) {
    const unsigned char *p = ww + size_t(block) * 18;
    __half_raw raw;
    raw.x = unsigned(p[0]) | (unsigned(p[1]) << 8);
    __half scale = raw;
    float d = __half2float(scale);
    int packed = p[2 + lane % 16];
    int j = block * 32 + lane % 16;
    acc += (d * float((packed & 15) - 8)) * xx[j];
    acc += (d * float((packed >> 4) - 8)) * xx[j + 16];
  }
  for (int delta = 16; delta; delta /= 2)
    acc += __shfl_down(acc, delta, 32);
  if (!lane)
    y[size_t(batch) * rows + row] = acc;
}
__global__ void emb(const unsigned char *w, const uint32_t *ids, float *y,
                    int vocab, int c) {
  size_t j = size_t(blockIdx.x) * T + threadIdx.x;
  int n = blockIdx.y;
  if (j < size_t(c))
    y[size_t(n)*c+j] = ids[n] < uint32_t(vocab) ? deq(w, ids[n], j, c) : NAN;
}
__global__ void rope(const float *x, float *y, int hd, int rd, const uint32_t *positions,
                     double base, const float *factors) {
  int h = blockIdx.x;
  uint32_t p = positions[blockIdx.y];
  x += size_t(blockIdx.y) * gridDim.x * hd;
  y += size_t(blockIdx.y) * gridDim.x * hd;
  for (int j = threadIdx.x; j < hd; j += T) {
    size_t off = size_t(h) * hd;
    if (j < rd / 2) {
      double angle = double(p) * pow(base, -2.0 * j / rd) /
                     (factors ? double(factors[j]) : 1.0);
      float sn = float(sin(angle)), cs = float(cos(angle));
      float a = x[off + j], b = x[off + j + rd / 2];
      y[off + j] = a * cs - b * sn;
      y[off + j + rd / 2] = a * sn + b * cs;
    } else if (j >= rd)
      y[off + j] = x[off + j];
  }
}
// Small expert counts use serial selection to preserve deterministic ordering.
__global__ void routing(const float *x, int n, int32_t *ids, float *w) {
  if (threadIdx.x)
    return;
  x += size_t(blockIdx.x) * n;
  ids += size_t(blockIdx.x) * 8;
  w += size_t(blockIdx.x) * 8;
  for (int i = 0; i < n; ++i)
    if (!isfinite(x[i])) {
      for (int j = 0; j < 8; ++j) {
        ids[j] = -1;
        w[j] = NAN;
      }
      return;
    }
  float v[8];
  int ix[8];
  for (int k = 0; k < 8; k++) {
    float best = -INFINITY;
    int bi = -1;
    for (int i = 0; i < n; i++) {
      bool used = false;
      for (int j = 0; j < k; j++)
        used |= ix[j] == i;
      float a = x[i];
      if (!used && !isnan(a) && (bi < 0 || a > best)) {
        best = a;
        bi = i;
      }
    }
    ix[k] = bi;
    v[k] = best;
    ids[k] = bi;
  }
  float s = 0, mx = v[0];
  for (int k = 0; k < 8; k++) {
    v[k] = isinf(mx) ? (v[k] == mx ? 1.f : 0.f) : expf(v[k] - mx);
    s += v[k];
  }
  for (int k = 0; k < 8; k++)
    w[k] = s ? v[k] / s : NAN;
}
__global__ void reduce_ex(const float *x, const float *w, float *y, int k,
                          int r) {
  x += size_t(blockIdx.y)*k*r;
  w += size_t(blockIdx.y)*k;
  y += size_t(blockIdx.y)*r;
  int i = blockIdx.x * T + threadIdx.x;
  if (i < r) {
    float v = 0;
    for (int j = 0; j < k; j++)
      v += w[j] * x[size_t(j) * r + i];
    y[i] = v;
  }
}
__global__ void scale_expert_rows(const float* x,const float* scales,
                                  const int32_t* ids,float* out,int experts,int hidden) {
  const size_t row=blockIdx.y;
  const size_t i=size_t(blockIdx.x)*T+threadIdx.x;
  if(i<size_t(hidden)) {
    const int expert=ids[row];
    out[row*hidden+i]=expert>=0 && expert<experts ? x[row*hidden+i]*scales[expert] : NAN;
  }
}
template <bool RejectNonfinite>
__global__ void maximum(const float *x, int n, int32_t *idx, float *val,
                        float cap) {
  x += size_t(blockIdx.x)*n;
  idx += blockIdx.x;
  if (val) val += blockIdx.x;
  __shared__ float vs[T];
  __shared__ int is[T];
  __shared__ int invalid[T];
  int t = threadIdx.x, bi = -1;
  float best = -INFINITY;
  int bad = 0;
  for (int i = t; i < n; i += T) {
    float a = x[i];
    if constexpr (RejectNonfinite)
      bad |= !isfinite(a);
    if (isnan(a))
      continue;
    if (cap > 0)
      a = cap * tanhf(a / cap);
    if (bi < 0 || a > best || (a == best && i < bi)) {
      best = a;
      bi = i;
    }
  }
  if constexpr (RejectNonfinite)
    invalid[t] = bad;
  vs[t] = best;
  is[t] = bi;
  __syncthreads();
  for (int s = T / 2; s; s /= 2) {
    if (t < s) {
      if constexpr (RejectNonfinite)
        invalid[t] |= invalid[t + s];
      int j = is[t + s];
      if (j >= 0 && (is[t] < 0 || vs[t + s] > vs[t] ||
                     (vs[t + s] == vs[t] && j < is[t]))) {
        vs[t] = vs[t + s];
        is[t] = j;
      }
    }
    __syncthreads();
  }
  if (!t) {
    if constexpr (RejectNonfinite) {
      if (invalid[0]) {
        *idx = -1;
        if (val)
          *val = NAN;
        return;
      }
    }
    *idx = is[0];
    if (val)
      *val = vs[0];
  }
}

__global__ void gelu_rows(const float *x, float *y, int width) {
  int row = blockIdx.y;
  size_t j = size_t(blockIdx.x)*T + threadIdx.x;
  if (j < size_t(width)) {
    float a = x[size_t(row)*2*width+j];
    y[size_t(row)*width+j] = 0.5f*a*(1+tanhf(0.7978845608028654f*
        (a+0.044715f*a*a*a)))*x[size_t(row)*2*width+width+j];
  }
}
void batch_shape(int n) { require(n > 0 && n <= 512); }
} // namespace
void embedding_batch_q4(const void *w, const uint32_t *ids, float *out,
                        int vocab, int cols, int n, hipStream_t s) {
  batch_shape(n); shape(vocab,cols);
  require(w && ids && out && cols%32==0);
  emb<<<dim3((uint64_t(cols)+T-1)/T,n),T,0,s>>>(
      (const unsigned char*)w,ids,out,vocab,cols); checked();
}
void rope_batch_neox(const float *x,float *out,int n,int heads,int hd,int rd,
                     const uint32_t *pos,double base,const float *f,hipStream_t s) {
  batch_shape(n);
  require(x && out && pos && heads>0 && heads<=65535 && hd>0 && rd>0 &&
          rd<=hd && rd%2==0 && base>0 && std::isfinite(base));
  rope<<<dim3(heads,n),T,0,s>>>(x,out,hd,rd,pos,base,f); checked();
}
void f32_matvec_batch(const float *w,const float *x,float *out,int r,int c,
                      int n,hipStream_t s) {
  batch_shape(n); shape(r,c); require(w && x && out);
  mv<<<dim3(r,n),T,0,s>>>(w,x,out,r,c,false,nullptr,0,false); checked();
}
void top8_batch(const float *x,int e,int32_t *ids,float *w,int n,hipStream_t s) {
  batch_shape(n); require(x && ids && w && e>=8);
  routing<<<n,1,0,s>>>(x,e,ids,w); checked();
}
void expert_batch_q4(const void *w,const float *x,const int32_t *ids,float *out,
                     int e,int r,int c,int n,bool px,hipStream_t s) {
  batch_shape(n); shape(r,c); require(w && x && ids && out && e>0 && c%32==0);
  if(linear_backend()==LinearBackend::packed4){
    fast_q4_matvec_variant(w,x,out,r,c,n*8,ids,e,c,px?1:8,
        c==704?FastQ4Variant::rows4:FastQ4Variant::packed4,s);return;
  }
  if (linear_backend()==LinearBackend::wave32)
    mv_wave32<<<dim3((uint64_t(r)+3)/4,n*8),128,0,s>>>(
        (const unsigned char*)w,x,out,r,c,ids,e,px);
  else
    mv<<<dim3(r,n*8),T,0,s>>>(w,x,out,r,c,true,ids,e,px);
  checked();
}
void gelu_expert(const float *x,float *out,int n,int width,hipStream_t s) {
  batch_shape(n); require(x && out && width>0);
  gelu_rows<<<dim3((uint64_t(width)+T-1)/T,n*8),T,0,s>>>(x,out,width); checked();
}
void scale_gather_batch(const float *w,const float *scales,const int32_t *ids,
                         float *out,int e,int n,hipStream_t s) {
  batch_shape(n); gather_mul(w,scales,ids,out,n*8,e,s);
}
void reduceexpert(const float *x,const float *w,float *out,int n,int h,hipStream_t s) {
  batch_shape(n); require(x && w && out && h>0);
  reduce_ex<<<dim3((uint64_t(h)+T-1)/T,n),T,0,s>>>(x,w,out,8,h); checked();
}
void scale_expert_outputs(const float* x,const float* scales,const int32_t* ids,
                          float* out,int experts,int n,int hidden,hipStream_t s) {
  batch_shape(n);require(x && scales && ids && out && experts>0 && hidden>0);
  scale_expert_rows<<<dim3((uint64_t(hidden)+T-1)/T,n*8),T,0,s>>>(x,scales,ids,out,experts,hidden);
  checked();
}
void argmax_batch_checked(const float *x,int v,int32_t *ids,int n,float *values,
                           float cap,hipStream_t s) {
  batch_shape(n); require(x && ids && v>0 && cap>=0 && std::isfinite(cap));
  maximum<true><<<n,T,0,s>>>(x,v,ids,values,cap); checked();
}
} // namespace g4::gpu
