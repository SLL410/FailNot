#include "g4/kernels.hpp"
#include "g4/fast_linear.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace g4::gpu {
namespace {
constexpr int T = 256;
std::atomic<LinearBackend> backend{LinearBackend::reference};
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
  const float *xx = x + (ids ? (px ? size_t(b) * c : 0) : size_t(b) * c);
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
  const float *xx = x + (ids ? (per_expert_x ? size_t(batch) * cols : 0)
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
__global__ void emb(const unsigned char *w, float *y, int c, uint32_t token) {
  size_t j = size_t(blockIdx.x) * T + threadIdx.x;
  if (j < size_t(c))
    y[j] = deq(w, token, j, c);
}
__global__ void norm(const float *x, const float *w, float *y, int c,
                     float eps) {
  size_t b = size_t(blockIdx.x) * c;
  float v = 0;
  for (int j = threadIdx.x; j < c; j += T)
    v += x[b + j] * x[b + j];
  float inv = rsqrtf(sum(v) / c + eps);
  for (int j = threadIdx.x; j < c; j += T)
    y[b + j] = x[b + j] * inv * (w ? w[j] : 1.f);
}
__global__ void elt(const float *x, const float *y, float *z, size_t n, float f,
                    int op) {
  size_t i = size_t(blockIdx.x) * T + threadIdx.x;
  if (i < n) {
    float a = x[i];
    z[i] = op == 0   ? a * f
           : op == 1 ? a + y[i]
           : op == 2 ? a * y[i]
                     : 0.5f * a *
                           (1 + tanhf(0.7978845608028654f *
                                      (a + 0.044715f * a * a * a))) *
                           y[i];
  }
}
__global__ void scale_ptr(const float *x, const float *factor, float *out,
                          size_t n) {
  size_t i = size_t(blockIdx.x) * T + threadIdx.x;
  if (i < n)
    out[i] = x[i] * factor[0];
}
__global__ void gather_scale(const float *x, const float *scales,
                             const int32_t *ids, float *out, int n, int count) {
  size_t i = size_t(blockIdx.x) * T + threadIdx.x;
  if (i < size_t(n)) {
    int id = ids[i];
    out[i] = id >= 0 && id < count ? x[i] * scales[id] : NAN;
  }
}
__global__ void rope(const float *x, float *y, int hd, int rd, uint32_t p,
                     double base, const float *factors) {
  int h = blockIdx.x;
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
  int i = blockIdx.x * T + threadIdx.x;
  if (i < r) {
    float v = 0;
    for (int j = 0; j < k; j++)
      v += w[j] * x[size_t(j) * r + i];
    y[i] = v;
  }
}
template <bool RejectNonfinite>
__global__ void maximum(const float *x, int n, int32_t *idx, float *val,
                        float cap) {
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
void validate(const Attention &a) {
  require(a.query_heads > 0 && a.kv_heads > 0 &&
          a.query_heads % a.kv_heads == 0 &&
          (a.key_dim == 256 || a.key_dim == 512) &&
          (a.value_dim == 256 || a.value_dim == 512) && a.capacity > 0 &&
          a.kv_begin <= a.kv_end &&
          uint64_t(a.kv_end) - a.kv_begin <= a.capacity && a.chunk_size > 0);
  // Bound all byte offsets for either storage type before launching kernels.
  require(size_t(a.capacity) <= SIZE_MAX / sizeof(float) / size_t(a.kv_heads) /
                                   size_t(std::max(a.key_dim, a.value_dim)));
  require(size_t(a.query_heads) <= SIZE_MAX / sizeof(float) /
                                      size_t(std::max(a.key_dim, a.value_dim)));
  if (!a.ring)
    require(a.kv_end <= a.capacity);
}
size_t chunks(const Attention &a) {
  return std::max<size_t>(
      1, (uint64_t(a.kv_end) - a.kv_begin + a.chunk_size - 1) / a.chunk_size);
}
template<class Storage>
__global__ void att_partial(const float *q, const Storage *k, const Storage *v,
                            float *scratch, Attention a, int nc) {
  if(a.device_position) {
    a.query_position=*a.device_position;
    a.kv_end=a.query_position+1;
    a.kv_begin=a.ring && a.kv_end>a.capacity?a.kv_end-a.capacity:0;
  }
  int h = blockIdx.x, c = blockIdx.y, t = threadIdx.x,
      kh = h / (a.query_heads / a.kv_heads);
  uint64_t lo = uint64_t(a.kv_begin) + uint64_t(c) * a.chunk_size,
           hi = min(uint64_t(a.kv_end), lo + a.chunk_size);
  uint64_t end = min(hi, uint64_t(a.query_position) + 1);
  if (a.window)
    lo = max(lo, uint64_t(a.query_position) + 1 > a.window
                     ? uint64_t(a.query_position) + 1 - a.window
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
  size_t off = (size_t(h) * nc + c) * (a.value_dim + 2);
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
  int h = blockIdx.x;
  for (int d = threadIdx.x; d < vd; d += T) {
    float m = -INFINITY;
    for (int c = 0; c < nc; c++)
      m = fmaxf(m, s[(size_t(h) * nc + c) * (vd + 2)]);
    float num = 0, den = 0;
    if (m != -INFINITY)
      for (int c = 0; c < nc; c++) {
        size_t b = (size_t(h) * nc + c) * (vd + 2);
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
                       int nh, int kd, int vd, uint32_t slot) {
  size_t i = size_t(blockIdx.x) * T + threadIdx.x;
  if (i < size_t(nh) * kd)
    ck[size_t(slot) * nh * kd + i] = Storage(k[i]);
  if (i < size_t(nh) * vd)
    cv[size_t(slot) * nh * vd + i] = Storage(v[i]);
}
template<class Storage>
__global__ void copykv_dynamic_kernel(const float* k,const float* v,Storage* ck,Storage* cv,
                                      int width,const uint32_t* position,uint32_t capacity,bool ring) {
  const uint32_t p=*position;
  if(p>=capacity && !ring)return;
  const size_t slot=ring?p%capacity:p;
  const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<size_t(width)){ck[slot*width+i]=Storage(k[i]);cv[slot*width+i]=Storage(v[i]);}
}
void element(const float *x, const float *y, float *z, size_t n, float f,
             int op, hipStream_t s) {
  require(x && z && n > 0 && n <= size_t(INT32_MAX) * T && (op == 0 || y));
  elt<<<(n + T - 1) / T, T, 0, s>>>(x, y, z, n, f, op);
  checked();
}
} // namespace
void set_linear_backend(LinearBackend choice) {
  require(choice == LinearBackend::reference ||
          choice == LinearBackend::wave32 || choice == LinearBackend::packed4);
  if (choice != LinearBackend::reference) {
    int device = 0;
    hipError_t status = hipGetDevice(&device);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    hipDeviceProp_t props{};
    status = hipGetDeviceProperties(&props, device);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    require(props.warpSize == 32);
  }
  backend.store(choice, std::memory_order_relaxed);
}
LinearBackend linear_backend() noexcept {
  return backend.load(std::memory_order_relaxed);
}
const char *linear_backend_name() noexcept {
  return linear_backend() == LinearBackend::packed4 ? "packed4" : linear_backend() == LinearBackend::reference ? "reference" : "wave32";
}
void q4_matvec_batch(const void *w, const float *x, float *y, int r, int c,
                     int b, hipStream_t s) {
  shape(r, c);
  require(w && x && y && c % 32 == 0 && b > 0 && b <= 65535);
  if(linear_backend()==LinearBackend::packed4){
    fast_q4_matvec(w,x,y,r,c,b,nullptr,1,c,1,s);return;
  }
  if (linear_backend() == LinearBackend::wave32)
    mv_wave32<<<dim3((uint64_t(r) + 3) / 4, b), 128, 0, s>>>(
        (const unsigned char *)w, x, y, r, c, nullptr, 0, false);
  else
    mv<<<dim3(r, b), T, 0, s>>>(w, x, y, r, c, true, nullptr, 0, false);
  checked();
}
void q4_matvec(const void *w, const float *x, float *y, int r, int c,
               hipStream_t s) {
  q4_matvec_batch(w, x, y, r, c, 1, s);
}
void f32_matvec(const float *w, const float *x, float *y, int r, int c,
                hipStream_t s) {
  shape(r, c);
  require(w && x && y);
  mv<<<r, T, 0, s>>>(w, x, y, r, c, false, nullptr, 0, false);
  checked();
}
void embedding_q4(const void *w, float *y, int vocab, int c, uint32_t token,
                  hipStream_t s) {
  shape(vocab, c);
  require(w && y && c % 32 == 0 && token < uint32_t(vocab));
  emb<<<(uint64_t(c) + T - 1) / T, T, 0, s>>>((const unsigned char *)w, y, c,
                                              token);
  checked();
}
void rms_norm(const float *x, const float *w, float *y, int r, int c, float eps,
              hipStream_t s) {
  shape(r, c);
  require(x && y && eps > 0 && std::isfinite(eps));
  norm<<<r, T, 0, s>>>(x, w, y, c, eps);
  checked();
}
void scale(const float *x, float f, float *y, size_t n, hipStream_t s) {
  require(std::isfinite(f));
  element(x, nullptr, y, n, f, 0, s);
}
void scale_device(const float *x, const float *factor, float *out, size_t n,
                  hipStream_t stream) {
  require(x && factor && out && n > 0 && n <= size_t(INT32_MAX) * T);
  scale_ptr<<<(n + T - 1) / T, T, 0, stream>>>(x, factor, out, n);
  checked();
}
void gather_mul(const float *x, const float *scales, const int32_t *ids,
                float *out, int n, int scale_count, hipStream_t stream) {
  require(x && scales && ids && out && n > 0 && scale_count > 0);
  gather_scale<<<(size_t(n) + T - 1) / T, T, 0, stream>>>(x, scales, ids, out,
                                                          n, scale_count);
  checked();
}
void add(const float *x, const float *z, float *y, size_t n, hipStream_t s) {
  element(x, z, y, n, 0, 1, s);
}
void mul(const float *x, const float *z, float *y, size_t n, hipStream_t s) {
  element(x, z, y, n, 0, 2, s);
}
void gelu_gate(const float *x, const float *z, float *y, size_t n,
               hipStream_t s) {
  element(x, z, y, n, 0, 3, s);
}
void rope_neox(const float *x, float *y, int h, int hd, int rd, uint32_t p,
               double b, const float *f, hipStream_t s) {
  require(x && y && h > 0 && hd > 0 && rd > 0 && rd <= hd && rd % 2 == 0 &&
          b > 0 && std::isfinite(b));
  rope<<<h, T, 0, s>>>(x, y, hd, rd, p, b, f);
  checked();
}
void top8(const float *x, int n, int32_t *ids, float *w, hipStream_t s) {
  require(x && ids && w && n >= 8);
  routing<<<1, 1, 0, s>>>(x, n, ids, w);
  checked();
}
void expert_q4(const void *w, const float *x, const int32_t *ids, float *y,
               int ne, int k, int r, int c, bool px, hipStream_t s) {
  shape(r, c);
  require(w && x && ids && y && ne > 0 && k > 0 && k <= 65535 && c % 32 == 0);
  if(linear_backend()==LinearBackend::packed4){
    fast_q4_matvec_variant(w,x,y,r,c,k,ids,ne,px?c:0,1,
        c==704?FastQ4Variant::rows4:FastQ4Variant::packed4,s);return;
  }
  if (linear_backend() == LinearBackend::wave32)
    mv_wave32<<<dim3((uint64_t(r) + 3) / 4, k), 128, 0, s>>>(
        (const unsigned char *)w, x, y, r, c, ids, ne, px);
  else
    mv<<<dim3(r, k), T, 0, s>>>(w, x, y, r, c, true, ids, ne, px);
  checked();
}
void expert_reduce(const float *x, const float *w, float *y, int k, int r,
                   hipStream_t s) {
  require(x && w && y && k > 0 && r > 0);
  reduce_ex<<<(uint64_t(r) + T - 1) / T, T, 0, s>>>(x, w, y, k, r);
  checked();
}
void argmax(const float *x, int n, int32_t *i, float *v, float cap,
            hipStream_t s) {
  require(x && i && n > 0 && cap >= 0 && std::isfinite(cap));
  maximum<false><<<1, T, 0, s>>>(x, n, i, v, cap);
  checked();
}
void argmax_checked(const float *x, int n, int32_t *i, float *v, float cap,
                    hipStream_t s) {
  require(x && i && n > 0 && cap >= 0 && std::isfinite(cap));
  maximum<true><<<1, T, 0, s>>>(x, n, i, v, cap);
  checked();
}
size_t attention_workspace_bytes(const Attention &a) {
  validate(a);
  size_t nc = chunks(a);
  require(nc <= 65535);
  size_t stride = size_t(a.value_dim + 2) * sizeof(float);
  require(size_t(a.query_heads) <= SIZE_MAX / nc / stride);
  return size_t(a.query_heads) * nc * stride;
}
void attention_decode(const float *q, const __half *k, const __half *v,
                      float *y, void *ws, size_t bytes, const Attention &a,
                      hipStream_t s) {
  size_t need = attention_workspace_bytes(a);
  require(q && k && v && y && ws && bytes >= need &&
          reinterpret_cast<uintptr_t>(ws) % alignof(float) == 0);
  int nc = chunks(a);
  att_partial<<<dim3(a.query_heads, nc), T, 0, s>>>(q, k, v, (float *)ws, a,
                                                    nc);
  checked();
  att_merge<<<a.query_heads, T, 0, s>>>((float *)ws, y, a.value_dim, nc);
  checked();
}
void kv_copy(const float *k, const float *v, __half *ck, __half *cv, int nh,
             int kd, int vd, uint32_t p, uint32_t cap, bool ring,
             hipStream_t s) {
  require(k && v && ck && cv && nh > 0 && kd > 0 && vd > 0 && cap > 0 &&
          (ring || p < cap));
  require(size_t(cap) <= SIZE_MAX / sizeof(float) / size_t(nh) /
                            size_t(std::max(kd, vd)));
  size_t n = size_t(nh) * std::max(kd, vd);
  require(n <= size_t(INT32_MAX) * T);
  copykv<<<(n + T - 1) / T, T, 0, s>>>(k, v, ck, cv, nh, kd, vd,
                                       ring ? p % cap : p);
  checked();
}
void attention_decode(const float *q, const float *k, const float *v,
                      float *y, void *ws, size_t bytes, const Attention &a,
                      hipStream_t s) {
  size_t need = attention_workspace_bytes(a);
  require(q && k && v && y && ws && bytes >= need &&
          reinterpret_cast<uintptr_t>(ws) % alignof(float) == 0);
  int nc = chunks(a);
  att_partial<<<dim3(a.query_heads, nc), T, 0, s>>>(q, k, v, (float *)ws, a,
                                                    nc);
  checked();
  att_merge<<<a.query_heads, T, 0, s>>>((float *)ws, y, a.value_dim, nc);
  checked();
}
void kv_copy(const float *k, const float *v, float *ck, float *cv, int nh,
             int kd, int vd, uint32_t p, uint32_t cap, bool ring,
             hipStream_t s) {
  require(k && v && ck && cv && nh > 0 && kd > 0 && vd > 0 && cap > 0 &&
          (ring || p < cap));
  require(size_t(cap) <= SIZE_MAX / sizeof(float) / size_t(nh) /
                            size_t(std::max(kd, vd)));
  size_t n = size_t(nh) * std::max(kd, vd);
  require(n <= size_t(INT32_MAX) * T);
  copykv<<<(n + T - 1) / T, T, 0, s>>>(k, v, ck, cv, nh, kd, vd,
                                       ring ? p % cap : p);
  checked();
}
void kv_copy_dynamic(const float* k,const float* v,void* ck,void* cv,int heads,int dim,
                     const uint32_t* position,uint32_t capacity,bool ring,bool fp32,hipStream_t stream) {
  require(k && v && ck && cv && position && heads>0 && dim>0 && capacity>0);
  if(fp32)copykv_dynamic_kernel<<<(heads*dim+255)/256,256,0,stream>>>(k,v,(float*)ck,(float*)cv,heads*dim,position,capacity,ring);
  else copykv_dynamic_kernel<<<(heads*dim+255)/256,256,0,stream>>>(k,v,(__half*)ck,(__half*)cv,heads*dim,position,capacity,ring);
  checked();
}
} // namespace g4::gpu
