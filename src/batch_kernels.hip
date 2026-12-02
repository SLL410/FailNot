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
// Batched F32 matvec for decode MoE router (M=128, K=2816, B=1..4).
// 128 CTAs x 256 threads (16 waves/SIMD, 1..4 KB LDS, 1 barrier): reads the
// 1.44 MB weight matrix ONCE across all B tokens with coalesced stride-256
// loads and exact binary-tree reduction, preserving 100% bitwise parity with
// mv and fast_q4_down_router (fixes fast_linear_test dag_fusion & B=1==B=4).
template<int Batch>
__global__ __launch_bounds__(256) void router_matvec_batch(
    const float* __restrict__ weights, const float* __restrict__ inputs,
    float* __restrict__ outputs) {
  constexpr int width = 2816, experts = 128;
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const float* __restrict__ w_row = weights + size_t(row) * width;
  float acc[Batch]{};
  auto step4 = [&](int base_j) {
    const float w0 = w_row[base_j];
    const float w1 = w_row[base_j + 256];
    const float w2 = w_row[base_j + 512];
    const float w3 = w_row[base_j + 768];
    #pragma unroll
    for (int b = 0; b < Batch; ++b) {
      const float* __restrict__ xb = inputs + size_t(b) * width;
      acc[b] += xb[base_j] * w0;
      acc[b] += xb[base_j + 256] * w1;
      acc[b] += xb[base_j + 512] * w2;
      acc[b] += xb[base_j + 768] * w3;
    }
  };
  step4(t);
  step4(t + 1024);
  {
    const int base_j = t + 2048;
    const float w0 = w_row[base_j];
    const float w1 = w_row[base_j + 256];
    const float w2 = w_row[base_j + 512];
    #pragma unroll
    for (int b = 0; b < Batch; ++b) {
      const float* __restrict__ xb = inputs + size_t(b) * width;
      acc[b] += xb[base_j] * w0;
      acc[b] += xb[base_j + 256] * w1;
      acc[b] += xb[base_j + 512] * w2;
    }
  }
  __shared__ float s[Batch][256];
  #pragma unroll
  for (int b = 0; b < Batch; ++b) s[b][t] = acc[b];
  __syncthreads();
  if (t < 32) {
    #pragma unroll
    for (int b = 0; b < Batch; ++b) {
      const float a = s[b][t] + s[b][t + 128];
      const float bb = s[b][t + 64] + s[b][t + 192];
      const float c = s[b][t + 32] + s[b][t + 160];
      const float d = s[b][t + 96] + s[b][t + 224];
      float total = (a + bb) + (c + d);
      #pragma unroll
      for (int delta = 16; delta; delta >>= 1)
        total += __shfl_down(total, delta, 32);
      if (!t) outputs[size_t(b) * experts + row] = total;
    }
  }
}

// High-BW 128-bit float4 batched F32 matvec for decode MoE router (M=128, K=2816, B=2..4).
// 128 CTAs x 256 threads (16 waves/SIMD, 128 B LDS, 1 barrier): issues all 3 float4 W loads
// (704 float4s = 2816 floats) up-front to saturate GDDR6 BW while X hits L0/L1.
template<int Batch>
__global__ __launch_bounds__(256) void router_matvec_batch_vec4(
    const float* __restrict__ weights, const float* __restrict__ inputs,
    float* __restrict__ outputs) {
  constexpr int width4 = 704, experts = 128;
  const int row = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const float4* __restrict__ w4 =
      reinterpret_cast<const float4*>(weights) + size_t(row) * width4;
  const float4 w0 = w4[t];
  const float4 w1 = w4[t + 256];
  const float4 w2 = (t < 192) ? w4[t + 512] : make_float4(0.f, 0.f, 0.f, 0.f);
  #if defined(__HIP_DEVICE_COMPILE__)
  __builtin_amdgcn_sched_barrier(0);
  #endif
  float acc[Batch];
  #pragma unroll
  for (int b = 0; b < Batch; ++b) {
    const float4* __restrict__ x4 =
        reinterpret_cast<const float4*>(inputs) + size_t(b) * width4;
    const float4 x0 = x4[t];
    const float4 x1 = x4[t + 256];
    float s0 = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x0.z, w0.z, x0.w * w0.w)));
    float s1 = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, fmaf(x1.z, w1.z, x1.w * w1.w)));
    float s = s0 + s1;
    if (t < 192) {
      const float4 x2 = x4[t + 512];
      s += fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x2.z, w2.z, x2.w * w2.w)));
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) s += __shfl_down(s, delta, 32);
    acc[b] = s;
  }
  __shared__ float ws[Batch][8];
  if (!lane) {
    #pragma unroll
    for (int b = 0; b < Batch; ++b) ws[b][wave] = acc[b];
  }
  __syncthreads();
  if (t < 8) {
    #pragma unroll
    for (int b = 0; b < Batch; ++b) {
      float total = ws[b][t];
      #pragma unroll
      for (int delta = 4; delta; delta >>= 1) total += __shfl_down(total, delta, 32);
      if (!t) outputs[size_t(b) * experts + row] = total;
    }
  }
}

// High-efficiency double-buffered FP32 SGEMM for prefill MoE router (M=128, K=2816, N>=16).
// 32x32 output tile, BK=32 (88 exact K-steps), 256 threads/CTA = 4 K-slices x 2 M-halves.
// Uses only 16 KB LDS (co-resident with 48 KB hipBLASLt CTAs), halves X global reads
// vs 16x32, has 0-way bank-conflict XOR-swizzled LDS stores & ds_load_b128 loads,
// prefetches next-k LDS vectors behind 16 FMAs, and reduces across 4 K-slices with
// all 256 threads active in deterministic FP32 order.
template<bool Vec4>
__global__ __launch_bounds__(256, 2) void router_gemm_32x32_k32(
    const float* __restrict__ weights, const float* __restrict__ inputs,
    float* __restrict__ outputs, int tokens) {
  constexpr int width = 2816, experts = 128, steps = width / 32;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int k_slice = wave >> 1;
  const int m_half = wave & 1;
  const int expert0 = blockIdx.x * 32;
  const int token0 = blockIdx.y * 32;

  const int lrow = tid >> 3;        // 0..31
  const int lcol4 = tid & 7;        // 0..7
  const int lcol = lcol4 * 4;       // 0, 4, ..., 28
  const int swiz = lrow ^ (lcol4 << 2);

  const int e_chunk = m_half * 4 + (lane & 3); // 0..7
  const int t_chunk = lane >> 2;               // 0..7
  const int k_wave = k_slice * 8;
  const int k4_0 = k_slice * 2;
  const int k4_1 = k4_0 + 1;
  const int w_off0 = (e_chunk ^ k4_0) * 4;
  const int x_off0 = (t_chunk ^ k4_0) * 4;
  const int w_off1 = (e_chunk ^ k4_1) * 4;
  const int x_off1 = (t_chunk ^ k4_1) * 4;

  union alignas(16) Shared {
    struct {
      float w[2][32][32];
      float x[2][32][32];
    } pipe;
    float red[4][32][32];
  };
  __shared__ Shared lds;

  auto load4 = [](const float* p) -> float4 {
    if constexpr (Vec4) return *reinterpret_cast<const float4*>(p);
    return make_float4(p[0], p[1], p[2], p[3]);
  };

  const float* w_row = weights + size_t(expert0 + lrow) * width + lcol;
  const bool valid_x = token0 + lrow < tokens;
  const float* x_row = inputs + size_t(valid_x ? (token0 + lrow) : 0) * width + lcol;

  auto store_tile = [&](int buf, float4 wv, float4 xv) {
    lds.pipe.w[buf][lcol + 0][swiz] = wv.x;
    lds.pipe.w[buf][lcol + 1][swiz] = wv.y;
    lds.pipe.w[buf][lcol + 2][swiz] = wv.z;
    lds.pipe.w[buf][lcol + 3][swiz] = wv.w;
    lds.pipe.x[buf][lcol + 0][swiz] = xv.x;
    lds.pipe.x[buf][lcol + 1][swiz] = xv.y;
    lds.pipe.x[buf][lcol + 2][swiz] = xv.z;
    lds.pipe.x[buf][lcol + 3][swiz] = xv.w;
  };

  {
    const float4 wv = load4(w_row);
    const float4 xv = valid_x ? load4(x_row) : make_float4(0.f, 0.f, 0.f, 0.f);
    store_tile(0, wv, xv);
  }
  __syncthreads();

  float acc[4][4]{};
  auto fma_4x4 = [&](float4 wv, float4 xv) {
    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
    acc[2][0] = fmaf(xv.z, wv.x, acc[2][0]); acc[2][1] = fmaf(xv.z, wv.y, acc[2][1]);
    acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.z, wv.w, acc[2][3]);
    acc[3][0] = fmaf(xv.w, wv.x, acc[3][0]); acc[3][1] = fmaf(xv.w, wv.y, acc[3][1]);
    acc[3][2] = fmaf(xv.w, wv.z, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
  };

  for (int step = 0; step < steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    float4 w_next{}, x_next{};
    if (step + 1 < steps) {
      const int k_off = (step + 1) * 32;
      w_next = load4(w_row + k_off);
      x_next = valid_x ? load4(x_row + k_off) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 wv_c = *reinterpret_cast<const float4*>(&lds.pipe.w[cur][k_wave][w_off0]);
    float4 xv_c = *reinterpret_cast<const float4*>(&lds.pipe.x[cur][k_wave][x_off0]);
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      float4 wv_n{}, xv_n{};
      if (kk < 7) {
        const int kn = k_wave + kk + 1;
        const int wo = (kk + 1 < 4) ? w_off0 : w_off1;
        const int xo = (kk + 1 < 4) ? x_off0 : x_off1;
        wv_n = *reinterpret_cast<const float4*>(&lds.pipe.w[cur][kn][wo]);
        xv_n = *reinterpret_cast<const float4*>(&lds.pipe.x[cur][kn][xo]);
      }
      fma_4x4(wv_c, xv_c);
      if (kk < 7) { wv_c = wv_n; xv_c = xv_n; }
    }
    if (step + 1 < steps) {
      store_tile(nxt, w_next, x_next);
      __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    *reinterpret_cast<float4*>(&lds.red[k_slice][t_chunk * 4 + ti][e_chunk * 4]) =
        make_float4(acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
  }
  __syncthreads();

  const int out_tok = tid >> 3;
  const int out_ec = tid & 7;
  if (token0 + out_tok < tokens) {
    float4 sum = *reinterpret_cast<const float4*>(&lds.red[0][out_tok][out_ec * 4]);
    #pragma unroll
    for (int s = 1; s < 4; ++s) {
      const float4 p = *reinterpret_cast<const float4*>(&lds.red[s][out_tok][out_ec * 4]);
      sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
    }
    float* dst = outputs + size_t(token0 + out_tok) * experts + expert0 + out_ec * 4;
    if constexpr (Vec4) *reinterpret_cast<float4*>(dst) = sum;
    else { dst[0] = sum.x; dst[1] = sum.y; dst[2] = sum.z; dst[3] = sum.w; }
  }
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
__global__ void reduce_ex_vec4(const float * __restrict__ x, const float * __restrict__ w,
                               float * __restrict__ y, int r4) {
  const int i = blockIdx.x * T + threadIdx.x;
  if (i >= r4) return;
  const float4 *x4 = reinterpret_cast<const float4 *>(x + size_t(blockIdx.y) * 8 * (r4 * 4));
  const float *ww = w + size_t(blockIdx.y) * 8;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float s = ww[j];
    const float4 a = x4[size_t(j) * r4 + i];
    v.x += s * a.x; v.y += s * a.y; v.z += s * a.z; v.w += s * a.w;
  }
  reinterpret_cast<float4 *>(y + size_t(blockIdx.y) * (r4 * 4))[i] = v;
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
__global__ void scale_expert_rows_vec4(const float* x,const float* __restrict__ scales,
                                       const int32_t* __restrict__ ids,float* out,
                                       int experts,int hidden4) {
  const size_t row=blockIdx.y;
  const size_t i=size_t(blockIdx.x)*T+threadIdx.x;
  if(i>=size_t(hidden4)) return;
  const int expert=ids[row];
  const float s=expert>=0 && expert<experts ? scales[expert] : NAN;
  const float4 a=reinterpret_cast<const float4*>(x+row*size_t(hidden4)*4)[i];
  reinterpret_cast<float4*>(out+row*size_t(hidden4)*4)[i]=
      expert>=0 && expert<experts ? make_float4(a.x*s,a.y*s,a.z*s,a.w*s) : make_float4(NAN,NAN,NAN,NAN);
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
__global__ void gelu_rows_vec4(const float * __restrict__ x, float * __restrict__ y, int width4) {
  const int row = blockIdx.y;
  const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= size_t(width4)) return;
  const size_t width = size_t(width4) * 4;
  const float4 a = reinterpret_cast<const float4 *>(x + size_t(row) * 2 * width)[j];
  const float4 b = reinterpret_cast<const float4 *>(x + size_t(row) * 2 * width + width)[j];
  auto f = [](float v, float u) {
    return 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))) * u;
  };
  reinterpret_cast<float4 *>(y + size_t(row) * width)[j] =
      make_float4(f(a.x, b.x), f(a.y, b.y), f(a.z, b.z), f(a.w, b.w));
}
void batch_shape(int n) { require(n > 0 && n <= 1024); }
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
  if(r==128 && c==2816 && n>=1 && n<=4) {
    const bool vec4=((reinterpret_cast<uintptr_t>(w)|reinterpret_cast<uintptr_t>(x))&15)==0;
    if(n==1 || !vec4) {
      switch(n) {
        case 1: router_matvec_batch<1><<<128,256,0,s>>>(w,x,out); break;
        case 2: router_matvec_batch<2><<<128,256,0,s>>>(w,x,out); break;
        case 3: router_matvec_batch<3><<<128,256,0,s>>>(w,x,out); break;
        case 4: router_matvec_batch<4><<<128,256,0,s>>>(w,x,out); break;
      }
    } else {
      switch(n) {
        case 2: router_matvec_batch_vec4<2><<<128,256,0,s>>>(w,x,out); break;
        case 3: router_matvec_batch_vec4<3><<<128,256,0,s>>>(w,x,out); break;
        case 4: router_matvec_batch_vec4<4><<<128,256,0,s>>>(w,x,out); break;
      }
    }
  } else if(r==128 && c==2816 && n>=16) {
    const bool vec4=((reinterpret_cast<uintptr_t>(w)|reinterpret_cast<uintptr_t>(x)|
                      reinterpret_cast<uintptr_t>(out))&15)==0;
    const dim3 grid(4,(n+31)/32);
    if(vec4) router_gemm_32x32_k32<true><<<grid,256,0,s>>>(w,x,out,n);
    else router_gemm_32x32_k32<false><<<grid,256,0,s>>>(w,x,out,n);
  } else {
    mv<<<dim3(r,n),T,0,s>>>(w,x,out,r,c,false,nullptr,0,false);
  }
  checked();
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
  if((width&3)==0 && ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(out))&15)==0) {
    const int width4=width/4;
    const int threads=width4<T?((width4+31)&~31):T;
    gelu_rows_vec4<<<dim3((uint64_t(width4)+threads-1)/threads,n*8),threads,0,s>>>(x,out,width4);
  } else {
    gelu_rows<<<dim3((uint64_t(width)+T-1)/T,n*8),T,0,s>>>(x,out,width);
  }
  checked();
}
void scale_gather_batch(const float *w,const float *scales,const int32_t *ids,
                         float *out,int e,int n,hipStream_t s) {
  batch_shape(n); gather_mul(w,scales,ids,out,n*8,e,s);
}
void reduceexpert(const float *x,const float *w,float *out,int n,int h,hipStream_t s) {
  batch_shape(n); require(x && w && out && h>0);
  if((h&3)==0 && ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(out))&15)==0) {
    const int h4=h/4;
    reduce_ex_vec4<<<dim3((uint64_t(h4)+T-1)/T,n),T,0,s>>>(x,w,out,h4);
  } else {
    reduce_ex<<<dim3((uint64_t(h)+T-1)/T,n),T,0,s>>>(x,w,out,8,h);
  }
  checked();
}
void scale_expert_outputs(const float* x,const float* scales,const int32_t* ids,
                          float* out,int experts,int n,int hidden,hipStream_t s) {
  batch_shape(n);require(x && scales && ids && out && experts>0 && hidden>0);
  if((hidden&3)==0 && ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(out))&15)==0) {
    const int h4=hidden/4;
    scale_expert_rows_vec4<<<dim3((uint64_t(h4)+T-1)/T,n*8),T,0,s>>>(x,scales,ids,out,experts,h4);
  } else {
    scale_expert_rows<<<dim3((uint64_t(hidden)+T-1)/T,n*8),T,0,s>>>(x,scales,ids,out,experts,hidden);
  }
  checked();
}
void argmax_batch_checked(const float *x,int v,int32_t *ids,int n,float *values,
                           float cap,hipStream_t s) {
  batch_shape(n); require(x && ids && v>0 && cap>=0 && std::isfinite(cap));
  maximum<true><<<n,T,0,s>>>(x,v,ids,values,cap); checked();
}

namespace {
__device__ __forceinline__ float q4_0_dot_wave32(const unsigned char* __restrict__ rp,
                                                 const float* __restrict__ xp,
                                                 int n_blocks, int lane) {
  float sum = 0.0f;
  for (int b = lane; b < n_blocks; b += 32) {
    const unsigned char* bp = rp + size_t(b) * 18u;
    uint16_t sb = 0;
    __builtin_memcpy(&sb, bp, 2);
    const float d = __half2float(__ushort_as_half(sb));
    const float* xb = xp + size_t(b) * 32u;
    float bsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint8_t q = bp[2 + j];
      const float lo = float(int(q & 0x0Fu) - 8);
      const float hi = float(int(q >> 4) - 8);
      bsum = fmaf(lo, xb[j], bsum);
      bsum = fmaf(hi, xb[j + 16], bsum);
    }
    sum = fmaf(bsum, d, sum);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
  return sum;
}

__global__ __launch_bounds__(128)
void expert_indexed_gate_up_gelu_kernel(const unsigned char* __restrict__ w_slots,
                                        const void* const* __restrict__ weight_ptrs,
                                        const float* __restrict__ x,
                                        const int32_t* __restrict__ hot_tok_ids,
                                        const int32_t* __restrict__ hot_slot_ids,
                                        float* __restrict__ out_act,
                                        int num_hot, int num_slots,
                                        int inter_dim, int hidden_dim) {
  const int m = int(blockIdx.y);
  const int wave = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int r = int(blockIdx.x) * 4 + wave;
  if (m >= num_hot || r >= inter_dim) return;
  const int slot = hot_slot_ids[m];
  if (slot < 0 || slot >= num_slots) return;
  const int tok = hot_tok_ids[m];
  const int n_blocks = hidden_dim / 32;
  const size_t row_bytes = size_t(n_blocks) * 18u;
  const size_t exp_bytes = size_t(2 * inter_dim) * row_bytes;
  const unsigned char* exp_base = weight_ptrs
      ? static_cast<const unsigned char*>(weight_ptrs[slot])
      : (w_slots + size_t(slot) * exp_bytes);
  if (!exp_base) return;
  const float* xp = x + size_t(tok) * hidden_dim;
  const float g = q4_0_dot_wave32(exp_base + size_t(r) * row_bytes, xp, n_blocks, lane);
  const float u = q4_0_dot_wave32(exp_base + size_t(r + inter_dim) * row_bytes, xp, n_blocks, lane);
  if (lane == 0) {
    const float act = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    out_act[size_t(m) * inter_dim + r] = act;
  }
}

__global__ __launch_bounds__(128)
void expert_indexed_down_kernel(const unsigned char* __restrict__ w_slots,
                                const void* const* __restrict__ weight_ptrs,
                                const float* __restrict__ act,
                                const int32_t* __restrict__ hot_slot_ids,
                                const int32_t* __restrict__ hot_out_slots,
                                float* __restrict__ exdown,
                                int num_hot, int num_slots,
                                int hidden_dim, int inter_dim) {
  const int m = int(blockIdx.y);
  const int wave = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int r = int(blockIdx.x) * 4 + wave;
  if (m >= num_hot || r >= hidden_dim) return;
  const int slot = hot_slot_ids[m];
  if (slot < 0 || slot >= num_slots) return;
  const int out_slot = hot_out_slots[m];
  const int n_blocks = inter_dim / 32;
  const size_t row_bytes = size_t(n_blocks) * 18u;
  const size_t exp_bytes = size_t(hidden_dim) * row_bytes;
  const unsigned char* exp_base = weight_ptrs
      ? static_cast<const unsigned char*>(weight_ptrs[slot])
      : (w_slots + size_t(slot) * exp_bytes);
  if (!exp_base) return;
  const unsigned char* rp = exp_base + size_t(r) * row_bytes;
  const float val = q4_0_dot_wave32(rp, act + size_t(m) * inter_dim, n_blocks, lane);
  if (lane == 0) exdown[size_t(out_slot) * hidden_dim + r] = val;
}

__global__ __launch_bounds__(256)
void scatter_rows_f32_kernel(const float* __restrict__ src,
                             const int32_t* __restrict__ dst_slots,
                             float* __restrict__ dst,
                             int count, int cols4) {
  const int m = int(blockIdx.y);
  if (m >= count) return;
  const int dst_slot = dst_slots[m];
  const float4* sp = reinterpret_cast<const float4*>(src + size_t(m) * cols4 * 4);
  float4* dp = reinterpret_cast<float4*>(dst + size_t(dst_slot) * cols4 * 4);
  for (int i = int(blockIdx.x) * 256 + int(threadIdx.x); i < cols4; i += int(gridDim.x) * 256) {
    dp[i] = sp[i];
  }
}
} // namespace

void expert_q4_indexed_gate_up_gelu(const void *w_slots, const float *x,
                                    const int32_t *hot_tok_ids, const int32_t *hot_slot_ids,
                                    float *out_act, int num_hot, int num_slots,
                                    int inter_dim, int hidden_dim, hipStream_t s,
                                    const void *const *weight_ptrs) {
  if (num_hot <= 0) return;
  require((w_slots || weight_ptrs) && x && hot_tok_ids && hot_slot_ids && out_act && num_slots > 0 &&
          inter_dim > 0 && hidden_dim > 0 && (hidden_dim % 32) == 0);
  expert_indexed_gate_up_gelu_kernel<<<dim3((inter_dim + 3) / 4, num_hot), 128, 0, s>>>(
      static_cast<const unsigned char*>(w_slots), weight_ptrs, x, hot_tok_ids, hot_slot_ids, out_act,
      num_hot, num_slots, inter_dim, hidden_dim);
  checked();
}

void expert_q4_indexed_down(const void *w_slots, const float *act,
                            const int32_t *hot_slot_ids, const int32_t *hot_out_slots,
                            float *exdown, int num_hot, int num_slots,
                            int hidden_dim, int inter_dim, hipStream_t s,
                            const void *const *weight_ptrs) {
  if (num_hot <= 0) return;
  require((w_slots || weight_ptrs) && act && hot_slot_ids && hot_out_slots && exdown && num_slots > 0 &&
          hidden_dim > 0 && inter_dim > 0 && (inter_dim % 32) == 0);
  expert_indexed_down_kernel<<<dim3((hidden_dim + 3) / 4, num_hot), 128, 0, s>>>(
      static_cast<const unsigned char*>(w_slots), weight_ptrs, act, hot_slot_ids, hot_out_slots, exdown,
      num_hot, num_slots, hidden_dim, inter_dim);
  checked();
}

void scatter_rows_f32(const float *src, const int32_t *dst_slots, float *dst,
                      int count, int cols, hipStream_t s) {
  if (count <= 0) return;
  require(src && dst_slots && dst && cols > 0 && (cols % 4) == 0);
  const int cols4 = cols / 4;
  scatter_rows_f32_kernel<<<dim3((cols4 + 255) / 256, count), 256, 0, s>>>(
      src, dst_slots, dst, count, cols4);
  checked();
}
} // namespace g4::gpu
