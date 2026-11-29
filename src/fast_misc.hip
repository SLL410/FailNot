#include "g4/fast_misc.hpp"
#include <cmath>
#include <climits>
#include <stdexcept>
#include <string>

// Original native implementation. Semantic reference: routing/maximum/norm in
// src/kernels.hip SHA256 b3e7c7cdcffc1e7a07700eee8b8fbbebded9373a8c3a3ea57f3b092aef07fd7c
// and src/batch_kernels.hip SHA256 62236a59bc159cad9a21a1bb1e7dc6111428d4c74b5139fbe6cab5b97feb7fc7.
// Revision 1 synthetic GPU results: reports/sprint-fast-misc.txt (Main's run).
// Revision 2 ordered H2816 normalization/router/residual fusion gates NOT_RUN.
// Revision 2 norm reference src/kernels.hip SHA256
// a033d0778c3771f6ce807cff5577c805e2b6151446aa3962b5619b9b20e7cd6c.
// Revision 3 norm/fusion/RoPE parity: reports/sprint-fast-misc-v3.txt (Main).
// Revision 3 timings overlapped model execution and are invalid.
// Revision 4 triple H2816 norm: independently gated before integration.
// Revision 10 opt-in routing sorts retain original normalization order; current
// route128 dispatch remains unchanged. Same-build interleaved tests compare both
// candidates against it before Main decides whether to integrate.
namespace g4::gpu {
namespace {
constexpr int threads = 256;
constexpr int chunk = 2048;
struct Partial { float value; int32_t id; int bad; };

void require(bool condition) {
  if (!condition) throw std::invalid_argument("g4::gpu::fast_misc: invalid argument");
}
void checked() {
  auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("g4::gpu::fast_misc: ") + hipGetErrorString(status));
}
void selection_shape(int vocab, int batch) {
  require(vocab > 0 && vocab <= 262144 && batch > 0 && batch <= 512);
}
__device__ bool better(float a, int ai, float b, int bi) {
  return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
}
// Logical wave32 partitions also work on wave64; no cross-partition votes.
__device__ Partial wave_max(Partial p) {
  for (int delta = 16; delta; delta /= 2) {
    float value = __shfl_down(p.value, delta, 32);
    int id = __shfl_down(p.id, delta, 32);
    p.bad |= __shfl_down(p.bad, delta, 32);
    if (better(value, id, p.value, p.id)) { p.value = value; p.id = id; }
  }
  return p;
}
__device__ float wave_sum(float value) {
  for (int delta = 16; delta; delta /= 2)
    value += __shfl_down(value, delta, 32);
  return value;
}
__global__ void route128(const float* x, int32_t* ids, float* weights, int batch) {
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  // Keep every physical wave active through shuffles, including tail rows.
  bool active = row < batch;
  float values[4];
  int bad = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = active ? x[size_t(row) * 128 + j * 32 + lane] : 0.f;
    bad |= !isfinite(values[j]);
  }
  Partial finite = wave_max({0.f, lane, bad});
  bad = __shfl(finite.bad, 0, 32);
  if (bad) {
    if (active && lane < 8) {
      ids[size_t(row) * 8 + lane] = -1;
      weights[size_t(row) * 8 + lane] = NAN;
    }
    return;
  }
  float selected = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    Partial p{-INFINITY, -1, 0};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      int id = j * 32 + lane;
      if (values[j] != -INFINITY && better(values[j], id, p.value, p.id))
        p = {values[j], id, 0};
    }
    p = wave_max(p);
    int winner = __shfl(p.id, 0, 32);
    float winner_value = __shfl(p.value, 0, 32);
    if (lane == k) selected = winner_value;
    if (!lane) {
      if (active) ids[size_t(row) * 8 + k] = winner;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
      if (j * 32 + lane == winner) values[j] = -INFINITY;
  }
  float maximum = __shfl(selected, 0, 32);
  // Eight selected lanes evaluate the same scalar expf concurrently. Every lane
  // participates in the following shuffles, including inactive tail rows.
  float exponential = lane < 8 ? expf(selected - maximum) : 0.f;
  float total = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    float term = __shfl(exponential, k, 32);
    // Keep the exact original left-to-right FP32 denominator summation.
    if (!lane) total += term;
  }
  total = __shfl(total, 0, 32);
  if (active && lane < 8)
    weights[size_t(row) * 8 + lane] = total ? exponential / total : NAN;
}

__device__ void route_compare(float& value, int& id, float other, int oid,
                               bool keep_best) {
  bool other_better = other > value || (other == value && oid < id);
  if (other_better == keep_best) { value = other; id = oid; }
}
__device__ void route_wave_sort(float& value, int& id, int lane) {
  #pragma unroll
  for (int width = 2; width <= 32; width *= 2) {
    #pragma unroll
    for (int stride = width / 2; stride; stride /= 2) {
      float other = __shfl_xor(value, stride, 32);
      int oid = __shfl_xor(id, stride, 32);
      bool keep_best = ((lane & stride) == 0) == ((lane & width) == 0);
      route_compare(value, id, other, oid, keep_best);
    }
  }
}
template<bool Hierarchical>
__global__ __launch_bounds__(128) void route_sort128(
    const float* __restrict__ x, int32_t* __restrict__ ids,
    float* __restrict__ weights) {
  __shared__ float values[128];
  __shared__ int indices[128], invalid[4];
  const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
  const size_t row = blockIdx.x;
  float value = x[row * 128 + t];
  int id = t;
  const int bad = __any(!isfinite(value));
  if (!lane) invalid[wave] = bad;
  if constexpr (Hierarchical) {
    // Single-barrier hierarchical merge: sort each wave while publishing its
    // finite flag, write odd waves reversed so pairs form 16-element bitonic
    // sequences, then run only the 9-stage bitonic merge (vs 15-stage full sort).
    route_wave_sort(value, id, lane);
    if (lane < 8) {
      const int dst = wave * 8 + ((wave & 1) ? (7 - lane) : lane);
      values[dst] = value;
      indices[dst] = id;
    }
    __syncthreads();
    if (wave) return;
    if (invalid[0] | invalid[1] | invalid[2] | invalid[3]) {
      if (lane < 8) { ids[row * 8 + lane] = -1; weights[row * 8 + lane] = NAN; }
      return;
    }
    value = values[lane];
    id = indices[lane];
    // Merge 0..15 descending and 16..31 ascending (width=16, 4 stages).
    #pragma unroll
    for (int stride = 8; stride; stride >>= 1) {
      const float other = __shfl_xor(value, stride, 32);
      const int oid = __shfl_xor(id, stride, 32);
      const bool keep_best = ((lane & stride) == 0) == ((lane & 16) == 0);
      route_compare(value, id, other, oid, keep_best);
    }
    // Merge bitonic 0..31 descending (width=32, 5 stages).
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1) {
      const float other = __shfl_xor(value, stride, 32);
      const int oid = __shfl_xor(id, stride, 32);
      const bool keep_best = (lane & stride) == 0;
      route_compare(value, id, other, oid, keep_best);
    }
  } else {
    __syncthreads();
    if (invalid[0] | invalid[1] | invalid[2] | invalid[3]) {
      if (t < 8) { ids[row * 8 + t] = -1; weights[row * 8 + t] = NAN; }
      return;
    }
    #pragma unroll
    for (int width = 2; width <= 128; width *= 2) {
      #pragma unroll
      for (int stride = width / 2; stride; stride /= 2) {
        float other;
        int oid;
        if (stride >= 32) {
          values[t] = value; indices[t] = id;
          __syncthreads();
          other = values[t ^ stride]; oid = indices[t ^ stride];
          __syncthreads();
        } else {
          other = __shfl_xor(value, stride, 32);
          oid = __shfl_xor(id, stride, 32);
        }
        bool keep_best = ((t & stride) == 0) == ((t & width) == 0);
        route_compare(value, id, other, oid, keep_best);
      }
    }
    if (wave) return;
  }
  // Only wave0 remains, holding the exact top8 in descending/lower-ID order.
  const float maximum = __shfl(value, 0, 32);
  const float exponential = lane < 8 ? expf(value - maximum) : 0.f;
  // Exact left-to-right FP32 summation across all lanes eliminates final broadcast.
  float denominator = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k)
    denominator += __shfl(exponential, k, 32);
  if (lane < 8) {
    ids[row * 8 + lane] = id;
    weights[row * 8 + lane] = denominator ? exponential / denominator : NAN;
  }
}

// Zero-LDS, zero-barrier single-wave top-8 routing for 128 experts.
// Each 32-thread CTA owns 1 row: loads 4 contiguous floats (float4), locally
// sorts its 4 elements descending (5 compare-swaps), then runs 8 wave_max
// selections with pure register shift on the winning lane. Eliminates all
// cross-wave LDS traffic and __syncthreads() barriers (especially when running
// concurrently with dense_stream on B=4) while preserving 100% bitwise parity.
template<bool Vec4>
__global__ __launch_bounds__(32) void route_top8_wave32(
    const float* __restrict__ x, int32_t* __restrict__ ids,
    float* __restrict__ weights) {
  const int lane = threadIdx.x;
  const size_t row = blockIdx.x;
  const float* __restrict__ xr = x + row * 128;
  float v0, v1, v2, v3;
  if constexpr (Vec4) {
    const float4 f = reinterpret_cast<const float4*>(xr)[lane];
    v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
  } else {
    v0 = xr[lane * 4];
    v1 = xr[lane * 4 + 1];
    v2 = xr[lane * 4 + 2];
    v3 = xr[lane * 4 + 3];
  }
  const int bad = __any(!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3));
  if (bad) {
    if (lane < 8) {
      ids[row * 8 + lane] = -1;
      weights[row * 8 + lane] = NAN;
    }
    return;
  }
  int i0 = lane * 4, i1 = i0 + 1, i2 = i0 + 2, i3 = i0 + 3;
  auto cmp_swap = [](float& a, int& ia, float& b, int& ib) {
    if (b > a || (b == a && ib < ia)) {
      const float tv = a; a = b; b = tv;
      const int ti = ia; ia = ib; ib = ti;
    }
  };
  cmp_swap(v0, i0, v1, i1);
  cmp_swap(v2, i2, v3, i3);
  cmp_swap(v0, i0, v2, i2);
  cmp_swap(v1, i1, v3, i3);
  cmp_swap(v1, i1, v2, i2);

  float sel_v = 0.f;
  int sel_id = -1;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    Partial p = wave_max({v0, i0, 0});
    const float win_v = __shfl(p.value, 0, 32);
    const int win_id = __shfl(p.id, 0, 32);
    if (lane == k) {
      sel_v = win_v;
      sel_id = win_id;
    }
    if (i0 == win_id) {
      v0 = v1; i0 = i1;
      v1 = v2; i1 = i2;
      v2 = v3; i2 = i3;
      v3 = -INFINITY; i3 = -1;
    }
  }
  const float maximum = __shfl(sel_v, 0, 32);
  const float exponential = lane < 8 ? expf(sel_v - maximum) : 0.f;
  float denominator = 0.f;
  #pragma unroll
  for (int k = 0; k < 8; ++k)
    denominator += __shfl(exponential, k, 32);
  if (lane < 8) {
    ids[row * 8 + lane] = sel_id;
    weights[row * 8 + lane] = denominator ? exponential / denominator : NAN;
  }
}

__device__ Partial block_max(Partial p, Partial* shared) {
  int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  p = wave_max(p);
  if (!lane) shared[wave] = p;
  __syncthreads();
  if (!wave) {
    p = lane < 8 ? shared[lane] : Partial{-INFINITY, -1, 0};
    p = wave_max(p);
  }
  return p;
}
__global__ void maximum_partial(const float* x, int vocab, int pieces,
                                Partial* scratch, float cap) {
  __shared__ Partial shared[8];
  int row = blockIdx.y;
  int begin = blockIdx.x * chunk, end = min(begin + chunk, vocab);
  Partial p{-INFINITY, -1, 0};
  for (int i = begin + threadIdx.x; i < end; i += threads) {
    float a = x[size_t(row) * vocab + i];
    p.bad |= !isfinite(a);
    if (!isfinite(a)) continue;
    if (cap > 0.f) a = cap * tanhf(a / cap);
    if (better(a, i, p.value, p.id)) { p.value = a; p.id = i; }
  }
  p = block_max(p, shared);
  if (!threadIdx.x) scratch[size_t(row) * pieces + blockIdx.x] = p;
}
__global__ void maximum_finish(const Partial* scratch, int pieces,
                               int32_t* ids, float* values) {
  __shared__ Partial shared[8];
  Partial p{-INFINITY, -1, 0};
  for (int i = threadIdx.x; i < pieces; i += threads) {
    Partial q = scratch[size_t(blockIdx.x) * pieces + i];
    p.bad |= q.bad;
    if (better(q.value, q.id, p.value, p.id)) { p.value = q.value; p.id = q.id; }
  }
  p = block_max(p, shared);
  if (!threadIdx.x) {
    ids[blockIdx.x] = p.bad ? -1 : p.id;
    if (values) values[blockIdx.x] = p.bad ? NAN : p.value;
  }
}

constexpr int sample_pieces = 256;
constexpr int sample_per_piece = 4;

// Pass 1: 256 CTAs/row scan the full vocabulary (<= 4 elements/thread for V <= 262144),
// validate finiteness of every logit, apply softcap, and extract exact top-4 per chunk.
// All thread-local arrays use compile-time unrolled indices to keep 0 private scratch spills.
__global__ __launch_bounds__(threads)
void sample_top_partial(const float* __restrict__ x, int vocab, int pieces,
                        Partial* __restrict__ scratch, float cap) {
  __shared__ Partial shared[8];
  __shared__ int s_win_id;
  const int row = blockIdx.y;
  const int chunk_len = (vocab + pieces - 1) / pieces;
  const int begin = blockIdx.x * chunk_len;
  const int end = min(begin + chunk_len, vocab);
  const float* __restrict__ row_x = x + size_t(row) * vocab;

  float vals[4];
  int tids[4];
  int bad = 0;
  float best_v = -INFINITY;
  int best_id = -1;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = begin + threadIdx.x + j * threads;
    if (i < end) {
      float a = row_x[i];
      if (!isfinite(a)) {
        bad = 1;
        vals[j] = -INFINITY;
        tids[j] = -1;
      } else {
        if (cap > 0.f) a = cap * tanhf(a / cap);
        vals[j] = a;
        tids[j] = i;
        if (better(a, i, best_v, best_id)) { best_v = a; best_id = i; }
      }
    } else {
      vals[j] = -INFINITY;
      tids[j] = -1;
    }
  }

  Partial* __restrict__ dst = scratch + (size_t(row) * pieces + blockIdx.x) * sample_per_piece;
  #pragma unroll
  for (int k = 0; k < sample_per_piece; ++k) {
    Partial p = block_max({best_v, best_id, k == 0 ? bad : 0}, shared);
    if (!threadIdx.x) {
      dst[k] = p;
      s_win_id = p.id;
    }
    __syncthreads();
    const int win_id = s_win_id;
    if (win_id >= 0 && best_id == win_id) {
      best_v = -INFINITY;
      best_id = -1;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (tids[j] == win_id) {
          vals[j] = -INFINITY;
          tids[j] = -1;
        } else if (tids[j] >= 0 && better(vals[j], tids[j], best_v, best_id)) {
          best_v = vals[j];
          best_id = tids[j];
        }
      }
    }
  }
}

// Pass 2: 1 CTA/row merges 256*4=1024 candidates into sorted top-K (<=128) with exact
// min-p early exit, applies temperature, min-p, top-p, and SplitMix64 RNG indexed by (seed, row, pos).
__global__ __launch_bounds__(threads)
void sample_top_finish(const Partial* __restrict__ scratch, int total_cand,
                       int32_t* __restrict__ ids, const uint32_t* __restrict__ positions,
                       uint32_t single_position, float temperature, int top_k,
                       float top_p, float min_p, uint64_t seed) {
  __shared__ Partial shared[8];
  __shared__ Partial s_top[128];
  __shared__ float s_w[128];
  __shared__ int s_win_id;
  __shared__ int s_bad;
  __shared__ int s_done;
  __shared__ int s_found;
  __shared__ float s_cutoff;
  const int row = blockIdx.x;
  const Partial* __restrict__ src = scratch + size_t(row) * total_cand;

  float vals[4];
  int tids[4];
  int bad = 0;
  float best_v = -INFINITY;
  int best_id = -1;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = threadIdx.x + j * threads;
    if (i < total_cand) {
      Partial q = src[i];
      bad |= q.bad;
      vals[j] = q.value;
      tids[j] = q.id;
      if (q.id >= 0 && better(q.value, q.id, best_v, best_id)) { best_v = q.value; best_id = q.id; }
    } else {
      vals[j] = -INFINITY;
      tids[j] = -1;
    }
  }

  const int k_limit = min(max(top_k, 1), 128);
  if (!threadIdx.x) {
    s_bad = 0;
    s_done = 0;
    s_found = 0;
    s_cutoff = -INFINITY;
  }
  __syncthreads();

  for (int k = 0; k < k_limit; ++k) {
    Partial win = block_max({best_v, best_id, k == 0 ? bad : 0}, shared);
    if (!threadIdx.x) {
      if (k == 0) {
        s_bad = win.bad;
        if (!win.bad && win.id >= 0 && min_p > 0.f && temperature > 0.f) {
          s_cutoff = win.value + temperature * logf(min_p) - 1e-4f;
        }
      }
      if (win.id < 0 || (k > 0 && win.value < s_cutoff)) {
        s_done = 1;
      } else {
        s_top[k] = win;
        s_found = k + 1;
      }
      s_win_id = win.id;
    }
    __syncthreads();
    if (s_bad) {
      if (!threadIdx.x) ids[row] = -1;
      return;
    }
    if (s_done) break;
    const int win_id = s_win_id;
    if (best_id == win_id) {
      best_v = -INFINITY;
      best_id = -1;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (tids[j] == win_id) {
          vals[j] = -INFINITY;
          tids[j] = -1;
        } else if (tids[j] >= 0 && better(vals[j], tids[j], best_v, best_id)) {
          best_v = vals[j];
          best_id = tids[j];
        }
      }
    }
  }

  if (threadIdx.x != 0) return;
  const int n_found = s_found;
  if (n_found <= 0 || s_top[0].id < 0) { ids[row] = -1; return; }
  if (temperature <= 0.f || k_limit == 1 || n_found == 1) {
    ids[row] = s_top[0].id;
    return;
  }

  const float max_v = s_top[0].value;
  const float inv_t = 1.0f / temperature;
  int m = 0;
  float sum_w = 0.f;
  for (int k = 0; k < n_found; ++k) {
    if (s_top[k].id < 0) break;
    const float wk = expf((s_top[k].value - max_v) * inv_t);
    if (k > 0 && min_p > 0.f && wk < min_p) break;
    s_w[m++] = wk;
    sum_w += wk;
  }
  if (m <= 1 || !(sum_w > 0.f) || !isfinite(sum_w)) {
    ids[row] = s_top[0].id;
    return;
  }

  // Top-P (nucleus) truncation on sorted descending weights.
  int m_p = m;
  float sum_p = sum_w;
  if (top_p > 0.f && top_p < 1.f) {
    float cum = 0.f;
    float keep_sum = 0.f;
    m_p = 0;
    for (int k = 0; k < m; ++k) {
      keep_sum += s_w[k];
      cum = keep_sum / sum_w;
      m_p = k + 1;
      if (cum >= top_p) break;
    }
    sum_p = keep_sum;
  }

  const uint32_t pos = positions ? positions[row] : single_position;
  uint64_t z = seed ^ (uint64_t(row + 1) * 0x9e3779b97f4a7c15ull) ^
               (uint64_t(pos + 1) * 0xbf58476d1ce4e5b9ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  const float u = float(z >> 40) * (1.0f / 16777216.0f);

  float cdf = 0.f;
  int chosen = m_p - 1;
  const float inv_sum_p = 1.0f / sum_p;
  for (int k = 0; k < m_p; ++k) {
    cdf += s_w[k] * inv_sum_p;
    if (u < cdf) { chosen = k; break; }
  }
  ids[row] = s_top[chosen].id;
}

__global__ __launch_bounds__(threads)
void softcap_penalized_rows_kernel(float* __restrict__ x, int vocab,
                                   const uint32_t* __restrict__ pen_lens, float cap) {
  const int row = blockIdx.y;
  if (pen_lens[row] == 0 || cap <= 0.f) return;
  const int idx = blockIdx.x * threads + threadIdx.x;
  if (idx < vocab) {
    float v = x[size_t(row) * vocab + idx];
    if (isfinite(v)) x[size_t(row) * vocab + idx] = cap * tanhf(v / cap);
  }
}

__global__ __launch_bounds__(threads)
void penalize_tokens_kernel(float* __restrict__ x, int vocab,
                            const uint32_t* __restrict__ pen_ids,
                            const uint32_t* __restrict__ pen_counts,
                            const uint32_t* __restrict__ pen_lens,
                            int max_pen_len,
                            const float* __restrict__ rp_arr,
                            const float* __restrict__ pp_arr,
                            const float* __restrict__ fp_arr) {
  const int row = blockIdx.x;
  const uint32_t len = pen_lens[row];
  if (len == 0) return;
  const float rp = rp_arr[row];
  const float pp = pp_arr[row];
  const float fp = fp_arr[row];
  float* row_x = x + size_t(row) * vocab;
  const uint32_t* ids = pen_ids + size_t(row) * max_pen_len;
  const uint32_t* cnts = pen_counts + size_t(row) * max_pen_len;
  for (uint32_t i = threadIdx.x; i < len; i += threads) {
    const uint32_t tid = ids[i];
    if (tid < uint32_t(vocab)) {
      float v = row_x[tid];
      if (isfinite(v)) {
        if (rp != 1.0f && rp > 0.f) v = (v > 0.f) ? (v / rp) : (v * rp);
        v -= pp + fp * float(cnts[i]);
        row_x[tid] = v;
      }
    }
  }
}

__global__ __launch_bounds__(threads)
void sample_top_partial_per_row(const float* __restrict__ x, int vocab, int pieces,
                                Partial* __restrict__ scratch,
                                const SampleConfig* __restrict__ cfgs) {
  __shared__ Partial shared[8];
  __shared__ int s_win_id;
  const int row = blockIdx.y;
  const float cap = cfgs[row].softcap;
  const int begin = blockIdx.x * (threads * 4);
  const int end = min(begin + threads * 4, vocab);
  const float* __restrict__ row_x = x + size_t(row) * vocab;

  float vals[4];
  int tids[4];
  int bad = 0;
  float best_v = -INFINITY;
  int best_id = -1;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = begin + threadIdx.x + j * threads;
    if (i < end) {
      float a = row_x[i];
      if (!isfinite(a)) {
        bad = 1;
        vals[j] = -INFINITY;
        tids[j] = -1;
      } else {
        if (cap > 0.f) a = cap * tanhf(a / cap);
        vals[j] = a;
        tids[j] = i;
        if (better(a, i, best_v, best_id)) { best_v = a; best_id = i; }
      }
    } else {
      vals[j] = -INFINITY;
      tids[j] = -1;
    }
  }

  Partial* __restrict__ dst = scratch + (size_t(row) * pieces + blockIdx.x) * sample_per_piece;
  #pragma unroll
  for (int k = 0; k < sample_per_piece; ++k) {
    Partial p = block_max({best_v, best_id, k == 0 ? bad : 0}, shared);
    if (!threadIdx.x) {
      dst[k] = p;
      s_win_id = p.id;
    }
    __syncthreads();
    const int win_id = s_win_id;
    if (win_id >= 0 && best_id == win_id) {
      best_v = -INFINITY;
      best_id = -1;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (tids[j] == win_id) {
          vals[j] = -INFINITY;
          tids[j] = -1;
        } else if (tids[j] >= 0 && better(vals[j], tids[j], best_v, best_id)) {
          best_v = vals[j];
          best_id = tids[j];
        }
      }
    }
  }
}

__global__ __launch_bounds__(threads)
void sample_top_finish_per_row(const Partial* __restrict__ scratch, int total_cand,
                               int32_t* __restrict__ ids,
                               const uint32_t* __restrict__ positions,
                               uint32_t single_position,
                               const SampleConfig* __restrict__ cfgs) {
  __shared__ Partial shared[8];
  __shared__ Partial s_top[128];
  __shared__ float s_w[128];
  __shared__ int s_win_id;
  __shared__ int s_bad;
  __shared__ int s_done;
  __shared__ int s_found;
  __shared__ float s_cutoff;
  const int row = blockIdx.x;
  const SampleConfig cfg = cfgs[row];
  const float temperature = cfg.temperature;
  const int top_k = cfg.top_k;
  const float top_p = cfg.top_p;
  const float min_p = cfg.min_p;
  const uint64_t seed = cfg.seed;
  const Partial* __restrict__ src = scratch + size_t(row) * total_cand;

  float vals[4];
  int tids[4];
  int bad = 0;
  float best_v = -INFINITY;
  int best_id = -1;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = threadIdx.x + j * threads;
    if (i < total_cand) {
      Partial q = src[i];
      bad |= q.bad;
      vals[j] = q.value;
      tids[j] = q.id;
      if (q.id >= 0 && better(q.value, q.id, best_v, best_id)) { best_v = q.value; best_id = q.id; }
    } else {
      vals[j] = -INFINITY;
      tids[j] = -1;
    }
  }

  const int k_limit = (temperature <= 0.f || top_k <= 1) ? 1 : min(top_k, 128);
  if (!threadIdx.x) {
    s_bad = 0;
    s_done = 0;
    s_found = 0;
    s_cutoff = -INFINITY;
  }
  __syncthreads();

  for (int k = 0; k < k_limit; ++k) {
    Partial win = block_max({best_v, best_id, k == 0 ? bad : 0}, shared);
    if (!threadIdx.x) {
      if (k == 0) {
        s_bad = win.bad;
        if (!win.bad && win.id >= 0 && min_p > 0.f && temperature > 0.f) {
          s_cutoff = win.value + temperature * logf(min_p) - 1e-4f;
        }
      }
      if (win.id < 0 || (k > 0 && win.value < s_cutoff)) {
        s_done = 1;
      } else {
        s_top[k] = win;
        s_found = k + 1;
      }
      s_win_id = win.id;
    }
    __syncthreads();
    if (s_bad) {
      if (!threadIdx.x) ids[row] = -1;
      return;
    }
    if (s_done) break;
    const int win_id = s_win_id;
    if (best_id == win_id) {
      best_v = -INFINITY;
      best_id = -1;
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (tids[j] == win_id) {
          vals[j] = -INFINITY;
          tids[j] = -1;
        } else if (tids[j] >= 0 && better(vals[j], tids[j], best_v, best_id)) {
          best_v = vals[j];
          best_id = tids[j];
        }
      }
    }
  }

  if (threadIdx.x != 0) return;
  const int n_found = s_found;
  if (n_found <= 0 || s_top[0].id < 0) { ids[row] = -1; return; }
  if (temperature <= 0.f || k_limit == 1 || n_found == 1) {
    ids[row] = s_top[0].id;
    return;
  }

  const float max_v = s_top[0].value;
  const float inv_t = 1.0f / temperature;
  int m = 0;
  float sum_w = 0.f;
  for (int k = 0; k < n_found; ++k) {
    if (s_top[k].id < 0) break;
    const float wk = expf((s_top[k].value - max_v) * inv_t);
    if (k > 0 && min_p > 0.f && wk < min_p) break;
    s_w[m++] = wk;
    sum_w += wk;
  }
  if (m <= 1 || !(sum_w > 0.f) || !isfinite(sum_w)) {
    ids[row] = s_top[0].id;
    return;
  }

  int m_p = m;
  float sum_p = sum_w;
  if (top_p > 0.f && top_p < 1.f) {
    float cum = 0.f;
    float keep_sum = 0.f;
    m_p = 0;
    for (int k = 0; k < m; ++k) {
      keep_sum += s_w[k];
      cum = keep_sum / sum_w;
      m_p = k + 1;
      if (cum >= top_p) break;
    }
    sum_p = keep_sum;
  }

  const uint32_t pos = positions ? positions[row] : single_position;
  uint64_t z = seed ^ (uint64_t(row + 1) * 0x9e3779b97f4a7c15ull) ^
               (uint64_t(pos + 1) * 0xbf58476d1ce4e5b9ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z = z ^ (z >> 31);
  const float u = float(z >> 40) * (1.0f / 16777216.0f);

  float cdf = 0.f;
  int chosen = m_p - 1;
  const float inv_sum_p = 1.0f / sum_p;
  for (int k = 0; k < m_p; ++k) {
    cdf += s_w[k] * inv_sum_p;
    if (u < cdf) { chosen = k; break; }
  }
  ids[row] = s_top[chosen].id;
}
template<int Cols>
__global__ void norm_heads(const float* x, const float* weight, float* out,
                           int rows, float eps) {
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + threadIdx.x / 32;
  bool active = row < rows;
  float v[Cols / 32], sum = 0.f;
  #pragma unroll
  for (int j = 0; j < Cols / 32; ++j) {
    v[j] = active ? x[size_t(row) * Cols + j * 32 + lane] : 0.f;
    sum += v[j] * v[j];
  }
  sum = wave_sum(sum);
  float inv = rsqrtf(__shfl(sum, 0, 32) / Cols + eps);
  if (active) {
    #pragma unroll
    for (int j = 0; j < Cols / 32; ++j) {
      int col = j * 32 + lane;
      out[size_t(row) * Cols + col] = v[j] * inv * (weight ? weight[col] : 1.f);
    }
  }
}
__global__ void norm_hidden(const float* x, const float* weight, float* out, float eps) {
  __shared__ float waves[8];
  int lane = threadIdx.x & 31, wave = threadIdx.x / 32;
  size_t base = size_t(blockIdx.x) * 2816;
  float v[11], sum = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    v[j] = x[base + j * threads + threadIdx.x];
    sum += v[j] * v[j];
  }
  sum = wave_sum(sum);
  if (!lane) waves[wave] = sum;
  __syncthreads();
  if (!wave) {
    sum = wave_sum(lane < 8 ? waves[lane] : 0.f);
    if (!lane) waves[0] = rsqrtf(sum / 2816 + eps);
  }
  __syncthreads();
  float inv = waves[0];
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    int col = j * threads + threadIdx.x;
    out[base + col] = v[j] * inv * (weight ? weight[col] : 1.f);
  }
}

enum class OrderedOp { norm, router, residual };
template<OrderedOp Operation, int Columns = 2816>
__global__ void norm_hidden_ordered(const float* x, const float* weight,
                                    float* out, int cols, float eps,
                                    float input_scale, const float* residual,
                                    const float* layer_scale) {
  __shared__ float partial[threads];
  int t = threadIdx.x;
  size_t base = size_t(blockIdx.x) * cols;
  float values[Columns / threads], total = 0.f;
  // Keep the original per-thread scalar multiply/accumulate chain. Do not
  // reassociate this chain or replace it with a differently partitioned sum.
  #pragma unroll
  for (int j = 0; j < Columns / threads; ++j) {
    values[j] = x[base + j * threads + t];
    // The reference loop emits v_fmac for each iteration. Explicit fmaf fixes
    // the product attached to each accumulation after register-cache unrolling;
    // otherwise contraction may fuse the previous square instead of this one.
    total = fmaf(values[j], values[j], total);
  }
  partial[t] = total;
  __syncthreads();
  if (t < 32) {
    // Original shared tree: stride128, then64, then32. Grouping is intentional.
    float a = partial[t] + partial[t + 128];
    float b = partial[t + 64] + partial[t + 192];
    float c = partial[t + 32] + partial[t + 160];
    float d = partial[t + 96] + partial[t + 224];
    total = (a + b) + (c + d);
    total = wave_sum(total);
    // cols is deliberately a kernel argument, like the reference kernel. A
    // constant reciprocal substitution can change division rounding.
    if (!t) partial[0] = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  float inv = partial[0];
  #pragma unroll
  for (int j = 0; j < Columns / threads; ++j) {
    int col = j * threads + t;
    if constexpr (Operation == OrderedOp::router) {
      #pragma clang fp contract(off)
      // HIP arithmetic intrinsics may inherit contraction flags; the lexical
      // pragma also preserves the original kernel stores' FP32 boundaries.
      float normalized = values[j] * inv;
      float scaled = normalized * input_scale;
      out[base + col] = scaled * weight[col];
    } else if constexpr (Operation == OrderedOp::residual) {
      #pragma clang fp contract(off)
      float normalized = values[j] * inv;
      float weighted = normalized * (weight ? weight[col] : 1.f);
      float combined = residual[base + col] + weighted;
      out[base + col] = layer_scale ? combined * layer_scale[0] : combined;
    } else {
      out[base + col] = values[j] * inv * (weight ? weight[col] : 1.f);
    }
  }
}

__global__ void norm_three(const float* x, const float* dense_weight,
                           const float* moe_weight, const float* router_scale,
                           float* dense_out, float* moe_out, float* router_out,
                           int cols, float eps, float router_scalar) {
  __shared__ float partial[threads];
  int t = threadIdx.x;
  size_t base = size_t(blockIdx.x) * cols;
  float values[11], total = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    values[j] = x[base + j * threads + t];
    total = fmaf(values[j], values[j], total);
  }
  partial[t] = total;
  __syncthreads();
  if (t < 32) {
    // Identical stride-128/64/32 grouping to norm_hidden_ordered.
    float a = partial[t] + partial[t + 128];
    float b = partial[t + 64] + partial[t + 192];
    float c = partial[t + 32] + partial[t + 160];
    float d = partial[t + 96] + partial[t + 224];
    total = wave_sum((a + b) + (c + d));
    if (!t) partial[0] = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  float inv = partial[0];
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    int col = j * threads + t;
    float normalized = values[j] * inv;
    dense_out[base + col] = normalized * dense_weight[col];
    moe_out[base + col] = normalized * moe_weight[col];
    float scaled = normalized * router_scalar;
    router_out[base + col] = scaled * router_scale[col];
  }
}

__device__ float ordered_tree_root(const float* p) {
  int t = threadIdx.x;
  float a = p[t] + p[t + 128];
  float b = p[t + 64] + p[t + 192];
  float c = p[t + 32] + p[t + 160];
  float d = p[t + 96] + p[t + 224];
  return wave_sum((a + b) + (c + d));
}
__global__ void post_attention_norm_three(const float* att_raw,
                                           const float* residual,
                                           const float* post_weight,
                                           const float* dense_weight,
                                           const float* moe_weight,
                                           const float* router_scale,
                                           float* residual_out, float* dense_out,
                                           float* moe_out, float* router_out,
                                           int cols, float eps, float factor) {
  __shared__ float partial[threads];
  int t=threadIdx.x;
  size_t base=size_t(blockIdx.x)*cols;
  float values[11], total=0.f;
  #pragma unroll
  for(int j=0;j<11;++j) {
    values[j]=att_raw[base+j*threads+t];
    total=fmaf(values[j],values[j],total);
  }
  partial[t]=total;
  __syncthreads();
  if(t<32) {
    total=ordered_tree_root(partial);
    if(!t)partial[0]=rsqrtf(total/cols+eps);
  }
  __syncthreads();
  float inv=partial[0];
  total=0.f;
  #pragma unroll
  for(int j=0;j<11;++j) {
    #pragma clang fp contract(off)
    int col=j*threads+t;
    float normalized=values[j]*inv;
    float weighted=normalized*post_weight[col];
    values[j]=residual[base+col]+weighted;
    residual_out[base+col]=values[j];
    total=fmaf(values[j],values[j],total);
  }
  __syncthreads();
  partial[t]=total;
  __syncthreads();
  if(t<32) {
    total=ordered_tree_root(partial);
    if(!t)partial[0]=rsqrtf(total/cols+eps);
  }
  __syncthreads();
  inv=partial[0];
  #pragma unroll
  for(int j=0;j<11;++j) {
    #pragma clang fp contract(off)
    int col=j*threads+t;
    float normalized=values[j]*inv;
    dense_out[base+col]=normalized*dense_weight[col];
    moe_out[base+col]=normalized*moe_weight[col];
    float scaled=normalized*factor;
    router_out[base+col]=scaled*router_scale[col];
  }
}
template<int Schedule>
__global__ __launch_bounds__(256) void post_attention_preload(
    const float* att_raw, const float* residual,
    const float* __restrict__ post_weight,
    const float* __restrict__ dense_weight,
    const float* __restrict__ moe_weight,
    const float* __restrict__ router_scale,
    float* residual_out, float* dense_out,
    float* moe_out, float* router_out,
    int cols, float eps, float factor) {
  __shared__ float partial0[threads], partial1[threads];
  const int t = threadIdx.x;
  const size_t base = size_t(blockIdx.x) * cols;
  float v[11], r[11], p[11], d[11], m[11], router[11], total = 0.f;
  // Cache inputs in registers before their dependent inverse RMS is available.
  // Every value and arithmetic operation retains the original FP32 boundaries.
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    const int col = j * threads + t;
    v[j] = att_raw[base + col];
    r[j] = residual[base + col];
    p[j] = post_weight[col];
    if constexpr (Schedule == 0) {
      d[j] = dense_weight[col];
      m[j] = moe_weight[col];
      router[j] = router_scale[col];
    }
    total = fmaf(v[j], v[j], total);
  }
  partial0[t] = total;
  __syncthreads();
  if (t < 32) {
    total = ordered_tree_root(partial0);
    if (!t) partial0[0] = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  float inv = partial0[0];
  total = 0.f;
  // Preload triple weights before residual stores so __restrict__ weight loads
  // issue in one burst and overlap with residual stores + second RMS reduction.
  if constexpr (Schedule == 1) {
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
      const int col = j * threads + t;
      d[j] = dense_weight[col];
      m[j] = moe_weight[col];
      router[j] = router_scale[col];
    }
  }
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    const int col = j * threads + t;
    const float normalized = v[j] * inv;
    const float weighted = normalized * p[j];
    v[j] = r[j] + weighted;
    residual_out[base + col] = v[j];
    total = fmaf(v[j], v[j], total);
  }
  // Separate partial1 buffer eliminates the pre-reuse __syncthreads().
  partial1[t] = total;
  __syncthreads();
  if (t < 32) {
    total = ordered_tree_root(partial1);
    if (!t) partial1[0] = rsqrtf(total / cols + eps);
  }
  __syncthreads();
  inv = partial1[0];
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    const int col = j * threads + t;
    const float normalized = v[j] * inv;
    dense_out[base + col] = normalized * d[j];
    moe_out[base + col] = normalized * m[j];
    const float scaled = normalized * factor;
    router_out[base + col] = scaled * router[j];
  }
}

__global__ void scale_reduce_experts(const float* __restrict__ exdown,
                                     const int32_t* __restrict__ ids,
                                     const float* __restrict__ scales,
                                     const float* __restrict__ route,
                                     float* __restrict__ moe, int experts) {
  #pragma clang fp contract(off)
  const int col = blockIdx.x * threads + threadIdx.x;
  const size_t row = blockIdx.y;
  float acc = 0.f;
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int id = ids[row * 8 + e];
    // Preserve the first kernel's rounded multiply before the second kernel's
    // FMA. Do not combine the expert scale with the routing probability.
    const float scaled = id >= 0 && id < experts ?
        exdown[(row * 8 + e) * 2816 + col] * scales[id] : NAN;
    acc = fmaf(route[row * 8 + e], scaled, acc);
  }
  moe[row * 2816 + col] = acc;
}

// Vectorized float4 (128-bit) scale_reduce_experts for 16-byte aligned buffers
// (4x fewer global load/store instructions; loads 8 expert IDs/scales/routes
// uniformly once; preserves exact FP32 rounding boundary bitwise).
__global__ __launch_bounds__(64) void scale_reduce_experts_vec4(
    const float* __restrict__ exdown, const int32_t* __restrict__ ids,
    const float* __restrict__ scales, const float* __restrict__ route,
    float* __restrict__ moe, int experts) {
  #pragma clang fp contract(off)
  const int col4 = blockIdx.x * 64 + threadIdx.x; // 11 * 64 = 704 float4s = 2816 floats
  const size_t row = blockIdx.y;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  const float4* __restrict__ ex4 = reinterpret_cast<const float4*>(exdown);
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int id = ids[row * 8 + e];
    const float rt = route[row * 8 + e];
    if (id >= 0 && id < experts) {
      const float sc = scales[id];
      const float4 v = ex4[(row * 8 + e) * 704 + col4];
      a0 = fmaf(rt, v.x * sc, a0);
      a1 = fmaf(rt, v.y * sc, a1);
      a2 = fmaf(rt, v.z * sc, a2);
      a3 = fmaf(rt, v.w * sc, a3);
    } else {
      a0 = fmaf(rt, NAN, a0);
      a1 = fmaf(rt, NAN, a1);
      a2 = fmaf(rt, NAN, a2);
      a3 = fmaf(rt, NAN, a3);
    }
  }
  reinterpret_cast<float4*>(moe)[row * 704 + col4] = make_float4(a0, a1, a2, a3);
}
template<bool Experts, bool Next = false>
__global__ void ffn_finish(const float* dense_raw, const float* moe_raw,
                            const float* residual, const float* dense_weight,
                            const float* moe_weight, const float* final_weight,
                            const float* layer_scale, float* out, int cols,
                            float eps, const int32_t* ids,
                            const float* expert_scales, const float* route_weights,
                            int experts, const float* next_weight = nullptr,
                            float* next_norm = nullptr) {
  __shared__ float dp[threads], mp[threads];
  int t = threadIdx.x;
  size_t row = blockIdx.x, base = row * cols;
  float dense[11], moe[11], ds = 0.f, ms = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    int col = j * threads + t;
    dense[j] = dense_raw[base + col];
    if constexpr (Experts) {
      #pragma clang fp contract(off)
      float acc = 0.f;
      // Explicit fmaf matches reduce_ex's generated scalar accumulation chain.
      #pragma unroll
      for (int e = 0; e < 8; ++e) {
        int id = ids[row * 8 + e];
        float scaled = id >= 0 && id < experts ?
            moe_raw[(row * 8 + e) * cols + col] * expert_scales[id] : NAN;
        acc = fmaf(route_weights[row * 8 + e], scaled, acc);
      }
      moe[j] = acc;
    } else moe[j] = moe_raw[base + col];
    ds = fmaf(dense[j], dense[j], ds);
    ms = fmaf(moe[j], moe[j], ms);
  }
  dp[t] = ds;
  mp[t] = ms;
  __syncthreads();
  if (t < 32) {
    ds = ordered_tree_root(dp);
    ms = ordered_tree_root(mp);
    if (!t) {
      dp[0] = rsqrtf(ds / cols + eps);
      mp[0] = rsqrtf(ms / cols + eps);
    }
  }
  __syncthreads();
  float di = dp[0], mi = mp[0];
  float combined[11], sum = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    int col = j * threads + t;
    float dn = dense[j] * di;
    float dw = dn * dense_weight[col];
    float mn = moe[j] * mi;
    float mw = mn * moe_weight[col];
    combined[j] = dw + mw;
    sum = fmaf(combined[j], combined[j], sum);
  }
  // Every thread must consume dp[0] before the shared reduction space is reused.
  __syncthreads();
  dp[t] = sum;
  __syncthreads();
  if (t < 32) {
    sum = ordered_tree_root(dp);
    if (!t) dp[0] = rsqrtf(sum / cols + eps);
  }
  __syncthreads();
  float inv = dp[0];
  sum = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    int col = j * threads + t;
    float n = combined[j] * inv;
    float weighted = n * final_weight[col];
    float added = residual[base + col] + weighted;
    float scaled = added * layer_scale[0];
    out[base + col] = scaled;
    if constexpr (Next) {
      combined[j] = scaled;
      sum = fmaf(scaled, scaled, sum);
    }
  }
  if constexpr (Next) {
    __syncthreads();
    dp[t] = sum;
    __syncthreads();
    if (t < 32) {
      sum = ordered_tree_root(dp);
      if (!t) dp[0] = rsqrtf(sum / cols + eps);
    }
    __syncthreads();
    inv = dp[0];
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
      #pragma clang fp contract(off)
      int col = j * threads + t;
      float normalized = combined[j] * inv;
      next_norm[base + col] = normalized * next_weight[col];
    }
  }
}

template<int Schedule>
__global__ __launch_bounds__(256) void ffn_next_preload(
    const float* dense_raw, const float* moe_raw, const float* residual,
    const float* __restrict__ dense_weight,
    const float* __restrict__ moe_weight,
    const float* __restrict__ final_weight,
    const float* __restrict__ layer_scale,
    const float* __restrict__ next_weight,
    float* out, float* next_norm, int cols, float eps) {
  // next_norm stays non-restrict: the API contract only guarantees it is
  // disjoint from out/weights, not from dense_raw/moe_raw/residual.
  // Separate reduction buffers eliminate 2 redundant __syncthreads() barriers.
  __shared__ float dp[threads], mp[threads], p2[threads], p3[threads];
  const int t = threadIdx.x;
  const size_t base = size_t(blockIdx.x) * cols;
  float d[11], m[11], dw[11], mw[11], fw[11], r[11], nw[11];
  float ds = 0.f, ms = 0.f;
  const float scale = layer_scale[0];
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    const int col = j * threads + t;
    d[j] = dense_raw[base + col]; m[j] = moe_raw[base + col];
    dw[j] = dense_weight[col]; mw[j] = moe_weight[col];
    if constexpr (Schedule == 0) {
      r[j] = residual[base + col]; fw[j] = final_weight[col]; nw[j] = next_weight[col];
    }
    ds = fmaf(d[j], d[j], ds); ms = fmaf(m[j], m[j], ms);
  }
  dp[t] = ds; mp[t] = ms;
  __syncthreads();
  if (t < 32) {
    ds = ordered_tree_root(dp); ms = ordered_tree_root(mp);
    if (!t) { dp[0] = rsqrtf(ds / cols + eps); mp[0] = rsqrtf(ms / cols + eps); }
  }
  __syncthreads();
  const float di = dp[0], mi = mp[0];
  float sum = 0.f;
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    const int col = j * threads + t;
    const float dn = d[j] * di, dweighted = dn * dw[j];
    const float mn = m[j] * mi, mweighted = mn * mw[j];
    d[j] = dweighted + mweighted;
    sum = fmaf(d[j], d[j], sum);
  }
  // Stage residual & final_weight loads here (after m/dw/mw die, cutting peak
  // VGPR pressure from 77+ down to ~44 while overlapping loads with reduction #2).
  if constexpr (Schedule == 1) {
    #pragma unroll
    for (int j = 0; j < 11; ++j) {
      const int col = j * threads + t;
      r[j] = residual[base + col];
      fw[j] = final_weight[col];
    }
  }
  p2[t] = sum;
  __syncthreads();
  if (t < 32) { sum = ordered_tree_root(p2); if (!t) p2[0] = rsqrtf(sum / cols + eps); }
  __syncthreads();
  float inv = p2[0]; sum = 0.f;
  // Preload next_weight before out stores so __restrict__ loads overlap with reduction #3.
  if constexpr (Schedule == 1) {
    #pragma unroll
    for (int j = 0; j < 11; ++j) nw[j] = next_weight[j * threads + t];
  }
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    const int col = j * threads + t;
    const float normalized = d[j] * inv;
    const float weighted = normalized * fw[j];
    const float added = r[j] + weighted;
    d[j] = added * scale;
    out[base + col] = d[j];
    sum = fmaf(d[j], d[j], sum);
  }
  p3[t] = sum;
  __syncthreads();
  if (t < 32) { sum = ordered_tree_root(p3); if (!t) p3[0] = rsqrtf(sum / cols + eps); }
  __syncthreads();
  inv = p3[0];
  #pragma unroll
  for (int j = 0; j < 11; ++j) {
    #pragma clang fp contract(off)
    const int col = j * threads + t;
    const float normalized = d[j] * inv;
    next_norm[base + col] = normalized * nw[j];
  }
}

__global__ __launch_bounds__(256) void rope_tables(const uint32_t* __restrict__ positions,
                            float* __restrict__ tables,
                            const float* __restrict__ full_factors, int local_dim,
                            int full_dim, double local_base, double full_base) {
  bool full = blockIdx.x != 0;
  int dim = full ? full_dim : local_dim;
  int j = threadIdx.x;
  if (j < dim / 2) {
    double base = full ? full_base : local_base;
    const float* factors = full ? full_factors : nullptr;
    // Runtime dimensions/bases and expression order match both original rope
    // kernels. Do not replace division with a precomputed inverse frequency.
    double angle = double(positions[blockIdx.y]) * pow(base, -2.0 * j / dim) /
                   (factors ? double(factors[j]) : 1.0);
    float sn = float(sin(angle)), cs = float(cos(angle));
    size_t off = size_t(blockIdx.y) * 768 + (full ? 256 : 0) + j * 2;
    tables[off] = sn;
    tables[off + 1] = cs;
  }
}
__global__ __launch_bounds__(256) void qk_rope_table(float* __restrict__ q, float* __restrict__ k,
                             const float* __restrict__ tables,
                             int query_heads, int kv_heads, int dim) {
  bool query = int(blockIdx.x) < query_heads;
  int head = query ? int(blockIdx.x) : int(blockIdx.x) - query_heads;
  int heads = query ? query_heads : kv_heads;
  float* x = query ? q : k;
  int j = threadIdx.x;
  if (j < dim / 2) {
    size_t tab = size_t(blockIdx.y) * 768 + (dim == 512 ? 256 : 0) + j * 2;
    float sn = tables[tab], cs = tables[tab + 1];
    size_t off = (size_t(blockIdx.y) * heads + head) * dim;
    float a = x[off + j], b = x[off + j + dim / 2];
    // Preserve the original RoPE scalar expressions and contraction policy.
    x[off + j] = a * cs - b * sn;
    x[off + j + dim / 2] = a * sn + b * cs;
  }
}
} // namespace

void top8_fast(const float* x, int experts, int32_t* ids, float* weights, hipStream_t s) {
  top8_batch_fast(x, experts, ids, weights, 1, s);
}
void top8_batch_sort_candidate(const float* x, int experts, int32_t* ids,
                                float* weights, int batch, int variant, hipStream_t s) {
  require(x && ids && weights && experts == 128 && batch > 0 && batch <= 512 &&
          (variant == 0 || variant == 1));
  if (variant == 0) route_sort128<false><<<batch, 128, 0, s>>>(x, ids, weights);
  else route_sort128<true><<<batch, 128, 0, s>>>(x, ids, weights);
  checked();
}
void top8_batch_fast(const float* x, int experts, int32_t* ids, float* weights,
                     int batch, hipStream_t s) {
  require(x && ids && weights && experts == 128 && batch > 0 && batch <= 1024);
  route128<<<(batch + 3) / 4, 128, 0, s>>>(x, ids, weights, batch);
  checked();
}
size_t argmax_fast_workspace_bytes(int vocab, int batch) {
  selection_shape(vocab, batch);
  return size_t((vocab + chunk - 1) / chunk) * batch * sizeof(Partial);
}
void argmax_fast_checked(const float* x, int vocab, int32_t* id, void* workspace,
                         size_t bytes, float* value, float cap, hipStream_t s) {
  argmax_batch_fast_checked(x, vocab, id, 1, workspace, bytes, value, cap, s);
}
void argmax_batch_fast_checked(const float* x, int vocab, int32_t* ids, int batch,
                               void* workspace, size_t bytes, float* values,
                               float cap, hipStream_t s) {
  size_t needed = argmax_fast_workspace_bytes(vocab, batch);
  require(x && ids && workspace && bytes >= needed &&
          reinterpret_cast<uintptr_t>(workspace) % alignof(Partial) == 0 &&
          cap >= 0.f && std::isfinite(cap));
  int pieces = (vocab + chunk - 1) / chunk;
  auto* scratch = static_cast<Partial*>(workspace);
  maximum_partial<<<dim3(pieces, batch), threads, 0, s>>>(x, vocab, pieces, scratch, cap);
  checked();
  maximum_finish<<<batch, threads, 0, s>>>(scratch, pieces, ids, values);
  checked();
}
size_t sample_fast_workspace_bytes(int vocab, int batch) {
  selection_shape(vocab, batch);
  return size_t(sample_pieces) * size_t(sample_per_piece) * size_t(batch) * sizeof(Partial);
}
void sample_batch_fast_checked(const float* x, int vocab, int32_t* ids, int batch,
                               const uint32_t* positions, uint32_t single_position,
                               void* workspace, size_t bytes, const SampleConfig& cfg,
                               hipStream_t s) {
  if (cfg.temperature <= 0.f || cfg.top_k == 1) {
    argmax_batch_fast_checked(x, vocab, ids, batch, workspace, bytes, nullptr, cfg.softcap, s);
    return;
  }
  size_t needed = sample_fast_workspace_bytes(vocab, batch);
  require(x && ids && workspace && bytes >= needed &&
          reinterpret_cast<uintptr_t>(workspace) % alignof(Partial) == 0 &&
          cfg.softcap >= 0.f && std::isfinite(cfg.softcap) &&
          cfg.temperature > 0.f && std::isfinite(cfg.temperature) &&
          cfg.top_k >= 1 && cfg.top_k <= 128 &&
          cfg.top_p > 0.f && cfg.top_p <= 1.f && std::isfinite(cfg.top_p) &&
          cfg.min_p >= 0.f && cfg.min_p <= 1.f && std::isfinite(cfg.min_p));
  auto* scratch = static_cast<Partial*>(workspace);
  require(vocab <= sample_pieces * threads * 4);
  sample_top_partial<<<dim3(sample_pieces, batch), threads, 0, s>>>(
      x, vocab, sample_pieces, scratch, cfg.softcap);
  checked();
  sample_top_finish<<<batch, threads, 0, s>>>(
      scratch, sample_pieces * sample_per_piece, ids, positions, single_position,
      cfg.temperature, cfg.top_k, cfg.top_p, cfg.min_p, cfg.seed);
  checked();
}
void sample_batch_fast_checked_per_row(const float* x, int vocab, int32_t* ids, int batch,
                                       const uint32_t* positions, uint32_t single_position,
                                       void* workspace, size_t bytes,
                                       const SampleConfig* device_cfgs,
                                       hipStream_t s) {
  size_t needed = sample_fast_workspace_bytes(vocab, batch);
  require(x && ids && workspace && device_cfgs && bytes >= needed &&
          reinterpret_cast<uintptr_t>(workspace) % alignof(Partial) == 0);
  auto* scratch = static_cast<Partial*>(workspace);
  require(vocab <= sample_pieces * threads * 4);
  sample_top_partial_per_row<<<dim3(sample_pieces, batch), threads, 0, s>>>(
      x, vocab, sample_pieces, scratch, device_cfgs);
  checked();
  sample_top_finish_per_row<<<batch, threads, 0, s>>>(
      scratch, sample_pieces * sample_per_piece, ids, positions, single_position, device_cfgs);
  checked();
}
void apply_logit_penalties_batch(float* logits, int vocab, int batch,
                                 const uint32_t* pen_ids, const uint32_t* pen_counts,
                                 const uint32_t* pen_lens, int max_pen_len,
                                 const float* repeat_penalties,
                                 const float* presence_penalties,
                                 const float* frequency_penalties,
                                 float softcap, hipStream_t s) {
  selection_shape(vocab, batch);
  require(logits && pen_ids && pen_counts && pen_lens &&
          repeat_penalties && presence_penalties && frequency_penalties &&
          max_pen_len > 0 && softcap >= 0.f && std::isfinite(softcap));
  if (softcap > 0.f) {
    softcap_penalized_rows_kernel<<<dim3((vocab + threads - 1) / threads, batch), threads, 0, s>>>(
        logits, vocab, pen_lens, softcap);
    checked();
  }
  penalize_tokens_kernel<<<batch, threads, 0, s>>>(
      logits, vocab, pen_ids, pen_counts, pen_lens, max_pen_len,
      repeat_penalties, presence_penalties, frequency_penalties);
  checked();
}
void rms_norm_fast(const float* x, const float* weight, float* out, int rows,
                   int cols, float eps, hipStream_t s) {
  require(x && out && rows > 0 && (cols == 256 || cols == 512 || cols == 2816) &&
          eps > 0.f && std::isfinite(eps));
  if (cols == 2816) norm_hidden<<<rows, threads, 0, s>>>(x, weight, out, eps);
  else if (cols == 256)
    norm_heads<256><<<(uint64_t(rows) + 3) / 4, 128, 0, s>>>(x, weight, out, rows, eps);
  else norm_heads<512><<<(uint64_t(rows) + 3) / 4, 128, 0, s>>>(x, weight, out, rows, eps);
  checked();
}
void rms_norm_2816_ordered(const float* x, const float* weight, float* out,
                           int rows, float eps, hipStream_t s) {
  fast_norm_exact(x, weight, out, rows, 2816, eps, s);
}
void fast_norm_exact(const float* x, const float* weight, float* out, int rows,
                      int cols, float eps, hipStream_t s) {
  require(x && out && rows > 0 && (cols == 256 || cols == 512 || cols == 2816) &&
          eps > 0.f && std::isfinite(eps));
  if (cols == 2816)
    norm_hidden_ordered<OrderedOp::norm, 2816><<<rows, threads, 0, s>>>(
        x, weight, out, cols, eps, 1.f, nullptr, nullptr);
  else if (cols == 256)
    norm_hidden_ordered<OrderedOp::norm, 256><<<rows, threads, 0, s>>>(
        x, weight, out, cols, eps, 1.f, nullptr, nullptr);
  else
    norm_hidden_ordered<OrderedOp::norm, 512><<<rows, threads, 0, s>>>(
        x, weight, out, cols, eps, 1.f, nullptr, nullptr);
  checked();
}
void router_input_2816(const float* x, const float* channel_scale, float* out,
                       int rows, float eps, float input_scale, hipStream_t s) {
  require(x && channel_scale && out && rows > 0 && rows <= 512 &&
          eps > 0.f && std::isfinite(eps) && std::isfinite(input_scale));
  norm_hidden_ordered<OrderedOp::router><<<rows, threads, 0, s>>>(
      x, channel_scale, out, 2816, eps, input_scale, nullptr, nullptr);
  checked();
}
void rms_norm_three(const float* x, const float* dense_weight,
                     const float* moe_weight, const float* router_scale,
                     float* dense_out, float* moe_out, float* router_out,
                     int rows, float eps, float router_scalar, hipStream_t s) {
  require(x && dense_weight && moe_weight && router_scale && dense_out &&
          moe_out && router_out && dense_out != moe_out && dense_out != router_out &&
          moe_out != router_out && rows > 0 && rows <= 512 &&
          eps > 0.f && std::isfinite(eps) && std::isfinite(router_scalar));
  norm_three<<<rows, threads, 0, s>>>(x, dense_weight, moe_weight, router_scale,
      dense_out, moe_out, router_out, 2816, eps, router_scalar);
  checked();
}
void fast_post_attention_norm_three(const float* att_raw, const float* residual,
                                     const float* post_weight,
                                     const float* dense_weight,
                                     const float* moe_weight,
                                     const float* router_scale,
                                     float* residual_out, float* dense_out,
                                     float* moe_out, float* router_out,
                                     int rows, float eps, float factor, hipStream_t s) {
  require(att_raw && residual && post_weight && dense_weight && moe_weight &&
          router_scale && residual_out && dense_out && moe_out && router_out &&
          residual_out!=dense_out && residual_out!=moe_out && residual_out!=router_out &&
          dense_out!=moe_out && dense_out!=router_out && moe_out!=router_out &&
          rows>0 && rows<=512 && eps>0.f && std::isfinite(eps) && std::isfinite(factor));
  post_attention_norm_three<<<rows,threads,0,s>>>(att_raw,residual,post_weight,
      dense_weight,moe_weight,router_scale,residual_out,dense_out,moe_out,router_out,
      2816,eps,factor);
  checked();
}
void fast_post_attention_norm_three_candidate(
    const float* att_raw, const float* residual, const float* post_weight,
    const float* dense_weight, const float* moe_weight, const float* router_scale,
    float* residual_out, float* dense_out, float* moe_out, float* router_out,
    int rows, float eps, float factor, int variant, hipStream_t s) {
  require(att_raw && residual && post_weight && dense_weight && moe_weight &&
          router_scale && residual_out && dense_out && moe_out && router_out &&
          residual_out!=dense_out && residual_out!=moe_out && residual_out!=router_out &&
          dense_out!=moe_out && dense_out!=router_out && moe_out!=router_out &&
          rows>0 && rows<=1024 && eps>0.f && std::isfinite(eps) && std::isfinite(factor) &&
          (variant==0 || variant==1));
  if(variant==0)post_attention_preload<0><<<rows,threads,0,s>>>(att_raw,residual,
      post_weight,dense_weight,moe_weight,router_scale,residual_out,dense_out,moe_out,router_out,2816,eps,factor);
  else post_attention_preload<1><<<rows,threads,0,s>>>(att_raw,residual,
      post_weight,dense_weight,moe_weight,router_scale,residual_out,dense_out,moe_out,router_out,2816,eps,factor);
  checked();
}
void fast_ffn_finish(const float* dense_raw, const float* moe_raw,
                      const float* residual, const float* dense_weight,
                      const float* moe_weight, const float* final_weight,
                      const float* layer_scale, float* out, int rows, int cols,
                      float eps, hipStream_t s) {
  require(dense_raw && moe_raw && residual && dense_weight && moe_weight &&
          final_weight && layer_scale && out && rows > 0 && rows <= 512 &&
          cols == 2816 && eps > 0.f && std::isfinite(eps));
  ffn_finish<false><<<rows, threads, 0, s>>>(dense_raw, moe_raw, residual,
      dense_weight, moe_weight, final_weight, layer_scale, out, cols, eps,
      nullptr, nullptr, nullptr, 0);
  checked();
}
void fast_ffn_finish_next_norm(const float* dense_raw, const float* moe_raw,
                                const float* residual, const float* dense_weight,
                                const float* moe_weight, const float* final_weight,
                                const float* layer_scale, const float* next_weight,
                                float* out, float* next_norm, int rows, int cols,
                                float eps, hipStream_t s) {
  require(dense_raw && moe_raw && residual && dense_weight && moe_weight &&
          final_weight && layer_scale && next_weight && out && next_norm &&
          out != next_norm && rows > 0 && rows <= 512 && cols == 2816 &&
          eps > 0.f && std::isfinite(eps));
  ffn_finish<false, true><<<rows, threads, 0, s>>>(dense_raw, moe_raw, residual,
      dense_weight, moe_weight, final_weight, layer_scale, out, cols, eps,
      nullptr, nullptr, nullptr, 0, next_weight, next_norm);
  checked();
}
void fast_ffn_finish_next_norm_candidate(
    const float* dense_raw, const float* moe_raw, const float* residual,
    const float* dense_weight, const float* moe_weight, const float* final_weight,
    const float* layer_scale, const float* next_weight,
    float* out, float* next_norm, int rows, int cols, float eps, int variant,
    hipStream_t s) {
  require(dense_raw && moe_raw && residual && dense_weight && moe_weight &&
          final_weight && layer_scale && next_weight && out && next_norm &&
          out!=next_norm && rows>0 && rows<=1024 && cols==2816 &&
          eps>0.f && std::isfinite(eps) && (variant==0 || variant==1));
  if(variant==0)ffn_next_preload<0><<<rows,threads,0,s>>>(dense_raw,moe_raw,residual,
      dense_weight,moe_weight,final_weight,layer_scale,next_weight,out,next_norm,cols,eps);
  else ffn_next_preload<1><<<rows,threads,0,s>>>(dense_raw,moe_raw,residual,
      dense_weight,moe_weight,final_weight,layer_scale,next_weight,out,next_norm,cols,eps);
  checked();
}
void fast_ffn_finish_experts(const float* dense_raw, const float* exdown_raw,
                              const int32_t* ids, const float* expert_scales,
                              const float* route_weights, const float* residual,
                              const float* dense_weight, const float* moe_weight,
                              const float* final_weight, const float* layer_scale,
                              float* out, int rows, int cols, int experts,
                              float eps, hipStream_t s) {
  require(dense_raw && exdown_raw && ids && expert_scales && route_weights &&
          residual && dense_weight && moe_weight && final_weight && layer_scale &&
          out && rows > 0 && rows <= 512 && cols == 2816 && experts > 0 &&
          eps > 0.f && std::isfinite(eps));
  ffn_finish<true><<<rows, threads, 0, s>>>(dense_raw, exdown_raw, residual,
      dense_weight, moe_weight, final_weight, layer_scale, out, cols, eps,
      ids, expert_scales, route_weights, experts);
  checked();
}
void fast_scale_reduce_experts(const float* exdown_raw, const int32_t* ids,
                                const float* scales, const float* route_weights,
                                float* moe_raw, int rows, int experts, hipStream_t s) {
  require(exdown_raw && ids && scales && route_weights && moe_raw &&
          exdown_raw != moe_raw && rows > 0 && rows <= 1024 && experts > 0);
  if ((reinterpret_cast<uintptr_t>(exdown_raw) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(moe_raw) & 15) == 0) {
    scale_reduce_experts_vec4<<<dim3(11, rows), 64, 0, s>>>(
        exdown_raw, ids, scales, route_weights, moe_raw, experts);
  } else {
    scale_reduce_experts<<<dim3(11, rows), threads, 0, s>>>(
        exdown_raw, ids, scales, route_weights, moe_raw, experts);
  }
  checked();
}
void fast_norm_residual(const float* x, const float* weight, const float* residual,
                        float* out, int rows, int cols, float eps,
                        const float* device_layer_scale, hipStream_t s) {
  require(x && residual && out && rows > 0 && cols == 2816 &&
          eps > 0.f && std::isfinite(eps));
  norm_hidden_ordered<OrderedOp::residual><<<rows, threads, 0, s>>>(
      x, weight, out, cols, eps, 1.f, residual, device_layer_scale);
  checked();
}
size_t rope_tables_workspace_bytes(int batch) {
  require(batch > 0 && batch <= 1024);
  return size_t(batch) * 768 * sizeof(float);
}
void prepare_rope_tables(const uint32_t* positions, int batch, float* sincos,
                          const float* full_factors, hipStream_t s) {
  (void)rope_tables_workspace_bytes(batch);
  require(positions && sincos);
  rope_tables<<<dim3(2, batch), 256, 0, s>>>(
      positions, sincos, full_factors, 256, 512, 10000., 1000000.);
  checked();
}
void fast_qk_rope(float* q, float* k, int batch, int query_heads, int kv_heads,
                   int head_dim, const float* sincos, hipStream_t s) {
  require(q && k && sincos && q != k && batch > 0 && batch <= 1024 &&
          query_heads > 0 && query_heads <= 65535 && kv_heads > 0 && kv_heads <= 65535 &&
          (head_dim == 256 || head_dim == 512));
  qk_rope_table<<<dim3(query_heads + kv_heads, batch), head_dim / 2, 0, s>>>(
      q, k, sincos, query_heads, kv_heads, head_dim);
  checked();
}
void prefill_key_rope(float* k,int batch,int heads,int dim,const float* tables,hipStream_t stream) {
  require(k && tables && batch>0 && batch<=1024 && heads>0 && heads<=65535 && (dim==256 || dim==512));
  qk_rope_table<<<dim3(heads,batch),dim/2,0,stream>>>(nullptr,k,tables,0,heads,dim);
  checked();
}
} // namespace g4::gpu
