#pragma once
#include "g4/kernels.hpp"
#include "g4/kv_format.hpp"

namespace g4::gpu {
struct BidirSpan {
  uint32_t begin = 0;
  uint32_t end = 0;
};
static constexpr int kMaxBidirSpans = 16;

// Device buffers only; no allocation or synchronization. All buffers disjoint.
// Q/out[N,query_heads,key_dim/value_dim], cache[capacity,kv_heads,dim].
// All prefix and chunk KV must be written before attention. Finite Q/K/V required.
struct PrefillAttention {
  int query_heads = 0, kv_heads = 0, key_dim = 0, value_dim = 0;
  uint32_t start_position = 0;
  int N = 0; // 1..512 contiguous query positions.
  uint32_t kv_begin = 0, kv_end = 0; // kv_end == start_position + N (or >= start_position + N with bidir).
  uint32_t capacity = 0, window = 0; // window is 0 (full) or 1024.
  bool ring = false;
  int max_splits = 32; // 1..64; splits=min(max_splits,ceil(resident range/256)).
  // Optional intra-image bidirectional span(s) (absolute half-open positions).
  // Use either legacy single-span [bidir_begin, bidir_end) or sorted, non-overlapping
  // bidir_spans[0..bidir_span_count). Allowed only on local sliding-window layers (window == 1024).
  // Exact Gemma 4 local mask:
  //   allow(q, k) = ((k <= q) || same_image_span(q, k)) && (q - k < window).
  uint32_t bidir_begin = 0, bidir_end = 0;
  uint32_t bidir_span_count = 0;
  BidirSpan bidir_spans[kMaxBidirSpans]{};
  // Optional split history + staged K/V for local layers (window == 1024):
  // Positions inside [stage_begin, stage_begin + stage_count) read from stage_k/stage_v
  // at index (pos - stage_begin); all other positions read from k/v (ring/linear).
  const void *stage_k = nullptr;
  const void *stage_v = nullptr;
  uint32_t stage_begin = 0;
  uint32_t stage_count = 0;
};
// chunk_size=ceil(resident range/splits). QK is unscaled, matching decode.
// FP32 scratch[N,query_heads,splits,value_dim+2]; no logits materialization.
// Ring requires window=1024 and capacity >= min(kv_end,window+N-1) (or >= kv_end-first with bidir).
// Linear storage requires capacity >= kv_end. Invalid arguments throw.
size_t attention_prefill_workspace_bytes(const PrefillAttention &a);
void attention_prefill(const float *q, const __half *k, const __half *v,
                       float *out, void *scratch, size_t scratch_bytes,
                       const PrefillAttention &a, hipStream_t stream = nullptr);
void attention_prefill(const float *q, const float *k, const float *v,
                       float *out, void *scratch, size_t scratch_bytes,
                       const PrefillAttention &a, hipStream_t stream = nullptr);

// Wave32 online-softmax local sliding-window attention (QH=16, KVH=8, D=256, W=1024)
// supporting intra-image bidirectional masking and optional split history + staged K/V:
//   - Positions outside [stage_begin, stage_begin + stage_count) read from hist_k/hist_v
//     (ring or linear, capacity hist_capacity).
//   - Positions inside [stage_begin, stage_begin + stage_count) read from contiguous
//     stage_k/stage_v at index (pos - stage_begin).
// Supports all KvFormat combinations (f16, f32, q8_0, q4_0) and arbitrary image span lengths
// (including 560 and 1120 tokens) without overflowing or corrupting the local ring buffer.
// Optional scratch enables split-K; scratch==nullptr or scratch_bytes==0 runs single-pass (splits=1).
struct LocalBidirAttention {
  uint32_t start_position = 0;
  int N = 0;
  uint32_t kv_begin = 0;
  uint32_t kv_end = 0;
  uint32_t hist_capacity = 0;
  bool hist_ring = true;
  uint32_t stage_begin = 0;
  uint32_t stage_count = 0;
  uint32_t window = 1024;
  uint32_t bidir_begin = 0;
  uint32_t bidir_end = 0;
  uint32_t bidir_span_count = 0;
  BidirSpan bidir_spans[kMaxBidirSpans]{};
  KvFormat k_fmt = KvFormat::f16;
  KvFormat v_fmt = KvFormat::f16;
};
void attention_prefill_local_bidir(const float *q,
                                   const void *hist_k, const void *hist_v,
                                   const void *stage_k, const void *stage_v,
                                   float *out, void *scratch, size_t scratch_bytes,
                                   const LocalBidirAttention &a,
                                   hipStream_t stream = nullptr);

// Copies `count` KV-formatted token rows from linear stage_k/stage_v[src_offset..] into
// ring or linear cache_k/cache_v starting at absolute position `dst_start_pos`.
void kv_commit_staged_to_cache(const void *stage_k, const void *stage_v,
                               void *cache_k, void *cache_v,
                               KvFormat k_fmt, KvFormat v_fmt,
                               int kv_heads, int head_dim,
                               uint32_t src_offset, uint32_t dst_start_pos,
                               uint32_t count, uint32_t capacity, bool ring,
                               hipStream_t stream = nullptr);

// k/v[N,kv_heads,key_dim/value_dim]. FP32 cache preserves activations exactly.
// Ring copy requires capacity >= N; attention enforces its stronger window bound.
void kv_copy_prefill(const float *k, const float *v, __half *cache_k, __half *cache_v,
                     int kv_heads, int key_dim, int value_dim,
                     uint32_t start_position, int N, uint32_t capacity, bool ring,
                     hipStream_t stream = nullptr);
void kv_copy_prefill(const float *k, const float *v, float *cache_k, float *cache_v,
                     int kv_heads, int key_dim, int value_dim,
                     uint32_t start_position, int N, uint32_t capacity, bool ring,
                     hipStream_t stream = nullptr);
} // namespace g4::gpu
