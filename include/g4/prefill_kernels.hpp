#pragma once
#include "g4/kernels.hpp"

namespace g4::gpu {
// Device buffers only; no allocation or synchronization. All buffers disjoint.
// Q/out[N,query_heads,key_dim/value_dim], cache[capacity,kv_heads,dim].
// All prefix and chunk KV must be written before attention. Finite Q/K/V required.
struct PrefillAttention {
  int query_heads = 0, kv_heads = 0, key_dim = 0, value_dim = 0;
  uint32_t start_position = 0;
  int N = 0; // 1..128 contiguous query positions.
  uint32_t kv_begin = 0, kv_end = 0; // kv_end == start_position + N.
  uint32_t capacity = 0, window = 0; // window is 0 (full) or 1024.
  bool ring = false;
  int max_splits = 32; // 1..64; splits=min(max_splits,ceil(resident range/256)).
};
// chunk_size=ceil(resident range/splits). QK is unscaled, matching decode.
// FP32 scratch[N,query_heads,splits,value_dim+2]; no logits materialization.
// Ring requires window=1024 and capacity >= min(kv_end,window+N-1).
// Linear storage requires capacity >= kv_end. Invalid arguments throw.
size_t attention_prefill_workspace_bytes(const PrefillAttention &a);
void attention_prefill(const float *q, const __half *k, const __half *v,
                       float *out, void *scratch, size_t scratch_bytes,
                       const PrefillAttention &a, hipStream_t stream = nullptr);
void attention_prefill(const float *q, const float *k, const float *v,
                       float *out, void *scratch, size_t scratch_bytes,
                       const PrefillAttention &a, hipStream_t stream = nullptr);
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
