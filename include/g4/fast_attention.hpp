#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace g4::gpu {
struct FastAttention {
  int query_heads = 16, kv_heads = 0, key_dim = 0, value_dim = 0;
  int queries = 1;
  uint32_t capacity = 0;
  uint32_t position_upper_bound = 0; // Optional exclusive bucket; 0 uses capacity.
  uint32_t kv_begin = 0;
  uint32_t window = 0; // 0 or 1024.
  bool ring = false;
  int splits = 0; // 0: automatic (cap 32); explicit 1..128, fixed during replay.
  bool separate_caches = false;
  uint64_t cache_row_offsets[4] = {}; // Elements, applied to both K and V bases.
};

// gfx1100/wave32. Unscaled QK, FP32 arithmetic, finite input required.
// Q[queries,query_heads,key_dim], out[queries,query_heads,value_dim].
// K/V[capacity,kv_heads,key_dim/value_dim], positions[queries] on device.
// Each query sees [max(kv_begin,position+1-window),position+1); window=0
// omits the window bound. All visible slots must already contain their KV.
// Ring prefill needs capacity >= min(bucket bound,window+queries-1) and
// consecutive positions. Decode uses queries=1 and may use positions+row.
// A zero bucket allows arbitrary absolute ring positions; capacity must then
// cover window+queries-1. Linear positions are always bounded by capacity.
// Invalid device positions produce NaN output without reading KV out of bounds.
// Scratch is FP32 [queries,query_heads,splits,value_dim+2] = (max,sum,value).
// Buffers must be disjoint. No allocation, host device read, or synchronization.
// separate_caches: queries=1..4 independent decoder sessions, each with its own
// position and cache. K/V point at the minimum session's common bases; offsets
// are element counts (not bytes) and may be nonmonotonic in query-row order.
// Each session uses the same capacity/layout; ring capacity covers only its
// window. With separate_caches=false, offsets are ignored and prefill is unchanged.
int fast_attention_splits(const FastAttention &a);
size_t fast_attention_workspace_bytes(const FastAttention &a);
// Capacity-only conservative sizing for equal key/value dimensions and either
// window mode. No host position bound needed. Returns 0 for single split.
size_t fast_attention_workspace_bytes(int queries, int heads, int dim,
                                      uint32_t capacity);
// Explicit decode ablation, never selected by the default dispatcher.
// Measured on gfx1100: local split16; full split32 (split16 for <=128 bucket).
int fast_attention_decode_candidate_splits(const FastAttention &a);
size_t fast_attention_workspace_bytes(int queries, int heads, int dim,
                                      uint32_t capacity, int splits);
void fast_attention(const float *q, const __half *k, const __half *v,
                    const uint32_t *positions, float *out, void *scratch,
                    size_t scratch_bytes, const FastAttention &a,
                    hipStream_t stream = nullptr);
void fast_attention(const float *q, const float *k, const float *v,
                    const uint32_t *positions, float *out, void *scratch,
                    size_t scratch_bytes, const FastAttention &a,
                    hipStream_t stream = nullptr);
// Explicit ordered V-prefetch experiment, rows is 4 or 8. Same layouts,
// workspace, FP32 expressions, and split order as fast_attention. Preloads V
// rows into registers, then applies their FMAs in original ascending key order.
// Existing automatic dispatch is unchanged. Supports queries=1..512.
void fast_attention_v_prefetch(const float *q, const __half *k, const __half *v,
                               const uint32_t *positions, float *out, void *scratch,
                               size_t bytes, const FastAttention &a, int rows,
                               hipStream_t stream = nullptr);
void fast_attention_v_prefetch(const float *q, const float *k, const float *v,
                               const uint32_t *positions, float *out, void *scratch,
                               size_t bytes, const FastAttention &a, int rows,
                               hipStream_t stream = nullptr);
// C1 wave-per-split experiment. Same scratch format and deterministic merge as
// fast_attention. a.splits must be explicit in 2..32. No default dispatch change.
// Separate caches are rejected by this C1-only experiment.
void fast_attention_split_short(const float *q, const __half *k, const __half *v,
                                const uint32_t *positions, float *out, void *scratch,
                                size_t bytes, const FastAttention &a,
                                hipStream_t stream = nullptr);
void fast_attention_split_short(const float *q, const float *k, const float *v,
                                const uint32_t *positions, float *out, void *scratch,
                                size_t bytes, const FastAttention &a,
                                hipStream_t stream = nullptr);
// Opt-in C1 last-block merge, one dispatch; existing FP32 partial/merge order.
// Requires a.queries=1, explicit a.splits in 2..32, ordinary attention scratch,
// and counters[query_heads] in disjoint device memory. Zero counters ONCE before
// first use/capture. All callers sharing scratch/counters must be serialized.
// Completed kernels reset counters after every head's merge; replay needs no
// clear. Reinitialize after an asynchronous execution failure. No spinning,
// global barrier, allocation, or device-position readback.
// Separate caches are rejected by this C1-only experiment.
void fast_attention_last_block_init(uint32_t *counters, int query_heads,
                                    hipStream_t stream = nullptr);
void fast_attention_last_block(const float *q, const __half *k, const __half *v,
                               const uint32_t *positions, float *out, void *scratch,
                               size_t bytes, const FastAttention &a,
                               uint32_t *counters, hipStream_t stream = nullptr);
void fast_attention_last_block(const float *q, const float *k, const float *v,
                               const uint32_t *positions, float *out, void *scratch,
                               size_t bytes, const FastAttention &a,
                               uint32_t *counters, hipStream_t stream = nullptr);
// Copy K/V[queries,kv_heads,key_dim/value_dim] to positions[queries] on device.
// Ring positions must select distinct slots. Invalid linear positions are skipped.
void fast_kv_copy(const float *k, const float *v, __half *cache_k,
                  __half *cache_v, const uint32_t *positions, int queries,
                  int kv_heads, int key_dim, int value_dim, uint32_t capacity,
                  bool ring, hipStream_t stream = nullptr);
void fast_kv_copy(const float *k, const float *v, float *cache_k,
                  float *cache_v, const uint32_t *positions, int queries,
                  int kv_heads, int key_dim, int value_dim, uint32_t capacity,
                  bool ring, hipStream_t stream = nullptr);

enum FastAttentionWmmaStatus : uint32_t {
  fast_attention_wmma_ok = 0,
  fast_attention_wmma_nonfinite = 1,
  fast_attention_wmma_query_overflow = 2,
  fast_attention_wmma_invalid_position = 4
};
// Experimental 16-query x 64-key gfx1100 tile; FP16 KV only. Q and softmax
// probabilities use high+scaled residual halves; all matrix accumulators,
// softmax statistics and outputs are FP32. This approximates FP32 operands
// and requires independent numerical validation before model use.
// Q must be finite with abs(Q)<=65504. Caller clears status before a sequence
// and checks it after completion; kernels OR flags without resetting them.
// Invalid query rows yield NaN. Layouts/residency match fast_attention.
// No workspace, allocation, host position read, or synchronization. Splits
// must be 0 or 1; the query tile supplies parallelism. Device is gfx1100/wave32.
size_t fast_attention_wmma_workspace_bytes(const FastAttention &a);
void fast_attention_wmma(const float *q, const __half *k, const __half *v,
                         const uint32_t *positions, float *out,
                         const FastAttention &a, uint32_t *status,
                         hipStream_t stream = nullptr);
// Alternative tile with preconverted Q in caller scratch and transposed V
// panels in LDS. Workspace is 256-byte aligned and disjoint from other buffers.
size_t fast_attention_wmma_cached_workspace_bytes(const FastAttention &a);
void fast_attention_wmma(const float *q, const __half *k, const __half *v,
                         const uint32_t *positions, float *out, void *workspace,
                         size_t workspace_bytes, const FastAttention &a,
                         uint32_t *status, hipStream_t stream = nullptr);
} // namespace g4::gpu
