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
  // Optional shared paged global KV table (64 tokens/page; global ring=false only).
  const int32_t *page_table = nullptr;
  uint32_t page_table_stride = 0;
  uint32_t page_sessions[4] = {0, 1, 2, 3};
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
// Opt-in local decode: D256 QH16 KVH8, fixed S32, ring capacity 1535.
// C1/2/4; C2/4 require independent caches. Same FP32 scratch/output bits
// and reduction order as fast_attention. V and session offsets must be
// half2 aligned. No default dispatch change, allocation or synchronization.
void fast_attention_local32(const float* q, const __half* k, const __half* v,
                            const uint32_t* positions, float* out, void* scratch,
                            size_t bytes, const FastAttention& a,
                            hipStream_t stream = nullptr);
// Single-launch local SWA decode: D256 QH16 KVH8 W1024, B=1..4, splits 1..32.
// Uses 128-bit coalesced uint4 K/V loads, per-wave online softmax (zero intra-loop
// barriers), 4-wave LDS merge, and lock-free agent-scope last-block merge across
// splits to eliminate the separate merge_attention dispatch.
// counters[queries * 8] must be zeroed ONCE before first use/capture; the last
// finishing split for each (row, kv_head) merges both query heads and resets its
// counter to 0 (safe for HIP Graph replay). Requires 16-byte aligned K/V bases
// and cache_row_offsets divisible by 8. All arithmetic and outputs are FP32.
// QK uses a lane*8+d dimension order and per-wave online softmax, so results
// are NOT bitwise equal to fast_attention; gate on FP64-oracle tolerance.
void fast_attention_local_single(const float* q, const __half* k, const __half* v,
                                 const uint32_t* positions, float* out, void* scratch,
                                 size_t bytes, const FastAttention& a,
                                 uint32_t* counters, hipStream_t stream = nullptr);
// Zero-LDS, zero-inner-barrier 2-wave-per-KV-head local SWA decode (D=256,
// QH=16, KVH=8, W=1024, B=1..4, splits 1..32). Both query heads sharing 1 KV
// head execute on the same CU (64 threads, 0 B LDS, 0 barriers, ~48 VGPRs,
// 16 waves/SIMD) with coalesced 128-bit uint4 K/V loads and 4-key FP32 online
// softmax, followed by merge_attention<256> when splits>1. Identical per-head
// FP32 math across B=1..4 preserves B=1==B=4 and graph==eager bitwise parity.
void fast_attention_local_wave2(const float* q, const __half* k, const __half* v,
                                const uint32_t* positions, float* out, void* scratch,
                                size_t bytes, const FastAttention& a,
                                hipStream_t stream = nullptr);
// Vectorized uint4-K / 8-key-V local32 decode (D=256, QH=16, KVH=8, W=1024,
// S=32, B=1..4). Keeps the proven local32_partial 128-thread, 4-wave, 528 B
// LDS, 16 waves/SIMD, 1-expf/key layout while upgrading K loads to coalesced
// 128-bit uint4 (8x fewer K load instructions, 4-key prefetch, dual-issue FMAs),
// V loads to 8-key half2 prefetch, and a hoisted contiguous non-wrap fast path.
// Identical per-head FP32 math across B=1..4 preserves B=1==B=4 and graph==eager
// bitwise parity.
void fast_attention_local32_u4(const float* q, const __half* k, const __half* v,
                               const uint32_t* positions, float* out, void* scratch,
                               size_t bytes, const FastAttention& a,
                               hipStream_t stream = nullptr);

// Wave 6 resident-CTA persistent Attention mega-kernel: collapses all 5 decode
// attention stages per layer (QKV Q4_0 proj -> QK-RMSNorm + NeoX RoPE + FP16 KV
// scatter -> Local32 / Global GQA partial -> Split Merge -> Attn Output Q4_0 proj)
// into ONE launch per layer (-120 dispatches/step across 30 layers).
// Fixed Gemma 4 26B-A4B dimensions: H=2816, QH=16, batch=1..4;
// Local (full=false): D=256, KVH=8, W=1024, ring=true, splits=32;
// Global (full=true): D=512, KVH=2, W=0, ring=false, shared V=K, splits=1..128 (default 96).
// grid_sync points to 2 device uint32_t words initialized to 0 ONCE by caller
// (monotonic epoch + self-resetting arrival counter; HIP Graph replay safe).
struct PersistentAttnParams {
  const float *norm_in = nullptr;         // [B, 2816]
  const void *q_w = nullptr;              // Q4_0 [16*D, 2816]
  const void *k_w = nullptr;              // Q4_0 [KVH*D, 2816]
  const void *v_w = nullptr;              // Q4_0 [KVH*D, 2816] (nullptr when full=true)
  const void *out_w = nullptr;            // Q4_0 [2816, 16*D]
  const float *q_norm_w = nullptr;        // F32 [D]
  const float *k_norm_w = nullptr;        // F32 [D]
  const uint32_t *positions = nullptr;    // [B]
  const float *rope_tables = nullptr;     // [B, 768]
  float *q_buf = nullptr;                 // [B, 16*D]
  float *k_buf = nullptr;                 // [B, KVH*D]
  float *v_buf = nullptr;                 // [B, KVH*D] (unused when full=true)
  __half *cache_k = nullptr;              // FP16 KV cache base (min session)
  __half *cache_v = nullptr;              // FP16 KV cache base (min session)
  float *att_buf = nullptr;               // [B, 16*D]
  float *scratch = nullptr;               // FP32 [B, 16, splits, D+2]
  size_t scratch_bytes = 0;
  float *out = nullptr;                   // [B, 2816]
  uint32_t *grid_sync = nullptr;          // 2 zero-initialized device uint32_t words
  uint64_t cache_row_offsets[4] = {};     // element offsets when separate_caches
  int batch = 1;
  bool full = false;
  bool separate_caches = false;
  uint32_t capacity = 0;
  uint32_t position_upper_bound = 0;
  uint32_t kv_begin = 0;
  int splits = 0;                         // 0 -> 32 (local) or 96 (global)
  float eps = 1e-6f;
};
void decode_persistent_attn_layer(const PersistentAttnParams &params,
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
