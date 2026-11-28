#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace g4::gpu {
struct DecodeQkv {
  int batch = 1, query_heads = 16, kv_heads = 0, head_dim = 0;
  uint32_t capacity = 0;
  bool ring = false;
  bool value_from_key = false;
  float eps = 1e-6f;
};
// gfx1100/wave32. Q[batch,query_heads,dim], K/V[batch,kv_heads,dim].
// Independent original 256-thread RMS variances, direct learned Q/K weights
// [dim] (nullable), unweighted V. Prepared tables[batch,768] match fast_misc:
// local 128 {sin,cos} pairs, then full 256 pairs. NeoX rotation covers Q/K.
// All outputs are FP32. Output Q is required; K/V outputs may be null when
// only cache is consumed. Corresponding input/output in-place is supported.
// Other input/output overlaps are forbidden. value_from_key ignores V input:
// the K block normalizes raw K into V before overwriting K, without a copy or
// a cross-block race. K and V outputs must remain disjoint.
// Cache[capacity,kv_heads,dim], position from device positions[batch]. Optional
// device cache_offsets[batch] are element offsets into each cache allocation;
// null selects contiguous per-row caches at row*capacity*kv_heads*dim.
// Invalid linear positions skip cache writes. Ring slots use position%capacity.
// Weights, tables, positions, offsets and caches are disjoint from activations;
// cache row ranges must be disjoint. No allocation, scratch, host read or sync.
void fast_qkv_transform(const float *q, const float *k, const float *v,
                         float *out_q, float *out_k, float *out_v,
                         __half *cache_k, __half *cache_v,
                         const uint32_t *positions, const float *rope_tables,
                         const float *q_weight, const float *k_weight,
                         const DecodeQkv &a, const uint64_t *cache_offsets = nullptr,
                         hipStream_t stream = nullptr);
void fast_qkv_transform(const float *q, const float *k, const float *v,
                         float *out_q, float *out_k, float *out_v,
                         float *cache_k, float *cache_v,
                         const uint32_t *positions, const float *rope_tables,
                         const float *q_weight, const float *k_weight,
                         const DecodeQkv &a, const uint64_t *cache_offsets = nullptr,
                         hipStream_t stream = nullptr);
// Decode rows share one allocation. Offsets are element counts in input
// order, copied into kernel arguments during graph capture.
struct DecodeCacheRows { uint64_t offsets[4]{}; };
void fast_qkv_cache_batch(float *q, const float *k, const float *v, void *cache_k, void *cache_v,
                          const uint32_t *positions, const float *tables,
                          const float *q_weight, const float *k_weight,
                          const DecodeQkv &shape, const DecodeCacheRows &rows,
                          bool fp32, hipStream_t stream);
// Compact in-place integration; typed APIs above also support separate outputs
// and device cache offsets. fp32 selects the existing cache storage format.
void fast_qkv_transform(float *q, float *k, float *v, void *cache_k, void *cache_v,
                         const uint32_t *positions, const float *rope_tables,
                         const float *q_weight, const float *k_weight,
                         int batch, int query_heads, int kv_heads, int head_dim,
                         uint32_t capacity, bool ring, bool fp32,
                         bool value_from_key = false, hipStream_t stream = nullptr);
} // namespace g4::gpu
