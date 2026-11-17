#pragma once
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace g4::gpu {
// All pointers are device pointers. Calls enqueue on stream; no allocation or
// sync. Invalid host shapes throw invalid_argument; launch failures throw
// runtime_error. Buffers must not overlap except elementwise ops, RMSNorm, and
// RoPE allow x==out. Q4_0 rows contain cols/32 consecutive 18-byte blocks: fp16
// scale then 16 bytes, low nibbles for columns 0..15, high for 16..31,
// subtracting 8.
// Process-wide Q4 dispatch only; F32 and other kernels are unchanged.
// Configure outside graph capture. Captured graphs retain their chosen kernels.
// wave32 requires warpSize==32 on the current device; no fallback is performed.
// The validated device must remain current for subsequent wave32 launches.
enum class LinearBackend { reference, wave32, packed4 };
void set_linear_backend(LinearBackend backend);
LinearBackend linear_backend() noexcept;
const char *linear_backend_name() noexcept;
void q4_matvec(const void *w, const float *x, float *out, int rows, int cols,
               hipStream_t stream = nullptr);
// x[batch,cols], out[batch,rows], shared row-major weights.
void q4_matvec_batch(const void *w, const float *x, float *out, int rows,
                     int cols, int batch, hipStream_t stream = nullptr);
void f32_matvec(const float *w, const float *x, float *out, int rows, int cols,
                hipStream_t stream = nullptr);
void embedding_q4(const void *w, float *out, int vocab, int cols,
                  uint32_t token, hipStream_t stream = nullptr);
// Independent contiguous rows; null weight means unweighted, direct weight (no
// +1).
void rms_norm(const float *x, const float *weight, float *out, int rows,
              int cols, float eps, hipStream_t stream = nullptr);
void scale(const float *x, float factor, float *out, size_t n,
           hipStream_t stream = nullptr);
// Device scalar broadcast: out[i] = x[i] * factor[0]. factor must not alias
// out.
void scale_device(const float *x, const float *factor, float *out, size_t n,
                  hipStream_t stream = nullptr);
// out[i] = x[i] * scales[ids[i]], for n selected experts. x==out is allowed.
// Invalid device IDs produce NaN without reading scales out of bounds.
void gather_mul(const float *x, const float *scales, const int32_t *ids,
                float *out, int n, int scale_count,
                hipStream_t stream = nullptr);
void add(const float *x, const float *y, float *out, size_t n,
         hipStream_t stream = nullptr);
void mul(const float *x, const float *y, float *out, size_t n,
         hipStream_t stream = nullptr);
void gelu_gate(const float *gate, const float *up, float *out, size_t n,
               hipStream_t stream = nullptr);
// Each head rotates its first rotary_dim elements in NeoX half-split pairs.
// angle = uint32 position * pow(base,-2*pair/rotary_dim) / factors[pair].
// factors may be null; supplied factors must be finite and positive.
// Remaining head elements are copied unchanged.
void rope_neox(const float *x, float *out, int heads, int head_dim,
               int rotary_dim, uint32_t position, double base,
               const float *factors = nullptr, hipStream_t stream = nullptr);
// Descending logits, earliest index breaks ties; softmax only over selected 8.
// Any nonfinite input invalidates routing: all IDs=-1 and all weights=NaN.
void top8(const float *logits, int experts, int32_t *ids, float *weights,
          hipStream_t stream = nullptr);
// w[experts,rows,cols], ids[selected]. x is shared or x[selected,cols].
// Invalid device IDs yield NaN rows (never read out of bounds).
void expert_q4(const void *w, const float *x, const int32_t *ids, float *out,
               int experts, int selected, int rows, int cols, bool per_expert_x,
               hipStream_t stream = nullptr);
void expert_reduce(const float *x, const float *weights, float *out,
                   int selected, int rows, hipStream_t stream = nullptr);
// Output device index and optional transformed maximum. NaNs ignored; all NaN
// => -1.
void argmax(const float *x, int n, int32_t *index, float *value = nullptr,
            float softcap = 0, hipStream_t stream = nullptr);

// Production selection: reject ANY NaN or +/-Inf in the original logits,
// before softcap. Invalid input produces index=-1 and optional value=NaN.
void argmax_checked(const float *x, int n, int32_t *index,
                    float *value = nullptr, float softcap = 0,
                    hipStream_t stream = nullptr);

struct Attention {
  int query_heads = 0, kv_heads = 0, key_dim = 0, value_dim = 0;
  uint32_t query_position = 0;
  uint32_t kv_begin = 0, kv_end = 0; // Absolute half-open resident range.
  uint32_t capacity = 0;
  uint32_t window = 0; // 0: full causal; otherwise position >= query+1-window.
  bool ring = false; // ring slot = absolute position % capacity; linear slot =
                     // position.
  int chunk_size = 256;
  const uint32_t* device_position = nullptr;
};
// Q[query_heads,key_dim], K[capacity,kv_heads,key_dim], V[...,value_dim].
// Unscaled QK dot product. Dimensions independently support 256 and 512.
// Scratch holds per-head per-chunk (max,sum,unnormalized value vector).
// Empty causal ranges produce zero. No full logits materialization.
// Caller guarantees resident slots match [kv_begin,kv_end) and finite Q/K/V.
// At most 65535 chunks; use a larger chunk_size for longer ranges.
size_t attention_workspace_bytes(const Attention &a);
void attention_decode(const float *q, const __half *k, const __half *v,
                      float *out, void *workspace, size_t workspace_bytes,
                      const Attention &a, hipStream_t stream = nullptr);
// Higher precision diagnostic storage; arithmetic and layout match FP16.
void attention_decode(const float *q, const float *k, const float *v,
                      float *out, void *workspace, size_t workspace_bytes,
                      const Attention &a, hipStream_t stream = nullptr);
// Copies one token, selecting the same ring/linear slot convention as
// attention.
void kv_copy(const float *k, const float *v, __half *cache_k, __half *cache_v,
             int kv_heads, int key_dim, int value_dim, uint32_t position,
             uint32_t capacity, bool ring, hipStream_t stream = nullptr);
void kv_copy(const float *k, const float *v, float *cache_k, float *cache_v,
             int kv_heads, int key_dim, int value_dim, uint32_t position,
             uint32_t capacity, bool ring, hipStream_t stream = nullptr);
void kv_copy_dynamic(const float* k,const float* v,void* cache_k,void* cache_v,
                     int heads,int dim,const uint32_t* position,uint32_t capacity,
                     bool ring,bool fp32,hipStream_t stream = nullptr);
// Preserve untyped-null validation calls after adding storage overloads.
inline void attention_decode(const float *q, std::nullptr_t, std::nullptr_t,
                             float *out, void *workspace, size_t bytes,
                             const Attention &a, hipStream_t stream = nullptr) {
  attention_decode(q, static_cast<const __half *>(nullptr),
                   static_cast<const __half *>(nullptr), out, workspace, bytes, a, stream);
}
inline void kv_copy(const float *k, const float *v, std::nullptr_t, std::nullptr_t,
                    int kv_heads, int key_dim, int value_dim, uint32_t position,
                    uint32_t capacity, bool ring, hipStream_t stream = nullptr) {
  kv_copy(k, v, static_cast<__half *>(nullptr), static_cast<__half *>(nullptr),
          kv_heads, key_dim, value_dim, position, capacity, ring, stream);
}
} // namespace g4::gpu
