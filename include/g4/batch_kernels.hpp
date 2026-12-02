#pragma once
#include "g4/kernels.hpp"

namespace g4::gpu {
// Native batched decode and prefill helpers. Device pointers only; enqueue without allocation,
// host reads, or synchronization. Configure set_linear_backend before capture.
// Batch is 1..1024 for prefill; the decode model enforces at most 4 sessions. All buffers are disjoint unless explicitly allowed below.
// Invalid host arguments throw invalid_argument; invalid device IDs yield NaN.
// Embedding is unscaled, matching embedding_q4. ids[N], out[N,cols].
void embedding_batch_q4(const void *w, const uint32_t *ids, float *out,
                        int vocab, int cols, int batch, hipStream_t stream = nullptr);
// x/out[N,heads,head_dim]; positions[N]. x==out allowed; factors may be null.
void rope_batch_neox(const float *x, float *out, int batch, int heads,
                     int head_dim, int rotary_dim, const uint32_t *positions,
                     double base, const float *factors = nullptr,
                     hipStream_t stream = nullptr);
// Shared w[rows,cols], x[N,cols], out[N,rows].
void f32_matvec_batch(const float *w, const float *x, float *out, int rows,
                      int cols, int batch, hipStream_t stream = nullptr);
// logits[N,experts], ids/weights[N,8]. Any nonfinite row => -1 IDs/NaN weights.
void top8_batch(const float *logits, int experts, int32_t *ids, float *weights,
                int batch, hipStream_t stream = nullptr);
// w[experts,rows,cols], ids[N,8], out[N,8,rows].
// x[N,cols] or x[N,8,cols] when per_expert_input is true.
void expert_batch_q4(const void *w, const float *x, const int32_t *ids,
                     float *out, int experts, int rows, int cols, int batch,
                     bool per_expert_input, hipStream_t stream = nullptr);
// gate_up[N,8,2*width] => out[N,8,width]; gate precedes up in each row.
void gelu_expert(const float *gate_up, float *out, int batch, int width = 704,
                 hipStream_t stream = nullptr);
// weights/out[N,8], scales[experts]. weights==out allowed.
void scale_gather_batch(const float *weights, const float *scales,
                         const int32_t *ids, float *out, int experts, int batch,
                         hipStream_t stream = nullptr);
// x/out[N,8,hidden]. Round each expert output times its scale before routing
// weighting, matching the model's operation order. x==out is allowed.
void scale_expert_outputs(const float *x, const float *scales, const int32_t *ids,
                          float *out, int experts, int batch, int hidden,
                          hipStream_t stream = nullptr);
// x[N,8,hidden], weights[N,8], out[N,hidden].
void reduceexpert(const float *x, const float *weights, float *out, int batch,
                   int hidden, hipStream_t stream = nullptr);
// x[N,vocab] => ids[N], optional values[N]. Strict finite check before softcap.
// Ties after softcap choose the earliest index. Invalid row => -1 / NaN.
void argmax_batch_checked(const float *x, int vocab, int32_t *ids, int batch,
                           float *values = nullptr, float softcap = 30.f,
                           hipStream_t stream = nullptr);
// Hybrid offload helpers: execute ONLY resident expert slots (num_hot <= n*8) and scatter
// directly into exact exdown[(row*8 + topk_idx) * cols] positions, preserving exact FP32 sum order.
void expert_q4_indexed_gate_up_gelu(const void *w_slots, const float *x,
                                    const int32_t *hot_tok_ids, const int32_t *hot_slot_ids,
                                    float *out_act, int num_hot, int num_slots,
                                    int inter_dim, int hidden_dim, hipStream_t stream = nullptr,
                                    const void *const *weight_ptrs = nullptr);
void expert_q4_indexed_down(const void *w_slots, const float *act,
                            const int32_t *hot_slot_ids, const int32_t *hot_out_slots,
                            float *exdown, int num_hot, int num_slots,
                            int hidden_dim, int inter_dim, hipStream_t stream = nullptr,
                            const void *const *weight_ptrs = nullptr);
void scatter_rows_f32(const float *src, const int32_t *dst_slots, float *dst,
                      int count, int cols, hipStream_t stream = nullptr);
} // namespace g4::gpu
