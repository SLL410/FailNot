#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::gpu {
// Experimental N=1 WMMA. w[experts,rows,cols] stays packed Q4_0. ids may be
// null (expert 0); x[b*input_stride], with stride=0 for shared X. Output[b,rows].
// Every decoded weight must round-trip through half exactly; status bits:
// 1 invalid expert ID, 2 nonfinite input/output, 4 input half overflow,
// 8 inexact weight. Status is required, sticky, and never cleared here.
// Activation = half(X)+half(256*(X-half(X)))/256; both terms accumulate FP32.
// Must pass independent numerical acceptance before model integration.
void decode_q4_wmma_vector(const void* weights, const float* x, float* out,
                            int rows, int cols, int batch, const int32_t* ids,
                            int experts, size_t input_stride, uint32_t* status,
                            hipStream_t stream=nullptr);
// Independent expert epilogue candidates below retain original FP32 packed-Q4
// arithmetic. These two epilogues do not issue WMMA or downcast X.
// Device buffers are disjoint, packed weights two-byte aligned, floats aligned.
// No allocation, device query, synchronization or hidden global state; caller
// validates wave32 gfx1100 before capture. Invalid device IDs produce NaN.
// These entry points are opt-in until same-build/full-model gates pass.
// w[experts,2*hidden,cols] contains gate rows then up rows. x[cols] is shared
// by selected expert IDs. out[selected,hidden] is GELU(gate)*up, with the
// repository's tanh-GELU equation and packed4 FP32 reduction boundary.
void decode_q4_expert_gate_up(const void* w, const float* x, const int32_t* ids,
                               float* out, int experts=128, int selected=8,
                               int hidden=704, int cols=2816,
                               hipStream_t stream=nullptr);
// Bounded batch 1..4, sharing w. x[batch,cols], ids[batch,selected],
// out[batch,selected,hidden]. Grid z selects the token; arithmetic is identical
// to the single-token entry point, which forwards here with batch=1.
void decode_q4_expert_gate_up_batch(const void* w, const float* x, const int32_t* ids,
                                     float* out, int experts, int selected,
                                     int hidden, int cols, int batch,
                                     hipStream_t stream=nullptr);
// w[experts,rows,cols], x[selected,cols], scales[experts]. Writes
// out[selected,rows] = FP32(gemv) * scales[ids]. Routing probability reduction
// must happen afterward, preserving the existing scale rounding boundary.
// Uses the validated packed4 rows4 reduction order for each output row.
void decode_q4_expert_down_scaled(const void* w, const float* x, const int32_t* ids,
                                   const float* scales, float* out,
                                   int experts=128, int selected=8,
                                   int rows=2816, int cols=704,
                                   hipStream_t stream=nullptr);
// C1 fused down projection and ordered reduction of exactly eight selections.
// w[experts,rows,cols] is original Q4_0; x[8,cols], ids[8], scales[experts],
// route[8], out[rows]. No exdown intermediate or scratch allocation is needed.
// One wave per selected expert preserves packed4's per-row FP32 FMA/shuffle
// order. Then round(dot*scale) before fmaf(route,scaled,acc) in selection order
// 0..7, exactly matching fast_scale_reduce_experts. Invalid IDs yield NaN.
// Device/layout/lifetime contracts above apply. rows_per_cta is 2, 4, or 8;
// these are bounded tuning candidates, not changes to arithmetic semantics.
void decode_q4_expert_down_reduce(const void* w, const float* x, const int32_t* ids,
                                   const float* scales, const float* route, float* out,
                                   int experts=128, int rows=2816, int cols=704,
                                   int rows_per_cta=4, hipStream_t stream=nullptr);
// Bounded batch 1..4, sharing w and scales. x[batch,8,cols], ids[batch,8],
// route[batch,8], out[batch,rows]. Grid y selects the token. The same ordered
// scale/reduction and invalid-ID NaN behavior apply; the C1 API forwards here.
void decode_q4_expert_down_reduce_batch(const void* w, const float* x, const int32_t* ids,
                                         const float* scales, const float* route, float* out,
                                         int experts, int rows, int cols, int rows_per_cta,
                                         int batch, hipStream_t stream=nullptr);
} // namespace g4::gpu
