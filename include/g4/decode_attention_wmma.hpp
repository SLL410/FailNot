#pragma once
#include "g4/fast_attention.hpp"

namespace g4::gpu {
// Bounded gfx1100/wave32 experiment, never selected by the default dispatcher.
// Full attention only: QH16/KVH2/D512, 1..4 device positions, explicit splits
// 32/64/128. FP32 Q/output, unchanged FP16 K/V and FastAttention cache offsets.
// Q and probabilities use FP16 hi + lo/256 with FP32 WMMA accumulators and
// softmax. This approximation requires numerical validation before model use.
// Scratch is exactly native [query,head,split,514] (max,sum,unnormalized output).
// All buffers are disjoint; scratch/Q/output/positions/status are 4-byte
// aligned, K/V are half aligned. Cache offsets are measured in half elements.
// Caller clears status before a sequence and checks it after completion.
// FastAttentionWmmaStatus flags are sticky; invalid positions, nonfinite Q,
// abs(Q)>65504, or nonfinite arithmetic yield NaNs for affected heads.
// No allocation, synchronization, host position readback, or status reset.
size_t decode_attention_wmma_workspace_bytes(const FastAttention &a);
void decode_attention_wmma(const float *q, const __half *k, const __half *v,
                           const uint32_t *positions, float *out, void *scratch,
                           size_t bytes, const FastAttention &a, uint32_t *status,
                           hipStream_t stream = nullptr);
} // namespace g4::gpu
