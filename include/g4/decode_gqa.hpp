#pragma once
#include "g4/fast_attention.hpp"

namespace g4::gpu {
// Opt-in gfx1100/wave32 full attention: FP32 Q/output, FP16 K/V, D=512,
// QH=16, KVH=2, queries=1..4, window=0, non-ring, explicit splits=32 or 64.
// FastAttention cache offsets and scratch layout apply unchanged. Each CTA
// shares K/V across eight query heads without changing FP32 operation order.
// Scratch size is fast_attention_workspace_bytes(a). No allocation or sync.
void fast_attention_gqa(const float* q,const __half* k,const __half* v,
                        const uint32_t* positions,float* out,void* scratch,
                        size_t bytes,const FastAttention& a,hipStream_t stream=nullptr);
} // namespace g4::gpu
