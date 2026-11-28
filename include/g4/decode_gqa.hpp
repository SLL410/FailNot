#pragma once
#include "g4/fast_attention.hpp"

namespace g4::gpu {
// Opt-in gfx1100/wave32 full attention: FP32 Q/output, FP16 K/V, D=512,
// QH=16, KVH=2, queries=1..4, window=0, non-ring, explicit splits=32 or 64.
// FastAttention cache offsets and scratch layout apply unchanged. Each CTA
// preserves native FP32 operation order. Aligned C1/2/4 split32 buckets in
// [10000,20000] with kv_begin=0 use two-head register groups; other shapes
// retain the eight-head staged path, including two-byte K/V alignment.
// Scratch size is fast_attention_workspace_bytes(a). No allocation or sync.
void fast_attention_gqa(const float* q,const __half* k,const __half* v,
                        const uint32_t* positions,float* out,void* scratch,
                        size_t bytes,const FastAttention& a,hipStream_t stream=nullptr);
// Explicit two-head register group. Native QK lane+32*d order with scalar
// FP16 K and packed-half2 V. All arithmetic, statistics and output are FP32.
// Scratch/output match fast_attention bitwise; no new approximation.
// Same layouts/workspace as above; K/V and session offsets must be half2 aligned.
void fast_attention_gqa_packed(const float* q,const __half* k,const __half* v,
                        const uint32_t* positions,float* out,void* scratch,
                        size_t bytes,const FastAttention& a,
                        hipStream_t stream=nullptr);
// Single-launch register-only global decode (D=512, QH=16, KVH=2, B=1..4,
// window=0, non-ring, splits=1..128). Uses coalesced 128-bit uint4 K loads,
// 4-key prefetched uint2 V loads, low LDS (1.1-2.1 KB, zero inner-loop panel
// barriers), and lock-free agent-scope last-block merge across splits.
// counters[queries*8] must be zeroed ONCE before first use/capture; the last
// finishing split for each head group merges its heads and resets its counter
// to 0 (safe for HIP Graph replay). All arithmetic and outputs are FP32.
void fast_attention_gqa_single(const float* q,const __half* k,const __half* v,
                        const uint32_t* positions,float* out,void* scratch,
                        size_t bytes,const FastAttention& a,uint32_t* counters,
                        hipStream_t stream=nullptr);
// Zero-LDS, zero-inner-barrier multi-wave global GQA decode (D=512, QH=16,
// KVH=2, B=1..4, window=0, non-ring, splits=1..128). Places waves_per_cta
// (8 or 4) query heads sharing the same KV head on the same CU so L0/L1 cache
// lines are reused naturally at 1.0x DRAM reads without LDS staging or
// workgroup barriers. Uses coalesced 128-bit uint4 K/V loads and exact FP32
// 4-key online softmax, followed by gqa_merge when splits>1. Identical per-head
// FP32 math across B=1..4 preserves B=1==B=4 and graph==eager bitwise parity.
void fast_attention_gqa_wave(const float* q,const __half* k,const __half* v,
                        const uint32_t* positions,float* out,void* scratch,
                        size_t bytes,const FastAttention& a,
                        int waves_per_cta=8,hipStream_t stream=nullptr);
} // namespace g4::gpu
