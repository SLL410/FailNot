#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

// Dedicated Gemma 4 26B-A4B Verify Linear WMMA, Grouped Unique-Expert FP32-Exact MoE (B=1..8),
// MTP B=1..4 Register-Resident GEMV, and Fused Non-Temporal LM Head API.
// Strictly isolated from 31B; cleanly separated by GPU architecture (gfx11 vs gfx12)
// under src/models/gemma4_26b/arch/{gfx11,gfx12}/. All dimensions are runtime-parameterized.
namespace g4::gpu::m26b {

// Canonical Gemma 4 26B-A4B and 26B MTP dimensions (runtime-parameterized in kernels).
constexpr int kLayers26B = 30;
constexpr int kHidden26B = 2816;
constexpr int kDenseFfn26B = 2112;
constexpr int kMoeExperts26B = 128;
constexpr int kMoeTopK26B = 8;
constexpr int kMoeHidden26B = 704;
constexpr int kVocab26B = 262144;
constexpr int kMtpHidden26B = 1024;
constexpr int kMtpFfn26B = 8192;
constexpr int kMtpPreProjIn26B = 5632;

// Sticky device status flags (matches repository Q4 WMMA convention).
constexpr uint32_t kStatusInvalid = 1u;
constexpr uint32_t kStatusNonFinite = 2u;
constexpr uint32_t kStatusHalfOverflow = 4u;

// Precision mode for fused register-dequant Q4_0 -> FP16 WMMA verify kernels:
//   - two_pass : Lossless dual-half FP32 input split (hi + lo/256) with exact
//                scale-factored Q4_0 integer WMMA (FP32-grade ~1e-6).
//   - fast_fp16: Single-pass FP16 input (optional pre-packed x_fp16 / out_fp16 chaining).
enum class WmmaPrecision26B {
    two_pass = 0,
    fast_fp16 = 1,
};

struct Verify26BOptions {
    WmmaPrecision26B precision = WmmaPrecision26B::two_pass;
    uint32_t* status = nullptr;       // optional sticky device error word
    const _Float16* x_fp16 = nullptr; // optional pre-packed FP16 X (fast_fp16 only)
    _Float16* out_fp16 = nullptr;     // optional FP16 output (gate_up_gelu fast_fp16 chaining)
};

struct alignas(16) Top2Prob26B {
    int32_t id0 = -1, id1 = -1;
    float p0 = 0.0f, p1 = 0.0f;
    float l0 = 0.0f, l1 = 0.0f;
    uint32_t bad = 0, _pad = 0;       // 32 bytes total
};
static_assert(sizeof(Top2Prob26B) == 32, "Top2Prob26B must be exactly 32 bytes");

struct MoeVerifyRoute26B {
    int32_t* unique_experts = nullptr; // [8 * max_batch]
    uint32_t* unique_count = nullptr;  // [1] device scalar
    int32_t* exp_offsets = nullptr;    // [8 * max_batch + 1]
    int32_t* slot_tok = nullptr;       // [8 * max_batch] (0..B-1)
    int32_t* slot_k = nullptr;         // [8 * max_batch] (0..top_k-1)
    uint32_t* status = nullptr;        // [1] sticky invalid-ID / null-ptr flag
};

// ============================================================================
// 1. Grouped Unique-Expert FP32-Exact Multi-Vector Q4_0 MoE (B = 1..8)
//    - 1-CTA GPU route compaction (0 host syncs, HIP-Graph capture safe).
//    - Reads each unique active expert weight ONCE from HBM across all routed tokens.
//    - Supports contiguous weights (w_ptrs == nullptr) and Elastic VMM pointer tables
//      (w_ptrs != nullptr). Invalid expert IDs or null w_ptrs[e] flag route status
//      with kStatusInvalid and deterministically write NaN to affected output slots.
// ============================================================================

size_t moe_verify_route_ws_bytes_26b(int max_batch = 8);

void moe_compact_routes_26b(const int32_t* ids, void* route_ws, size_t route_ws_bytes,
                            int batch, int experts, int top_k,
                            const void* const* weight_ptrs, // nullptr if contiguous
                            hipStream_t stream = nullptr);

// Fused expert Gate + Up + exact tanh-GeGLU:
//   Weight per expert e: Q4_0 [2 * hidden, cols] where rows [0..hidden-1] are gate and
//   rows [hidden..2*hidden-1] are up.
//   Input x: FP32 [batch, cols].
//   Output exact_out: FP32 [batch, top_k, hidden] with gelu_tanh(gate) * up.
void verify_moe_gate_up_gelu_26b(const void* w_contig, const void* const* w_ptrs,
                                 const float* x, const void* route_ws, float* exact_out,
                                 int batch, int experts, int top_k, int hidden, int cols,
                                 hipStream_t stream = nullptr);

// Expert Down projection with optional per-expert down_scales[experts]:
//   Weight per expert e: Q4_0 [rows, cols].
//   Input exact_in: FP32 [batch, top_k, cols].
//   Output exdown_out: FP32 [batch, top_k, rows], scaled by down_scales[e] if non-null.
void verify_moe_down_26b(const void* w_contig, const void* const* w_ptrs,
                         const float* exact_in, const float* down_scales,
                         const void* route_ws, float* exdown_out,
                         int batch, int experts, int top_k, int rows, int cols,
                         hipStream_t stream = nullptr);

// ============================================================================
// 2. Shared Dense Verify + MTP Linear Suite (B = 1..8)
//    - High-BW B=1 GEMV and B=2..4 register-resident SubWidth=16 0-LDS GEMV.
//    - Arch-separated gfx11/gfx12 fused Q4_0 -> FP16 WMMA verify GEMM / QKV / Gate+Up+GeGLU.
// ============================================================================

void q4_gemv_b1_26b(const void* w, const float* x, float* y, int M, int K,
                    hipStream_t stream = nullptr);

void q4_gemv_bn_26b(const void* w, const float* x, float* y, int M, int K, int B,
                    hipStream_t stream = nullptr);

void q4_verify_gemm_26b(const void* w, const float* x, float* y, int M, int K, int B,
                        Verify26BOptions opts = {}, hipStream_t stream = nullptr);

// Fused QKV (local: w_v != nullptr, v != nullptr) or QK (global: w_v == nullptr, v == nullptr).
void q4_verify_qkv_26b(const void* w_q, const void* w_k, const void* w_v,
                       const float* x, float* q, float* k, float* v,
                       int M_q, int M_kv, int K, int B,
                       Verify26BOptions opts = {}, hipStream_t stream = nullptr);

// Fused Gate + Up + exact tanh-GeGLU: y[b, m] = gelu_tanh(x[b] . w_gate[m]) * (x[b] . w_up[m]).
// When opts.out_fp16 != nullptr, also writes FP16 activations for downstream fast_fp16 chaining
// (y may be nullptr if opts.out_fp16 != nullptr).
void q4_verify_gate_up_gelu_26b(const void* w_gate, const void* w_up,
                                const float* x, float* y, int M, int K, int B,
                                Verify26BOptions opts = {}, hipStream_t stream = nullptr);

// ============================================================================
// 3. Fused Non-Temporal LM Heads (HIP-Graph safe, 0 host syncs)
// ============================================================================

size_t q4_verify_lm_head_ws_bytes_26b(int vocab, int max_batch = 8);

// Fused Batched Q4_0 LM Head + Softcap + Tie-Safe Lowest-ID Argmax (+ optional max logit,
// exact online-LSE max softmax probability, and raw pre-softcap logits materialization).
//   - softcap > 0 applies softcap * tanhf(raw / softcap) to out_ids / out_vals / out_probs.
//   - raw_logits_out (if non-null) receives [B, vocab] raw pre-softcap FP32 logits.
//   - Any NaN/Inf logit in row b sets out_ids[b] = -1 (and out_vals[b]/out_probs[b] = NaN).
void q4_verify_lm_head_argmax_26b(const void* w, const float* x, int vocab, int cols, int B,
                                  int32_t* out_ids, float* out_vals, float* out_probs,
                                  void* ws, size_t ws_bytes, float softcap, bool nontemporal,
                                  float* raw_logits_out, hipStream_t stream = nullptr);

size_t q4_lm_head_top2_batch_ws_bytes_26b(int vocab, int max_batch = 2);

// Fused Batched Q4_0 LM Head + Exact Top-2 Softmax Probabilities & Logits (no softcap).
// Writes B records of Top2Prob26B {id0, id1, p0, p1, l0, l1, bad, _pad}.
// Any NaN/Inf logit in row b sets bad = 1, id0 = id1 = -1, p0 = p1 = l0 = l1 = NaN.
void q4_lm_head_top2_batch_26b(const void* w, const float* x, int vocab, int cols, int B,
                               Top2Prob26B* out_top2, void* ws, size_t ws_bytes,
                               bool nontemporal, hipStream_t stream = nullptr);

} // namespace g4::gpu::m26b
