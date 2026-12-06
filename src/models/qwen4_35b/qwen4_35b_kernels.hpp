#pragma once

// Phase 3A native HIP kernels and host helpers for Qwen4-35B-A3B (qwen4exp):
//   1. Hyper-Connections (hc=4, d_model=2048, low_rank=256)
//   2. Layer-1 PLE (Engram N-gram Hash Embedding + Dilated Conv1D, dilation=3)
//   3. Gated DeltaNet (30 recurrent layers, 32 V-heads / 16 QK-heads modulo sharing, S[32,128,128])
//   4. MoE Router (256->top-8 softmax+renorm), Shared Expert, and Prefill Bucketing
//
// Reference semantics verified line-by-line against vendor/llama.cpp commit
// 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License):
//   - src/models/qwen4exp.cpp (lines 348-445, 487-574, 668-711, 1083-1263, 1293-1505)
//   - src/models/delta-net-base.cpp
//   - src/llama-graph.cpp (lines 2284-2422)
//   - ggml/src/ggml-cpu/ops.cpp (lines 9859-9910, 11105-11202)
//   - ggml/src/ggml-cuda/gated_delta_net.cu (lines 1-179)
//   - ggml/src/ggml-cuda/unary.cu (op_sgn, op_softplus)
//   - ggml/src/ggml-quants.c (dequantize_row_iq4_nl)

#include "g4/gguf.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/quant/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace g4::qwen4 {

// ============================================================================
// Architecture Constants (qwen4exp / Qwen4-35B-A3B)
// ============================================================================

constexpr int kHcCount            = 4;
constexpr int kHidden             = 2048;
constexpr int kHcHidden           = kHcCount * kHidden; // 8192
constexpr int kHcLowRank          = 256;
constexpr int kHcDownInjectRows   = kHcLowRank + kHcCount; // 260

constexpr int kPleNgramSize       = 3;
constexpr int kPleHeadsPerNgram   = 8;
constexpr int kPleNumHeads        = (kPleNgramSize - 1) * kPleHeadsPerNgram; // 16
constexpr int kPleHeadDim         = 128;
constexpr int kPleEmbDim          = kPleNumHeads * kPleHeadDim; // 2048
constexpr int kPleRowBytesIq4Nl   = (kPleHeadDim / 32) * 18;    // 72 bytes
constexpr int kPleConvKernel      = 4;
constexpr int kPleConvDilation    = 3;
constexpr int kPleConvHistory     = (kPleConvKernel - 1) * kPleConvDilation; // 9
constexpr int32_t kPleEosTokenId  = 248044;
constexpr int32_t kPleImageTokenId = 248056;
constexpr int32_t kDefaultEosTokenId = 248046;

constexpr int kGdnHeadDim         = 128;
constexpr int kGdnNumKHeads       = 16;
constexpr int kGdnNumVHeads       = 32;
constexpr int kGdnInnerSize       = kGdnNumVHeads * kGdnHeadDim; // 4096
constexpr int kGdnConvChannels    = 2 * kGdnNumKHeads * kGdnHeadDim + kGdnInnerSize; // 8192
constexpr int kGdnQkvzDim         = kGdnConvChannels + kGdnInnerSize; // 12288
constexpr int kGdnConvKernel      = 4;
constexpr int kGdnConvHistory     = kGdnConvKernel - 1; // 3
constexpr int kTreeVerifyMaxNodes = 16;

constexpr int kMoeNumExperts      = 256;
constexpr int kMoeTopK            = 8;
constexpr int kMoeIntermediate    = 512;
constexpr int kSharedIntermediate = 512;

constexpr float kRmsEps           = 1e-6f;
constexpr float kMoeNormMinSum    = 6.103515625e-5f; // 2^-14 (ggml clamp)

// ============================================================================
// 1. Hyper-Connections (src/models/qwen4_35b/qwen4_35b_hc_ple.hip)
// ============================================================================
// All RMSNorm weights in qwen4exp already have (1 + w) folded in.
// Tensor layouts:
//   res_hc:    [tokens, hc, d_model] contiguous in d_model, i.e. [tokens, hc*d_model]
//   w_norm:    [hc * d_model] F32
//   w_down:    TensorRef [low_rank + hc, hc*d_model] (or [low_rank, hc*d_model] for output_hc)
//   w_up:      TensorRef [hc*d_model, low_rank]
//   mixed:     [tokens, d_model] F32
//   inject:    [tokens, hc] F32 (nullptr for output_hc_mix)

// Broadcast initial token embeddings [tokens, d_model] -> res_hc [tokens, hc, d_model].
void hc_init_from_embed(const float* embed,
                        float* res_hc,
                        int tokens,
                        int hc = kHcCount,
                        int d_model = kHidden,
                        hipStream_t stream = nullptr);

// Grouped per-stream RMSNorm over d_model:
//   xn[t, c, d] = rms_norm_d(res_hc[t, c, :], eps) * w_norm[c, d]
// Optionally writes pre-quantized BlockQ8_1 activations into xn_q8 [tokens, (hc*d_model)/32]
// in the same kernel launch for zero-overhead B=1..4 Q8_0 decode GEMV.
void hc_grouped_rmsnorm(const float* res_hc,
                        const float* w_norm,
                        float* xn_out,
                        g4::quant::BlockQ8_1* xn_q8_out,
                        int tokens,
                        int hc = kHcCount,
                        int d_model = kHidden,
                        float eps = kRmsEps,
                        hipStream_t stream = nullptr);

// Scale + split + SiLU helper for generic/prefill hc_mix:
//   lo_silu[t, r] = silu(inv_hc * lo_inject[t, r])            for r in [0, low_rank)
//   inject[t, c]  = inv_hc * lo_inject[t, low_rank + c]       for c in [0, hc) if inject != nullptr
void hc_scale_split_silu(const float* lo_inject,
                         float* lo_silu_out,
                         float* inject_out,
                         int tokens,
                         int low_rank = kHcLowRank,
                         int hc = kHcCount,
                         hipStream_t stream = nullptr);

// Generic sigmoid gate + stream mean:
//   mixed[t, d] = (1.0f / hc) * sum_{c=0..hc-1} (xn[t, c, d] * sigmoid(gate[t, c, d]))
void hc_sigmoid_mix(const float* xn,
                    const float* gate,
                    float* mixed_out,
                    int tokens,
                    int hc = kHcCount,
                    int d_model = kHidden,
                    hipStream_t stream = nullptr);

// Scratch pointers required by hc_mix_forward.
// Required capacities for `tokens`:
//   xn:        tokens * hc * d_model floats
//   xn_q8:     tokens * (hc * d_model / 32) BlockQ8_1 (optional; used for Q8_0 fused decode)
//   lo_inject: tokens * (low_rank + hc) floats
//   lo_silu:   tokens * low_rank floats
//   gate:      tokens * hc * d_model floats (only needed when fallback/prefill path runs)
struct HcMixScratch {
    float* xn = nullptr;
    g4::quant::BlockQ8_1* xn_q8 = nullptr;
    float* lo_inject = nullptr;
    float* lo_silu = nullptr;
    float* gate = nullptr;
    __half* xn_f16 = nullptr; // optional [tokens, hc * d_model] FP16 buffer for D5 f16_fdot2 decode HC
};

// Complete Hyper-Connection mix (handles both per-layer hc_attn/hc_ffn with inject != nullptr
// and final output_hc_mix with inject == nullptr, w_down.rows == low_rank).
// For tokens <= 4 and Q8_0 weights in q8_1_dp4a mode, runs the high-BW fused decode path:
//   (1) hc_grouped_rmsnorm (writes xn + xn_q8)
//   (2) high-BW coalesced Q8_0 hc_down_inject + 0.25x scale + SiLU + inject split
//   (3) high-BW coalesced Q8_0 hc_up + sigmoid + stream mean (+ optional mixed_q8_out)
// For other dtypes, fp32_ref mode, or prefill (tokens > 4 with QuantBlas*), dispatches cleanly
// via g4::quant::quant_gemv_decode / QuantBlas.
void hc_mix_forward(const float* res_hc,
                    const float* w_norm,
                    const g4::quant::TensorRef& w_down_or_down_inject,
                    const g4::quant::TensorRef& w_up,
                    float* mixed_out,
                    float* inject_out, // nullptr for output_hc_mix
                    const HcMixScratch& scratch,
                    int tokens,
                    int hc = kHcCount,
                    int d_model = kHidden,
                    int low_rank = kHcLowRank,
                    float eps = kRmsEps,
                    hipStream_t stream = nullptr,
                    g4::quant::QuantBlas* blas = nullptr,
                    g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a,
                    g4::quant::BlockQ8_1* mixed_q8_out = nullptr,
                    bool non_temporal = false);

// Hyper-Connection mix starting from pre-computed normalized streams (scratch.xn and scratch.xn_q8),
// intended to follow hc_combine_and_norm_q8_1 without redundant RMSNorm or res_hc memory traffic.
void hc_mix_from_norm_forward(const g4::quant::TensorRef& w_down_or_down_inject,
                              const g4::quant::TensorRef& w_up,
                              float* mixed_out,
                              float* inject_out, // nullptr for output_hc_mix
                              const HcMixScratch& scratch,
                              int tokens,
                              int hc = kHcCount,
                              int d_model = kHidden,
                              int low_rank = kHcLowRank,
                              hipStream_t stream = nullptr,
                              g4::quant::QuantBlas* blas = nullptr,
                              g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a,
                              g4::quant::BlockQ8_1* mixed_q8_out = nullptr,
                              bool non_temporal = false,
                              const float* deferred_inv_rms_opt = nullptr);

// In-place Hyper-Connection residual scatter-add:
//   res_hc[t, c, d] += (block_out[t, d] + block_out2_opt[t, d]) * (2.0f * sigmoid(inject[t, c]))
void hc_combine_inplace(float* res_hc,
                        const float* block_out,
                        const float* inject,
                        int tokens,
                        int hc = kHcCount,
                        int d_model = kHidden,
                        hipStream_t stream = nullptr,
                        const float* block_out2_opt = nullptr);

// Fused Hyper-Connection residual scatter-add + next block's grouped RMSNorm (+ optional Q8_1 quant):
//   res_hc[t, c, d]      += (block_out[t, d] + block_out2_opt[t, d]) * (2.0f * sigmoid(inject[t, c]))
//   next_xn_out[t, c, d]  = rms_norm_d(res_hc[t, c, :], eps) * next_w_norm[c, d]
//   next_xn_q8_out        = quant_q8_1(next_xn_out)  (if non-null)
// Eliminates 1 launch and 1 global R+W pass over res_hc per layer block, and optionally fuses
// the join of parallel MoE-8 + SharedExp outputs (block_out + block_out2_opt) with zero extra add kernel.
void hc_combine_and_norm_q8_1(float* res_hc_inplace,
                              const float* block_out,
                              const float* inject,
                              const float* next_w_norm,
                              float* next_xn_out,
                              g4::quant::BlockQ8_1* next_xn_q8_out,
                              int tokens,
                              int hc = kHcCount,
                              int d_model = kHidden,
                              float eps = kRmsEps,
                              hipStream_t stream = nullptr,
                              const float* block_out2_opt = nullptr,
                              float* deferred_inv_rms_out_opt = nullptr);

// Phase 4C/6 1-launch fused B=1,2,4 decode HC (generalized across Q8_0/Q6_K/Q5_K/Q4_K w_down
// and Q8_0/Q6_K/Q5_K/Q4_K/BF16 w_up, packed+SoA):
//   [Optional Combine: res_hc += (block_out + block_out2_opt) * 2*sigmoid(inject_in_opt)]
//   -> Grouped RMSNorm (+ xn_q8) -> hc_down (+ inject split) -> hc_up + sigmoid mix (+ bit-exact mixed_q8_out).
// Falls back transparently to weight-shared B<=32 fused multi-launch path (or QuantBlas) when
// tokens > 4, shapes/dtypes don't match, or co-residency is unavailable.
void hc_combine_norm_mix_decode_q8_0(float* res_hc_inplace,
                                     const float* block_out_opt,
                                     const float* block_out2_opt,
                                     const float* inject_in_opt,
                                     const float* w_norm,
                                     const g4::quant::TensorRef& w_down_or_down_inject,
                                     const g4::quant::TensorRef& w_up,
                                     float* mixed_out,
                                     float* inject_out, // nullptr for output_hc_mix
                                     const HcMixScratch& scratch,
                                     uint32_t* grid_bar,
                                     int tokens,
                                     int hc = kHcCount,
                                     int d_model = kHidden,
                                     int low_rank = kHcLowRank,
                                     float eps = kRmsEps,
                                     hipStream_t stream = nullptr,
                                     g4::quant::QuantBlas* blas = nullptr,
                                     g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a,
                                     g4::quant::BlockQ8_1* mixed_q8_out = nullptr,
                                     bool non_temporal = false);

// Phase 5D Phase-0-Free, Single-Barrier B=1 Decode HC:
// Consumes in-place updated res_hc[4, 2048] + lock-free per-block partial sum-of-squares
// partial_rms_sq_in[64, 4] (1 KiB) + pre-inv_rms Q8 codes y_q8_qs[4, 2048] & FP32 scales y_q8_d[4, 64] (9 KiB)
// emitted by the preceding 64-CTA GEMV/MoE-down HcCombineEpilogue.
// Eliminates Phase 0 (4-CTA serial bottleneck), L2 Barrier #1, and all Phase-1 res_hc/w_norm reads!
// Falls back transparently to hc_mix_forward if shapes/dtypes/residency don't match.
void hc_mix_from_res_rmssq_decode_q8_0(const float* res_hc,
                                       const float* partial_rms_sq_in,
                                       const int8_t* y_q8_qs_in,
                                       const float* y_q8_d_in,
                                       const float* w_norm,
                                       const g4::quant::TensorRef& w_down_or_down_inject,
                                       const g4::quant::TensorRef& w_up,
                                       float* mixed_out,
                                       float* inject_out, // nullptr for output_hc_mix
                                       const HcMixScratch& scratch,
                                       uint32_t* grid_bar,
                                       int tokens,
                                       int hc = kHcCount,
                                       int d_model = kHidden,
                                       int low_rank = kHcLowRank,
                                       float eps = kRmsEps,
                                       hipStream_t stream = nullptr,
                                       g4::quant::QuantBlas* blas = nullptr,
                                       g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a,
                                       g4::quant::BlockQ8_1* mixed_q8_out = nullptr,
                                       bool non_temporal = false);

// D5 FP16-activation v_dot2_f32_f16 (f16_fdot2) Hyper-Connections support query.
// Returns true for hc==4, d_model==2048, low_rank==256, w_down in {Q8_0 (packed/SoA), Q6_K (packed/SoA),
// Q5_K, Q4_K}, and w_up in {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K, BF16}.
bool hc_is_f16_supported(const g4::quant::TensorRef& w_down_or_down_inject,
                         const g4::quant::TensorRef& w_up,
                         int hc = kHcCount,
                         int d_model = kHidden,
                         int low_rank = kHcLowRank) noexcept;

// D5 FP16-activation v_dot2_f32_f16 (f16_fdot2) fused decode Hyper-Connections (B = 1..32):
//   [Optional exact FP32 Combine: res_hc += (block_out + block_out2_opt) * 2*sigmoid(inject_in_opt)]
//   -> Exact FP32 Grouped RMSNorm (stores FP32 xn + FP16 xn_f16, zero BlockQ8_1 amax shuffle/divide!)
//   -> fdot2 hc_down (+ inject split) -> FP32 lo_silu -> fdot2 hc_up + FP32 xn sigmoid mix
//   -> FP32 mixed_out + optional __half* mixed_f16_out.
// Uses 1-launch 64x512 super-fused kernel for B in {1, 2, 4} and single-pass TileB=16 (gy = ceil(B/16),
// non_temporal gated on gy == 1) for B=3 or B>=5, preserving 0.0e+00 bit-exact B=1 == B=2..32 parity.
// Requires xn_f16 buffer via xn_f16_scratch_opt or scratch.xn_f16 (falls back to scratch.gate alias if provided).
void hc_combine_norm_mix_decode_f16(float* res_hc_inplace,
                                    const float* block_out_opt,
                                    const float* block_out2_opt,
                                    const float* inject_in_opt,
                                    const float* w_norm,
                                    const g4::quant::TensorRef& w_down_or_down_inject,
                                    const g4::quant::TensorRef& w_up,
                                    float* mixed_out,
                                    float* inject_out, // nullptr for output_hc_mix
                                    const HcMixScratch& scratch,
                                    uint32_t* grid_bar,
                                    int tokens,
                                    int hc = kHcCount,
                                    int d_model = kHidden,
                                    int low_rank = kHcLowRank,
                                    float eps = kRmsEps,
                                    hipStream_t stream = nullptr,
                                    __half* mixed_f16_out = nullptr,
                                    bool non_temporal = false,
                                    __half* xn_f16_scratch_opt = nullptr);

// D5 Phase-0-Free, Single-Barrier B=1 Decode HC consuming HcF16Epilogue outputs:
//   partial_rms_sq_in[64, 4] + pre-inv_rms y_f16_in[4, 2048] + in-place updated res_hc[4, 2048].
// Supports ALL active HC weight dtypes {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K} for w_down
// and {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K, BF16} for w_up.
// Falls back cleanly to hc_combine_norm_mix_decode_f16 if shapes/dtypes/tokens/residency don't match.
void hc_mix_from_res_rmssq_decode_f16(const float* res_hc,
                                      const float* partial_rms_sq_in,
                                      const __half* y_f16_in,
                                      const float* w_norm,
                                      const g4::quant::TensorRef& w_down_or_down_inject,
                                      const g4::quant::TensorRef& w_up,
                                      float* mixed_out,
                                      float* inject_out, // nullptr for output_hc_mix
                                      const HcMixScratch& scratch,
                                      uint32_t* grid_bar,
                                      int tokens,
                                      int hc = kHcCount,
                                      int d_model = kHidden,
                                      int low_rank = kHcLowRank,
                                      float eps = kRmsEps,
                                      hipStream_t stream = nullptr,
                                      __half* mixed_f16_out = nullptr,
                                      bool non_temporal = false,
                                      __half* xn_f16_scratch_opt = nullptr);

// Phase 5B Ultra-Prefill FP16-X Hyper-Connections pipeline (halves xn/lo_silu activation traffic
// and feeds FP16 inputs directly into QuantBlas::gemm_f16_in and FP16 WMMA MoE_pf):
//   1. hc_grouped_rmsnorm_f16_prefill: exact FP32 grouped RMSNorm in registers -> xn_f16 [T, hc*d_model].
//   2. hc_combine_and_norm_f16_prefill: in-place FP32 residual scatter-add (+ optional block_out2_opt)
//      fused with exact FP32 grouped RMSNorm -> next_xn_f16 [T, hc*d_model].
//   3. hc_silu_scale_to_f16_prefill: (1/hc) scale + SiLU(lo) -> lo_f16 [T, low_rank] + optional inject [T, hc].
//   4. hc_sigmoid_mix_f16_prefill: reads xn_f16 [T, hc*d_model] + gate [T, hc*d_model] (FP32 or FP16),
//      computes (1/hc) * sum_c(xn * sigmoid(gate)) in FP32, and emits mixed_f32_out (if non-null)
//      AND optional mixed_f16_opt [T, d_model] in one coalesced pass.
void hc_grouped_rmsnorm_f16_prefill(const float* res_hc,
                                    const float* w_norm,
                                    __half* xn_f16_out,
                                    int tokens,
                                    int hc = kHcCount,
                                    int d_model = kHidden,
                                    float eps = kRmsEps,
                                    hipStream_t stream = nullptr);

void hc_combine_and_norm_f16_prefill(float* res_hc_inplace,
                                     const float* block_out,
                                     const float* inject,
                                     const float* next_w_norm,
                                     __half* next_xn_f16_out,
                                     int tokens,
                                     int hc = kHcCount,
                                     int d_model = kHidden,
                                     float eps = kRmsEps,
                                     hipStream_t stream = nullptr,
                                     const float* block_out2_opt = nullptr);

void hc_silu_scale_to_f16_prefill(const float* lo_inject,
                                  __half* lo_f16_out,
                                  float* inject_out, // nullptr for output_hc_mix
                                  int tokens,
                                  int low_rank = kHcLowRank,
                                  int hc = kHcCount,
                                  hipStream_t stream = nullptr);

void hc_sigmoid_mix_f16_prefill(const __half* xn_f16,
                                const float* gate,
                                float* mixed_f32_out,
                                __half* mixed_f16_opt,
                                int tokens,
                                int hc = kHcCount,
                                int d_model = kHidden,
                                hipStream_t stream = nullptr);

void hc_sigmoid_mix_f16_prefill(const __half* xn_f16,
                                const __half* gate_f16,
                                float* mixed_f32_out,
                                __half* mixed_f16_opt,
                                int tokens,
                                int hc = kHcCount,
                                int d_model = kHidden,
                                hipStream_t stream = nullptr);

// ============================================================================
// 2. Layer-1 PLE: Host Hasher, IQ4_NL Dequantizer, Row Cache & GPU Forward
//    (src/models/qwen4_35b/qwen4_35b_hc_ple.hip)
// ============================================================================

struct PleHashConfig {
    int ngram_size       = kPleNgramSize;
    int heads_per_ngram  = kPleHeadsPerNgram;
    int num_heads        = kPleNumHeads;
    int head_dim         = kPleHeadDim;
    int32_t ple_eos_id   = kPleEosTokenId;
    int32_t ple_image_id = kPleImageTokenId;
    std::array<uint64_t, 3> multipliers = {
        23703573157769ULL,
        20109073645365ULL,
        8052911324071ULL,
    };
    std::array<uint64_t, 16> head_offsets = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL,
    };
    std::array<uint64_t, 16> head_vocab_sizes = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL,
    };
};

// Per-session 2-token predecessor history for PLE N-gram hashing.
// Trivially copyable for O(1) snapshot/restore across prefix-cache or rollback states.
struct PleTokenHistory {
    int32_t prev2 = -1; // token at p-2 (-1 = before sequence start)
    int32_t prev1 = -1; // token at p-1 (-1 = before sequence start)

    void reset() noexcept {
        prev2 = -1;
        prev1 = -1;
    }
};

// Computes exact 16 PLE row IDs per token matching qwen4exp.cpp:1326-1352.
//   - Only ple_eos_id (248044) or missing (< 0) predecessors cut the context window;
//     tokenizer.eos (248046) does NOT cut.
//   - Current token tokens[i] is NEVER cut even if tokens[i] == ple_eos_id.
//   - Advances `history` to reflect the trailing 2 tokens of `tokens[0..num_tokens-1]`.
//   - out_row_ids must have capacity >= num_tokens * cfg.num_heads.
void compute_ple_row_ids(const int32_t* tokens,
                         int num_tokens,
                         PleTokenHistory& history,
                         const PleHashConfig& cfg,
                         int32_t* out_row_ids);

// Computes exact 16 PLE row IDs per node for a topologically sorted tree without mutating
// `saved_hist` (0..num_nodes-1, parent[0] == -1, -1 <= parent[i] < i).
// Walks parent[i] (p-1) and parent[parent[i]] (p-2), falling back to saved_hist.prev1 / prev2
// when climbing above root. Only ple_eos_id (248044) or missing (< 0) cuts context; tokens[i]
// is never cut. out_row_ids must have capacity >= num_nodes * cfg.num_heads.
void compute_ple_row_ids_tree(const int32_t* tokens,
                              const int32_t* parent,
                              int num_nodes,
                              const PleTokenHistory& saved_hist,
                              const PleHashConfig& cfg,
                              int32_t* out_row_ids);

// Host-side exact IQ4_NL row dequantizer (128 elements = 4 blocks = 72 bytes).
void dequant_iq4_nl_row_f32(const uint8_t* src72, float* dst128) noexcept;
void dequant_iq4_nl_row_f16(const uint8_t* src72, uint16_t* dst128) noexcept;

// Multi-quant host-side GGML row dequantizers (all 21 supported GGML types).
// Supports both <=128-element block types (F32, F16, BF16, Q4_0..Q8_0, IQ4_NL, MXFP4)
// and 256-element superblock types (Q2_K..Q6_K, IQ2_*, IQ3_*, IQ4_XS), where one
// 256-element superblock spans two adjacent 128-dim PLE rows (even -> [0..127], odd -> [128..255]).
constexpr size_t kPleMaxReadBytes = static_cast<size_t>(kPleHeadDim) * sizeof(float); // 512 B (F32)

constexpr size_t ple_row_read_bytes(g4::quant::GgmlType dtype) noexcept {
    const auto tr = g4::quant::ggml_type_traits(dtype);
    if (tr.block_elements <= 0 || tr.block_bytes <= 0) return 0;
    if (tr.block_elements <= kPleHeadDim) {
        return static_cast<size_t>(kPleHeadDim / tr.block_elements) *
               static_cast<size_t>(tr.block_bytes);
    }
    return static_cast<size_t>(tr.block_bytes); // 256-elem superblock spanning 2 rows
}

constexpr uint64_t ple_row_byte_offset(g4::quant::GgmlType dtype, int32_t row_id) noexcept {
    const auto tr = g4::quant::ggml_type_traits(dtype);
    if (tr.block_elements <= 0 || tr.block_bytes <= 0) return 0;
    if (tr.block_elements <= kPleHeadDim) {
        return static_cast<uint64_t>(row_id) * static_cast<uint64_t>(ple_row_read_bytes(dtype));
    }
    return static_cast<uint64_t>(row_id >> 1) * static_cast<uint64_t>(tr.block_bytes);
}

void dequant_ggml_row_f32(g4::quant::GgmlType dtype,
                          const uint8_t* src,
                          float* dst,
                          int cols) noexcept;

void dequant_ple_row_f32(g4::quant::GgmlType dtype,
                         const uint8_t* raw_unit,
                         int32_t row_id,
                         float* dst128) noexcept;

void dequant_ple_row_f16(g4::quant::GgmlType dtype,
                         const uint8_t* raw_unit,
                         int32_t row_id,
                         uint16_t* dst128) noexcept;

// Callback reading one 72-byte IQ4_NL row from Shard 2 (or an in-memory test buffer).
using PleRowReadFn = std::function<void(int32_t row_id, uint8_t* dst72)>;

// Bounded small-RAM 2-way set-associative hot-row cache for raw 72-byte IQ4_NL PLE rows.
// Default cache_mib == 0 allocates 0 bytes and passes every read straight through to NVMe/read_fn.
class PleRowCache {
public:
    explicit PleRowCache(size_t cache_mib = 0);

    size_t capacity_rows() const noexcept { return slots_.size(); }
    size_t memory_bytes() const noexcept;
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    void reset_stats() noexcept { hits_ = 0; misses_ = 0; }
    void clear() noexcept;

    // Fetches raw 72-byte IQ4_NL row into dst72 using cache (when enabled) or read_fn on miss.
    void fetch_row(int32_t row_id, uint8_t* dst72, const PleRowReadFn& read_fn);

private:
    struct Slot {
        int32_t row_id = -1;
        uint8_t raw[kPleRowBytesIq4Nl] = {};
    };
    static constexpr size_t kWays = 2;
    size_t num_sets_ = 0;
    size_t set_mask_ = 0;
    std::vector<Slot> slots_;
    std::vector<uint8_t> lru_; // 1 bit per set (way to evict next)
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

// Prefill chunk-wide deduplicated PLE row gather + IQ4_NL dequantization.
// Fetches each unique row_id across [0, num_tokens * 16) at most once (sorted ascending by
// row_id for NVMe locality), dequantizes once, and scatters to out_emb [num_tokens, 2048].
// Returns the number of unique rows fetched.
size_t gather_ple_embeddings_f32(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache, // nullptr => uncached direct reads
                                 const PleRowReadFn& read_fn,
                                 float* out_emb);

size_t gather_ple_embeddings_f16(const int32_t* row_ids,
                                 int num_tokens,
                                 PleRowCache* cache,
                                 const PleRowReadFn& read_fn,
                                 uint16_t* out_emb);

// Convenience GgufReader-backed row reader (uses pread/ReadFile via read_tensor_at, zero mmap fault).
inline PleRowReadFn make_gguf_ple_reader(const g4::GgufReader& reader,
                                         const g4::TensorInfo& ple_tensor) {
    return [&reader, &ple_tensor](int32_t row_id, uint8_t* dst72) {
        const uint64_t byte_off =
            static_cast<uint64_t>(row_id) * static_cast<uint64_t>(kPleRowBytesIq4Nl);
        reader.read_tensor_at(ple_tensor, byte_off, dst72, kPleRowBytesIq4Nl);
    };
}

// Host-GPU coherent pinned mailbox for Phase 5A Single-Stage Unified hipGraph B=1 decode.
// Allocated with hipHostMallocMapped | hipHostMallocCoherent; host PLE workers write 16x128 FP32
// rows into emb_f32 and release-store ready_seq = expected_seq (or abort_flag = 1 on error/teardown).
// GPU spins on ready_seq >= expected_seq || abort_flag != 0 inside the unified graph right before
// Layer-1 PLE, eliminating Graph A/B split and ple_h2d_stream_ overhead while matching B>1 FP32 PLE.
struct alignas(64) PleCoherentMailbox {
    float emb_f32[kPleEmbDim];           // 8192 B: 16 heads x 128 FP32
    alignas(64) uint32_t ready_seq;      // Host release-stored monotonic step counter
    uint32_t abort_flag;                 // Host release-stored safety escape hatch (non-zero => abort spin)
    alignas(64) uint32_t expected_seq;   // Host-written target step counter for current graph launch
    uint32_t record_stall;               // Non-zero => GPU measures wall_clock64() spin cycles
    alignas(64) uint64_t stall_cycles;   // GPU-written wall_clock64() spin duration
    uint32_t aborted_observed;           // GPU-written 1 if spin exited via abort_flag
    uint32_t pad0;
};

// 1-CTA GPU spin-wait + coalesced FP32 load from coherent host-mapped mailbox into d_ple_emb_out [2048].
// Capture-safe for hipGraph (reads expected_seq and record_stall from mailbox at execution time).
void ple_wait_and_load_f32(PleCoherentMailbox* dev_mailbox,
                           float* d_ple_emb_out,
                           hipStream_t stream = nullptr);

// GPU PLE fused gate + conv RMSNorm:
//   K = grouped_rms_norm(key_proj, w_norm_key)       [T, 4, 2048]
//   Q = grouped_rms_norm(res_hc, w_norm_query)       [T, 4, 2048]
//   s = sum_d(K * Q) / sqrt(d_model)                 [T, 4]
//   gate = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))    [T, 4]
//   gated[t, c, d] = val_proj[t, d] * gate[t, c]     [T, 4, 2048]
//   normed = grouped_rms_norm(gated, w_norm_conv)    [T, 4, 2048]
void ple_gate_and_conv_norm(const float* key_proj,
                            const float* val_proj,
                            const float* res_hc,
                            const float* w_norm_key,
                            const float* w_norm_query,
                            const float* w_norm_conv,
                            float* gated_out,
                            float* normed_out,
                            int tokens,
                            int hc = kHcCount,
                            int d_model = kHidden,
                            float eps = kRmsEps,
                            hipStream_t stream = nullptr);

// GPU PLE depthwise causal dilated 1D conv (kernel=4, dilation=3, history=9) + SiLU + residual add:
//   conv_state: [9, hc*d_model] F32 (chronological: slot 0 = oldest t-9, slot 8 = newest t-1; updated in-place)
//   ple_conv1d: [hc*d_model, 4] F16 (GGML [4, 8192]: tap k=0..3 contiguous per channel; k=0 weights t-9, k=3 weights t)
//   res_hc[t, ch] += gated[t, ch] + silu(conv_out[t, ch])
// Exact match between sequential T=1 decode and arbitrary chunked T>1 prefill.
void ple_dilated_conv1d_silu_add(const float* normed,
                                 const float* gated,
                                 const uint16_t* ple_conv1d_f16,
                                 float* conv_state,
                                 float* res_hc_inplace,
                                 int tokens,
                                 int channels = kHcHidden,
                                 hipStream_t stream = nullptr,
                                 bool write_back_state = true);

// Deferred commit of PLE dilated conv_state by n_accept = d_n_accept[0] (in 1..8) steps
// from verify scratch normed[0..n_accept-1, channels] (HIP-Graph safe, runs on aux_stream_).
void ple_conv_state_commit_device(const float* normed,
                                  float* conv_state,
                                  const int32_t* d_n_accept,
                                  int channels = kHcHidden,
                                  hipStream_t stream = nullptr);

// Multi-session batched PLE dilated conv1d + SiLU + res_hc add (1 launch across n_seqs sessions,
// 1 token per session; indexes per-session conv_state via d_sess_ids[seq]).
void ple_dilated_conv1d_silu_add_batch_sessions(const float* normed,
                                                const float* gated,
                                                const uint16_t* ple_conv1d_f16,
                                                float* conv_state_base,
                                                size_t conv_session_stride_floats,
                                                const uint32_t* d_sess_ids,
                                                float* res_hc_inplace,
                                                int n_seqs,
                                                int channels = kHcHidden,
                                                hipStream_t stream = nullptr,
                                                bool write_back_state = true);

// Multi-session read-only verify PLE dilated conv1d + SiLU + res_hc add (flat [n_seqs, tokens_per_seq, channels],
// conv_state untouched; 100% bit-exact with per-session sequential decode).
void ple_dilated_conv1d_silu_add_verify_batch_sessions(const float* normed,
                                                       const float* gated,
                                                       const uint16_t* ple_conv1d_f16,
                                                       const float* conv_state_base,
                                                       size_t conv_session_stride_floats,
                                                       const uint32_t* d_sess_ids,
                                                       float* res_hc_inplace,
                                                       int n_seqs,
                                                       int tokens_per_seq,
                                                       int channels = kHcHidden,
                                                       hipStream_t stream = nullptr);

// Multi-session deferred commit of PLE dilated conv_state by per-session d_n_accept[seq] (in 1..16)
// from verify scratch normed[n_seqs, tokens_per_seq, channels] (HIP-Graph safe).
void ple_conv_state_commit_device_batch_sessions(const float* normed,
                                                 float* conv_state_base,
                                                 size_t conv_session_stride_floats,
                                                 const uint32_t* d_sess_ids,
                                                 const int32_t* d_n_accept,
                                                 int n_seqs,
                                                 int tokens_per_seq,
                                                 int channels = kHcHidden,
                                                 hipStream_t stream = nullptr);

// Multi-session (n_seqs=1..4, tokens_per_seq=1..16) read-only tree verify PLE dilated conv1d
// (kernel=4, dilation=3, history=9) + SiLU + res_hc add (HIP-Graph safe).
// Walks d_parent[seq * tree_stride + i] (tree_stride >= tokens_per_seq) for taps -3, -6, -9,
// falling back to read-only conv_state above root. d_sess_ids may be nullptr (sid = seq).
void ple_dilated_conv1d_silu_add_verify_tree(const float* normed,
                                             const float* gated,
                                             const uint16_t* ple_conv1d_f16,
                                             const float* conv_state_base,
                                             size_t conv_session_stride_floats,
                                             const uint32_t* d_sess_ids,
                                             const int32_t* d_parent,
                                             int tree_stride,
                                             float* res_hc_inplace,
                                             int n_seqs,
                                             int tokens_per_seq,
                                             int channels = kHcHidden,
                                             hipStream_t stream = nullptr);

// Multi-session (n_seqs=1..4) HIP-Graph-safe deferred commit of PLE dilated conv_state along
// each session's winning accepted path d_accept_nodes[seq * accept_stride + 0 .. d_n_accept[seq] - 1].
// d_sess_ids may be nullptr (sid = seq).
void ple_conv_state_commit_device_tree(const float* normed,
                                       float* conv_state_base,
                                       size_t conv_session_stride_floats,
                                       const uint32_t* d_sess_ids,
                                       const int32_t* d_accept_nodes,
                                       int accept_stride,
                                       const int32_t* d_n_accept,
                                       int n_seqs,
                                       int tokens_per_seq,
                                       int channels = kHcHidden,
                                       hipStream_t stream = nullptr);

// Scratch pointers for ple_forward.
// Required capacities for `tokens`:
//   key_proj: tokens * hc * d_model floats
//   val_proj: tokens * d_model floats
//   gated:    tokens * hc * d_model floats
//   normed:   tokens * hc * d_model floats
struct PleForwardScratch {
    float* key_proj = nullptr;
    float* val_proj = nullptr;
    float* gated    = nullptr;
    float* normed   = nullptr;
};

// Full Layer-1 GPU PLE forward pass (runs BEFORE Layer-1 hc_attn):
//   emb:           [tokens, 2048] F32 (uploaded from host gather_ple_embeddings_f32)
//   ple_key:       TensorRef [8192, 2048] (BF16 in GGUF)
//   ple_value:     TensorRef [2048, 2048] (BF16 in GGUF)
//   w_norm_key:    [8192] F32
//   w_norm_query:  [8192] F32
//   w_norm_conv:   [8192] F32
//   ple_conv1d_f16:[8192, 4] F16 (raw uint16_t / __half bits)
//   conv_state:    [9, 8192] F32 (updated in-place)
//   res_hc:        [tokens, 4, 2048] F32 (updated in-place)
void ple_forward(const float* emb,
                 const g4::quant::TensorRef& ple_key,
                 const g4::quant::TensorRef& ple_value,
                 const float* w_norm_key,
                 const float* w_norm_query,
                 const float* w_norm_conv,
                 const uint16_t* ple_conv1d_f16,
                 float* conv_state,
                 float* res_hc_inplace,
                 const PleForwardScratch& scratch,
                 int tokens,
                 int hc = kHcCount,
                 int d_model = kHidden,
                 float eps = kRmsEps,
                 hipStream_t stream = nullptr,
                 g4::quant::QuantBlas* blas = nullptr,
                 g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a,
                 bool write_back_state = true);

// ============================================================================
// 3. Gated DeltaNet (src/models/qwen4_35b/qwen4_35b_gdn.hip)
// ============================================================================
// Dimensions:
//   head_dim = 128, num_k_heads = 16, num_v_heads = 32 (modulo head-sharing: h_qk = h % 16)
//   conv_channels = 8192 (q=2048 | k=2048 | v=4096), z = 4096
//   conv_state: [n_seqs, 3, 8192] F32 (slot 0 = t-3, slot 1 = t-2, slot 2 = t-1)
//   ssm_state:  [n_seqs, 32, 128, 128] F32 stored transposed: state[seq, h, j, i] = S[i][j]
//               (row j contiguous over i in 0..127, matching ops.cpp:11155 & gated_delta_net.cu:66)

// Fused GDN preparation kernel (single launch for both T=1 decode and T>1 prefill):
//   - Computes beta = sigmoid(beta_raw), gate = softplus(alpha_raw + ssm_dt_bias) * ssm_a
//   - Causal depthwise conv1d (k=4, 3-step history, 8192 ch, ssm_conv1d [8192, 4] F32) + SiLU
//   - Updates conv_state [n_seqs, 3, 8192] in-place
//   - Splits into q[n_seqs, tokens, 16, 128], k[n_seqs, tokens, 16, 128], v[n_seqs, tokens, 32, 128]
//   - Applies exact L2 norm x / sqrt(sum(x^2) + eps) to q and k per 128-dim head
// qkv_mixed layout: [n_seqs, tokens, qkv_row_stride] where first 8192 floats are qkv_mixed
//                   (pass qkv_row_stride = 12288 directly for fused attn_qkv_gate output, or 8192).
// ba_raw layout:    [n_seqs, tokens, 64] where [0..31] = beta_raw, [32..63] = alpha_raw.
void gdn_conv1d_silu_l2norm_prep(const float* qkv_mixed,
                                 int qkv_row_stride,
                                 const float* ba_raw,
                                 const float* ssm_conv1d,
                                 const float* ssm_a,
                                 const float* ssm_dt_bias,
                                 float* conv_state,
                                 float* q_out,
                                 float* k_out,
                                 float* v_out,
                                 float* beta_out,
                                 float* gate_out,
                                 int n_seqs,
                                 int tokens,
                                 float eps = kRmsEps,
                                 hipStream_t stream = nullptr);

// Fused GDN recurrence over S[n_seqs, 32, 128, 128] (single-pass R+W state update in registers):
//   For each seq, V-head h in [0..31], h_qk = h % 16, token t in [0..tokens-1]:
//     g = exp(gate[seq, t, h])
//     delta[j] = beta[seq, t, h] * (v[seq, t, h, j] - g * sum_i(S[i,j] * k[seq, t, h_qk, i]))
//     S[i, j] = g * S[i, j] + k[seq, t, h_qk, i] * delta[j]
//     o_out[seq, t, h, j] = (sum_i(S[i, j] * q[seq, t, h_qk, i])) / sqrt(128.0f)
// Bit-consistent between T=1 sequential decode and arbitrary T>1 prefill.
void gdn_recurrence(const float* q,
                    const float* k,
                    const float* v,
                    const float* beta,
                    const float* gate,
                    float* ssm_state_inplace,
                    float* o_out,
                    int n_seqs,
                    int tokens,
                    hipStream_t stream = nullptr,
                    uint16_t* ssm_state_bf16 = nullptr);

// Gated RMSNorm for GDN output (uses sigmoid(z), NOT silu(z)!):
//   out[seq, t, h, j] = rms_norm_j(o[seq, t, h, :], eps) * ssm_norm[j] * sigmoid(z[seq, t, h, j])
// z layout: [n_seqs, tokens, z_row_stride] starting at z_base (pass qkvz + 8192 with z_row_stride = 12288
//           for zero-copy direct read from fused attn_qkv_gate output, or z_row_stride = 4096).
void gdn_gated_rmsnorm(const float* o,
                       const float* ssm_norm,
                       const float* z,
                       int z_row_stride,
                       float* out,
                       int n_seqs,
                       int tokens,
                       float eps = kRmsEps,
                       hipStream_t stream = nullptr,
                       __half* out_f16_opt = nullptr,
                       g4::quant::BlockQ8_1* out_q8_opt = nullptr);

// Shared verify stash layout per GDN layer (max B = 8, 450 KiB/layer -> 13.18 MiB across 30L).
constexpr int    kGdnVerifyMaxBatch         = 8;
constexpr size_t kGdnVerifyStashQkvFloats   = size_t(kGdnVerifyMaxBatch) * kGdnConvChannels;               // 65,536
constexpr size_t kGdnVerifyStashKFloats     = size_t(kGdnVerifyMaxBatch) * kGdnNumKHeads * kGdnHeadDim;    // 16,384
constexpr size_t kGdnVerifyStashVFloats     = size_t(kGdnVerifyMaxBatch) * kGdnNumVHeads * kGdnHeadDim;    // 32,768
constexpr size_t kGdnVerifyStashBetaFloats  = size_t(kGdnVerifyMaxBatch) * kGdnNumVHeads;                  //    256
constexpr size_t kGdnVerifyStashGateFloats  = size_t(kGdnVerifyMaxBatch) * kGdnNumVHeads;                  //    256
constexpr size_t kGdnVerifyLayerStashFloats =
    kGdnVerifyStashQkvFloats + kGdnVerifyStashKFloats + kGdnVerifyStashVFloats +
    kGdnVerifyStashBetaFloats + kGdnVerifyStashGateFloats; // 115,200 floats = 460,800 B (450 KiB)

// Generalized per-layer verify stash float count for arbitrary verify_max_tokens (e.g. 8, 16, 32, 64).
constexpr size_t gdn_verify_layer_stash_floats(int verify_max_tokens) noexcept {
    return static_cast<size_t>(verify_max_tokens) *
           static_cast<size_t>(kGdnConvChannels +
                               kGdnNumKHeads * kGdnHeadDim +
                               kGdnNumVHeads * kGdnHeadDim +
                               kGdnNumVHeads +
                               kGdnNumVHeads);
}

// Read-only B<=8 verify GDN step:
//   - Leaves conv_state and ssm_state completely untouched!
//   - Stashes (qkv_mixed, k, v, beta, gate)[0..tokens-1] into layer_stash_out (size kGdnVerifyLayerStashFloats).
//   - Computes gated RMSNorm output (+ optional out_q8_opt) ready for ssm_out GEMV.
void gdn_verify_step_readonly(const float* qkvz,
                              const float* ba_raw,
                              const float* ssm_conv1d,
                              const float* ssm_a,
                              const float* ssm_dt_bias,
                              const float* ssm_norm,
                              const float* conv_state_readonly,
                              const float* ssm_state_readonly,
                              const uint16_t* ssm_state_bf16_readonly,
                              float* layer_stash_out,
                              float* q_scratch,
                              float* o_scratch,
                              float* out,
                              g4::quant::BlockQ8_1* out_q8_opt,
                              int tokens,
                              float eps = kRmsEps,
                              hipStream_t stream = nullptr,
                              __half* out_f16_opt = nullptr);

// 2-launch batched commit across all num_layers (30) GDN layers on aux_stream_:
// Advances ssm_state (FP32 or BF16) and conv_state by n_accept = d_n_accept[0] (in 1..8) steps
// using the stashed (qkv_mixed, k, v, beta, gate) from d_all_layers_stash (HIP-Graph safe).
void gdn_commit_all_layers_device(float* ssm_state_base,
                                  uint16_t* ssm_state_bf16_base,
                                  size_t ssm_layer_stride_elems,
                                  float* conv_state_base,
                                  size_t conv_layer_stride_floats,
                                  const float* d_all_layers_stash,
                                  const int32_t* d_n_accept,
                                  int num_layers,
                                  int verify_tokens,
                                  hipStream_t stream = nullptr);

// Multi-session read-only verify GDN step (n_seqs=1..4, tokens_per_seq=1..16, flat [n_seqs, tokens_per_seq, ...]):
// Reads conv_state and ssm_state via d_sess_ids[seq] READ-ONLY, stashes (qkv, k, v, beta, gate)
// at stride stash_stride_tokens (must be >= n_seqs * tokens_per_seq) inside layer_stash_out,
// and emits gated RMSNorm out (+ optional out_q8_opt).
void gdn_verify_step_readonly_batch_sessions(const float* qkvz,
                                             const float* ba_raw,
                                             const float* ssm_conv1d,
                                             const float* ssm_a,
                                             const float* ssm_dt_bias,
                                             const float* ssm_norm,
                                             const float* conv_state_layer_base,
                                             size_t conv_session_stride_floats,
                                             const float* ssm_state_layer_base,
                                             const uint16_t* ssm_state_bf16_layer_base,
                                             size_t ssm_session_stride_elems,
                                             const uint32_t* d_sess_ids,
                                             float* layer_stash_out,
                                             int stash_stride_tokens,
                                             float* q_scratch,
                                             float* o_scratch,
                                             float* out,
                                             g4::quant::BlockQ8_1* out_q8_opt,
                                             int n_seqs,
                                             int tokens_per_seq,
                                             float eps = kRmsEps,
                                             hipStream_t stream = nullptr,
                                             __half* out_f16_opt = nullptr);

// 2-launch batched commit across all (num_layers x n_seqs) GDN states reading per-session
// d_n_accept[seq] (in 1..16) and per-session d_sess_ids[seq] (HIP-Graph safe).
void gdn_commit_all_layers_device_batch_sessions(float* ssm_state_base,
                                                 uint16_t* ssm_state_bf16_base,
                                                 size_t ssm_layer_stride_elems,
                                                 size_t ssm_session_stride_elems,
                                                 float* conv_state_base,
                                                 size_t conv_layer_stride_floats,
                                                 size_t conv_session_stride_floats,
                                                 const uint32_t* d_sess_ids,
                                                 const float* d_all_layers_stash,
                                                 size_t stash_layer_stride_floats,
                                                 int stash_stride_tokens,
                                                 const int32_t* d_n_accept,
                                                 int num_layers,
                                                 int n_seqs,
                                                 int verify_tokens_per_seq,
                                                 hipStream_t stream = nullptr);

// Single-layer shared FP32 branch-state scratch capacity (in floats) for tree GDN verify:
//   [max_seqs, max_branch_slots, 32, 128, 128] FP32 (2 MiB per (seq, slot)).
// Shared across all 30 GDN layers sequentially on the verify stream.
// DFS-ordered trees of N nodes require <= floor((N - 1) / 2) slots (<=3 for N<=8, <=7 for N<=16).
constexpr size_t gdn_verify_tree_branch_scratch_floats(int max_seqs,
                                                       int max_branch_slots) noexcept {
    if (max_seqs <= 0 || max_branch_slots <= 0) return 0;
    return static_cast<size_t>(max_seqs) *
           static_cast<size_t>(max_branch_slots) *
           static_cast<size_t>(kGdnNumVHeads) *
           static_cast<size_t>(kGdnHeadDim) *
           static_cast<size_t>(kGdnHeadDim);
}

// Host helper computing minimal-reuse save/load branch slots for a topologically sorted tree
// (0..num_nodes-1, parent[0] == -1, -1 <= parent[i] < i). Returns peak branch slot count used.
// Slot reuse on the same node is valid because recurrence loads before updating and saves after.
int compute_gdn_tree_slots(const int32_t* parent,
                           int num_nodes,
                           int32_t* out_save_slot,
                           int32_t* out_load_slot);

// Multi-session (n_seqs=1..4, tokens_per_seq=1..16) read-only tree verify GDN step (HIP-Graph safe):
//   - Leaves conv_state and ssm_state (FP32 or BF16) untouched.
//   - Conv1D (k=4) walks d_parent[seq * tree_stride + i], falling back to conv_state above root.
//   - Recurrence traverses nodes 0..tokens_per_seq-1 in order; saves post-node FP32 S[32,128,128]
//     into d_branch_scratch when save_slot[i] >= 0 and restores pre-node FP32 S when load_slot[i] >= 0
//     (or reloads committed ssm_state if parent[i] < 0 for i > 0).
//   - If d_save_slot == nullptr || d_load_slot == nullptr, optimal slots are derived on-device from
//     d_parent in LDS.
//   - Stashes (qkv_mixed, k, v, beta, gate) in existing gdn_verify_layer_stash_floats layout at stride
//     stash_stride_tokens (>= n_seqs * tokens_per_seq) and emits gated RMSNorm out (+ optional out_q8_opt).
//   - d_sess_ids may be nullptr (sid = seq). d_branch_scratch may be nullptr iff max_branch_slots == 0.
void gdn_verify_step_readonly_tree(const float* qkvz,
                                   const float* ba_raw,
                                   const float* ssm_conv1d,
                                   const float* ssm_a,
                                   const float* ssm_dt_bias,
                                   const float* ssm_norm,
                                   const float* conv_state_layer_base,
                                   size_t conv_session_stride_floats,
                                   const float* ssm_state_layer_base,
                                   const uint16_t* ssm_state_bf16_layer_base,
                                   size_t ssm_session_stride_elems,
                                   const uint32_t* d_sess_ids,
                                   const int32_t* d_parent,
                                   const int32_t* d_save_slot,
                                   const int32_t* d_load_slot,
                                   int tree_stride,
                                   float* d_branch_scratch,
                                   int max_branch_slots,
                                   float* layer_stash_out,
                                   int stash_stride_tokens,
                                   float* q_scratch,
                                   float* o_scratch,
                                   float* out,
                                   g4::quant::BlockQ8_1* out_q8_opt,
                                   int n_seqs,
                                   int tokens_per_seq,
                                   float eps = kRmsEps,
                                   hipStream_t stream = nullptr,
                                   __half* out_f16_opt = nullptr);

// 2-launch HIP-Graph-safe deferred commit across all (num_layers x n_seqs) GDN states along each
// session's winning accepted path d_accept_nodes[seq * accept_stride + 0 .. d_n_accept[seq] - 1].
// Supports both FP32 and BF16 ssm_state; d_sess_ids may be nullptr (sid = seq).
void gdn_commit_all_layers_device_tree(float* ssm_state_base,
                                       uint16_t* ssm_state_bf16_base,
                                       size_t ssm_layer_stride_elems,
                                       size_t ssm_session_stride_elems,
                                       float* conv_state_base,
                                       size_t conv_layer_stride_floats,
                                       size_t conv_session_stride_floats,
                                       const uint32_t* d_sess_ids,
                                       const float* d_all_layers_stash,
                                       size_t stash_layer_stride_floats,
                                       int stash_stride_tokens,
                                       const int32_t* d_accept_nodes,
                                       int accept_stride,
                                       const int32_t* d_n_accept,
                                       int num_layers,
                                       int n_seqs,
                                       int verify_tokens_per_seq,
                                       hipStream_t stream = nullptr);

// Phase 5B Ultra-Prefill 1-WMMA FP16 Chunked WY Gated DeltaNet with fused sigmoid(z) Gated RMSNorm
// epilogue and optional FP16 output emit (eliminates gdn_gated_rmsnorm launch & [T, 4096] o round-trip).
// Uses 1 CTA per V-head (V=128) so head RMSNorm fuses in-CTA with zero cross-CTA atomics.
// Works natively on gfx1100 (RDNA3 Half16 w32) and gfx1201 (RDNA4 Half8 w32_gfx12).
void gdn_recurrence_chunked_wmma_fast_f16(const float* q,
                                         const float* k,
                                         const float* v,
                                         const float* beta,
                                         const float* gate,
                                         const float* ssm_norm,
                                         const float* z,
                                         int z_row_stride,
                                         float* ssm_state_inplace,
                                         float* out,
                                         __half* out_f16_opt,
                                         int n_seqs,
                                         int tokens,
                                         float eps = kRmsEps,
                                         hipStream_t stream = nullptr,
                                         uint16_t* ssm_state_bf16 = nullptr);

// Scratch pointers for gdn_step_forward (all device pointers).
// Required capacities for total = n_seqs * tokens:
//   q:         total * 16 * 128 floats
//   k:         total * 16 * 128 floats
//   v:         total * 32 * 128 floats
//   beta:      total * 32 floats
//   gate:      total * 32 floats
//   o:         total * 32 * 128 floats (not read/written when fast_f16_wmma == true && tokens >= 32)
// Optional Phase 4A/4C fused decode fields (default nullptr keeps full compatibility):
//   head_sq:   n_seqs * 32 * 8 floats (per-CTA tile_sq slots for deterministic balanced-tree reduction)
//   head_done: n_seqs * 32 uint32_t (zero-initialized once; self-resets in fused decode!)
//   out_q8:    total * 128 BlockQ8_1 (optional pre-quantized output for ssm_out GEMV!)
//   qk_done:   n_seqs * 16 uint32_t (zero-initialized once; enables 1-launch fused GDN decode!)
// Optional Phase 5B Ultra-Prefill fields (default false/nullptr keeps exact 3-WMMA hi+lo default!):
//   fast_f16_wmma: if true and tokens >= 32 on WMMA arch, runs 1-WMMA FP16 WY + fused Gated RMSNorm
//   out_f16_opt:   optional [n_seqs, tokens, 4096] __half output emitted in the same epilogue pass
// Optional Phase 5C BF16 recurrent state storage (default nullptr keeps FP32 ssm_state_inplace):
//   ssm_state_bf16: [n_seqs, 32, 128, 128] raw BF16 (uint16_t) storage with full FP32 register math!
//                   Halves state R+W bandwidth (120 -> 60 MiB) and footprint (60 -> 30 MiB across 30L).
struct GdnStepScratch {
    float* q    = nullptr;
    float* k    = nullptr;
    float* v    = nullptr;
    float* beta = nullptr;
    float* gate = nullptr;
    float* o    = nullptr;
    float* head_sq = nullptr;
    uint32_t* head_done = nullptr;
    g4::quant::BlockQ8_1* out_q8 = nullptr;
    uint32_t* qk_done = nullptr;
    bool fast_f16_wmma = false;
    __half* out_f16_opt = nullptr;
    uint16_t* ssm_state_bf16 = nullptr;
};

// Complete post-projection GDN step: prep (conv1d+SiLU+L2norm+beta/gate) -> recurrence -> gated RMSNorm.
// Consumes fused attn_qkv_gate output qkvz [n_seqs, tokens, 12288] and ssm_beta_alpha output ba [n_seqs, tokens, 64],
// updates conv_state and ssm_state (FP32 or optional BF16) in-place, and writes out [n_seqs, tokens, 4096].
void gdn_step_forward(const float* qkvz,
                      const float* ba_raw,
                      const float* ssm_conv1d,
                      const float* ssm_a,
                      const float* ssm_dt_bias,
                      const float* ssm_norm,
                      float* conv_state_inplace,
                      float* ssm_state_inplace,
                      float* out,
                      const GdnStepScratch& scratch,
                      int n_seqs,
                      int tokens,
                      float eps = kRmsEps,
                      hipStream_t stream = nullptr,
                      uint16_t* ssm_state_bf16 = nullptr,
                      __half* out_f16_opt = nullptr);

// Multi-session 1-launch fused GDN decode (T=1/seq across n_seqs sessions):
// Indexes per-session conv_state and ssm_state (FP32 or BF16) via d_sess_ids[seq] while
// consuming contiguous qkvz[n_seqs, 12288], ba_raw[n_seqs, 64], out[n_seqs, 4096], and scratch.
// Bit-exact with per-session gdn_step_forward(..., n_seqs=1, tokens=1).
void gdn_step_forward_batch_sessions(const float* qkvz,
                                     const float* ba_raw,
                                     const float* ssm_conv1d,
                                     const float* ssm_a,
                                     const float* ssm_dt_bias,
                                     const float* ssm_norm,
                                     float* conv_state_layer_base,
                                     size_t conv_session_stride_floats,
                                     float* ssm_state_layer_base,
                                     uint16_t* ssm_state_bf16_layer_base,
                                     size_t ssm_session_stride_elems,
                                     const uint32_t* d_sess_ids,
                                     float* out,
                                     const GdnStepScratch& scratch,
                                     int n_seqs,
                                     float eps = kRmsEps,
                                     hipStream_t stream = nullptr,
                                     __half* out_f16_opt = nullptr);

// ============================================================================
// 4. MoE Router, Shared Expert & Prefill Bucketing (src/models/qwen4_35b/qwen4_35b_moe.hip)
// ============================================================================

constexpr int      kRouteCounterLayers     = 40;
constexpr int      kRouteCounterLayerSize  = kMoeNumExperts;                           // 256
constexpr uint32_t kRouteCounterBankElems  = static_cast<uint32_t>(kRouteCounterLayers * kMoeNumExperts); // 10240
constexpr uint32_t kRouteCounterTotalElems = 2u * kRouteCounterBankElems;              // 20480

// Double-buffered, HIP-graph-safe device control block for exact 40x256 logical expert route counting.
// Graphs capture a fixed `uint32_t* hits_banks` (contiguous [2, bank_stride], e.g. 2 * 40 * 256) and
// a fixed `const RouteCounterCtrl* d_ctrl`. Host rotates `active_bank` (0 <-> 1) or updates `enabled` /
// `sample_mask` / `step_ticket` via async H2D without recapturing HIP graphs.
// Keep prefill and decode counts separate by allocating distinct (hits_banks, d_ctrl) pairs per phase.
//
// Uniform scalar predicate (single 16B scalar load -> near-zero cost when disabled or skipped):
//   should_count = (ctrl->enabled != 0u) && ((ctrl->step_ticket & ctrl->sample_mask) == 0u)
//   - Always-on (prefill / offload mailbox): enabled=1, sample_mask=0 -> counts every logical assignment once.
//   - Bounded 1/N sampling (all-resident decode, N power-of-2 e.g. 8): enabled=1, sample_mask=N-1,
//     calling moe_route_counter_advance_step(d_ctrl, stream) once per decode step before layer 0.
//   - Disabled: enabled=0 -> skips all counter atomics.
// Target element: hits_banks + (ctrl->active_bank & 1u) * bank_stride + layer_offset + logical_id.
struct alignas(16) RouteCounterCtrl {
    uint32_t active_bank = 0u; // 0 or 1 (masked with & 1u on device)
    uint32_t enabled     = 1u; // 0 => skip atomics; non-zero => active
    uint32_t sample_mask = 0u; // 0 => count every step; (2^k - 1) => count iff (step_ticket & sample_mask) == 0
    uint32_t step_ticket = 0u; // monotonic step counter (advanced via moe_route_counter_advance_step or host)
};
static_assert(sizeof(RouteCounterCtrl) == 16, "RouteCounterCtrl must be 16-byte POD");

// Fused 256-expert softmax + top-8 selection (lower expert ID wins ties) + weight renormalization:
//   probs = softmax(logits[t, :])
//   select top_k largest probs -> top_ids[t, k], top_weights[t, k] = p_k / max(sum(p), 2^-14)
// Optimized 1-wave32-per-token zero-LDS zero-spill path for num_experts==256, top_k==8;
// supports general num_experts <= 1024, top_k <= 32 via LDS fallback.
// Optional trailing route counter args fuse exact logical hit counting with zero extra launches.
void moe_router_softmax_topk(const float* logits,
                             int32_t* top_ids,
                             float* top_weights,
                             int tokens,
                             int num_experts = kMoeNumExperts,
                             int top_k = kMoeTopK,
                             hipStream_t stream = nullptr,
                             uint32_t* route_hits_banks = nullptr,
                             const RouteCounterCtrl* d_route_ctrl = nullptr,
                             uint32_t route_bank_stride = kRouteCounterBankElems,
                             uint32_t route_layer_offset = 0u);

// High-BW fused F32 router projection [num_experts, d_model] + softmax + top-k + renorm
// for decode (tokens <= 4, num_experts == 256, top_k == 8, d_model % 4 == 0).
//   logits_scratch: device buffer of >= tokens * num_experts floats (required).
//   done_counter:   optional zero-initialized device uint32_t[tokens] for 1-launch last-CTA
//                   fused epilogue (self-resets to 0 for hipGraph replay!). When nullptr,
//                   runs deterministic 2-launch high-BW F32 GEMV + softmax/topk.
// Optional trailing route counter args fuse exact logical hit counting (counted once whether
// done_counter is null or non-null).
void moe_router_f32_fused_decode(const float* w_router_f32,
                                 const float* x,
                                 int32_t* top_ids,
                                 float* top_weights,
                                 float* logits_scratch,
                                 int tokens,
                                 int num_experts = kMoeNumExperts,
                                 int d_model = kHidden,
                                 int top_k = kMoeTopK,
                                 hipStream_t stream = nullptr,
                                 uint32_t* done_counter = nullptr,
                                 bool non_temporal = false,
                                 uint32_t* route_hits_banks = nullptr,
                                 const RouteCounterCtrl* d_route_ctrl = nullptr,
                                 uint32_t route_bank_stride = kRouteCounterBankElems,
                                 uint32_t route_layer_offset = 0u);

// Bit-exact 4-token weight-shared FP32 prefill router projection:
//   logits_out[t, e] = dot(w_router_f32[e, :], x[t, :])
// Shares each F32 router weight float4 load across 4 tokens while preserving per-token
// vector-load, FMA, and wave32 reduction order identically to fp32_ref (0 VGPR spills).
void moe_router_f32_prefill_tiled(const float* w_router_f32,
                                  const float* x,
                                  float* logits_out,
                                  int tokens,
                                  int num_experts = kMoeNumExperts,
                                  int d_model = kHidden,
                                  hipStream_t stream = nullptr);

// High-BW 2-launch fused Q8_0 Shared Expert decode + optional gated residual add into out:
//   if add_residual == true:  out += sigmoid(w_gate_inp_shexp . x) * down_shexp(silu(gate(x)) * up(x))
//   if add_residual == false: out  = sigmoid(w_gate_inp_shexp . x) * down_shexp(silu(gate(x)) * up(x))
// Setting add_residual=false with a dedicated output buffer enables 100% race-free multi-stream
// concurrency alongside Router + MoE-8 inside hipGraph!
// Supports optional pre-quantized BlockQ8_1* x_q8 (e.g. from hc_mix_forward mixed_q8_out) to skip
// activation quantization. Requires scratch_gate_scalar[tokens] and scratch_hidden[tokens * d_ff].
void shared_expert_decode_fused_q8_0(const g4::quant::TensorRef& w_gate_shexp,
                                     const g4::quant::TensorRef& w_up_shexp,
                                     const g4::quant::TensorRef& w_down_shexp,
                                     const float* w_gate_inp_shexp,
                                     const float* x,
                                     const g4::quant::BlockQ8_1* x_q8, // optional (nullptr quantizes x)
                                     float* moe_out_inplace,
                                     float* scratch_gate_scalar,
                                     float* scratch_hidden,
                                     int tokens,
                                     hipStream_t stream = nullptr,
                                     bool add_residual = true,
                                     bool non_temporal = false);

// Phase 4C/6 1-Launch Super-Fused B=1,2,4 Decode Router + Shared Expert (128 CTAs x 256T,
// generalized across Q8_0/Q6_K/Q5_K/Q4_K shared expert weights, packed+SoA):
//   Phase 0: F32 Router GEMV [256, 2048] + SharedExp gate/up+SiLU [512, 2048] + gate_scalar[0..B-1]
//   Barrier: self-resetting 2-word L2 grid barrier (grid_bar[0..1], zero-initialized once)
//   Phase 1: SharedExp down * gate_scalar -> shexp_out [B, 2048] AND Router softmax+top-8+renorm
//            overlapped across CTA 33 waves 0..B-1 (zero serial softmax tail!).
// Writes shexp_out directly (add_residual=false) for zero-overhead dual-residual HC combine.
// Falls back automatically to weight-shared separate router + shared_expert_decode_fused_q8_0
// when tokens > 4, grid_bar is null, or co-residency prerequisites are not met.
void moe_router_and_shexp_decode_q8_0(const float* w_router_f32,
                                      const g4::quant::TensorRef& w_gate_shexp,
                                      const g4::quant::TensorRef& w_up_shexp,
                                      const g4::quant::TensorRef& w_down_shexp,
                                      const float* w_gate_inp_shexp,
                                      const float* x,
                                      const g4::quant::BlockQ8_1* x_q8,
                                      float* scratch_router_logits,
                                      int32_t* top_ids,
                                      float* top_weights,
                                      float* scratch_gate_scalar,
                                      float* scratch_hidden,
                                      float* shexp_out,
                                      uint32_t* grid_bar,
                                      uint32_t* fallback_router_done,
                                      hipStream_t stream = nullptr,
                                      bool non_temporal = false,
                                      int tokens = 1,
                                      uint32_t* route_hits_banks = nullptr,
                                      const RouteCounterCtrl* d_route_ctrl = nullptr,
                                      uint32_t route_bank_stride = kRouteCounterBankElems,
                                      uint32_t route_layer_offset = 0u);

// D5 FP16-activation v_dot2_f32_f16 (f16_fdot2) 2-launch fused Shared Expert decode (B = 1..32):
//   - Exact FP32 gate_scalar = sigmoid(dot(w_gate_inp_shexp, x_f32))
//   - fdot2 gate/up + SiLU -> __half scratch_hidden_f16[tokens, d_ff] (consumes x_f16, or casts x_f32 if nullptr)
//   - fdot2 down * gate_scalar (+ optional residual add into moe_out_inplace)
// Supports {Q8_0 (packed/SoA), Q6_K (packed/SoA), Q5_K, Q4_K} with TileB=16 single-pass
// (non_temporal gated on gy == 1) and 0.0e+00 B=1 == B=2..32 parity.
void shared_expert_decode_fused_f16(const g4::quant::TensorRef& w_gate_shexp,
                                    const g4::quant::TensorRef& w_up_shexp,
                                    const g4::quant::TensorRef& w_down_shexp,
                                    const float* w_gate_inp_shexp,
                                    const float* x_f32,
                                    const __half* x_f16, // optional (nullptr casts x_f32 -> f16 in LDS)
                                    float* moe_out_inplace,
                                    float* scratch_gate_scalar,
                                    __half* scratch_hidden_f16,
                                    int tokens,
                                    hipStream_t stream = nullptr,
                                    bool add_residual = true,
                                    bool non_temporal = false);

// D5 1-Launch Super-Fused B in {1, 2, 4} Decode Exact-FP32 Router + f16_fdot2 Shared Expert (128 CTAs x 256T):
//   Phase 0: Exact FP32 Router GEMV [256, 2048] + fdot2 SharedExp gate/up+SiLU -> __half + exact FP32 gate_scalar
//   Barrier: self-resetting 2-word L2 grid barrier (grid_bar[0..1], zero-initialized once)
//   Phase 1: fdot2 SharedExp down * gate_scalar -> shexp_out [B, 2048] AND Router softmax+top-8+renorm
//            overlapped across CTA 33 waves 0..B-1.
// Falls back cleanly to moe_router_f32_fused_decode + shared_expert_decode_fused_f16 for B=3, B>4,
// null grid_bar/x_f16, or non-resident devices with 0.0e+00 parity across B=1..32.
void moe_router_and_shexp_decode_f16(const float* w_router_f32,
                                     const g4::quant::TensorRef& w_gate_shexp,
                                     const g4::quant::TensorRef& w_up_shexp,
                                     const g4::quant::TensorRef& w_down_shexp,
                                     const float* w_gate_inp_shexp,
                                     const float* x_f32,
                                     const __half* x_f16,
                                     float* scratch_router_logits,
                                     int32_t* top_ids,
                                     float* top_weights,
                                     float* scratch_gate_scalar,
                                     __half* scratch_hidden_f16,
                                     float* shexp_out,
                                     uint32_t* grid_bar,
                                     uint32_t* fallback_router_done,
                                     hipStream_t stream = nullptr,
                                     bool non_temporal = false,
                                     int tokens = 1,
                                     uint32_t* route_hits_banks = nullptr,
                                     const RouteCounterCtrl* d_route_ctrl = nullptr,
                                     uint32_t route_bank_stride = kRouteCounterBankElems,
                                     uint32_t route_layer_offset = 0u);

// Computes per-token shared expert sigmoid scalar gate:
//   shared_gate_out[t] = sigmoid(dot(w_gate_inp_shexp, x[t]))
void shared_expert_gate_scalar(const float* w_gate_inp_shexp,
                               const float* x,
                               float* shared_gate_out,
                               int tokens,
                               int d_model = kHidden,
                               hipStream_t stream = nullptr);

// Elementwise SwiGLU for shared expert (prefill path after QuantBlas gate/up projections):
//   hidden_out[t, r] = silu(gate_proj[t, r]) * up_proj[t, r]
void shared_expert_swiglu(const float* gate_proj,
                          const float* up_proj,
                          float* hidden_out,
                          int tokens,
                          int d_ff = kSharedIntermediate,
                          hipStream_t stream = nullptr);

// Fused shared expert gated add:
//   out[t, d] = moe_out[t, d] + shared_gate[t] * shexp_down[t, d]
// out == moe_out (in-place) is supported.
void shared_expert_gated_add(const float* moe_out,
                             const float* shexp_down,
                             const float* shared_gate,
                             float* out,
                             int tokens,
                             int d_model = kHidden,
                             hipStream_t stream = nullptr);

// Scratch pointers for shared_expert_gate_swiglu_add (device pointers):
//   zero_ids:    int32_t[tokens] initialized to 0 (only needed for decode path tokens <= 4;
//                if nullptr on decode path, falls back to quant_gemv_decode + shared_expert_gated_add)
//   gate_scalar: float[tokens]
//   hidden:      float[tokens * d_ff]
//   gate_proj:   float[tokens * d_ff]    (only needed when tokens > 4 or zero_ids == nullptr)
//   up_proj:     float[tokens * d_ff]    (only needed when tokens > 4 or zero_ids == nullptr)
//   down_out:    float[tokens * d_model] (only needed when tokens > 4 or zero_ids == nullptr)
struct SharedExpertScratch {
    const int32_t* zero_ids = nullptr;
    float* gate_scalar      = nullptr;
    float* hidden           = nullptr;
    float* gate_proj        = nullptr;
    float* up_proj          = nullptr;
    float* down_out         = nullptr;
};

// Complete shared expert forward + gated residual add into moe_out_inplace:
//   moe_out_inplace += sigmoid(w_gate_inp_shexp . x) * down_shexp(silu(gate_shexp(x)) * up_shexp(x))
// Uses g4::quant::quant_moe_gate_up_silu + shared_expert_gate_scalar + quant_moe_down_weighted_sum
// (add_residual=true, zero intermediate [d_model] buffer!) for B=1..4 decode when zero_ids != nullptr,
// and QuantBlas (or quant_gemv_decode) + SwiGLU + shared_expert_gated_add for prefill.
void shared_expert_gate_swiglu_add(const g4::quant::TensorRef& w_gate_shexp,
                                   const g4::quant::TensorRef& w_up_shexp,
                                   const g4::quant::TensorRef& w_down_shexp,
                                   const float* w_gate_inp_shexp,
                                   const float* x,
                                   float* moe_out_inplace,
                                   const SharedExpertScratch& scratch,
                                   int tokens,
                                   hipStream_t stream = nullptr,
                                   g4::quant::QuantBlas* blas = nullptr,
                                   g4::quant::GemvActMode mode = g4::quant::GemvActMode::q8_1_dp4a);

// Prefill token-expert bucketing descriptor (T > 1 batched MoE):
struct MoeBuckets {
    int tokens = 0;
    int num_experts = 0;
    int top_k = 0;
    std::vector<int32_t> expert_offsets;       // size num_experts + 1 (CSR prefix sums)
    std::vector<int32_t> active_experts;       // expert IDs with count > 0, ascending
    std::vector<int32_t> sorted_token_ids;     // size tokens * top_k: token idx per bucketed slot
    std::vector<float>   sorted_weights;       // size tokens * top_k: router weight per bucketed slot
    std::vector<int32_t> token_slot_to_sorted; // size tokens * top_k: inverse map for deterministic gather-sum
};

// Host-side O(T*K + E) counting-sort bucketing of top_ids[tokens * top_k] & top_weights[tokens * top_k].
MoeBuckets build_moe_buckets(const int32_t* top_ids,
                             const float* top_weights,
                             int tokens,
                             int num_experts = kMoeNumExperts,
                             int top_k = kMoeTopK);

// Zero-sync single-launch GPU counting-sort bucketing for 256-expert prefill/verify MoE.
// Produces CSR expert_offsets[257], sorted_token_ids[tokens * top_k], and optional
// sorted_weights[tokens * top_k] and/or token_slot_to_sorted[tokens * top_k] directly on GPU.
// When zero_out_opt != nullptr && zero_out_floats > 0, zeroes zero_out_opt[0..zero_out_floats)
// in the same launch (eliminating a separate memset before quant_moe_verify_down_gather_f32).
void moe_build_buckets_gpu(const int32_t* top_ids,
                           const float* top_weights,
                           int32_t* expert_offsets,
                           int32_t* sorted_token_ids,
                           float* sorted_weights,
                           int32_t* token_slot_to_sorted,
                           int tokens,
                           int num_experts = kMoeNumExperts,
                           int top_k = kMoeTopK,
                           hipStream_t stream = nullptr,
                           int32_t* active_experts_opt = nullptr,
                           int32_t* num_active_opt = nullptr,
                           float* zero_out_opt = nullptr,
                           int zero_out_floats = 0);

// GPU gather of input rows for bucketed prefill MoE:
//   x_gathered[s, d] = x[sorted_token_ids[s], d]  for s in [0, total_assignments)
void moe_gather_tokens(const float* x,
                       const int32_t* sorted_token_ids,
                       float* x_gathered,
                       int total_assignments,
                       int d_model = kHidden,
                       hipStream_t stream = nullptr);

// Deterministic atomic-free weighted reduction of bucketed MoE expert outputs:
//   out[t, d] = sum_{k=0..top_k-1} top_weights[t*top_k + k] *
//               expert_outs[token_slot_to_sorted[t*top_k + k], d]
void moe_gather_weighted_sum(const float* expert_outs,
                             const int32_t* token_slot_to_sorted,
                             const float* top_weights,
                             float* out,
                             int tokens,
                             int top_k = kMoeTopK,
                             int d_model = kHidden,
                             hipStream_t stream = nullptr);

// ============================================================================
// 5. Elastic/Static Expert Offload & Coherent Mailbox Kernels (decode B <= 4)
// ============================================================================
// Allocated in hipHostMallocCoherent | hipHostMallocMapped uncached system memory.
// Separate 64-byte cache lines avoid false sharing between GPU request publication
// and CPU completion publication.
struct alignas(64) Qwen4OffloadMailboxLayer {
    alignas(64) uint32_t req_seq;
    uint32_t batch;
    uint32_t cold_count;
    uint32_t has_q8;
    uint32_t abort_flag;
    uint32_t _pad_req[11];
    int32_t  cold_phys[4 * kMoeTopK];
    int32_t  cold_slots[4 * kMoeTopK];

    alignas(64) uint32_t done_seq;
    uint32_t completed_count;
    uint32_t _pad_done[14];

    alignas(64) float input_f32[4 * kHidden];
    alignas(64) quant::BlockQ8_1 input_q8[4 * (kHidden / 32)];
    alignas(64) float output_f32[4 * kMoeTopK * kHidden];
};
static_assert(sizeof(quant::BlockQ8_1) % 4 == 0, "BlockQ8_1 must be 4-byte aligned in size");
static_assert(offsetof(Qwen4OffloadMailboxLayer, done_seq) % 64 == 0, "done_seq cacheline alignment");
static_assert(offsetof(Qwen4OffloadMailboxLayer, input_f32) % 64 == 0, "input_f32 cacheline alignment");
static_assert(offsetof(Qwen4OffloadMailboxLayer, input_q8) % 64 == 0, "input_q8 cacheline alignment");
static_assert(offsetof(Qwen4OffloadMailboxLayer, output_f32) % 64 == 0, "output_f32 cacheline alignment");

// Increments GPU step sequence number (wrapping 0 -> 1 so 0 remains the idle sentinel).
void moe_offload_increment_step(uint32_t* d_step_seq, hipStream_t stream = nullptr);

// Remaps logical expert IDs -> physical slots via d_perm (may alias top_ids == out_ids),
// optionally increments live logical hit counters, and optionally masks slots >= *d_hot_count_opt to -1.
// When d_route_ctrl != nullptr, d_expert_hits_opt is treated as hits_banks_base and indexed via
// (d_route_ctrl->active_bank & 1u) * route_bank_stride + route_layer_offset + logical (HIP-graph safe).
void moe_offload_remap_and_count(const int32_t* top_ids,
                                 const int32_t* d_perm,
                                 const uint32_t* d_hot_count_opt,
                                 uint32_t* d_expert_hits_opt,
                                 int32_t* out_ids,
                                 int count,
                                 int num_experts = kMoeNumExperts,
                                 hipStream_t stream = nullptr,
                                 const RouteCounterCtrl* d_route_ctrl = nullptr,
                                 uint32_t route_bank_stride = kRouteCounterBankElems,
                                 uint32_t route_layer_offset = 0u);

// Graph-capturable decode dispatch: remaps logical IDs via d_perm, increments logical hits,
// writes -1 to out_perm_ids for cold slots (>= *d_hot_count), and when cold > 0 copies
// input_f32 (and optional input_q8_opt) into mb_dev and publishes req_seq with system release.
// When d_route_ctrl != nullptr, d_expert_hits is treated as hits_banks_base (HIP-graph safe bank swap).
void moe_offload_mailbox_dispatch(const int32_t* top_ids,
                                  const float* input_f32,
                                  const quant::BlockQ8_1* input_q8_opt,
                                  const int32_t* d_perm,
                                  const uint32_t* d_hot_count,
                                  uint32_t* d_expert_hits,
                                  int32_t* out_perm_ids,
                                  uint32_t* d_has_cold,
                                  const uint32_t* d_step_seq,
                                  Qwen4OffloadMailboxLayer* mb_dev,
                                  int batch,
                                  int hidden_dim = kHidden,
                                  hipStream_t stream = nullptr,
                                  const uint32_t* d_timeout_flag = nullptr,
                                  const RouteCounterCtrl* d_route_ctrl = nullptr,
                                  uint32_t route_bank_stride = kRouteCounterBankElems,
                                  uint32_t route_layer_offset = 0u);

// Standalone exact logical route counter (fallback / comparison vs fused router counting).
// Targets: hits_banks + bank * bank_stride + layer_offset + logical_id.
//   - When d_ctrl != nullptr: uses d_ctrl->{active_bank, enabled, sample_mask, step_ticket}.
//   - Otherwise: uses bank = (d_active_bank != nullptr) ? (*d_active_bank & 1u) : 0u;
//     when sample_stride > 1u, counts assignments with (idx % sample_stride) == 0u.
void moe_count_logical_routes(const int32_t* top_ids,
                              uint32_t* hits_banks,
                              const uint32_t* d_active_bank,
                              uint32_t bank_stride,
                              uint32_t layer_offset,
                              int n_assign,
                              int num_experts = kMoeNumExperts,
                              hipStream_t stream = nullptr,
                              uint32_t sample_stride = 1u,
                              const RouteCounterCtrl* d_ctrl = nullptr);

// HIP-graph-safe 1-thread increment of d_ctrl->step_ticket (invoke once per step before layer 0
// so all 40 layers observe the same sampling decision under bounded 1/N sampling).
void moe_route_counter_advance_step(RouteCounterCtrl* d_ctrl,
                                    hipStream_t stream = nullptr);

// Zeroes bank (bank_idx & 1u) of hits_banks (equivalent to hipMemsetAsync on that bank slice).
void moe_route_counter_zero_bank(uint32_t* hits_banks,
                                 uint32_t bank_idx,
                                 uint32_t bank_stride = kRouteCounterBankElems,
                                 hipStream_t stream = nullptr);

// HIP-graph-safe zeroing of the currently INACTIVE bank (1u - (d_ctrl->active_bank & 1u)).
void moe_route_counter_zero_inactive_bank(uint32_t* hits_banks,
                                          const RouteCounterCtrl* d_ctrl,
                                          uint32_t bank_stride = kRouteCounterBankElems,
                                          hipStream_t stream = nullptr);

// Graph-capturable decode join: returns immediately if *d_has_cold == 0; otherwise polls
// mb_dev->done_seq == *d_step_seq and copies the compact CPU rows to their original expert slots.
void moe_offload_mailbox_wait_copy(const uint32_t* d_has_cold,
                                  const uint32_t* d_step_seq,
                                  const Qwen4OffloadMailboxLayer* mb_dev,
                                  float* cold_outputs,
                                  uint32_t* d_timeout_flag,
                                  int batch,
                                  int hidden_dim = kHidden,
                                  hipStream_t stream = nullptr,
                                  uint64_t max_spins = 500000000ull);

} // namespace g4::qwen4
