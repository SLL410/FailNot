#pragma once

// Standalone DFlash 2 Draft Model module for Qwen4-35B-A3B.
// Supports both BF16 and Q8_0 GGUF checkpoints without dtype hardcoding,
// per-session 2048-token circular sliding-window KV ring (10 MiB/session),
// and dual-arch (gfx1100 RDNA3 + gfx1201 RDNA4, wave32) HIP kernels.
//
// Reference provenance:
//   vendor/llama.cpp commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License):
//     src/models/dflash.cpp, src/models/dflash2.cpp, common/speculative.cpp.

#include "g4/gguf.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/quant/types.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace g4 {

// ============================================================================
// Fixed Qwen4-35B-A3B DFlash 2 Geometry Constants
// ============================================================================

constexpr uint32_t kDFlash2Layers         = 5;
constexpr uint32_t kDFlash2Hidden         = 2048;
constexpr uint32_t kDFlash2AuxInputDim    = kDFlash2Layers * kDFlash2Hidden; // 10240
constexpr uint32_t kDFlash2Ffn            = 6144;
constexpr uint32_t kDFlash2QueryHeads     = 16;
constexpr uint32_t kDFlash2KvHeads        = 2;
constexpr uint32_t kDFlash2HeadDim        = 128;
constexpr uint32_t kDFlash2RopeDim        = 128;
constexpr double   kDFlash2RopeFreqBase   = 10000000.0;
constexpr float    kDFlash2RmsEps         = 1e-6f;
constexpr uint32_t kDFlash2BlockSize      = 8;
constexpr uint32_t kDFlash2DraftTokens    = kDFlash2BlockSize - 1; // 7
constexpr uint32_t kDFlash2MaxBlockSize   = 16;
constexpr uint32_t kDFlash2MaxBatchTokens = 32; // up to B=4 x K=8, B=2 x K=16, or B=1 x K=16
constexpr uint32_t kDFlash2ConvKernelSize = 2;
constexpr uint32_t kDFlash2ConvGroupSize  = 16;
constexpr uint32_t kDFlash2ConvGroups     = kDFlash2Hidden / kDFlash2ConvGroupSize; // 128
constexpr uint32_t kDFlash2ConvProjDim    = 2 * kDFlash2ConvKernelSize * kDFlash2ConvGroups; // 512
constexpr uint32_t kDFlash2SelectorRank   = 256;
constexpr uint32_t kDFlash2SelectorTopK   = 16;
constexpr uint32_t kDFlash2SlidingWindow  = 2048;
constexpr uint32_t kDFlash2MaskTokenId    = 248077;
constexpr uint32_t kDFlash2VocabSize      = 248320;
constexpr uint32_t kDFlash2ExpectedTensors = 81;
constexpr uint32_t kDFlash2MaxSessions    = 4;
constexpr std::array<uint32_t, kDFlash2Layers> kDFlash2TargetLayers = {{20, 24, 28, 32, 36}};

// ============================================================================
// GGUF Inspection & Architecture Detection (Host-only, CPU-safe)
// ============================================================================

struct DFlash2Inspection {
    uint32_t block_count = 0;
    uint64_t context_length = 0;
    uint32_t embedding_length = 0;
    uint32_t feed_forward_length = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t rope_dimension_count = 0;
    double   rope_freq_base = 0.0;
    double   rms_eps = 0.0;
    uint32_t block_size = 0;
    uint32_t conv_kernel_size = 0;
    uint32_t conv_group_size = 0;
    uint32_t selector_rank = 0;
    uint32_t selector_top_k = 0;
    double   logit_scale = 1.0;
    uint32_t sliding_window = 0;
    bool     causal = false;
    uint32_t mask_token_id = 0;
    uint32_t vocab_size = 0;
    std::vector<uint32_t> target_layers;
    std::vector<bool>     sliding_window_pattern;
    std::array<uint32_t, 4> rope_dimension_sections = {{0, 0, 0, 0}};

    uint32_t kv_count = 0;
    uint32_t tensor_count = 0;
    quant::GgmlType primary_weight_dtype = quant::GgmlType::BF16;
    uint64_t total_weight_bytes = 0;
    uint64_t weight_arena_bytes = 0;   // Exact sum of 256B-aligned tensor slots in d_weight_arena.
    uint64_t kv_bytes_per_session = 0; // 10 MiB/session (5L x 2(K,V) x 2048 x 2 x 128 x 2B)
    uint64_t scratch_bytes = 0;        // Exact d_scratch_arena size allocated in DFlash2Engine ctor.
    uint64_t upload_repack_bytes = 0;  // Transient d_repack_tmp size during Q8_0 SoA upload (freed before KV/scratch).
};

// Fast check: true iff general.architecture == "dflash" and selector_hidden.weight is present.
bool is_dflash2_model(const GgufReader& r);

// Validates all required DFlash 2 metadata keys and all 81 tensor shapes/dtypes.
// Supports both BF16 and Q8_0 checkpoints without dtype hardcoding.
// Throws std::runtime_error / std::invalid_argument on any mismatch.
DFlash2Inspection inspect_dflash2(const GgufReader& r);
DFlash2Inspection inspect_dflash2(const std::string& path);

// ============================================================================
// DFlash 2 Engine (GPU Weight Resident + Per-Session 2048-Token KV Ring)
// ============================================================================

struct DFlash2Options {
    int max_sessions = 1; // 1..4
    // Optional externally-owned QuantBlas instance (e.g., shared from Qwen4_35B_Engine)
    // used for large prefill-tail injections (n_tokens > 8). When nullptr, DFlash2Engine
    // lazily creates its own QuantBlas only if inject_target_hidden is called with n_tokens > 8.
    quant::QuantBlas* shared_blas = nullptr;
};

// Optional custom target LM head callback:
//   Projects d_hidden[n_rows, 2048] FP32 -> d_logits_out[n_rows, vocab_size] FP32.
using DFlash2LmHeadFn = std::function<void(
    const float* d_hidden,
    int n_rows,
    float* d_logits_out,
    hipStream_t stream)>;

// Optional fused target LM head + top-16 callback (skips materializing [7, vocab_size] logits):
//   Projects d_hidden[n_rows, 2048] FP32 and writes descending top-16
//   d_cand_ids[n_rows, 16] (int32) and d_unary_vals[n_rows, 16] (float, already scaled by logit_scale).
using DFlash2LmHeadTopKFn = std::function<void(
    const float* d_hidden,
    int n_rows,
    int32_t* d_cand_ids,
    float* d_unary_vals,
    hipStream_t stream)>;

// Fused target LM head + top-16 callback with aligned FP32 and pre-quantized
// BlockQ8_1 output_norm rows, compacted across sessions with anchors omitted.
using DFlash2LmHeadTopKQ8Fn = std::function<void(
    const float* d_hidden_f32,
    const quant::BlockQ8_1* d_hidden_q8,
    int n_rows,
    int32_t* d_cand_ids,
    float* d_unary_vals,
    hipStream_t stream)>;

// Multi-session batch draft / inject descriptors (1 <= n_sessions <= 4, n_sessions * block_size <= 32).
struct DFlash2BatchSessionInput {
    int session = 0;
    int anchor_token_id = 0;
    int pos_start = 0;
    bool greedy = true;
    float temperature = 1.0f;
    uint64_t rng_seed = 0;
};

struct DFlash2BatchInjectInput {
    int session = 0;
    int pos_start = 0;
    int n_tokens = 0;
};

constexpr int kDFlash2TreeMaxNodes = 16;

// One DFS-ordered proposal per session, including the root at index zero.
struct DFlash2Proposal {
    int32_t count;
    uint32_t token[kDFlash2TreeMaxNodes];
    int32_t parent[kDFlash2TreeMaxNodes];
    int32_t depth[kDFlash2TreeMaxNodes];
    uint32_t ancestors[kDFlash2TreeMaxNodes];
    int32_t save_slot[kDFlash2TreeMaxNodes];
    int32_t load_slot[kDFlash2TreeMaxNodes];
    float probability[kDFlash2TreeMaxNodes];
};

// Extend the last leaf as a verify-only chain. The proposal count remains unchanged.
void dflash2_pad_proposal(DFlash2Proposal& proposal, int verify_nodes);

struct DFlash2SelectorOutput {
    DFlash2Proposal* proposals = nullptr;
    int max_nodes = 0;
    float p_min = 0.0f;
    bool tree = false;
    bool operator==(const DFlash2SelectorOutput&) const = default;
};

struct DFlash2AcceptedPath {
    int count = 0;
    int32_t node[kDFlash2BlockSize]{};
    uint32_t emitted[kDFlash2BlockSize]{};
};

// The final emission becomes the next anchor. Only rows that predicted an
// emission enter the committed path, including at EOS or the output limit.
DFlash2AcceptedPath dflash2_accept_greedy(const DFlash2Proposal& proposal,
                                        const int32_t* target_argmax, uint32_t output_limit,
                                        const std::vector<uint32_t>& stop_ids);

class DFlash2Engine {
public:
    explicit DFlash2Engine(const GgufReader& r, const DFlash2Options& opts = {});
    explicit DFlash2Engine(const std::string& path, const DFlash2Options& opts = {});
    ~DFlash2Engine() noexcept;

    DFlash2Engine(const DFlash2Engine&) = delete;
    DFlash2Engine& operator=(const DFlash2Engine&) = delete;
    DFlash2Engine(DFlash2Engine&&) noexcept;
    DFlash2Engine& operator=(DFlash2Engine&&) noexcept;

    const DFlash2Inspection& inspection() const noexcept;
    int max_sessions() const noexcept;
    int session_ring_pos_end(int session) const;
    int session_ring_valid_count(int session) const;

    // Resets a session's circular KV ring state (O(1), zero GPU rollback required).
    void reset_session(int session);

    // Projects target multi-layer hidden features d_aux_hidden[n_tokens, 10240] FP32
    // through fc.weight + enc.output_norm + 5-layer K/V + k_norm + NeoX-128 RoPE
    // and writes into the session's 2048-token FP16 circular ring at [(pos_start + t) % 2048].
    // Fast path for n_tokens <= 8 (single-weight-read GEMV); chunked QuantBlas path for n_tokens <= 2048.
    void inject_target_hidden(int session,
                              const float* d_aux_hidden,
                              int n_tokens,
                              int pos_start,
                              hipStream_t stream = nullptr);

    // Runs one 8-token DFlash 2 draft pass at [pos_start .. pos_start + 7]:
    //   1) Embeds [anchor_token_id, mask_token_id x 7] via target_tok_embd
    //   2) Executes 5 causal SWA + 2-tap dynamic conv layers (B=8)
    //   3) Applies output_norm on positions t=1..7
    //   4) Projects target LM head (t=1..7) + exact per-row top-16 extraction
    //   5) Projects selector_hidden (t=1..7) + 1-CTA sequential selector walk -> d_draft_tokens_out[7]
    //      (and optional d_draft_probs_opt[7 * 16] softmax distribution over the top-16 candidates).
    void draft_block(int session,
                     int anchor_token_id,
                     int pos_start,
                     const quant::TensorRef& target_tok_embd,
                     const quant::TensorRef& target_lm_head_soa,
                     const uint32_t* target_lm_head_soa_ptr_opt,
                     int* d_draft_tokens_out,
                     float* d_draft_probs_opt,
                     bool greedy,
                     float temperature,
                     uint64_t rng_seed,
                     hipStream_t stream = nullptr);

    // Overload accepting a custom target LM head projection callback (e.g., Qwen4_35B_Engine's
    // peak-BW Q6_K SoA B=7 LM head) instead of default dispatch on target_lm_head_soa.
    void draft_block(int session,
                     int anchor_token_id,
                     int pos_start,
                     const quant::TensorRef& target_tok_embd,
                     const DFlash2LmHeadFn& lm_head_fn,
                     int* d_draft_tokens_out,
                     float* d_draft_probs_opt,
                     bool greedy,
                     float temperature,
                     uint64_t rng_seed,
                     hipStream_t stream = nullptr);

    // Overload accepting a fused target LM head + top-16 callback (avoids [7, vocab] logit buffer).
    void draft_block(int session,
                     int anchor_token_id,
                     int pos_start,
                     const quant::TensorRef& target_tok_embd,
                     const DFlash2LmHeadTopKFn& lm_head_topk_fn,
                     int* d_draft_tokens_out,
                     float* d_draft_probs_opt,
                     bool greedy,
                     float temperature,
                     uint64_t rng_seed,
                     hipStream_t stream = nullptr);

    // Overload accepting a fused target LM head + top-16 callback consuming pre-quantized BlockQ8_1
    // directly from output_norm (zero extra quant_q8_1_vec launch + full HIP Graph capture!).
    void draft_block(int session,
                     int anchor_token_id,
                     int pos_start,
                     const quant::TensorRef& target_tok_embd,
                     const DFlash2LmHeadTopKQ8Fn& lm_head_topk_q8_fn,
                     int* d_draft_tokens_out,
                     float* d_draft_probs_opt,
                     bool greedy,
                     float temperature,
                     uint64_t rng_seed,
                     hipStream_t stream = nullptr);

    // Multi-session batched target hidden injection (total_tokens = sum(inputs[i].n_tokens) <= 32):
    // Reads fc.weight + 5-layer K/V weights ONCE across all sessions in a single weight-shared pass.
    void inject_target_hidden_batch(const DFlash2BatchInjectInput* inputs,
                                    int n_sessions,
                                    const float* d_aux_hidden,
                                    int total_tokens,
                                    hipStream_t stream = nullptr);

    // Multi-session / flexible-K batched draft pass (n_sessions in 1..4, block_size in 2..16,
    // n_sessions * block_size <= 32):
    //   - Runs ONE HIP-Graph-captured 5-layer draft pass reading all draft weights ONCE.
    //   - Compacts all n_sessions * (block_size - 1) draft rows contiguously in FP32 and BlockQ8_1.
    //   - Invokes lm_head_topk_q8_fn ONCE across all n_sessions * (block_size - 1) draft rows.
    //   - Runs one batched selector launch. A proposal output replaces the legacy token/probability outputs.
    void draft_block_batch(const DFlash2BatchSessionInput* inputs,
                           int n_sessions,
                           int block_size,
                           const quant::TensorRef& target_tok_embd,
                           const DFlash2LmHeadTopKQ8Fn& lm_head_topk_q8_fn,
                           int* d_draft_tokens_out,
                           float* d_draft_probs_opt,
                           hipStream_t stream = nullptr,
                           DFlash2SelectorOutput selection = {});

    // Multi-session / flexible-K fallback accepting a generic target LM head callback.
    void draft_block_batch(const DFlash2BatchSessionInput* inputs,
                           int n_sessions,
                           int block_size,
                           const quant::TensorRef& target_tok_embd,
                           const DFlash2LmHeadFn& lm_head_fn,
                           int* d_draft_tokens_out,
                           float* d_draft_probs_opt,
                           hipStream_t stream = nullptr,
                           DFlash2SelectorOutput selection = {});

    // Device pointer to the most recent top-16 candidate IDs [n_sessions * (block_size - 1), 16] (int32).
    const int32_t* last_cand_ids_device() const noexcept;

    // Device pointer to the most recent post-output_norm hidden states [8, 2048] FP32 (for parity tests).
    const float* last_hidden_device() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Low-Level DFlash 2 HIP Kernel Launchers (Exposed for Unit Parity Testing)
// ============================================================================

namespace dflash2_ops {

// Device-side dynamic parameters enabling 100% static-grid HIP Graph capture of draft_block & inject.
struct alignas(16) DFlash2DraftDeviceParams {
    int32_t  anchor_token_id;
    int32_t  pos_start;
    int32_t  ctx_pos_begin;
    int32_t  greedy;
    float    temperature;
    uint32_t _pad;
    uint64_t rng_seed;
};

struct alignas(8) DFlash2InjectDeviceParams {
    int32_t pos_start;
    int32_t _pad;
};

struct alignas(16) DFlash2BatchSessionParams {
    int32_t  session_id;
    int32_t  anchor_token_id;
    int32_t  pos_start;
    int32_t  ctx_pos_begin;
    int32_t  greedy;
    float    temperature;
    uint64_t rng_seed;
};

struct alignas(16) DFlash2BatchDraftDeviceParams {
    DFlash2BatchSessionParams sess[kDFlash2MaxSessions];
};

struct alignas(8) DFlash2BatchInjectTokenMeta {
    int32_t session_id;
    int32_t pos;
};

struct alignas(16) DFlash2BatchInjectDeviceParams {
    DFlash2BatchInjectTokenMeta tok[kDFlash2MaxBatchTokens];
};

constexpr int kDFlash2AttnSplits = 8;

// Standard RMSNorm: out[t, d] = x[t, d] * rsqrt(mean(x[t]^2) + eps) * w[d].
// When out_q8_opt != nullptr (requires cols % 32 == 0), also quantizes out to BlockQ8_1 in-register.
void rmsnorm(const float* x,
             const float* w,
             float* out,
             quant::BlockQ8_1* out_q8_opt,
             int n_tokens,
             int cols,
             float eps,
             hipStream_t stream = nullptr);

// Exact 2-tap grouped causal dynamic depthwise convolution (side in {0, 1}):
//   w0(t, d) = base[(side*2 + 0)*H + d] + dynamic[t*512 + (side*2 + 0)*128 + (d >> 4)]
//   w1(t, d) = base[(side*2 + 1)*H + d] + dynamic[t*512 + (side*2 + 1)*128 + (d >> 4)]
//   y[t, d]  = w0 * hidden[t, d] + (t > 0 ? w1 * hidden[t - 1, d] : 0)
// If residual_opt != nullptr, writes out[t, d] = residual_opt[t, d] + y[t, d].
// If out_q8_opt != nullptr (only when residual_opt == nullptr), also quantizes y to BlockQ8_1.
void conv_2tap(const float* hidden,
               const float* dynamic,
               const float* base,
               float* out,
               const float* residual_opt,
               quant::BlockQ8_1* out_q8_opt,
               int n_tokens,
               int hidden_size,
               int group_size,
               int side,
               hipStream_t stream = nullptr,
               int block_size = 0);

// Fused 2-tap dynamic conv (side=1) + residual add + next RMSNorm (+ optional BlockQ8_1 +
// optional compaction of non-anchor rows t_loc in [1..block_size-1] for multi-session LM head/selector).
void conv_2tap_res_rmsnorm(const float* hidden,
                           const float* dynamic,
                           const float* base,
                           const float* residual,
                           const float* norm_w,
                           float* out_res_opt,
                           float* out_norm_opt,
                           quant::BlockQ8_1* out_q8_opt,
                           float* out_compact_f32_opt,
                           quant::BlockQ8_1* out_compact_q8_opt,
                           int n_tokens,
                           int block_size,
                           int hidden_size,
                           int group_size,
                           int side,
                           float eps,
                           hipStream_t stream = nullptr);

// Headwise RMSNorm + NeoX-128 RoPE on K, then FP16 write of K & V into circular ring
// k_ring/v_ring layout: [kv_heads=2, sliding_window=2048, head_dim=128] FP16.
void kv_inject_ring(const float* k_raw,
                    const float* v_raw,
                    const float* k_norm_w,
                    __half* k_ring,
                    __half* v_ring,
                    int n_tokens,
                    int pos_start,
                    int kv_heads,
                    int head_dim,
                    int sliding_window,
                    float rms_eps,
                    double rope_freq_base,
                    hipStream_t stream = nullptr,
                    const DFlash2InjectDeviceParams* d_params_opt = nullptr);

// In-place headwise RMSNorm + NeoX-128 RoPE on block Q [B, q_heads, D] and K [B, kv_heads, D].
void qk_norm_rope(float* q_blk,
                  float* k_blk,
                  const float* q_norm_w,
                  const float* k_norm_w,
                  int n_tokens,
                  int pos_start,
                  int q_heads,
                  int kv_heads,
                  int head_dim,
                  float rms_eps,
                  double rope_freq_base,
                  hipStream_t stream = nullptr,
                  const DFlash2DraftDeviceParams* d_params_opt = nullptr);

// Causal sliding-window attention for B<=8 draft block:
//   Query t in [0..B-1] at pos_q = pos_start + t attends to:
//     - Cached ring positions [max(ctx_pos_begin, pos_q - (W - 1)) .. pos_start - 1]
//     - Ephemeral block positions [0 .. t] (strictly causal)
void causal_swa_attn(const float* q_blk,
                     const float* k_blk,
                     const float* v_blk,
                     const __half* k_ring,
                     const __half* v_ring,
                     float* out,
                     int n_tokens,
                     int pos_start,
                     int ctx_pos_begin,
                     int q_heads,
                     int kv_heads,
                     int head_dim,
                     int sliding_window,
                     hipStream_t stream = nullptr);

// High-BW GQA-8 KV-shared Split-KV (S=8) causal SWA attention with optional fused BlockQ8_1 emission
// and device-side parameter struct for HIP Graph capture.
// split_m / split_l: [n_tokens * q_heads * kDFlash2AttnSplits] FP32
// split_o:           [n_tokens * q_heads * kDFlash2AttnSplits * 128] FP32
void causal_swa_attn_split_gqa8(const float* q_blk,
                                const float* k_blk,
                                const float* v_blk,
                                const __half* k_ring,
                                const __half* v_ring,
                                float* split_m,
                                float* split_l,
                                float* split_o,
                                float* out,
                                quant::BlockQ8_1* out_q8_opt,
                                int n_tokens,
                                int pos_start,
                                int ctx_pos_begin,
                                int q_heads,
                                int kv_heads,
                                int head_dim,
                                int sliding_window,
                                hipStream_t stream = nullptr,
                                const DFlash2DraftDeviceParams* d_params_opt = nullptr);

// High-BW B<=8 single-weight-read GEMV: y[B, M] = x[B, K] @ W[M, K]^T.
// Supports:
//   - Q8_0 (packed or Row-Local SoA when is_row_local_soa == true), consuming x_q8 [B, K/32]
//   - BF16, consuming x_f32 [B, K]
void gemv_b8(const quant::TensorRef& w,
             bool is_row_local_soa,
             const float* x_f32,
             const quant::BlockQ8_1* x_q8,
             float* y,
             int batch,
             hipStream_t stream = nullptr);

// High-BW B<=8 fused QKV projection sharing ONE input x[B, K]:
//   y_q[B, M_q], y_k[B, M_k], y_v[B, M_v].
// w_q may be Row-Local SoA (q_is_soa) while w_k/w_v remain packed (or BF16).
void gemv_qkv_b8(const quant::TensorRef& w_q,
                 bool q_is_soa,
                 const quant::TensorRef& w_k,
                 const quant::TensorRef& w_v,
                 const float* x_f32,
                 const quant::BlockQ8_1* x_q8,
                 float* y_q,
                 float* y_k,
                 float* y_v,
                 int batch,
                 hipStream_t stream = nullptr);

// High-BW B<=8 fused KV projection sharing ONE input x[B, K] (for inject_target_hidden n<=8).
void gemv_kv_b8(const quant::TensorRef& w_k,
                const quant::TensorRef& w_v,
                const float* x_f32,
                const quant::BlockQ8_1* x_q8,
                float* y_k,
                float* y_v,
                int batch,
                hipStream_t stream = nullptr);

// High-BW B<=8 fused FFN gate + up + SiLU*mul:
//   out[b, r] = silu(dot(w_gate[r], x[b])) * dot(w_up[r], x[b]).
// When out_q8_opt != nullptr (Q8_0 weights, rows % 32 == 0, batch == 8), emits BlockQ8_1 directly
// from 32-row/CTA LDS epilogue (eliminates FP32 intermediate write + quant_q8_1_vec launch!).
void gemv_ffn_gate_up_silu_b8(const quant::TensorRef& w_gate,
                              const quant::TensorRef& w_up,
                              bool is_row_local_soa,
                              const float* x_f32,
                              const quant::BlockQ8_1* x_q8,
                              float* out,
                              int batch,
                              hipStream_t stream = nullptr,
                              quant::BlockQ8_1* out_q8_opt = nullptr);

// Exact per-row Top-16 extraction on logits[n_rows, vocab_size] FP32 (multiplied by logit_scale).
// Writes descending top-16 cand_ids[n_rows, 16] and unary_vals[n_rows, 16].
// scratch_vals and scratch_ids must each hold at least n_rows * 128 * 16 elements.
constexpr int kTopK16Stage1Chunks = 128;
void topk16(const float* logits,
            int n_rows,
            int vocab_size,
            float logit_scale,
            float* scratch_vals,
            int32_t* scratch_ids,
            int32_t* out_cand_ids,
            float* out_unary_vals,
            hipStream_t stream = nullptr);

// 1-CTA sequential left-to-right DFlash 2 candidate path selector walk (steps = n_draft = 7).
// Supports both BF16 and Q8_0 selector_predecessor / selector_successor tables [vocab, rank=256].
// Outputs draft_tokens_out[n_draft] and optional draft_probs_opt[n_draft * top_k].
void selector_walk(int anchor_token_id,
                   const int32_t* cand_ids,
                   const float* unary_vals,
                   const float* gate,
                   const quant::TensorRef& selector_predecessor,
                   const quant::TensorRef& selector_successor,
                   int* draft_tokens_out,
                   float* draft_probs_opt,
                   int n_draft,
                   int top_k,
                   int rank,
                   bool greedy,
                   float temperature,
                   uint64_t rng_seed,
                   hipStream_t stream = nullptr,
                   const DFlash2DraftDeviceParams* d_params_opt = nullptr);

// Writes [anchor_token_id, mask_token_id, ..., mask_token_id] (length = block_size) on device.
void fill_block_tokens(uint32_t* d_tokens,
                       uint32_t anchor_token_id,
                       uint32_t mask_token_id,
                       int block_size,
                       hipStream_t stream = nullptr,
                       const DFlash2DraftDeviceParams* d_params_opt = nullptr);

void kv_inject_ring_batch(const float* k_raw,
                          const float* v_raw,
                          const float* k_norm_w,
                          __half* kv_arena,
                          size_t sess_stride_halves,
                          size_t layer_k_off_halves,
                          size_t layer_v_off_halves,
                          int n_tokens,
                          int kv_heads,
                          int head_dim,
                          int sliding_window,
                          float rms_eps,
                          double rope_freq_base,
                          const DFlash2BatchInjectDeviceParams* d_batch_params,
                          hipStream_t stream = nullptr);

void qk_norm_rope_batch(float* q_blk,
                        float* k_blk,
                        const float* q_norm_w,
                        const float* k_norm_w,
                        int n_sessions,
                        int block_size,
                        int q_heads,
                        int kv_heads,
                        int head_dim,
                        float rms_eps,
                        double rope_freq_base,
                        const DFlash2BatchDraftDeviceParams* d_batch_params,
                        hipStream_t stream = nullptr);

void causal_swa_attn_split_gqa8_batch(const float* q_blk,
                                      const float* k_blk,
                                      const float* v_blk,
                                      const __half* kv_arena,
                                      size_t sess_stride_halves,
                                      size_t layer_k_off_halves,
                                      size_t layer_v_off_halves,
                                      float* split_m,
                                      float* split_l,
                                      float* split_o,
                                      float* out,
                                      quant::BlockQ8_1* out_q8_opt,
                                      int n_sessions,
                                      int block_size,
                                      int q_heads,
                                      int kv_heads,
                                      int head_dim,
                                      int sliding_window,
                                      const DFlash2BatchDraftDeviceParams* d_batch_params,
                                      hipStream_t stream = nullptr);

// Scores conditional candidates using one CTA per session. In chain mode the
// cutoff is conditional, while tree mode applies it to cumulative probability.
void selector_tree(const int32_t* cand_ids, const float* unary_vals, const float* gate,
                   const quant::TensorRef& predecessor, const quant::TensorRef& successor,
                   int n_sessions, int n_draft, const DFlash2BatchDraftDeviceParams* params,
                   DFlash2SelectorOutput selection, hipStream_t stream = nullptr);

// Compacts only the accepted node rows into session order for draft-ring injection.
void gather_accepted_aux(const float* aux, float* compact, const int32_t* accept_nodes,
                         const int32_t* n_accept, int n_sessions, int nodes_per_seq,
                         hipStream_t stream = nullptr);

void selector_walk_batch(const int32_t* cand_ids,
                         const float* unary_vals,
                         const float* gate,
                         const quant::TensorRef& selector_predecessor,
                         const quant::TensorRef& selector_successor,
                         int* draft_tokens_out,
                         float* draft_probs_opt,
                         int n_sessions,
                         int n_draft,
                         int top_k,
                         int rank,
                         const DFlash2BatchDraftDeviceParams* d_batch_params,
                         hipStream_t stream = nullptr);

void fill_block_tokens_batch(uint32_t* d_tokens,
                             uint32_t mask_token_id,
                             int n_sessions,
                             int block_size,
                             const DFlash2BatchDraftDeviceParams* d_batch_params,
                             hipStream_t stream = nullptr);

} // namespace dflash2_ops

} // namespace g4
