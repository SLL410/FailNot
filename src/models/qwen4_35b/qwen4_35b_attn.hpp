#pragma once

// Native QSA Sparse Lightning Indexer + Gated GQA Full Attention +
// Compact Indexer Cache + Paged KV Cache for Qwen4-35B-A3B (`qwen4exp`).
//
// Reference semantics verified against vendor/llama.cpp at commit
// 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License):
//   - src/models/qwen4exp.cpp:808-1081 (QSA k-pool indexer + Gated GQA)
//   - src/llama-memory-hybrid-idx.cpp:431-973 (4-token block grouping & tail)
//   - src/llama-model.cpp:3866 (LLAMA_ROPE_TYPE_IMROPE)
//   - ggml/src/ggml-cuda/rope.cu:200-301 & ggml-cpu/ops.cpp:6384 (IMRoPE half-split)
//   - ggml/src/ggml-cuda/lightning-indexer.cu:189-329 (ReLU head-sum scoring)

#include "g4/kv_format.hpp"
#include "g4/quant/types.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::qwen4 {

// Fixed architecture constants for Qwen4-35B-A3B full-attention QSA layers
// (trunk layers L3, 7, 11, 15, 19, 23, 27, 31, 35, 39).
constexpr int   kQsaNumLayers          = 10;
constexpr int   kQsaNumHeads           = 16;
constexpr int   kQsaNumKvHeads         = 2;
constexpr int   kQsaGqaRatio           = kQsaNumHeads / kQsaNumKvHeads; // 8
constexpr int   kQsaHeadDim            = 256;
constexpr int   kQsaRopeDims           = 64;     // partial IMRoPE: first 64 dims rotated, 64..dim-1 untouched
constexpr float kQsaRopeFreqBase       = 10000000.0f;
constexpr int   kQsaRopeSections[4]    = {11, 11, 10, 0};
constexpr float kQsaRmsEps             = 1.0e-6f;
constexpr float kQsaAttnScale          = 1.0f / 16.0f; // 1.0f / sqrtf(256.0f)

constexpr int   kQsaCompressRatio      = 4;      // 4 tokens per pooled indexer block
constexpr int   kQsaIdxNumHeads        = 4;
constexpr int   kQsaIdxHeadDim         = 128;
constexpr int   kQsaTopKTokens         = 2048;
constexpr int   kQsaTopKBlocks         = kQsaTopKTokens / kQsaCompressRatio; // 512
constexpr int   kQsaTailMaxTokens      = kQsaCompressRatio - 1;              // 3
constexpr float kQsaInvSqrtIdxDim      = 0.088388347648318446f;              // 1.0f / sqrtf(128.0f)

// Paged geometry alignment: 64-token KV page == 16 completed 4-token QSA blocks.
// Block b covers positions [4*b .. 4*b+3], which never crosses a 64-token page boundary.
constexpr uint32_t kQsaBlocksPerKvPage     = kKvPageTokens / uint32_t(kQsaCompressRatio); // 16
constexpr uint32_t kQsaBlocksPerPageShift  = 4;
constexpr uint32_t kQsaBlocksPerPageMask   = kQsaBlocksPerKvPage - 1;
static_assert(kKvPageTokens == 64 && kQsaBlocksPerKvPage == 16,
              "QSA block-to-page alignment requires 64-token KV pages and compress_ratio=4");

constexpr int kQsaMaxDecodeSplits = 32;
constexpr int kQsaVerifySplits    = 32;

constexpr uint32_t qsa_completed_blocks(uint32_t seq_len) noexcept {
    return seq_len >> 2;
}

constexpr uint32_t qsa_tail_tokens(uint32_t seq_len) noexcept {
    return seq_len & 3u;
}

// Bytes per 64-token physical KV page for one QSA full-attention layer (K or V individually).
constexpr size_t qsa_kv_page_bytes(KvFormat fmt) noexcept {
    return size_t(kKvPageTokens) * kv_token_bytes(fmt, uint32_t(kQsaNumKvHeads), uint32_t(kQsaHeadDim));
}

// One FP32 K and V page per BMS session and layer, reused after sealing.
constexpr size_t qsa_bms_stage_bytes() noexcept {
    return 2 * qsa_kv_page_bytes(KvFormat::f32);
}

// Bytes per 64-token physical page for compact pooled indexer keys (16 blocks x 128 FP16 = 4096 B).
// Amortized cost across 10 full-attention layers: 64 B/tok/layer = 640 B/tok (0.625 KiB/tok).
constexpr size_t qsa_idx_pooled_page_bytes() noexcept {
    return size_t(kQsaBlocksPerKvPage) * size_t(kQsaIdxHeadDim) * sizeof(uint16_t);
}

// Per-session rolling raw tail buffer bytes for one QSA layer (3 x 128 FP32 = 1536 B).
constexpr size_t qsa_idx_tail_bytes() noexcept {
    return size_t(kQsaTailMaxTokens) * size_t(kQsaIdxHeadDim) * sizeof(float);
}

// Workspace sizing helpers (16-byte aligned sub-allocations).
constexpr size_t qsa_align_up(size_t n, size_t align = 256) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// Workspace required by qsa_decode_attn (split-K partials: 16 heads * splits * (256 + 2) floats).
constexpr size_t qsa_decode_attn_workspace_bytes(int max_splits) noexcept {
    const int s = (max_splits < 1) ? 1 : (max_splits > kQsaMaxDecodeSplits ? kQsaMaxDecodeSplits : max_splits);
    return (s <= 1) ? 0 : qsa_align_up(size_t(kQsaNumHeads) * size_t(s) * size_t(kQsaHeadDim + 2) * sizeof(float));
}

// Multi-CTA radix scratch bytes for fast long-context T=1 top-512 selection.
constexpr size_t qsa_radix_scratch_bytes() noexcept {
    return qsa_align_up(2048 * sizeof(uint32_t) + 128 * sizeof(uint32_t) + 64 * sizeof(uint32_t)); // 9216 B
}

// Scratch bytes for fused decode prep & zero-spin split-K arrival counters:
//   split_done [16] U32 (aligned 256 B) + fallback prep scratch [34 KiB].
constexpr size_t qsa_prep_scratch_bytes() noexcept {
    return qsa_align_up(size_t(kQsaNumHeads) * sizeof(uint32_t)) +
           qsa_align_up((size_t(kQsaNumHeads) * kQsaHeadDim * 2u +
                         size_t(kQsaIdxNumHeads) * kQsaIdxHeadDim) * sizeof(float));
}

// Workspace required by qsa_decode_select_and_attn and qsa_prep_select_and_attn_decode:
//   scores [max_blocks] FP32 + selected_blocks [512] I32 + selected_count [1] U32 +
//   radix_scratch [9 KiB] + attn partials + zero-spin sync & fallback scratch.
constexpr size_t qsa_decode_workspace_bytes(uint32_t max_blocks, int max_splits) noexcept {
    const size_t scores_bytes   = qsa_align_up(size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t count_bytes    = qsa_align_up(sizeof(uint32_t));
    const size_t radix_bytes    = qsa_radix_scratch_bytes();
    const size_t attn_bytes     = qsa_decode_attn_workspace_bytes(max_splits);
    const size_t prep_bytes     = qsa_prep_scratch_bytes();
    return scores_bytes + selected_bytes + count_bytes + radix_bytes + attn_bytes + prep_bytes;
}

// One-time async zero-initialization of self-resetting atomic counters and radix histogram
// inside caller-owned `workspace` (required once after allocation before calling
// qsa_prep_select_and_attn_decode; zero device-global static state is used).
void qsa_decode_workspace_init(
    void* workspace,
    size_t workspace_bytes,
    uint32_t max_blocks,
    int max_splits = 16,
    hipStream_t stream = nullptr);

// Workspace required by qsa_prefill_attn when (start_pos + tokens) / 4 > 512:
//   scores [tokens * max_blocks] FP32 + selected_blocks [tokens * 512] I32 + selected_counts [tokens] U32.
constexpr size_t qsa_prefill_workspace_bytes(int max_tokens, uint32_t max_blocks) noexcept {
    if (max_tokens <= 0) return 0;
    const size_t scores_bytes   = qsa_align_up(size_t(max_tokens) * size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(max_tokens) * size_t(kQsaTopKBlocks) * sizeof(int32_t));
    const size_t counts_bytes   = qsa_align_up(size_t(max_tokens) * sizeof(uint32_t));
    return scores_bytes + selected_bytes + counts_bytes;
}

// Workspace required by qsa_verify_select_and_attn_device (prefill indexer buffers + 32-split KV partials).
constexpr size_t qsa_verify_workspace_bytes(int max_tokens, uint32_t max_blocks) noexcept {
    if (max_tokens <= 0) return 0;
    const size_t base_bytes = qsa_prefill_workspace_bytes(max_tokens, max_blocks);
    const size_t part_o_bytes = qsa_align_up(
        size_t(max_tokens) * size_t(kQsaNumHeads) * size_t(kQsaVerifySplits) * size_t(kQsaHeadDim) * sizeof(float));
    const size_t part_ml_bytes = qsa_align_up(
        size_t(max_tokens) * size_t(kQsaNumHeads) * size_t(kQsaVerifySplits) * 2u * sizeof(float));
    return base_bytes + part_o_bytes + part_ml_bytes;
}

// Workspace required by qsa_prep_select_and_attn_decode_batch_sessions (per-session Q/gate/idx_q
// scratch + batched verify indexer/split-K partials; requires zero memset init, 100% HIP-Graph safe).
constexpr size_t qsa_batch_decode_workspace_bytes(int max_seqs, uint32_t max_blocks) noexcept {
    if (max_seqs <= 0) return 0;
    const size_t q_bytes     = qsa_align_up(size_t(max_seqs) * size_t(kQsaNumHeads) * size_t(kQsaHeadDim) * sizeof(float));
    const size_t gate_bytes  = qsa_align_up(size_t(max_seqs) * size_t(kQsaNumHeads) * size_t(kQsaHeadDim) * sizeof(float));
    const size_t idx_q_bytes = qsa_align_up(size_t(max_seqs) * size_t(kQsaIdxNumHeads) * size_t(kQsaIdxHeadDim) * sizeof(float));
    return q_bytes + gate_bytes + idx_q_bytes + qsa_verify_workspace_bytes(max_seqs, max_blocks);
}

// View of one QSA layer's KV cache (either paged via 64-token page_table or linear contiguous).
// Row byte layout matches g4::kv_head_row_bytes(fmt, 256) and src/kv_quant.hip verbatim:
//   slot(pos) = page_table ? ((page_table[session_id * page_table_stride + (pos >> 6)] << 6) | (pos & 63)) : pos
//   row_ptr   = base + (slot * 2 + kv_head) * kv_head_row_bytes(fmt, 256)
struct QsaKvCacheView {
    void*          cache_k           = nullptr;
    void*          cache_v           = nullptr;
    KvFormat       k_fmt             = KvFormat::f16;
    KvFormat       v_fmt             = KvFormat::f16;
    const int32_t* page_table        = nullptr; // nullptr => linear contiguous slots [0 .. capacity_tokens)
    uint32_t       page_table_stride = 0;       // logical pages per session in page_table
    uint32_t       session_id        = 0;
    uint32_t       capacity_tokens   = 0;       // linear token capacity (when page_table == nullptr)
    // Opt-in KV transform & 64-token paged BMS metadata (default none/nullptr => zero overhead).
    KvTransform    kv_transform      = KvTransform::none;
    uint16_t*      bms_mu_k          = nullptr; // FP16 [max_physical_pages, 2, 256]
    uint16_t*      bms_mu_v          = nullptr; // FP16 [max_physical_pages, 2, 256]
    uint8_t*       bms_sealed        = nullptr; // U8   [max_physical_pages, 2]
    float*         bms_stage         = nullptr; // FP32 [2 (K/V), 64, 2, 256], owned by this session and layer
};

// Clear BMS sealed flags for every physical page currently mapped in a session's page table row.
// No-op when bms_sealed == nullptr or num_logical_pages == 0.
void qsa_bms_clear_session_sealed(
    uint8_t* bms_sealed,
    const int32_t* page_table_row,
    uint32_t num_logical_pages,
    hipStream_t stream = nullptr);

// View of one QSA layer's compact Lightning Indexer cache.
// Stores k_pooled ([128] FP16) ONLY ONCE per completed 4-token block, indexed by the SAME
// 64-token page_table (16 blocks per page) or linearly when page_table == nullptr:
//   blk_slot(b) = page_table ? ((page_table[session_id * page_table_stride + (b >> 4)] << 4) | (b & 15)) : b
// Incomplete tail tokens (0..3) live in per-session `tail_k_raw` ([3, 128] FP32).
// `k_raw_optional` may be provided ([slots, 128] FP16) if mid-block prefix truncation is needed;
// leave nullptr for the 0.625 KiB/tok compact layout.
struct QsaIndexerCacheView {
    uint16_t*      k_pooled          = nullptr; // FP16 [physical_blocks, 128]
    float*         tail_k_raw        = nullptr; // FP32 [3, 128] per-session rolling tail
    uint16_t*      k_raw_optional    = nullptr; // optional FP16 [physical_tokens, 128] raw history
    const int32_t* page_table        = nullptr; // nullptr => linear contiguous blocks
    uint32_t       page_table_stride = 0;
    uint32_t       session_id        = 0;
    uint32_t       capacity_blocks   = 0;       // linear block capacity (when page_table == nullptr)
};

// ============================================================================
// 0. Fused BF16 Indexer q_proj + k_proj Decode Projection
// ============================================================================

// Computes BOTH idx_q_out [batch, q_rows] (default 512) AND idx_k_out [batch, k_rows]
// (default 128) from x [batch, cols] (default 2048) in ONE high-occupancy Split-K
// BF16 GEMV launch (~2.5 MiB total weight read, zero workspace, zero global atomics).
// Supports arbitrary batch >= 1 and HIP-Graph capture. `cols` must be divisible by 8.
void qsa_idx_qk_proj_bf16_decode(
    const void* w_idx_q_bf16,
    const void* w_idx_k_bf16,
    const float* x,
    float* idx_q_out,
    float* idx_k_out,
    int batch = 1,
    hipStream_t stream = nullptr,
    int cols = 2048,
    int q_rows = kQsaIdxNumHeads * kQsaIdxHeadDim,
    int k_rows = kQsaIdxHeadDim);

// Convenience TensorRef overload validating BF16 dtype and matching inner dimensions.
inline void qsa_idx_qk_proj_bf16_decode(
    const g4::quant::TensorRef& w_idx_q,
    const g4::quant::TensorRef& w_idx_k,
    const float* x,
    float* idx_q_out,
    float* idx_k_out,
    int batch = 1,
    hipStream_t stream = nullptr) {
    if (w_idx_q.dtype != g4::quant::GgmlType::BF16 ||
        w_idx_k.dtype != g4::quant::GgmlType::BF16 ||
        w_idx_q.cols != w_idx_k.cols) {
        throw std::invalid_argument(
            "qsa_idx_qk_proj_bf16_decode: requires BF16 weights with matching cols");
    }
    qsa_idx_qk_proj_bf16_decode(
        w_idx_q.ptr, w_idx_k.ptr, x, idx_q_out, idx_k_out,
        batch, stream, w_idx_q.cols, w_idx_q.rows, w_idx_k.rows);
}

// ============================================================================
// 0B. Heterogeneous-CTA Fused Q8_0 QKV + BF16 Indexer Q/K Decode Projection
// ============================================================================

// Computes BOTH Q8_0 QKV (w_q [rows_q, cols], w_k [rows_k, cols], w_v [rows_v, cols])
// AND BF16 Lightning Indexer Q/K (w_idx_q [idx_q_rows, cols], w_idx_k [idx_k_rows, cols])
// in ONE single heterogeneous-CTA kernel launch (zero fork/join event overhead, zero LDS).
// - When x_q8 != nullptr, the Q8_0 QKV CTAs consume pre-quantized BlockQ8_1 activations
//   (exact parity with quant_gemv_decode_q8_0_qkv); when x_q8 == nullptr, x_f32 is quantized
//   in-register on the fly.
// - The BF16 indexer CTAs consume x_f32 directly (exact parity with qsa_idx_qk_proj_bf16_decode).
// - Supports arbitrary batch >= 1 and HIP-Graph capture. `cols` must be divisible by 32.
void qsa_qkv_and_idx_decode_q8_0_bf16(
    const g4::quant::TensorRef& w_q,
    const g4::quant::TensorRef& w_k,
    const g4::quant::TensorRef& w_v,
    const g4::quant::TensorRef& w_idx_q,
    const g4::quant::TensorRef& w_idx_k,
    const float* x_f32,
    const g4::quant::BlockQ8_1* x_q8,
    float* y_q,
    float* y_k,
    float* y_v,
    float* idx_q_out,
    float* idx_k_out,
    int batch = 1,
    hipStream_t stream = nullptr);

// Heterogeneous-CTA Fused Q8_0 (v_dot2_f32_f16) QKV + BF16 Indexer Q/K Decode Projection:
// - Q/K/V CTAs consume pre-cast FP16 activations `x_f16` (if nullptr, casts `x_f32` to FP16
//   via IEEE RNE on the fly) with Q8_0 (packed or row-local SoA) weights via v_dot2_f32_f16.
// - BF16 Lightning Indexer Q/K CTAs continue consuming exact `x_f32` directly.
// - Single-pass TileB=16 for B <= 16 (and tiled gy = ceil(batch/16) for B > 16, gating
//   non-temporal weight loads on gy == 1) with bit-exact 0.0e+00 B=1 vs B=2..32 parity.
void qsa_qkv_and_idx_decode_f16_bf16(
    const g4::quant::TensorRef& w_q,
    const g4::quant::TensorRef& w_k,
    const g4::quant::TensorRef& w_v,
    const g4::quant::TensorRef& w_idx_q,
    const g4::quant::TensorRef& w_idx_k,
    const float* x_f32,
    const __half* x_f16,
    float* y_q,
    float* y_k,
    float* y_v,
    float* idx_q_out,
    float* idx_k_out,
    int batch = 1,
    hipStream_t stream = nullptr);

// ============================================================================
// 1. Fused Q/gate Split + QK RMSNorm + Partial IMRoPE(64) + KV Store +
//    Indexer Q Prep + Compact 4-Token Block Pooling
// ============================================================================

// Prefill / multi-token entry point (tokens >= 1 at consecutive positions [start_pos .. start_pos + tokens - 1]).
// - q_gate_raw : [tokens, 16 * 512] FP32, interleaved [Q(256) | gate(256)] per head 0..15
// - k_in       : [tokens, 2 * 256]  FP32
// - v_in       : [tokens, 2 * 256]  FP32
// - q_norm_w   : [256] FP32 (weights already have (1+w) folded)
// - k_norm_w   : [256] FP32
// - q_out      : [tokens, 16 * 256] FP32 (RMSNorm + IMRoPE(64) Q)
// - gate_out   : [tokens, 16 * 256] FP32 (extracted gate; may be nullptr if unused)
// - idx_q_raw  : [tokens, 4 * 128]  FP32 (optional; if nullptr, indexer prep is skipped)
// - idx_k_raw  : [tokens, 128]      FP32 (optional; if nullptr, indexer pooling is skipped)
// - idx_q_norm_w / idx_k_norm_w : [128] FP32
// - idx_q_out  : [tokens, 4 * 128]  FP32 (RMSNorm + IMRoPE(64) indexer Q)
// - d_pos_thw_opt : optional device [tokens, 3] U32 contiguous (pos_t, pos_h, pos_w) per token
//                   for 3D IMRoPE (sections=[11,11,10,0]). When nullptr, uses 1D (kv_pos,kv_pos,kv_pos)
//                   (bit-exact text-only path). `start_pos` always remains strictly KV cache position.
// - d_pool_pos_thw_opt : optional device [n_new, 3] U32 contiguous (pos_t, pos_h, pos_w) where
//                   b_begin = start_pos >> 2, b_end = (start_pos + tokens) >> 2, n_new = b_end - b_begin.
//                   Entry bid = blk - b_begin gives the (pos_t, pos_h, pos_w) of completed 4-token pool
//                   `blk`'s FIRST member token (kv_idx = blk * 4), covering cross-chunk pools where
//                   blk * 4 < start_pos. Required if idx_k_raw != nullptr, d_pos_thw_opt != nullptr,
//                   n_new > 0, and (start_pos & 3) != 0; otherwise falls back to d_pos_thw_opt[(blk*4-start_pos)*3].
// In BMS mode, append and attend one logical page at a time via qsa_bms_prefill.
void qsa_qkv_prep_and_store_prefill(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView* idx_cache,
    uint32_t start_pos,
    int tokens,
    hipStream_t stream = nullptr,
    const uint32_t* d_pos_thw_opt = nullptr,
    const uint32_t* d_pool_pos_thw_opt = nullptr);

// HIP-Graph capture-safe single-token decode entry point (reads kv_pos from device_pos[0]).
// Executes Q/gate split + QK RMSNorm + IMRoPE(64) + paged KV append + idx_q prep +
// rolling tail / 4-token block pooling in one kernel launch. BMS first seals the
// previous page at the first append to a new page.
// - d_rope_positions_opt : optional device [1] U32 scalar 1D rope_pos for rotating decode Q, K, and idx_q
//                          (when nullptr, defaults to kv_pos = device_pos[0]).
// - d_pool_pos0_thw_opt  : optional device [3] U32 (pos_t, pos_h, pos_w) of the first member token
//                          (kv_pos & ~3u) of the currently open 4-token pool, used when (kv_pos & 3u) == 3u
//                          to rotate k_pooled via 3D IMRoPE. When nullptr, uses (rope_pos - 3) if
//                          d_rope_positions_opt != nullptr, or (kv_pos & ~3u) if both are nullptr.
void qsa_qkv_prep_and_store_decode(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView* idx_cache,
    const uint32_t* device_pos,
    hipStream_t stream = nullptr,
    const uint32_t* d_rope_positions_opt = nullptr,
    const uint32_t* d_pool_pos0_thw_opt = nullptr);

// Rebuild rolling tail_k_raw[0 .. (new_seq_len & 3) - 1] from idx_cache.k_raw_optional
// after a mid-block prefix truncation. No-op when (new_seq_len & 3) == 0.
void qsa_indexer_rebuild_tail(
    const QsaIndexerCacheView& idx_cache,
    uint32_t new_seq_len,
    hipStream_t stream = nullptr);

// ============================================================================
// 2. Lightning Indexer Scoring + Exact Top-512 Block Selection
// ============================================================================

// Compute Lightning Indexer scores for tokens [0 .. tokens) at positions [start_pos .. start_pos + tokens - 1]:
//   score[t, b] = sum_{h=0..3} ReLU(dot(idx_q[t, h], k_pooled[b])) / sqrt(128.0f)
// for every causally completed block b < (start_pos + t + 1) / 4.
// Only tokens with n_vis_blocks > 512 need scoring unless score_all_tokens == true (for diagnostics/tests).
void qsa_indexer_score_prefill(
    const float* idx_q,
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* scores_out,
    uint32_t scores_stride,
    bool score_all_tokens = false,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe T=1 decode indexer scorer.
// Reads pos = device_pos[0], n_vis = (pos + 1) / 4.
// If !force_score and n_vis <= 512, returns immediately (zero-cost bypass).
void qsa_indexer_score_decode(
    const float* idx_q,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    float* scores_out,
    bool force_score = false,
    hipStream_t stream = nullptr);

// Exact per-token Top-512 selection with deterministic smaller-index tie-breaking:
//   (score[a] > score[b]) || (score[a] == score[b] && a < b).
// For each token t with n_vis = (start_pos + t + 1) / 4:
//   - n_vis <= 512: writes 0..n_vis-1 into selected_blocks_out[t, :] and selected_counts_out[t] = n_vis
//   - n_vis >  512: writes exact top-512 block IDs into selected_blocks_out[t, 0..511] and count = 512.
void qsa_top512_select_prefill(
    const float* scores,
    uint32_t scores_stride,
    uint32_t start_pos,
    int tokens,
    int32_t* selected_blocks_out,
    uint32_t* selected_counts_out,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe T=1 decode Top-512 selector.
// If n_vis <= 512: sets *selected_count_out = n_vis and returns without sorting.
// If n_vis >  512: writes exact top-512 block IDs into selected_blocks_out[0..511] and *selected_count_out = 512.
// When `radix_scratch` (>= qsa_radix_scratch_bytes()) is provided, uses the fast 64-CTA parallel
// radix selector (~20 us even at 50,000 blocks / 200k context); otherwise falls back to 1-CTA radix select.
void qsa_top512_select_decode(
    const float* scores,
    const uint32_t* device_pos,
    int32_t* selected_blocks_out,
    uint32_t* selected_count_out,
    hipStream_t stream = nullptr,
    void* radix_scratch = nullptr,
    size_t radix_scratch_bytes = 0);

// ============================================================================
// 3. Sparse / Dense Gated GQA Decode & Prefill Attention
// ============================================================================

// Fast wave32 GQA decode attention (16 Q heads, 2 KV heads, head_dim = 256) with
// fused output gating: out[h, d] = attn_out[h, d] * sigmoid(gate[h, d]) (when gate != nullptr).
// - When selected_blocks == nullptr OR ((device_pos[0] + 1) / 4) <= 512:
//     dense bypass path attending all positions [0 .. device_pos[0]].
// - Otherwise:
//     attends all selected_count[0] (<= 512) blocks (4 contiguous tokens each) +
//     the (device_pos[0] + 1) % 4 incomplete tail tokens.
// - Supports f16, q8_0, q4_0, f32 KV formats and paged or linear caches.
// - Optional `out_q8_opt` ([4096 / 32] = 128 BlockQ8_1): when non-null, emits
//   quantized BlockQ8_1 activations of the gated output in the same epilogue,
//   eliminating a separate quant_q8_1_vec launch before attn_output.
// - HIP-Graph capture-safe (reads pos and selected_count from device memory).
void qsa_decode_attn(
    const float* q,
    const float* gate,
    const QsaKvCacheView& kv_cache,
    const uint32_t* device_pos,
    const int32_t* selected_blocks,
    const uint32_t* selected_count,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits = 16,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr);

// End-to-end T=1 decode helper: runs indexer score + top-512 selection (auto-bypassed
// with zero extra launches when n_vis_blocks <= 512) + qsa_decode_attn using a single
// workspace buffer sized via qsa_decode_workspace_bytes(max_blocks, max_splits).
// Optional `out_q8_opt` / `out_f16_opt` fuse BlockQ8_1 / FP16 cast of the [4096] gated output.
void qsa_decode_select_and_attn(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    uint32_t max_blocks,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits = 16,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr);

// End-to-end fused QSA T=1 decode (zero-spin, zero cooperative-launch tax, zero static globals):
// Fuses qsa_qkv_prep_and_store_decode (Q/gate split, Q/K RMSNorm, partial IMRoPE-64,
// paged/linear KV store across f16/q8_0/q4_0/f32, idx_q norm+IMRoPE, and 4-token k_pooled
// FP16 update) with sparse top-512 selection, Gated GQA, and bit-exact BlockQ8_1 / FP16 epilogue.
// - Eliminates [8192] Q/gate global round-trips and cooperative launch overhead.
// - Short-ctx (seq_len <= 256): ZERO atomics, ZERO global partials, ZERO Q/gate global traffic.
// - Mid/Long-ctx: 100% zero-spin one-way last-CTA atomic reduction (forward-progress guaranteed
//   even on 1 CU under concurrent GPU load; 1 launch when max_blocks <= 512, 2 standard launches
//   when max_blocks > 512, 100% HIP-Graph capture/replay safe across dynamic pos 0..199,999).
// - All sync/counter/scratch state lives strictly in caller-owned `workspace` (initialize once
//   after allocation via qsa_decode_workspace_init or hipMemsetAsync(..., 0, ...); self-resetting).
// - Optional `d_rope_positions_opt` ([1] U32) & `d_pool_pos0_thw_opt` ([3] U32) separate RoPE /
//   completing-pool first-member 3D (t, h, w) coordinates from KV position `device_pos[0]`
//   across both `s_k_cur` (current-step indexer scoring) and persistent `k_pooled` cache writes,
//   100% HIP-Graph capture-safe without recapture. Both nullptr => bit-exact text-only fast path.
void qsa_prep_select_and_attn_decode(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos,
    uint32_t max_blocks,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    int max_splits = 16,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr,
    const uint32_t* d_rope_positions_opt = nullptr,
    const uint32_t* d_pool_pos0_thw_opt = nullptr);

// Prefill Gated GQA attention given pre-selected blocks (or dense when selected_blocks == nullptr).
// For each token t at pos_t = start_pos + t:
//   - If selected_blocks == nullptr or (pos_t + 1)/4 <= 512: dense causal over [0 .. pos_t].
//   - Else: sparse over selected_blocks[t * 512 + 0..511] (4 tokens each) + tail tokens.
// Fuses `* sigmoid(gate)` when gate != nullptr.
void qsa_prefill_attn_with_selection(
    const float* q,
    const float* gate,
    const QsaKvCacheView& kv_cache,
    uint32_t start_pos,
    int tokens,
    const int32_t* selected_blocks,
    const uint32_t* selected_counts,
    float* out,
    hipStream_t stream = nullptr);

// End-to-end chunked causal prefill attention (tokens >= 1):
// - If (start_pos + tokens) / 4 <= 512: pure dense causal Gated GQA (zero indexer overhead).
// - If (start_pos + tokens) / 4 >  512: runs indexer score + exact top-512 select for every
//   token crossing the 512-block boundary + sparse Gated GQA using `workspace` sized via
//   qsa_prefill_workspace_bytes(tokens, (start_pos + tokens) / 4).
void qsa_prefill_attn(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr);

// Append and attend a BMS prefill chunk in causal order. Completes each page's
// queries before staging rows for the next page. Requires qsa_bms_stage_bytes()
// of persistent storage in kv_cache.bms_stage and supports the same bounded
// sparse workspace as a single-token qsa_prefill_attn call at the chunk end.
// Optional `d_pos_thw_opt` ([tokens, 3]) and `d_pool_pos_thw_opt` ([n_new, 3])
// follow the exact same indexing contract as qsa_qkv_prep_and_store_prefill.
void qsa_bms_prefill(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView& idx_cache,
    uint32_t start_pos,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    const uint32_t* d_pos_thw_opt = nullptr,
    const uint32_t* d_pool_pos_thw_opt = nullptr);

// ============================================================================
// 4. Speculative Verify (K<=16, none|hadamard) & Multi-Session Batch (B<=4)
//    Device-Pos Prep, Batched Indexer, Attn & Tail Rollback
// ============================================================================

// Snapshot tail_k_raw[num_layers, 3, 128] (15 KiB for 10 layers) before K<=16 verify.
void qsa_snapshot_tails_all_layers(
    const float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    float* d_tail_prev_out,
    int num_layers,
    hipStream_t stream = nullptr);

// Rebuild tail_k_raw[fa][0 .. ((pos0 + n_accept) & 3) - 1] across all num_layers (10)
// on aux_stream_ in 1 tiny launch (< 1 us, HIP-Graph safe, zero k_raw_optional bloat).
void qsa_rollback_tails_all_layers_device(
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    const float* d_tail_prev,
    const float* d_idx_k_raw_verify,
    const uint32_t* d_pos0,
    const int32_t* d_n_accept,
    int num_layers,
    int verify_tokens,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe K<=16 verify QKV prep + paged KV store + idx_q prep + idx_k_pool + stash.
// Supports KvTransform::none and KvTransform::hadamard.
// Reads start_pos = device_pos0[0]. Saves idx_k_raw[0..tokens-1, 128] into idx_k_raw_stash_out.
void qsa_qkv_prep_and_store_verify_device(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView& idx_cache,
    float* idx_k_raw_stash_out,
    const uint32_t* device_pos0,
    int tokens,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe K<=16 verify batched Lightning Indexer (reads k_pooled ONCE for all K tokens!)
// + exact per-token top-512 + 32-split causal sparse/dense Gated GQA (+ optional fused BlockQ8_1 epilogue).
// Supports KvTransform::none and KvTransform::hadamard (bit-exact vs B=1 decode).
// workspace must be sized via qsa_verify_workspace_bytes(tokens, max_blocks).
void qsa_verify_select_and_attn_device(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* device_pos0,
    uint32_t max_blocks,
    int tokens,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr);

// Multi-session (n_seqs in 1..4) tail snapshot across all QSA layers.
// d_tail_prev_out: [n_seqs, num_layers, 3, 128].
void qsa_snapshot_tails_all_layers_batch_sessions(
    const float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const uint32_t* d_sess_ids,
    float* d_tail_prev_out,
    int num_layers,
    int n_seqs,
    hipStream_t stream = nullptr);

// Multi-session (n_seqs in 1..4) GPU-side per-session tail rollback using independent d_n_accept[n_seqs].
// d_tail_prev: [n_seqs, num_layers, 3, 128]; d_idx_k_raw_verify: [num_layers, n_seqs, verify_tokens_per_seq, 128].
void qsa_rollback_tails_all_layers_device_batch_sessions(
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const float* d_tail_prev,
    const float* d_idx_k_raw_verify,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_n_accept,
    int num_layers,
    int n_seqs,
    int verify_tokens_per_seq,
    hipStream_t stream = nullptr);

// Multi-session (n_seqs in 1..4, tokens_per_seq in 1..16) HIP-Graph-safe verify QKV prep + paged KV store
// + idx_q prep + idx_k_pool + stash. Flat [n_seqs * tokens_per_seq, ...] token layout.
// idx_cache.tail_k_raw is the layer base for session 0; session sid tail is +sid * tail_session_stride_floats.
// Supports KvTransform::none and KvTransform::hadamard.
void qsa_qkv_prep_and_store_verify_device_batch_sessions(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    float* idx_q_out,
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    float* idx_k_raw_stash_out,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream = nullptr);

// Multi-session (n_seqs in 1..4, tokens_per_seq in 1..16) HIP-Graph-safe verify batched Lightning Indexer
// + exact per-token top-512 + 32-split causal sparse/dense Gated GQA (+ optional fused BlockQ8_1 epilogue).
// Supports KvTransform::none and KvTransform::hadamard (bit-exact per-session vs B=1).
// workspace must be sized via qsa_verify_workspace_bytes(n_seqs * tokens_per_seq, max_blocks).
void qsa_verify_select_and_attn_device_batch_sessions(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    uint32_t max_blocks,
    int n_seqs,
    int tokens_per_seq,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr);

// Multi-session (n_seqs in 1..4) HIP-Graph-safe non-drafter QSA decode (fused prep+store+idx_k_pool
// + batched indexer score/top-512 + 32-split Gated GQA + optional fused BlockQ8_1 / FP16 epilogue).
// Supports KvTransform::none and KvTransform::hadamard (bit-exact per-session vs B=1).
// workspace must be sized via qsa_batch_decode_workspace_bytes(n_seqs, max_blocks).
// - d_rope_positions_opt : optional device [n_seqs] U32 scalar 1D rope_pos per batch row s
//                          (indexed by batch row s in 0..n_seqs-1, matching d_positions[s]).
// - d_pool_pos0_thw_opt  : optional device [n_seqs, 3] U32 contiguous (pos_t, pos_h, pos_w)
//                          of the first member token (d_positions[s] & ~3u) of row s's open 4-token pool.
void qsa_prep_select_and_attn_decode_batch_sessions(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    const QsaKvCacheView& kv_cache,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    const float* idx_k_norm_w,
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    const uint32_t* d_sess_ids,
    const uint32_t* d_positions,
    uint32_t max_blocks,
    int n_seqs,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr,
    const uint32_t* d_rope_positions_opt = nullptr,
    const uint32_t* d_pool_pos0_thw_opt = nullptr);

// ============================================================================
// 5. Tree Speculative Verify (n_seqs in 1..4, N in 1..16, none|hadamard)
//    Read-Only Ephemeral Prep, Path-Aware Sparse/Dense Attn & Deferred Commit
// ============================================================================

constexpr int kQsaTreeMaxNodes = 16;

// Per-layer ephemeral buffer sizes (256-byte aligned) for read-only tree verify.
// Inside one layer, token (s, i) occupies linear slot gt = s * tokens_per_seq + i:
//   - d_tree_k        : [n_seqs * tokens_per_seq, 2, kv_head_row_bytes(k_fmt, 256)]
//   - d_tree_v        : [n_seqs * tokens_per_seq, 2, kv_head_row_bytes(v_fmt, 256)]
//   - d_tree_idx_k_raw: [n_seqs * tokens_per_seq, 128] FP32
constexpr size_t qsa_tree_ephemeral_k_bytes(KvFormat k_fmt, int max_seqs, int max_nodes) noexcept {
    if (max_seqs <= 0 || max_nodes <= 0) return 0;
    return qsa_align_up(size_t(max_seqs) * size_t(max_nodes) *
                        kv_token_bytes(k_fmt, uint32_t(kQsaNumKvHeads), uint32_t(kQsaHeadDim)));
}

constexpr size_t qsa_tree_ephemeral_v_bytes(KvFormat v_fmt, int max_seqs, int max_nodes) noexcept {
    return qsa_tree_ephemeral_k_bytes(v_fmt, max_seqs, max_nodes);
}

constexpr size_t qsa_tree_ephemeral_idx_k_bytes(int max_seqs, int max_nodes) noexcept {
    if (max_seqs <= 0 || max_nodes <= 0) return 0;
    return qsa_align_up(size_t(max_seqs) * size_t(max_nodes) * size_t(kQsaIdxHeadDim) * sizeof(float));
}

// Total ephemeral bytes across `num_layers` QSA layers (K + V + idx_k_raw, each 256-byte aligned per layer).
constexpr size_t qsa_tree_ephemeral_kv_bytes(
    KvFormat k_fmt,
    KvFormat v_fmt,
    int max_seqs,
    int max_nodes,
    int num_layers = kQsaNumLayers) noexcept {
    if (max_seqs <= 0 || max_nodes <= 0 || num_layers <= 0) return 0;
    return size_t(num_layers) * (
        qsa_tree_ephemeral_k_bytes(k_fmt, max_seqs, max_nodes) +
        qsa_tree_ephemeral_v_bytes(v_fmt, max_seqs, max_nodes) +
        qsa_tree_ephemeral_idx_k_bytes(max_seqs, max_nodes));
}

// Workspace bytes required by qsa_verify_select_and_attn_tree_device
// (matches qsa_verify_workspace_bytes(max_seqs * max_nodes, max_blocks); zero extra VRAM vs chain verify).
constexpr size_t qsa_tree_verify_workspace_bytes(
    int max_seqs,
    int max_nodes,
    uint32_t max_blocks) noexcept {
    if (max_seqs <= 0 || max_nodes <= 0) return 0;
    return qsa_verify_workspace_bytes(max_seqs * max_nodes, max_blocks);
}

// By-value per-layer destination & indexer k-norm weight table for 1-launch HIP-Graph-safe
// deferred tree commit across up to kQsaNumLayers (10) QSA layers.
struct QsaTreeCommitLayers {
    void*        cache_k[kQsaNumLayers]      = {};
    void*        cache_v[kQsaNumLayers]      = {};
    uint16_t*    k_pooled[kQsaNumLayers]     = {};
    const float* idx_k_norm_w[kQsaNumLayers] = {};
};

// HIP-Graph capture-safe tree verify QKV prep (1 launch per QSA layer).
// Does NOT mutate committed KV, k_pooled, or tail_k_raw.
// Applies QK RMSNorm + IMRoPE(64) at d_pos0[s] + d_tree_depth[s * tokens_per_seq + i]
// + optional Hadamard FWHT, quantizes & stores K/V into linear ephemeral d_tree_k / d_tree_v
// in exact (k_fmt, v_fmt), preps idx_q into idx_q_out, and copies idx_k_raw into d_tree_idx_k_raw.
void qsa_qkv_prep_verify_tree_device(
    const float* q_gate_raw,
    const float* k_in,
    const float* v_in,
    const float* q_norm_w,
    const float* k_norm_w,
    float* q_out,
    float* gate_out,
    void* d_tree_k,
    void* d_tree_v,
    KvFormat k_fmt,
    KvFormat v_fmt,
    KvTransform kv_transform,
    const float* idx_q_raw,
    const float* idx_k_raw,
    const float* idx_q_norm_w,
    float* idx_q_out,
    float* d_tree_idx_k_raw,
    const uint32_t* d_pos0,
    const int32_t* d_tree_depth,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream = nullptr);

// HIP-Graph capture-safe tree verify batched Lightning Indexer + exact per-node top-512
// + 32-split path-aware sparse/dense Gated GQA (+ optional fused BlockQ8_1 epilogue).
// Does NOT mutate committed KV, k_pooled, or tail_k_raw.
// Streams committed k_pooled ONCE per session across all N tree nodes; computes newly completed
// 4-token blocks along each node's ancestor path (tail_k_raw + d_tree_idx_k_raw, rounded to FP16)
// bit-for-bit identically to sequential B=1 decode.
// d_sess_ids may be nullptr iff n_seqs == 1 (uses kv_cache/idx_cache session_id & tail_k_raw directly).
void qsa_verify_select_and_attn_tree_device(
    const float* q,
    const float* gate,
    const float* idx_q,
    const QsaKvCacheView& kv_cache,
    const QsaIndexerCacheView& idx_cache,
    size_t tail_session_stride_floats,
    const void* d_tree_k,
    const void* d_tree_v,
    const float* d_tree_idx_k_raw,
    const float* idx_k_norm_w,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_tree_depth,
    const uint32_t* d_tree_anc_mask,
    uint32_t max_blocks,
    int n_seqs,
    int tokens_per_seq,
    float* out,
    void* workspace,
    size_t workspace_bytes,
    hipStream_t stream = nullptr,
    g4::quant::BlockQ8_1* out_q8_opt = nullptr,
    __half* out_f16_opt = nullptr);

// HIP-Graph capture-safe 1-launch deferred tree commit across num_layers (1..10) QSA layers
// (designed for aux_stream_ overlap; no prior tail snapshot is required).
// Copies winning path nodes d_accept_nodes[s * accept_stride + 0 .. d_n_accept[s] - 1]
// from ephemeral d_tree_k_all / d_tree_v_all into committed KV slots [pos0[s] .. pos0[s] + n_accept[s] - 1],
// pools newly completed 4-token k_pooled blocks, and rebuilds tail_k_raw strictly after pooling.
// d_n_accept[s] <= 0 is a safe no-op for session s.
// d_sess_ids and page_table may each be nullptr iff n_seqs == 1.
void qsa_commit_all_layers_device_tree(
    const QsaTreeCommitLayers& layers,
    KvFormat k_fmt,
    KvFormat v_fmt,
    const int32_t* page_table,
    uint32_t page_table_stride,
    float* tail_k_raw_base,
    size_t tail_layer_stride_floats,
    size_t tail_session_stride_floats,
    const void* d_tree_k_all,
    size_t tree_k_layer_stride_bytes,
    const void* d_tree_v_all,
    size_t tree_v_layer_stride_bytes,
    const float* d_tree_idx_k_raw_all,
    size_t tree_idx_k_layer_stride_floats,
    const uint32_t* d_sess_ids,
    const uint32_t* d_pos0,
    const int32_t* d_accept_nodes,
    int accept_stride,
    const int32_t* d_n_accept,
    int num_layers,
    int n_seqs,
    int tokens_per_seq,
    hipStream_t stream = nullptr);

} // namespace g4::qwen4
