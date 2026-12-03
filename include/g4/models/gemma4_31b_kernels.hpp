#pragma once
#include "g4/kv_format.hpp"
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace g4::gpu {

// Compile-time Gemma 4 31B Dense QAT and 31B MTP Assistant dimensions.
constexpr int kGemma4_31B_Layers = 60;
constexpr int kGemma4_31B_Hidden = 5376;
constexpr int kGemma4_31B_Ffn = 21504;
constexpr int kGemma4_31B_QueryHeads = 32;
constexpr int kGemma4_31B_LocalKvHeads = 16;
constexpr int kGemma4_31B_GlobalKvHeads = 4;
constexpr int kGemma4_31B_LocalHeadDim = 256;
constexpr int kGemma4_31B_GlobalHeadDim = 512;
constexpr int kGemma4_31B_Window = 1024;
constexpr int kGemma4_31B_Vocab = 262144;
constexpr int kGemma4_31B_MaxBatch = 16;

constexpr int kGemma4_31B_MtpLayers = 4;
constexpr int kGemma4_31B_MtpHidden = 1024;
constexpr int kGemma4_31B_MtpFfn = 8192;
constexpr int kGemma4_31B_MtpPreProjIn = 10752; // concat(embed[5376], h[5376])

// ============================================================================
// 1. Norms & Dense Residual Fusions (src/models/gemma4_31b/gemma4_31b_kernels.hip)
// ============================================================================

// Contiguous row-major FP32 RMSNorm (direct weight, no +1; w==nullptr -> unweighted).
// Optimized for cols in {256, 512, 1024, 5376}; also supports arbitrary positive cols.
// x == out is permitted; w must be disjoint from out. Optional out_fp16 mirrors out as FP16.
// HIP-Graph capture safe.
void rms_norm_31b(const float* x, const float* w, float* out,
                  int rows, int cols, float eps = 1e-6f,
                  hipStream_t stream = nullptr,
                  _Float16* out_fp16 = nullptr);

// Fused dense post-attention RMSNorm -> residual add -> pre-FFN RMSNorm:
//   res_out = res_in + rms_norm(att_raw, post_w, eps)
//   ffn_in  = rms_norm(res_out, ffn_w, eps)
//   if (out_fp16) out_fp16 = _Float16(ffn_in)
// Supports cols in {1024, 5376} (and general positive cols).
// res_out == res_in and ffn_in == att_raw are permitted; res_out and ffn_in must be disjoint.
void post_attn_norm_dense_31b(const float* att_raw, const float* post_w,
                              const float* res_in, const float* ffn_w,
                              float* res_out, float* ffn_in,
                              int rows, int cols, float eps = 1e-6f,
                              hipStream_t stream = nullptr,
                              _Float16* out_fp16 = nullptr);

// Fused dense post-FFN RMSNorm -> residual add -> device layer_output_scale ->
// optional next layer attn_norm / final output_norm:
//   out = (res_in + rms_norm(ffn_raw, post_w, eps)) * (layer_scale ? layer_scale[0] : 1.0f)
//   if (next_norm_w && next_norm_out) next_norm_out = rms_norm(out, next_norm_w, eps)
//   if (out_fp16) out_fp16 = _Float16(next_norm_out ? next_norm_out : out)
// Supports cols in {1024, 5376} (and general positive cols).
// out == res_in or out == ffn_raw is permitted; next_norm_out must be disjoint from out/weights.
void ffn_finish_dense_31b(const float* ffn_raw, const float* post_w,
                          const float* res_in, const float* layer_scale,
                          const float* next_norm_w, float* out,
                          float* next_norm_out, int rows, int cols,
                          float eps = 1e-6f, hipStream_t stream = nullptr,
                          _Float16* out_fp16 = nullptr);

// ============================================================================
// 2. Q4_0 Linear / Verify / Prefill / MTP Helpers (gemma4_31b_kernels.hip)
// ============================================================================

struct Q4Proj31B {
    const void* weights = nullptr; // device Q4_0 [rows, cols]
    float* output = nullptr;       // device FP32 [batch, rows]
    int rows = 0;
};

// Single-weight-read Q4_0 matvec for batch = 1..8 (chunks automatically if batch > 8).
// w[rows, cols] Q4_0 (cols % 32 == 0), x[batch, cols] FP32, y[batch, rows] FP32.
// All pointers are device pointers; buffers disjoint. HIP-Graph capture safe.
void q4_matvec_batch_31b(const void* w, const float* x, float* y,
                         int rows, int cols, int batch = 1,
                         hipStream_t stream = nullptr);

// Fused multi-projection Q4_0 matvec (count in {2, 3}, e.g., QKV or MTP lm_head+post_proj).
// projs is a HOST array copied by value into kernel arguments; weights/output inside are DEVICE pointers.
// Single weight read per projection across batch = 1..8 (chunks automatically if batch > 8).
void q4_multi_proj_31b(const Q4Proj31B* projs, int count,
                       const float* x, int cols, int batch = 1,
                       hipStream_t stream = nullptr);

// Fused Q4_0 dense gate + up projection with exact tanh-GeGLU activation:
//   out[b, r] = gelu_tanh(w_gate[r] . x[b]) * (w_up[r] . x[b])
//   gelu_tanh(g) = 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)))
// Single weight & input read across batch = 1..8 (chunks automatically if batch > 8).
void q4_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                         const float* x, float* out,
                         int rows, int cols, int batch = 1,
                         hipStream_t stream = nullptr);

// Fused register-dequant FP16 WMMA Q4_0 small-N GEMM for batch = 2..16 (falls back to
// q4_matvec_batch_31b for batch == 1; chunks in tiles of 16 if batch > 16).
// Uses native RDNA3 (gfx11 16-elem w32) and RDNA4 (gfx12 8-elem w32_gfx12) WMMA with
// dual-half FP32 input split (hi + lo/256) for FP32-grade accuracy and single weight read.
void q4_wmma_small_n_31b(const void* w, const float* x, float* y,
                         int rows, int cols, int batch,
                         hipStream_t stream = nullptr);

// Strided K-slice Q4_0 -> FP16 dequantization for K-tiled Q4Blas31B (K = 5376/8192/16384/21504):
// Reads w[0..m_rows-1, k_offset .. k_offset+k_tile-1] with row stride k_total (Q4_0 blocks),
// writes contiguous row-major dst[m_rows, k_tile] FP16. k_tile, k_total, k_offset % 32 == 0.
// If status != nullptr and !allow_fp16_round, ORs bit 8u when any weight is not FP16-exact.
void dequant_q4_half_strided_31b(const void* w, __half* dst,
                                 int m_rows, int k_tile, int k_total, int k_offset,
                                 uint32_t* status = nullptr,
                                 hipStream_t stream = nullptr,
                                 bool allow_fp16_round = false);

// Device-driven Q4_0 embedding lookup with scalar scale (e.g., sqrt(5376.0f)):
//   out[i, 0..cols-1] = target_embd_q4[d_tokens[i]] * scale  (i = 0..count-1).
// Out-of-range token IDs write NaN without out-of-bounds reads. HIP-Graph capture safe.
void embed_lookup_scaled_31b(const void* target_embd_q4, const uint32_t* d_tokens,
                             float* out, int count, int vocab, int cols, float scale,
                             hipStream_t stream = nullptr);

// Zero-bubble MTP input preparation (single token):
//   out_xh[0..5375]    = target_embd_q4[*d_tok] * scale   (scale = sqrt(5376.0f))
//   out_xh[5376..10751] = d_h[0..5375]
// HIP-Graph capture safe.
void embed_concat_31b(const void* target_embd_q4, const uint32_t* d_tok,
                      const float* d_h, float* out_xh, float scale,
                      hipStream_t stream = nullptr);

// Batched MTP input preparation (batch = 1..8, for depth-parallel tree drafting):
//   out_xh[b, 0..5375]     = target_embd_q4[d_tokens[b]] * scale
//   out_xh[b, 5376..10751] = d_h[b, 0..5375]
// HIP-Graph capture safe.
void embed_concat_batch_31b(const void* target_embd_q4, const uint32_t* d_tokens,
                            const float* d_h, float* out_xh, int batch, float scale,
                            hipStream_t stream = nullptr);

// Single-thread GPU draft chaining helper for All-in-One K-Step MTP HIP Graph:
//   Reads *d_argmax_id; if valid in [0, vocab), writes d_draft_chain[step_idx] = id and
//   *d_tok = uint32_t(id); otherwise sets *d_bad = 1, d_draft_chain[step_idx] = -1, *d_tok = 0.
// HIP-Graph capture safe.
void mtp_chain_draft_token_31b(const int32_t* d_argmax_id, uint32_t* d_tok,
                               int32_t* d_draft_chain, uint32_t* d_bad,
                               int step_idx, int vocab,
                               hipStream_t stream = nullptr);

// Checked batched Top-2 + exact softmax probabilities (online LSE, no softcap; vocab 1..262144, batch 1..8).
// Rejects any non-finite logit (sets bad = 1, id0 = id1 = -1, prob0 = prob1 = NaN).
struct alignas(16) Top2Prob31B {
    int32_t id0 = -1;
    float prob0 = 0.0f;
    int32_t id1 = -1;
    float prob1 = 0.0f;
    uint32_t bad = 0u;
    uint32_t pad[3] = {0u, 0u, 0u};
};
size_t top2_softmax_batch_31b_workspace_bytes(int vocab, int batch = 1);
void top2_softmax_batch_31b(const float* logits, int vocab, int batch,
                            Top2Prob31B* out, void* workspace, size_t workspace_bytes,
                            hipStream_t stream = nullptr);

// Race-free O(1) KV slot compaction for speculative tree verification.
// Copies moves[0..num_moves-1] (src_slot -> dst_slot) sequentially per buffer inside
// one CTA per buffer across d_buf_ptrs[0..num_bufs-1]. Supports num_moves in 0..15.
struct KvCompactMove31B {
    uint32_t src_slot = 0;
    uint32_t dst_slot = 0;
};
void compact_kv_slots_31b(void* const* d_buf_ptrs, int num_bufs, size_t token_bytes,
                          const KvCompactMove31B* moves, int num_moves,
                          hipStream_t stream = nullptr);

// Device-resident state for 0-sync HIP-Graph-capturable 7-depth SpineTree16 drafting:
//   d=0 (B=1): root (node 0) + spine node 1 (d0.id0) + side node 2 (d0.id1) -> num_nodes = 3
//   d=1..5 (B=2): promote spine slot0.id0 + best of {slot0.id1, slot1.id0, slot1.id1} -> +2/step (13)
//   d=6 (B=2, final_depth=true): promote spine slot0.id0 + top-2 of remaining 3 -> +3 (16 exact!)
// Always preserves the exact K=7 greedy linear chain as a subtree so SpineTree16 >= Linear7.
struct SpineTree16State31B {
    int32_t  tokens[16] = {};
    int32_t  positions[16] = {};
    int32_t  parents[16] = {};
    uint16_t tree_mask[16] = {};
    int32_t  node_depth[16] = {};
    float    cum_logprob[16] = {};
    int32_t  frontier_idx[2] = {};
    int32_t  frontier_tokens[2] = {};
    int32_t  frontier_pos[2] = {};
    int32_t  num_nodes = 0;
    uint32_t kv_base = 0;
    uint32_t any_bad = 0;
};

void mtp_spine_tree16_init_31b(SpineTree16State31B* st,
                               const int32_t* d_root_token,
                               const uint32_t* d_root_pos,
                               const Top2Prob31B* d_d0_top2,
                               hipStream_t stream = nullptr);

void mtp_spine_tree16_step_31b(SpineTree16State31B* st,
                               int depth,
                               const Top2Prob31B* d_top2_pair,
                               bool final_depth,
                               hipStream_t stream = nullptr);

// Zero-sync GPU frontier preparation for SpineTree16 depths 1..6 (batch=2):
// Reads st->frontier_tokens[0..1], selects each child's parent hidden state from
// d_h_prev_pair[0..1] using (st->parents[st->frontier_idx[1]] == st->parents[st->frontier_idx[0]]),
// embeds target_embd_q4[tok] * scale, and writes out_xh[2, 10752]. HIP-Graph safe.
void mtp_spine_tree16_embed_concat_31b(const void* target_embd_q4,
                                       const SpineTree16State31B* st,
                                       const float* d_h_prev_pair,
                                       float* out_xh,
                                       float scale,
                                       hipStream_t stream = nullptr);

// Elementwise tanh-GeGLU for prefill FFN: out[i] = gelu_tanh(gate[i]) * up[i].
// gate == out or up == out is permitted.
void gelu_gate_31b(const float* gate, const float* up, float* out, size_t n,
                   hipStream_t stream = nullptr);

// In-place logit softcapping: logits[i] = softcap * tanhf(logits[i] / softcap).
// No-op if softcap <= 0.
void softcap_logits_31b(float* logits, size_t n, float softcap = 30.0f,
                        hipStream_t stream = nullptr);

// Batched checked argmax (vocab 1..262144, batch 1..64; HIP-Graph capture safe).
// Rejects any non-finite original logit (writes id=-1, value=NaN).
// Applies softcap * tanhf(x / softcap) before comparison when softcap > 0; softcap == 0 disables.
size_t argmax_batch_31b_workspace_bytes(int vocab, int batch = 1);
void argmax_batch_31b(const float* logits, int vocab, int32_t* ids, int batch,
                      void* workspace, size_t workspace_bytes,
                      float* values = nullptr, float softcap = 0.0f,
                      hipStream_t stream = nullptr);

// Internal FP32->FP16 activation conversion helpers used by Q4Blas31B.
void split_fp32_to_half_pair_31b(const float* src, __half* dst_hi, __half* dst_lo,
                                 size_t n, uint32_t* status = nullptr,
                                 hipStream_t stream = nullptr);
void cast_fp32_to_half_31b(const float* src, __half* dst, size_t n,
                           uint32_t* status = nullptr,
                           hipStream_t stream = nullptr);

// ============================================================================
// 3. Attention & KV Store (src/models/gemma4_31b/gemma4_31b_attn.hip)
// ============================================================================

struct KvStore31BParams {
    int batch = 1;                    // decode/verify: 1..16; prefill (d_positions==nullptr): any N >= 1
    int query_heads = kGemma4_31B_QueryHeads;
    int kv_heads = kGemma4_31B_LocalKvHeads; // 16 (local) or 4 (global)
    int head_dim = kGemma4_31B_LocalHeadDim; // 256 (local) or 512 (global)
    uint32_t capacity = 0;            // ring capacity (local, >=1056) or linear capacity (global)
    uint32_t start_position = 0;      // used when d_positions == nullptr (pos = start_position + row)
    bool ring = true;                 // true (local SWA) or false (global)
    bool separate_caches = false;     // true: per-row offsets/sessions; false: all rows use index 0
    bool keqv = true;                 // global only: true = single-tensor S; false = dual (K_rot, S)
    bool stage_write = false;         // local only: when true, RoPE uses pos but KV writes linear slot uint32_t(row)
    KvFormat k_fmt = KvFormat::f16;
    KvFormat v_fmt = KvFormat::f16;
    float eps = 1e-6f;
    double rope_base = 10000.0;       // 10000.0 (local) or 1000000.0 (global)
    int64_t cache_k_byte_offsets[kGemma4_31B_MaxBatch] = {};
    int64_t cache_v_byte_offsets[kGemma4_31B_MaxBatch] = {};
    // Optional paged global KV table (64 tokens/page; ring==false only).
    const int32_t* page_table = nullptr;
    uint32_t page_table_stride = 0;
    uint32_t sessions[kGemma4_31B_MaxBatch] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    // Optional separate KV slot addressing for speculative tree nodes:
    // when true, RoPE uses d_positions[row] (tree depth), while KV writes to
    // logical slot ((d_kv_slot_base ? *d_kv_slot_base : kv_slot_base) + row) (ring/linear/paged).
    bool separate_kv_slot_pos = false;
    uint32_t kv_slot_base = 0;
    const uint32_t* d_kv_slot_base = nullptr;
    // Optional fused FP16 Q_eff[KVH, batch*G, D] output for global k_eq_v verify (w_k_norm folded on unrotated dims).
    _Float16* q_eff_out = nullptr;
};

// Local SWA Q/K/V norm + NeoX RoPE (base 1e4) + KV ring/linear store (FP16/F32/Q8_0/Q4_0).
// - q[batch, QH=32, D=256] modified in-place (optional: q==nullptr skips Q transform).
// - k_raw[batch, KVH=16, D=256] -> rms_norm(k_norm_w) -> RoPE -> cache_k (p.k_fmt).
// - v_raw[batch, KVH=16, D=256] -> rms_norm(nullptr)  -> cache_v (p.v_fmt).
// - d_positions: device uint32_t[batch] for decode/verify, or nullptr for contiguous prefill.
void qkv_norm_rope_kvstore_local_31b(float* q, const float* k_raw, const float* v_raw,
                                     const float* q_norm_w, const float* k_norm_w,
                                     void* cache_k, void* cache_v,
                                     const uint32_t* d_positions,
                                     const KvStore31BParams& p,
                                     hipStream_t stream = nullptr);

// Global Full-layer Q/K norm + proportional RoPE (base 1e6) + single-tensor k_eq_v KV store.
// - q[batch, QH=32, D=512] modified in-place (optional: q==nullptr skips Q transform).
// - k_raw[batch, KVH=4, D=512]: computes unit-RMS S = rms_norm(k_raw, nullptr, eps).
//   * If p.keqv == true: writes ONLY S into cache_s (in p.k_fmt, linear or paged); cache_v_dual ignored.
//   * If p.keqv == false: writes RoPE_prop(S * k_norm_w) into cache_s (p.k_fmt) and S into cache_v_dual (p.v_fmt).
// - rope_freqs: device float[256] (vals[0..63]=1.0f, vals[64..255]=1e30f; nullptr uses default 64-pair prop).
// - q_eff_out (or p.q_eff_out): optional _Float16[KVH, batch*G, 512] with w_k_norm folded on unrotated dims.
void qkv_norm_rope_kvstore_global_keqv_31b(float* q, const float* k_raw,
                                           const float* q_norm_w, const float* k_norm_w,
                                           const float* rope_freqs,
                                           void* cache_s, void* cache_v_dual,
                                           const uint32_t* d_positions,
                                           const KvStore31BParams& p,
                                           hipStream_t stream = nullptr,
                                           _Float16* q_eff_out = nullptr);

// Q-only per-head RMSNorm + NeoX RoPE for MTP draft layers (blk.0..2 local D=256, blk.3 global D=512).
// d_pos: device uint32_t[batch] (MTP uses batch=1 at fixed pos0).
// rope_freqs: nullptr for full local RoPE, device float[head_dim/2] for proportional global RoPE.
void q_norm_rope_mtp_31b(float* q, const float* q_norm_w, const float* rope_freqs,
                         const uint32_t* d_pos, int batch, int query_heads, int head_dim,
                         float eps = 1e-6f, double rope_base = 10000.0,
                         hipStream_t stream = nullptr);

struct Attn31BParams {
    int batch = 1;                       // 1..16 (single-session verify or multi-session decode)
    int query_heads = kGemma4_31B_QueryHeads;
    int kv_heads = kGemma4_31B_LocalKvHeads; // 16 (local) or 4 (global)
    int head_dim = kGemma4_31B_LocalHeadDim; // 256 (local) or 512 (global)
    uint32_t capacity = 0;               // ring capacity (local, >=1056) or linear capacity (global)
    uint32_t position_upper_bound = 0;   // optional exclusive upper bound for auto split sizing (0->capacity)
    uint32_t kv_begin = 0;
    uint32_t window = kGemma4_31B_Window;// 1024 (local SWA) or 0 (global full)
    bool ring = true;                    // true (local) or false (global)
    bool separate_caches = false;        // true: multi-session decode; false: single-session decode/verify
    bool exclusive_kv_end = false;       // false: attend [begin, pos] inclusive; true: [begin, pos) for MTP
    bool keqv = true;                    // global only: true = single-tensor S + on-the-fly w_k_norm & 64-pair RoPE
    int splits = 0;                      // 0 = automatic; explicit 1..128 (fixed for HIP Graph capture)
    double rope_base = 1000000.0;        // global k_eq_v on-the-fly RoPE base
    int64_t cache_k_byte_offsets[kGemma4_31B_MaxBatch] = {};
    int64_t cache_v_byte_offsets[kGemma4_31B_MaxBatch] = {};
    // Optional paged global KV table (64 tokens/page; ring==false only).
    const int32_t* page_table = nullptr;
    uint32_t page_table_stride = 0;
    uint32_t sessions[kGemma4_31B_MaxBatch] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    // Optional 16-bit speculative tree attention mask (batch <= 16, !separate_caches, !exclusive_kv_end).
    // Prefix tokens < tree_kv_base are attended normally (respecting kv_begin and window);
    // tree KV entries sit at logical slots [tree_kv_base .. tree_kv_base + batch - 1]
    // (with per-node RoPE depth positions in d_pos[0..batch-1]), and query i attends to
    // tree KV entry j iff ((mask[i] >> j) & 1u) != 0.
    // Device pointers d_tree_mask / d_tree_kv_base override host fields when non-null (HIP-Graph safe).
    bool use_tree_mask = false;
    uint16_t tree_mask[kGemma4_31B_MaxBatch] = {};
    uint32_t tree_kv_base = 0;
    const uint16_t* d_tree_mask = nullptr;
    const uint32_t* d_tree_kv_base = nullptr;
    // Optional pre-packed FP16 Q_eff[KVH, batch*G, 512] for global k_eq_v verify (skips pack_q_eff launch).
    const _Float16* q_eff = nullptr;
    // Optional fused FP16 attention output [batch, QH, D] (skips cast_fp32_to_half launch before O-proj).
    // When non-null on the WMMA fastpath (or splits > 1), `out` may be nullptr to skip FP32 writes.
    _Float16* out_fp16 = nullptr;
};

int decode_attn_31b_splits(const Attn31BParams& p);
size_t decode_attn_31b_workspace_bytes(const Attn31BParams& p);

// Local SWA decode / verify / MTP attention (QH=32, KVH=16, D=256, G=2, W=1024, B=1..8).
// Unscaled QK (scale=1.0), FP32 softmax/accumulation, supports FP16/F32/Q8_0/Q4_0 KV,
// ring capacity >= 1056, separate_caches multi-session decode, single-session causal verify,
// and exclusive_kv_end for MTP blk.0..2. HIP-Graph capture safe.
void decode_attn_local_31b(const float* q, const void* ck, const void* cv,
                           KvFormat kf, KvFormat vf, const uint32_t* d_pos,
                           float* out, void* ws, size_t ws_b,
                           const Attn31BParams& p,
                           hipStream_t stream = nullptr);

// Global single-tensor k_eq_v decode / verify / MTP attention (QH=32, KVH=4, D=512, G=8, B=1..8).
// - When p.keqv == true: reads ONLY unit-RMS S from c_s (FP16/F32/Q8_0/Q4_0, linear or paged),
//   pre-multiplies w_k_norm into unrotated Q[64..255, 320..511] once, and reconstructs the 64
//   rotating pairs (j=0..63, j+256) with on-the-fly w_k_norm + RoPE(pos_k, p.rope_base) amortized
//   across all G=8 query heads!
// - When p.keqv == false: dual-KV fallback reading pre-rotated K from c_s (sf) and V from c_v_dual (vf_dual).
// Supports separate_caches multi-session, single-session causal verify, and exclusive_kv_end for MTP blk.3.
void decode_attn_global_keqv_31b(const float* q, const void* c_s,
                                 const float* w_k_norm, KvFormat sf,
                                 const uint32_t* d_pos, float* out,
                                 void* ws, size_t ws_b,
                                 const Attn31BParams& p,
                                 hipStream_t stream = nullptr,
                                 const void* c_v_dual = nullptr,
                                 KvFormat vf_dual = KvFormat::f16);

} // namespace g4::gpu
