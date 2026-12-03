#pragma once

#include "g4/kv_format.hpp"
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace g4::gpu::m26b {

constexpr int kMaxVerifyBatch26B = 8;

struct Attn26BParams {
    int batch = 1;                    // 1..8
    int query_heads = 16;             // 16 (runtime for TP)
    int kv_heads = 8;                 // 8 (local) or 2 (global)
    int head_dim = 256;               // 256 (local) or 512 (global)
    uint32_t capacity = 0;            // local_capacity (ring) or context/pool_tokens (global)
    uint32_t position_upper_bound = 0;// graph bucket upper bound
    uint32_t kv_begin = 0;
    uint32_t window = 0;              // 1024 (local) or 0 (global)
    bool ring = false;                // true (local) or false (global)
    bool exclusive_kv_end = false;    // true for MTP cross-attention at pos0 (reads [0..pos0))
    int splits = 0;                   // 0 = auto; explicit 1..72
    const int32_t* page_table = nullptr;
    uint32_t page_table_stride = 0;
    uint32_t session = 0;
    uint16_t tree_mask[kMaxVerifyBatch26B] = {}; // 0 = causal; nonzero = bitmask over [0..batch-1]
    const uint16_t* d_tree_mask = nullptr;       // optional device tree mask (HIP-Graph safe)
    const uint32_t* d_tree_kv_base = nullptr;    // optional device pos0 base for tree slots
};

int verify_attn_26b_splits(const Attn26BParams& p);
size_t verify_attn_26b_ws_bytes(const Attn26BParams& p);

// Zero-libm-power fused QKV RMSNorm + NeoX RoPE + Dual-KV Store (B=1..8, F16/Q8_0/Q4_0/F32, ring/paged).
// - q[batch, query_heads, head_dim] transformed in-place (optional: nullptr skips Q transform).
// - k[batch, kv_heads, head_dim] -> rms_norm(w_k_norm) -> RoPE -> cache_k (k_fmt).
// - v[batch, kv_heads, head_dim] -> unit rms_norm -> cache_v (v_fmt); if copy_v_from_k is true,
//   V is computed directly from raw K before w_k_norm/RoPE and `v` may be nullptr.
// - If d_kv_slot_base != nullptr, KV writes to logical slot (*d_kv_slot_base + row) while RoPE
//   uses d_positions[row] (tree verify HIP-Graph capture).
void qkv_norm_rope_kvstore_verify_26b(
    float* q, float* k, float* v, const float* w_q_norm, const float* w_k_norm,
    const float* rope_freqs, // nullptr for local SWA; [256] for global
    void* cache_k, void* cache_v, KvFormat k_fmt, KvFormat v_fmt,
    const uint32_t* d_positions, const uint32_t* d_kv_slot_base, // nullptr => slot == d_positions[r]
    int batch, int query_heads, int kv_heads, int head_dim, uint32_t capacity,
    bool ring, bool copy_v_from_k, float eps, double rope_base,
    const int32_t* page_table, uint32_t page_table_stride, uint32_t session,
    hipStream_t stream = nullptr);

// Cooperative single-KV-read verify & MTP cross-attention (Local D=256, Global Dual-KV D=512).
// When p.exclusive_kv_end is true (MTP cross-attention), all batch rows attend [kv_begin .. d_positions[0]).
// When tree mask is active (p.d_tree_mask != nullptr or any p.tree_mask[b] != 0), prefix slots < kv_base
// are attended normally and tree slots [kv_base .. kv_base + batch - 1] follow the per-row 16-bit bitmask
// (kv_base = p.d_tree_kv_base ? *p.d_tree_kv_base : d_positions[0]).
void verify_attn_local_26b(const float* q, const void* cache_k, const void* cache_v,
                           KvFormat k_fmt, KvFormat v_fmt, const uint32_t* d_positions,
                           float* out, void* ws, size_t ws_bytes, const Attn26BParams& p,
                           hipStream_t stream = nullptr);

void verify_attn_global_26b(const float* q, const void* cache_k, const void* cache_v,
                            KvFormat k_fmt, KvFormat v_fmt, const uint32_t* d_positions,
                            float* out, void* ws, size_t ws_bytes, const Attn26BParams& p,
                            hipStream_t stream = nullptr);

// MTP & Verify fused elementwise / norm / compaction / GPU tree state machine:
void embed_concat_26b(const void* target_embd_q4, const uint32_t* d_tok, const float* d_h_in,
                      float* d_xh, int batch, int target_hidden, float emb_scale,
                      hipStream_t stream = nullptr);

void q_norm_rope_mtp_26b(float* q, const float* w_q_norm, const float* rope_freqs,
                         const uint32_t* d_pos0, int batch, int query_heads, int head_dim,
                         float eps, double rope_base, hipStream_t stream = nullptr);

void rms_norm_26b(const float* x, const float* w, float* out, _Float16* out_fp16,
                  int batch, int cols, float eps, hipStream_t stream = nullptr);

void post_attn_norm_mtp_26b(const float* att_proj, const float* w_post_attn, const float* res_in,
                            const float* w_ffn_norm, float* res_out, float* ffn_in,
                            int batch, int cols, float eps, hipStream_t stream = nullptr);

void ffn_finish_mtp_26b(const float* ffn_raw, const float* w_post_ffw, const float* res_in,
                        const float* w_layer_scale, const float* w_next_norm,
                        float* res_out, float* next_norm_out, int batch, int cols, float eps,
                        hipStream_t stream = nullptr);

void post_attn_norm_three_verify_26b(const float* att_proj, const float* res_in,
                                     const float* w_post_attn, const float* w_ffn_norm,
                                     const float* w_pre_ffw2, const float* w_router_scale,
                                     float* res_out, float* dense_in, _Float16* dense_in_fp16,
                                     float* moe_in, float* router_in,
                                     int batch, int cols, float eps, float router_scalar,
                                     hipStream_t stream = nullptr);

void moe_reduce_ffn_finish_verify_26b(const float* exdown_scaled, const float* route_weights,
                                      const float* dense_raw, const float* res_in,
                                      const float* w_post1, const float* w_post2,
                                      const float* w_post_ffw, const float* w_layer_scale,
                                      const float* w_next_norm, float* res_out,
                                      float* next_norm_out, _Float16* next_norm_fp16,
                                      int batch, int top_k, int cols, float eps,
                                      hipStream_t stream = nullptr);

// Race-free dual-KV slot compaction for speculative tree verify (num_moves <= 7).
// layer_k, layer_v, layer_is_global, src_offsets, dst_offsets are HOST arrays copied by value
// into kernel arguments; layer_k[l], layer_v[l], and page_table are DEVICE pointers.
void compact_kv_slots_26b(void* const* layer_k, void* const* layer_v,
                          const uint8_t* layer_is_global, int num_layers,
                          KvFormat k_fmt, KvFormat v_fmt,
                          uint32_t local_cap, uint32_t global_cap,
                          const int32_t* page_table, uint32_t page_table_stride, uint32_t session,
                          uint32_t pos0, const uint32_t* src_offsets, const uint32_t* dst_offsets,
                          int num_moves, hipStream_t stream = nullptr);

// HIP-Graph-safe GPU-chained SpineTree8 (B <= 8) state machine + min_prob early stop.
// d_top2_d0 / d_top2 point to device 32-byte Top2Prob26B records with layout:
//   { int32_t id0, id1; float p0, p1, l0, l1; uint32_t bad, _pad; }
struct alignas(64) SpineTree8State26B {
    uint32_t tokens[8];
    uint32_t positions[8];
    int32_t  parent[8];
    uint16_t tree_mask[8];
    uint32_t pos0;
    uint32_t node_count;
    uint32_t any_bad;
    uint32_t active_batch;      // 1 or 2 for next draft depth
    uint32_t cur_tok[2];        // draft input tokens for next depth
    int32_t  cur_node[2];       // tree node index owning each active slot
    uint32_t cur_depth[2];
    float    branch_min_prob;
};

void mtp_spine_tree8_init_26b(SpineTree8State26B* st, const void* d_top2_d0,
                              uint32_t root_tok, uint32_t pos0, float branch_min_prob,
                              const float* d_h_d0, float* d_h_next_pair, int target_hidden,
                              hipStream_t stream = nullptr);

void mtp_spine_tree8_step_26b(SpineTree8State26B* st, const void* d_top2,
                              int depth, bool final_depth,
                              const float* d_h_out_pair, float* d_h_next_pair, int target_hidden,
                              hipStream_t stream = nullptr);

} // namespace g4::gpu::m26b
