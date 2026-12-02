#pragma once

#include "g4/gguf.hpp"
#include "g4/kv_format.hpp"
#include "g4/model.hpp"
#include "g4/model_engine.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace g4 {

// Fast architecture detector for Gemma 4 31B Dense QAT checkpoints
// (general.architecture == "gemma4", block_count == 60, expert_count == 0/absent).
inline bool is_gemma4_31b(const GgufReader& r) {
    if (r.get_string("general.architecture") != "gemma4") return false;
    const auto blocks = r.get_uint("gemma4.block_count");
    if (!blocks || *blocks != 60u) return false;
    const auto experts = r.get_uint("gemma4.expert_count");
    return !experts || *experts == 0u;
}

// Host-only GGUF validation and exact VRAM inspection for Gemma 4 31B Dense QAT.
ModelInspection inspect_gemma4_31b(const GgufReader& r, const ModelOptions& o = {});

// Computes the largest shared paged global KV pool (multiple of 64 tokens, capped
// at sessions*context) that fits within available_bytes including reserve_bytes.
uint32_t recommend_paged_kv_pool_tokens_31b(const GgufReader& r,
                                            const ModelOptions& o,
                                            uint64_t available_bytes);

// Constructs the dedicated Gemma 4 31B Dense QAT engine behind IModelEngine.
std::unique_ptr<IModelEngine> make_gemma4_31b_engine(const GgufReader& r,
                                                     ModelOptions o = {});

// ============================================================================
// MTP Host / Assistant Coordination Contract (shared with gemma4_31b_mtp.hpp)
// ============================================================================

// Read-only view of a target 31B KV cache layer shared with MtpAssistant31B:
//   - Target layer 58 (local SWA, QH=32, KVH=16, D=256, W=1024, ring=true)
//   - Target layer 59 (global full, QH=32, KVH=4, D=512, k_eq_v single-tensor S or dual K/V)
struct KvLayerView31B {
    bool is_global = false;              // false = layer 58 (local SWA), true = layer 59 (global)
    bool ring = true;                    // true for layer 58, false for layer 59
    bool keqv = false;                   // true for layer 59 single-tensor S; false for dual K/V
    bool paged = false;                  // true for layer 59 when paged global KV is active
    int kv_heads = 16;                   // 16 (layer 58) or 4 (layer 59)
    int head_dim = 256;                  // 256 (layer 58) or 512 (layer 59)
    uint32_t window = 1024;              // 1024 (layer 58) or 0 (layer 59)
    uint32_t capacity = 0;               // ring capacity (layer 58) or linear/pool capacity (layer 59)
    KvFormat k_fmt = KvFormat::f16;      // format of cache_k (or cache_s when keqv == true)
    KvFormat v_fmt = KvFormat::f16;      // format of cache_v (unused when keqv == true)
    const void* cache_k = nullptr;       // device ptr: session L58 K ring, or L59 S/K base (pool base when paged)
    const void* cache_v = nullptr;       // device ptr: session L58 V ring, or L59 V dual (nullptr when keqv == true)
    const float* w_k_norm = nullptr;     // device ptr: L59 attn_k_norm.weight [512] (nullptr on L58)
    const int32_t* page_table = nullptr; // device ptr: global page table base (when paged == true)
    uint32_t page_table_stride = 0;      // max_logical_pages per session (when paged == true)
    uint32_t session = 0;                // session index for paged lookup
    double rope_base = 10000.0;          // 10000.0 (layer 58) or 1000000.0 (layer 59)
};

// Descriptor for single-session speculative tree verification (1 <= count <= 16 nodes).
// Node 0 is always the root token at depth 0 (positions[0] == pos0, attention_mask[0] == 1).
// Node i writes its KV to logical slot (pos0 + i) using RoPE position positions[i] == pos0 + depth[i],
// and attends to prefix [0 .. pos0) plus tree slot j iff ((attention_mask[i] >> j) & 1u) != 0.
struct TreeVerifyBatch31B {
    static constexpr uint32_t kMaxNodes = 16;
    uint32_t count = 0;
    std::array<uint32_t, kMaxNodes> tokens{};
    std::array<uint32_t, kMaxNodes> positions{};
    std::array<uint16_t, kMaxNodes> attention_mask{};
};

// Device-resident descriptor for zero-sync GPU-chained speculative tree verification (1..16 nodes).
// All pointers are stable device addresses populated on execution_stream() (e.g. SpineTree16State31B).
struct DeviceTreeVerify31B {
    uint32_t count = 0;
    const uint32_t* d_tokens = nullptr;
    const uint32_t* d_positions = nullptr;
    const uint16_t* d_tree_mask = nullptr;
    const uint32_t* d_tree_kv_base = nullptr;
    uint32_t max_depth = 0;
};

// Output view of Gemma4_31B_MtpHost::step_verify() / step_verify_tree().
// Device buffers remain valid on execution_stream() until the next engine forward/reset call.
struct VerifyResult31B {
    const float* d_logits = nullptr;       // device FP32 [batch, 262144] raw target logits (nullptr if fused_argmax)
    const int32_t* d_greedy_ids = nullptr; // device int32_t[batch] post-softcap greedy argmax IDs (when fused_argmax)
    const float* d_hidden = nullptr;       // device FP32 [batch, 5376] post-output_norm hidden states h_verify[0..batch-1]
    uint32_t batch = 0;                    // == tokens.size() (1..16)
    uint32_t start_pos = 0;                // session position before step_verify (KV now holds [0 .. start_pos + batch))
};

// Host interface implemented by Gemma4_31B_Engine and consumed by MtpAssistant31B.
class Gemma4_31B_MtpHost {
public:
    virtual ~Gemma4_31B_MtpHost() = default;

    static constexpr uint32_t kHidden = 5376;
    static constexpr uint32_t kVocab = 262144;
    static constexpr uint32_t kMaxVerifyBatch = 16;

    virtual uint32_t context_length() const noexcept = 0;
    virtual uint32_t sessions() const noexcept = 0;
    virtual uint32_t position(uint32_t session) const = 0;
    virtual bool is_stop(uint32_t token) const noexcept = 0;
    virtual SamplingOptions session_sampling(uint32_t session) const = 0;

    // Recent token history for incremental repeat/presence/frequency penalties (oldest..newest).
    virtual std::span<const uint32_t> recent_tokens(uint32_t session) const = 0;
    // Commits ONLY accepted tokens [input_token, d_0 .. d_{n_acc-1}] into the penalty buffer.
    virtual void commit_recent_tokens(uint32_t session, std::span<const uint32_t> tokens) = 0;

    // Shared device resources (stable for the lifetime of the 31B engine).
    virtual hipStream_t execution_stream() const noexcept = 0;
    virtual const void* target_token_embd_q4() const noexcept = 0; // device Q4_0 [262144, 5376]
    virtual const float* target_rope_freqs() const noexcept = 0;   // device FP32 [256]
    virtual KvLayerView31B kv_layer_view_58(uint32_t session) const = 0;
    virtual KvLayerView31B kv_layer_view_59(uint32_t session) const = 0;

    // Per-session saved post-output_norm hidden state h_final [5376] (device pointer).
    // Returns nullptr if invalid (e.g. immediately after reset/truncate before next target step).
    virtual const float* pending_hidden_device(uint32_t session) const = 0;
    // Copies device FP32 [5376] into session's pending_h buffer on execution_stream() and marks valid.
    virtual void set_pending_hidden_device(uint32_t session, const float* d_h5376) = 0;
    virtual void invalidate_pending_hidden(uint32_t session) noexcept = 0;

    // Standard single-token target-only decode step (advances KV by 1, commits token to
    // recent_tokens, updates pending_hidden_device(session), returns sampled successor).
    virtual uint32_t step_target_single(uint32_t session, uint32_t token) = 0;

    // Single-session causal target verification on tokens[0..B-1] (1 <= B <= 16) at
    // [pos0 .. pos0 + B - 1], advancing KV to pos0 + B. Does NOT mutate recent_tokens.
    // When fused_greedy_argmax == true, runs non-temporal fused LM head + softcap argmax
    // inside the captured verify HIP Graph and populates VerifyResult31B::d_greedy_ids.
    virtual VerifyResult31B step_verify(uint32_t session,
                                        std::span<const uint32_t> tokens,
                                        bool fused_greedy_argmax = false) = 0;

    // Single-session speculative tree verification on batch.count (1..16) nodes.
    // Writes node i to KV logical slot (pos0 + i) with RoPE position batch.positions[i],
    // advancing KV to pos0 + batch.count. Does NOT mutate recent_tokens.
    virtual VerifyResult31B step_verify_tree(uint32_t session,
                                             const TreeVerifyBatch31B& batch,
                                             bool fused_greedy_argmax = false) = 0;

    // Zero-sync device-driven speculative tree verification reading tokens/positions/tree_mask/
    // kv_base directly from device memory (e.g. SpineTree16State31B) inside a captured HIP Graph.
    virtual VerifyResult31B step_verify_tree_device(uint32_t session,
                                                    const DeviceTreeVerify31B& batch,
                                                    bool fused_greedy_argmax = false) = 0;

    // O(1) KV compaction after step_verify_tree: moves accepted tree slots
    // (pos0 + accepted_node_indices[k]) -> (pos0 + k) in ascending order across all
    // 50 local SWA and 10 global layers (ring/linear/paged, all KV formats), then
    // rewinds session KV to pos0 + accepted_node_indices.size().
    virtual void compact_tree_kv(uint32_t session,
                                 uint32_t pos0,
                                 std::span<const uint32_t> accepted_node_indices) = 0;

    // O(1) KV position rewind after step_verify (frees excess paged global KV pages beyond
    // kv_pages_for_tokens(new_pos); preserves local ring overwrite watermark safely).
    virtual void rollback_kv(uint32_t session, uint32_t new_pos) = 0;
};

// Polymorphic MTP assistant interface implemented by MtpAssistant31B
// (src/models/gemma4_31b/gemma4_31b_mtp.cpp).
class IMtpAssistant31B {
public:
    virtual ~IMtpAssistant31B() = default;

    virtual const MtpOptions& options() const noexcept = 0;
    virtual MtpStats stats() const noexcept = 0;
    virtual void reset_stats() noexcept = 0;
    virtual void on_session_reset(uint32_t session) noexcept = 0;

    // Runs one speculative draft+verify round for `session` given unconsumed `input_token`
    // and remaining output budget `max_remaining` (>= 1).
    // Returns 1 .. min(K + 1, max_remaining) verified output tokens [e_0 .. e_{m-1}]
    // (stopping immediately after any stop token).
    // Post-conditions:
    //   - host.position(session) == pos0 + m (input_token and e_0..e_{m-2} are in KV; e_{m-1} is not).
    //   - host.pending_hidden_device(session) holds h_final for position pos0 + m - 1.
    //   - host.recent_tokens(session) includes [input_token, e_0..e_{m-2}].
    virtual std::vector<uint32_t> speculative_step(uint32_t session,
                                                   uint32_t input_token,
                                                   uint32_t max_remaining) = 0;
};

// Factory implemented in src/models/gemma4_31b/gemma4_31b_mtp.cpp.
std::unique_ptr<IMtpAssistant31B> make_mtp_assistant_31b(Gemma4_31B_MtpHost& host,
                                                         const GgufReader& mtp_gguf,
                                                         const MtpOptions& opts = {});

} // namespace g4
