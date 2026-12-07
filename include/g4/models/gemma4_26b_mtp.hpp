#pragma once

#include "g4/gguf.hpp"
#include "g4/kv_format.hpp"
#include "g4/model.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace g4 {

// Compile-time Gemma 4 26B-A4B MTP assistant ("gemma4-assistant") geometry.
constexpr uint32_t kMtp26B_Layers = 4;
constexpr uint32_t kMtp26B_Hidden = 1024;
constexpr uint32_t kMtp26B_BackboneHidden = 2816;
constexpr uint32_t kMtp26B_PreProjIn = 2 * kMtp26B_BackboneHidden; // 5632
constexpr uint32_t kMtp26B_Ffn = 8192;
constexpr uint32_t kMtp26B_QueryHeads = 16;
constexpr uint32_t kMtp26B_LocalKvHeads = 8;
constexpr uint32_t kMtp26B_GlobalKvHeads = 2;
constexpr uint32_t kMtp26B_LocalHeadDim = 256;
constexpr uint32_t kMtp26B_GlobalHeadDim = 512;
constexpr uint32_t kMtp26B_Window = 1024;
constexpr uint32_t kMtp26B_Vocab = 262144;
constexpr float kMtp26B_RmsEps = 1e-6f;
constexpr float kMtp26B_TargetSoftcap = 30.0f;
constexpr uint32_t kMtp26B_MaxVerifyBatch = 8;
constexpr uint32_t kMtp26B_MaxDraftK = 7;
constexpr uint32_t kMtp26B_DefaultDraftK = 4; // B=5 MoE throughput sweet spot

// Returns recommended default MtpOptions for Gemma 4 26B-A4B (Linear K=4, B=5).
inline MtpOptions default_mtp_options_26b() noexcept {
    MtpOptions opts{};
    opts.draft_tokens = kMtp26B_DefaultDraftK;
    return opts;
}

// Host-only GGUF inspection summary for Gemma 4 26B-A4B MTP assistant checkpoints.
struct MtpInspection26B {
    uint32_t block_count = 0;
    uint32_t hidden_dim = 0;
    uint32_t backbone_hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t query_heads = 0;
    uint32_t vocab_size = 0;
    uint32_t tensor_count = 0;
    uint64_t weight_bytes = 0;
    uint64_t weight_arena_bytes = 0; // Exact 256B-aligned device weight slab bytes.
    uint64_t scratch_bytes = 0;      // Exact device scratch slab bytes for MtpAssistant26B.
    uint64_t kv_bytes = 0; // Always 0: MTP shares target layer 28 (SWA) & 29 (Global dual K/V).
};

// Fast detector for Gemma 4 26B-A4B MTP assistant GGUF checkpoints.
// Verifies general.architecture == "gemma4-assistant" and embedding_length_out == 2816
// (returns false for Gemma 4 31B MTP checkpoints whose embedding_length_out == 5376).
bool is_gemma4_26b_mtp(const GgufReader& r);

// Validates all metadata keys and all 49 tensors of a Gemma 4 26B-A4B MTP GGUF.
// Throws std::invalid_argument / std::runtime_error on any mismatch (including 31B MTP).
MtpInspection26B inspect_gemma4_26b_mtp(const GgufReader& r);

// ============================================================================
// 26B-A4B MTP Host / Assistant Coordination Contract
// ============================================================================

// Read-only view of a target 26B-A4B KV cache layer shared with MtpAssistant26B:
//   - Target layer 28 (local SWA, QH=16, KVH=8, D=256, W=1024, ring=true, dual K/V)
//   - Target layer 29 (global full, QH=16, KVH=2, D=512, ring=false, dual K/V, linear or paged)
// Note: 26B stores separate cache_k and cache_v on L29 (no single-tensor k_eq_v un-RoPE).
struct KvLayerView26B {
    bool is_global = false;              // false = layer 28 (local SWA), true = layer 29 (global)
    bool ring = true;                    // true for layer 28, false for layer 29
    bool paged = false;                  // true for layer 29 when paged global KV is active
    int kv_heads = 8;                    // 8 (layer 28) or 2 (layer 29)
    int head_dim = 256;                  // 256 (layer 28) or 512 (layer 29)
    uint32_t window = 1024;              // 1024 (layer 28) or 0 (layer 29)
    uint32_t capacity = 0;               // ring capacity (layer 28) or linear/pool capacity (layer 29)
    KvFormat k_fmt = KvFormat::f16;      // format of cache_k
    KvFormat v_fmt = KvFormat::f16;      // format of cache_v
    const void* cache_k = nullptr;       // device ptr: session L28 K ring, or L29 K base (pool base when paged)
    const void* cache_v = nullptr;       // device ptr: session L28 V ring, or L29 V base (pool base when paged)
    const int32_t* page_table = nullptr; // device ptr: global page table base (when paged == true)
    uint32_t page_table_stride = 0;      // max_logical_pages per session (when paged == true)
    uint32_t session = 0;                // session index for paged lookup
    double rope_base = 10000.0;          // 10000.0 (layer 28) or 1000000.0 (layer 29)
};

// Descriptor for host-staged single-session speculative tree verification (1 <= count <= 8 nodes).
// Node 0 is always the root token at depth 0 (positions[0] == pos0, attention_mask[0] == 1).
// Node i writes its KV to logical slot (pos0 + i) using RoPE position positions[i] == pos0 + depth[i],
// and attends to prefix [0 .. pos0) plus tree slot j iff ((attention_mask[i] >> j) & 1u) != 0.
struct TreeVerifyBatch26B {
    static constexpr uint32_t kMaxNodes = kMtp26B_MaxVerifyBatch; // 8
    uint32_t count = 0;
    std::array<uint32_t, kMaxNodes> tokens{};
    std::array<uint32_t, kMaxNodes> positions{};
    std::array<uint16_t, kMaxNodes> attention_mask{};
};

// Device-resident descriptor for zero-sync GPU-chained speculative tree verification (1..8 nodes).
// All pointers are stable device addresses populated on execution_stream() (e.g. SpineTree8State26B).
struct DeviceTreeVerify26B {
    uint32_t count = 0;
    const uint32_t* d_tokens = nullptr;
    const uint32_t* d_positions = nullptr;
    const uint16_t* d_tree_mask = nullptr;
    const uint32_t* d_tree_kv_base = nullptr;
    uint32_t max_depth = 0;
};

// Output view of Gemma4_26B_MtpHost::step_verify() / step_verify_tree() / step_verify_tree_device().
// Device buffers remain valid on execution_stream() until the next engine forward/reset call.
struct VerifyResult26B {
    const float* d_logits = nullptr;       // device FP32 [batch, 262144] raw target logits (nullptr if fused_argmax)
    const int32_t* d_greedy_ids = nullptr; // device int32_t[batch] post-softcap greedy argmax IDs (when fused_argmax)
    const float* d_hidden = nullptr;       // device FP32 [batch, 2816] post-output_norm hidden states h_verify[0..batch-1]
    uint32_t batch = 0;                    // == verified node count (1..8)
    uint32_t start_pos = 0;                // session position before verify (KV now holds [0 .. start_pos + batch))
};

// Host interface implemented by the Gemma 4 26B-A4B target engine and consumed by MtpAssistant26B.
class Gemma4_26B_MtpHost {
public:
    virtual ~Gemma4_26B_MtpHost() = default;

    static constexpr uint32_t kHidden = kMtp26B_BackboneHidden;        // 2816
    static constexpr uint32_t kVocab = kMtp26B_Vocab;                  // 262144
    static constexpr uint32_t kMaxVerifyBatch = kMtp26B_MaxVerifyBatch; // 8

    virtual uint32_t context_length() const noexcept = 0;
    virtual uint32_t sessions() const noexcept = 0;
    virtual uint32_t position(uint32_t session) const = 0;
    virtual bool is_stop(uint32_t token) const noexcept = 0;
    virtual SamplingOptions session_sampling(uint32_t session) const = 0;

    // Returns true when cold CPU MoE offload is active (slabs evicted or static CPU offload).
    // Elastic VMM at 0/128 offloaded returns false so MTP runs at full GPU speed.
    virtual bool is_offload_active() const noexcept { return false; }

    // Recent token history for incremental repeat/presence/frequency penalties (oldest..newest).
    virtual std::span<const uint32_t> recent_tokens(uint32_t session) const = 0;
    // Commits ONLY accepted tokens [input_token, e_0 .. e_{m-2}] into the penalty buffer.
    virtual void commit_recent_tokens(uint32_t session, std::span<const uint32_t> tokens) = 0;

    // Shared device resources (stable for the lifetime of the 26B engine).
    virtual hipStream_t execution_stream() const noexcept = 0;
    virtual const void* target_token_embd_q4() const noexcept = 0; // device Q4_0 [262144, 2816]
    virtual const float* target_rope_freqs() const noexcept = 0;   // device FP32 [256]
    virtual KvLayerView26B kv_layer_view_28(uint32_t session) const = 0;
    virtual KvLayerView26B kv_layer_view_29(uint32_t session) const = 0;

    // Per-session saved post-output_norm hidden state h_final [2816] (device pointer).
    // Returns nullptr if invalid (e.g. immediately after reset/truncate/prefix-cache hit).
    virtual const float* pending_hidden_device(uint32_t session) const = 0;
    // Copies device FP32 [2816] into session's pending_h buffer on execution_stream() and marks valid.
    virtual void set_pending_hidden_device(uint32_t session, const float* d_h2816) = 0;
    virtual void invalidate_pending_hidden(uint32_t session) noexcept = 0;

    // Standard single-token target-only decode step (advances KV by 1, commits token to
    // recent_tokens, updates pending_hidden_device(session), returns sampled successor).
    virtual uint32_t step_target_single(uint32_t session, uint32_t token) = 0;

    // Single-session causal target verification on tokens[0..B-1] (1 <= B <= 8) at
    // [pos0 .. pos0 + B - 1], advancing KV to pos0 + B. Does NOT mutate recent_tokens.
    // When fused_greedy_argmax == true, runs non-temporal fused LM head + softcap argmax
    // inside the captured verify HIP Graph and populates VerifyResult26B::d_greedy_ids.
    virtual VerifyResult26B step_verify(uint32_t session,
                                        std::span<const uint32_t> tokens,
                                        bool fused_greedy_argmax = false) = 0;

    // Single-session speculative tree verification on batch.count (1..8) nodes.
    // Writes node i to KV logical slot (pos0 + i) with RoPE position batch.positions[i],
    // advancing KV to pos0 + batch.count. Does NOT mutate recent_tokens.
    virtual VerifyResult26B step_verify_tree(uint32_t session,
                                             const TreeVerifyBatch26B& batch,
                                             bool fused_greedy_argmax = false) = 0;

    // Zero-sync device-driven speculative tree verification reading tokens/positions/tree_mask/
    // kv_base directly from device memory (e.g. SpineTree8State26B) inside a captured HIP Graph.
    virtual VerifyResult26B step_verify_tree_device(uint32_t session,
                                                    const DeviceTreeVerify26B& batch,
                                                    bool fused_greedy_argmax = false) = 0;

    // O(1) KV compaction after step_verify_tree: moves accepted tree slots
    // (pos0 + accepted_node_indices[k]) -> (pos0 + k) in ascending order across all
    // 25 local SWA and 5 global dual-KV layers (ring/linear/paged, all KV formats), then
    // rewinds session KV to pos0 + accepted_node_indices.size().
    virtual void compact_tree_kv(uint32_t session,
                                 uint32_t pos0,
                                 std::span<const uint32_t> accepted_node_indices) = 0;

    // O(1) KV position rewind after step_verify (frees excess paged global KV pages beyond
    // kv_pages_for_tokens(new_pos); preserves local ring overwrite watermark safely).
    virtual void rollback_kv(uint32_t session, uint32_t new_pos) = 0;

    // Convenience non-virtual aliases.
    bool has_pending_hidden(uint32_t session) const { return pending_hidden_device(session) != nullptr; }
    KvLayerView26B kv_layer_view(uint32_t session, bool is_global) const {
        return is_global ? kv_layer_view_29(session) : kv_layer_view_28(session);
    }
};

// Polymorphic MTP assistant interface implemented by MtpAssistant26B.
class IMtpAssistant26B {
public:
    virtual ~IMtpAssistant26B() = default;

    virtual const MtpOptions& options() const noexcept = 0;
    virtual MtpStats stats() const noexcept = 0;
    virtual void reset_stats() noexcept = 0;
    virtual void on_session_reset(uint32_t session) noexcept = 0;

    // Runs one speculative draft+verify round for `session` given unconsumed `input_token`,
    // remaining output budget `max_remaining` (>= 1), and explicit SamplingOptions `sampling`.
    // Returns 1 .. min(K + 1, max_remaining) verified output tokens [e_0 .. e_{m-1}]
    // (stopping immediately after any stop token).
    // Post-conditions:
    //   - host.position(session) == pos0 + m (input_token and e_0..e_{m-2} are in KV; e_{m-1} is not).
    //   - host.pending_hidden_device(session) holds h_final for position pos0 + m - 1.
    //   - host.recent_tokens(session) includes [input_token, e_0..e_{m-2}].
    virtual std::vector<uint32_t> step_burst(uint32_t session,
                                             uint32_t input_token,
                                             uint32_t max_remaining,
                                             const SamplingOptions& sampling) = 0;

    // Convenience entry point using host.session_sampling(session).
    virtual std::vector<uint32_t> speculative_step(uint32_t session,
                                                   uint32_t input_token,
                                                   uint32_t max_remaining) = 0;
};

// ============================================================================
// Pure Lossless Speculative Sampling & Verification Primitives (CPU/Unit-Testable)
// ============================================================================

// Sparse categorical probability distribution over at most 128 top candidates,
// matching the exact top_k / min_p / top_p / temperature semantics of fast_misc.hip.
struct SparseDist26B {
    static constexpr uint32_t kMaxEntries = 128;
    struct Entry {
        uint32_t id = 0;
        float prob = 0.0f;
    };

    uint32_t count = 0;
    float max_prob = 0.0f; // Probability of the highest-probability candidate.
    std::array<Entry, kMaxEntries> entries{};

    // Returns probability assigned to `token_id`, or 0.0f if outside support.
    float prob(uint32_t token_id) const noexcept;
};

// Exact SplitMix64 uniform [0, 1) draw matching fast_misc.hip float precision (24-bit mantissa).
float mtp_next_uniform_26b(uint64_t& rng_state) noexcept;

// Builds the exact sparse sampling distribution from raw FP32 logits [0..vocab-1].
// - Rejects any non-finite logit (throws std::runtime_error).
// - Applies softcap * tanhf(x / softcap) when softcap > 0.0f (0.0f for MTP draft logits,
//   30.0f for target 26B-A4B logits).
// - Applies exact repeat/presence/frequency penalties over recent_tokens (when enabled).
// - For greedy sampling, returns a 1-entry point mass at argmax (with earliest-ID tie-break).
SparseDist26B mtp_build_distribution_26b(std::span<const float> raw_logits,
                                         const SamplingOptions& sampling,
                                         std::span<const uint32_t> recent_tokens,
                                         float softcap);

// Computes greedy argmax and optional softmax max probability from raw FP32 logits
// (no softcap, no penalties). Rejects non-finite logits.
struct DraftGreedyPick26B {
    uint32_t token = 0;
    float max_prob = 1.0f;
};
DraftGreedyPick26B mtp_pick_draft_greedy_26b(std::span<const float> raw_logits,
                                             bool compute_max_prob);

// Samples one token ID from a normalized SparseDist26B using `u` in [0, 1).
uint32_t mtp_sample_sparse_26b(const SparseDist26B& dist, float u) noexcept;

// Samples from the exact lossless residual distribution norm(max(0, p - q)).
// Falls back to sampling from `p` if numerical cancellation yields zero residual mass.
uint32_t mtp_sample_residual_26b(const SparseDist26B& target_p,
                                 const SparseDist26B& draft_q,
                                 float u) noexcept;

// Outcome of verifying K drafted tokens against (K + 1) target logit rows.
struct VerifyDecision26B {
    std::vector<uint32_t> emitted; // 1 .. K + 1 verified output tokens [e_0 .. e_{m-1}].
    uint32_t accepted_drafts = 0;  // Number of drafted tokens accepted (0 .. K).
    uint32_t h_row_index = 0;      // Index into h_verify[0..K] for next pending_h (== emitted.size() - 1).
    bool stopped_eos = false;      // True iff emitted.back() satisfies is_stop.
};

// Runs exact lossless greedy or stochastic rejection-sampling verification on
// contiguous target raw logits [B, vocab] where B == verify_tokens.size() == draft_count + 1.
// - verify_tokens = [input_token, d_0, ..., d_{K-1}].
// - In greedy mode, draft_dists may be empty.
// - In stochastic mode, draft_dists.size() must equal K (draft_dists[i] is q_i for d_i).
// - Applies incremental repeat/presence/frequency penalties at each position i = 0..K
//   over [initial_recent_tokens..., verify_tokens[0..i]], matching target-only step().
VerifyDecision26B mtp_verify_logits_cpu_26b(std::span<const float> target_raw_logits,
                                            uint32_t vocab,
                                            std::span<const uint32_t> verify_tokens,
                                            std::span<const SparseDist26B> draft_dists,
                                            const SamplingOptions& sampling,
                                            std::span<const uint32_t> initial_recent_tokens,
                                            const std::function<bool(uint32_t)>& is_stop,
                                            uint64_t& rng_state,
                                            float target_softcap = kMtp26B_TargetSoftcap);

// Outcome of verifying a speculative tree (1..8 nodes) against target logit rows.
struct TreeVerifyDecision26B {
    std::vector<uint32_t> emitted;          // 1 .. max_remaining verified output tokens [e_0 .. e_{m-1}].
    std::vector<uint32_t> accepted_nodes;   // Strictly increasing tree node indices kept in KV (starts with 0).
    std::vector<uint32_t> committed_tokens; // Tokens corresponding to accepted_nodes (for penalty history).
    uint32_t accepted_drafts = 0;           // Number of drafted tree nodes accepted.
    uint32_t h_row_index = 0;               // Tree node index into h_verify[0..B-1] for next pending_h.
    bool stopped_eos = false;               // True iff emitted.back() satisfies is_stop.
};

// Pure CPU greedy (with optional repeat/presence/frequency penalties) speculative tree verification.
// `tree_parent[0]` must be -1; for i >= 1, `0 <= tree_parent[i] < i`.
TreeVerifyDecision26B mtp_verify_tree_greedy_cpu_26b(std::span<const float> target_raw_logits,
                                                     uint32_t vocab,
                                                     std::span<const uint32_t> tree_tokens,
                                                     std::span<const int32_t> tree_parent,
                                                     const SamplingOptions& sampling,
                                                     std::span<const uint32_t> initial_recent_tokens,
                                                     const std::function<bool(uint32_t)>& is_stop,
                                                     uint32_t max_remaining,
                                                     float target_softcap = kMtp26B_TargetSoftcap);

// ============================================================================
// Gemma 4 26B-A4B Dedicated MTP Assistant Engine
// ============================================================================

class MtpAssistant26B final : public IMtpAssistant26B {
public:
    MtpAssistant26B(Gemma4_26B_MtpHost& host,
                    const GgufReader& mtp_gguf,
                    const MtpOptions& opts = default_mtp_options_26b());
    ~MtpAssistant26B() override;

    MtpAssistant26B(const MtpAssistant26B&) = delete;
    MtpAssistant26B& operator=(const MtpAssistant26B&) = delete;

    const MtpOptions& options() const noexcept override;
    MtpStats stats() const noexcept override;
    void reset_stats() noexcept override;
    void on_session_reset(uint32_t session) noexcept override;

    std::vector<uint32_t> step_burst(uint32_t session,
                                     uint32_t input_token,
                                     uint32_t max_remaining,
                                     const SamplingOptions& sampling) override;

    std::vector<uint32_t> speculative_step(uint32_t session,
                                           uint32_t input_token,
                                           uint32_t max_remaining) override;

    // Direct 1-step Q-only MTP forward pass (exposed for testing & latency microbenchmarking):
    //   - Embeds `tok_in` using target 26B's token_embd * sqrt(2816), concatenates with d_h_in[2816]
    //   - Runs 4 Q-only blocks at fixed `pos0` reading target layer 28 (SWA) & 29 (Global dual K/V)
    //     with exclusive_kv_end = pos0 (NO KV writes)
    //   - Writes post-projected hidden state to d_h_out[2816] (device pointer, may alias d_h_in)
    //   - Optionally copies raw [262144] draft logits (no softcap) to host buffer h_logits_out
    //   - Returns greedy argmax token ID of draft logits (throws on non-finite logits).
    uint32_t draft_one_step(uint32_t session,
                            uint32_t tok_in,
                            uint32_t pos0,
                            const float* d_h_in,
                            float* d_h_out,
                            std::span<float> h_logits_out = {});

    uint64_t weight_bytes() const noexcept;
    uint64_t scratch_bytes() const noexcept;
    uint64_t graph_capture_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Factory implemented in src/models/gemma4_26b/gemma4_26b_mtp.cpp.
std::unique_ptr<IMtpAssistant26B> make_mtp_assistant_26b(
    Gemma4_26B_MtpHost& host,
    const GgufReader& mtp_gguf,
    const MtpOptions& opts = default_mtp_options_26b());

} // namespace g4
