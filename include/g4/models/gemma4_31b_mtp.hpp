#pragma once

#include "g4/gguf.hpp"
#include "g4/model.hpp"
#include "g4/models/gemma4_31b.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace g4 {

// Compile-time Gemma 4 31B MTP assistant ("gemma4-assistant") geometry.
constexpr uint32_t kMtp31B_Layers = 4;
constexpr uint32_t kMtp31B_Hidden = 1024;
constexpr uint32_t kMtp31B_BackboneHidden = 5376;
constexpr uint32_t kMtp31B_PreProjIn = 2 * kMtp31B_BackboneHidden; // 10752
constexpr uint32_t kMtp31B_Ffn = 8192;
constexpr uint32_t kMtp31B_QueryHeads = 32;
constexpr uint32_t kMtp31B_LocalKvHeads = 16;
constexpr uint32_t kMtp31B_GlobalKvHeads = 4;
constexpr uint32_t kMtp31B_LocalHeadDim = 256;
constexpr uint32_t kMtp31B_GlobalHeadDim = 512;
constexpr uint32_t kMtp31B_Window = 1024;
constexpr uint32_t kMtp31B_Vocab = 262144;
constexpr float kMtp31B_RmsEps = 1e-6f;
constexpr float kMtp31B_TargetSoftcap = 30.0f;
constexpr uint32_t kMtp31B_MaxDraftK = 15;

// Host-only GGUF inspection summary for Gemma 4 31B MTP assistant checkpoints.
struct MtpInspection31B {
    uint32_t block_count = 0;
    uint32_t hidden_dim = 0;
    uint32_t backbone_hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t query_heads = 0;
    uint32_t vocab_size = 0;
    uint32_t tensor_count = 0;
    uint64_t weight_bytes = 0;
    uint64_t weight_arena_bytes = 0; // Exact 256B-aligned device weight slab bytes.
    uint64_t scratch_bytes = 0;      // Exact device scratch slab bytes for MtpAssistant31B.
    uint64_t kv_bytes = 0; // Always 0: MTP shares target layer 58 & 59 KV.
};

// Fast detector for Gemma 4 31B MTP assistant GGUF checkpoints.
bool is_gemma4_31b_mtp(const GgufReader& r);

// Validates all metadata keys and all 49 tensors of a Gemma 4 31B MTP GGUF.
// Throws std::invalid_argument / std::runtime_error on any mismatch.
MtpInspection31B inspect_gemma4_31b_mtp(const GgufReader& r);

// ============================================================================
// Pure Lossless Speculative Sampling & Verification Primitives (CPU/Unit-Testable)
// ============================================================================

// Sparse categorical probability distribution over at most 128 top candidates,
// matching the exact top_k / min_p / top_p / temperature semantics of fast_misc.hip.
struct SparseDist31B {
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
float mtp_next_uniform(uint64_t& rng_state) noexcept;

// Builds the exact sparse sampling distribution from raw FP32 logits [0..vocab-1].
// - Rejects any non-finite logit (throws std::runtime_error).
// - Applies softcap * tanhf(x / softcap) when softcap > 0.0f (0.0f for MTP draft logits,
//   30.0f for target 31B logits).
// - Applies exact repeat/presence/frequency penalties over recent_tokens (when enabled).
// - For greedy sampling, returns a 1-entry point mass at argmax (with earliest-ID tie-break).
SparseDist31B mtp_build_distribution(std::span<const float> raw_logits,
                                     const SamplingOptions& sampling,
                                     std::span<const uint32_t> recent_tokens,
                                     float softcap);

// Computes greedy argmax and optional softmax max probability from raw FP32 logits
// (no softcap, no penalties). Rejects non-finite logits.
struct DraftGreedyPick31B {
    uint32_t token = 0;
    float max_prob = 1.0f;
};
DraftGreedyPick31B mtp_pick_draft_greedy(std::span<const float> raw_logits,
                                         bool compute_max_prob);

// Samples one token ID from a normalized SparseDist31B using `u` in [0, 1).
uint32_t mtp_sample_sparse(const SparseDist31B& dist, float u) noexcept;

// Samples from the exact lossless residual distribution norm(max(0, p - q)).
// Falls back to sampling from `p` if numerical cancellation yields zero residual mass.
uint32_t mtp_sample_residual(const SparseDist31B& target_p,
                             const SparseDist31B& draft_q,
                             float u) noexcept;

// Outcome of verifying K drafted tokens against (K + 1) target logit rows.
struct VerifyDecision31B {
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
VerifyDecision31B mtp_verify_logits_cpu(std::span<const float> target_raw_logits,
                                        uint32_t vocab,
                                        std::span<const uint32_t> verify_tokens,
                                        std::span<const SparseDist31B> draft_dists,
                                        const SamplingOptions& sampling,
                                        std::span<const uint32_t> initial_recent_tokens,
                                        const std::function<bool(uint32_t)>& is_stop,
                                        uint64_t& rng_state,
                                        float target_softcap = kMtp31B_TargetSoftcap);

// Outcome of verifying a speculative tree (1..8 nodes) against target logit rows.
struct TreeVerifyDecision31B {
    std::vector<uint32_t> emitted;         // 1 .. max_remaining verified output tokens [e_0 .. e_{m-1}].
    std::vector<uint32_t> accepted_nodes;  // Strictly increasing tree node indices kept in KV (starts with 0, size == emitted.size()).
    std::vector<uint32_t> committed_tokens;// Tokens corresponding to accepted_nodes (for recent_tokens penalty history).
    uint32_t accepted_drafts = 0;          // Number of drafted tree nodes accepted.
    uint32_t h_row_index = 0;              // Tree node index into h_verify[0..B-1] for next pending_h.
    bool stopped_eos = false;              // True iff emitted.back() satisfies is_stop.
};

// Pure CPU greedy (with optional repeat/presence/frequency penalties) speculative tree verification.
// `tree_parent[0]` must be -1; for i >= 1, `0 <= tree_parent[i] < i`.
TreeVerifyDecision31B mtp_verify_tree_greedy_cpu(std::span<const float> target_raw_logits,
                                                 uint32_t vocab,
                                                 std::span<const uint32_t> tree_tokens,
                                                 std::span<const int32_t> tree_parent,
                                                 const SamplingOptions& sampling,
                                                 std::span<const uint32_t> initial_recent_tokens,
                                                 const std::function<bool(uint32_t)>& is_stop,
                                                 uint32_t max_remaining,
                                                 float target_softcap = kMtp31B_TargetSoftcap);

// ============================================================================
// Gemma 4 31B Dedicated MTP Assistant Engine
// ============================================================================

class MtpAssistant31B final : public IMtpAssistant31B {
public:
    MtpAssistant31B(Gemma4_31B_MtpHost& host,
                    const GgufReader& mtp_gguf,
                    const MtpOptions& opts = {});
    ~MtpAssistant31B() override;

    MtpAssistant31B(const MtpAssistant31B&) = delete;
    MtpAssistant31B& operator=(const MtpAssistant31B&) = delete;

    const MtpOptions& options() const noexcept override;
    MtpStats stats() const noexcept override;
    void reset_stats() noexcept override;
    void on_session_reset(uint32_t session) noexcept override;

    std::vector<uint32_t> speculative_step(uint32_t session,
                                           uint32_t input_token,
                                           uint32_t max_remaining) override;

    // Direct 1-step Q-only MTP forward pass (exposed for testing & latency microbenchmarking):
    //   - Embeds `tok_in` using target 31B's token_embd * sqrt(5376), concatenates with d_h_in[5376]
    //   - Runs 4 Q-only blocks at fixed `pos0` reading target layer 58 (SWA) & 59 (Global k_eq_v)
    //     with exclusive_kv_end = pos0 (NO KV writes)
    //   - Writes post-projected hidden state to d_h_out[5376] (device pointer, may alias d_h_in)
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

} // namespace g4
