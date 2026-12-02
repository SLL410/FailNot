#pragma once
#include "g4/gguf.hpp"
#include "g4/kv_format.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace g4 {
// Explicit experimental prefill; sequential remains the release default.
enum class PrefillBackend { sequential, rocblas, wmma, ggml };
struct SamplingOptions {
    bool greedy = true; // C++ API default stays greedy; CLI defaults to non-greedy with --greedy opt-in.
    float temperature = 0.3f;
    int top_k = 64;
    float top_p = 0.95f;
    float min_p = 0.05f;
    uint64_t seed = 42;
    float repeat_penalty = 1.0f;    // >1.0 penalizes repeated tokens in the recent window.
    float presence_penalty = 0.0f;  // OpenAI presence_penalty in [-2.0, 2.0].
    float frequency_penalty = 0.0f; // OpenAI frequency_penalty in [-2.0, 2.0].
    uint32_t repeat_last_n = 64;    // Recent token window for penalties (capped at 512 unique tokens on device).
    bool is_greedy() const noexcept { return greedy || temperature <= 0.f || top_k == 1; }
    bool has_penalties() const noexcept {
        return repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f;
    }
};
struct ModelOptions {
    uint32_t context = 200000;
    uint32_t sessions = 4;
    uint64_t reserve_bytes = 256ull << 20;
    std::string diagnostic_name;
    std::string dump_dir;
    KvFormat kv_format = KvFormat::f16;
    std::optional<KvFormat> kv_k_format; // Optional independent Key KV format; defaults to kv_format.
    std::optional<KvFormat> kv_v_format; // Optional independent Value KV format; defaults to kv_format.
    KvFormat effective_kv_k_format() const { return kv_k_format.value_or(kv_format); }
    KvFormat effective_kv_v_format() const { return kv_v_format.value_or(kv_format); }
    // Optional shared 64-token paged global KV cache across sessions (layers l%6==5).
    // Local 1024-token sliding-window layers remain fixed per-session rings.
    // kv_pool_tokens==0 defaults to sessions*context; >0 implies paged_kv=true.
    bool paged_kv = false;
    uint32_t kv_pool_tokens = 0;
    bool effective_paged_kv() const { return paged_kv || kv_pool_tokens > 0; }
    PrefillBackend prefill_backend = PrefillBackend::sequential;
    uint32_t prefill_chunk = 128; // rocBLAS <=128; WMMA <=1024; GGML <=1024 (opt-in).
    int prefill_passes = 3;
    bool decode_graph = false;
    bool fast_attention = false;
    bool tiled_prefill_attention = false;
    bool parallel_ffn = false;
    bool fused_ffn_dag = false;
    bool repack_global_output = false;
    int decode_rows_per_wave = 1;
    int local_attention_splits = 16;
    int global_attention_splits = 32;
    // Maximum soft tokens per image (e.g. 70/140/280/560/1120). Zero disables
    // image spans. Preallocates shared staging when the cap exceeds the direct
    // prefill limit, without expanding the per-session local KV rings.
    uint32_t vision_max_tokens = 0;
    SamplingOptions sampling{};
};
struct ModelInspection {
    // Explicit device buffers only: configured BLAS workspace is included;
    // driver/rocBLAS handle internals are unmeasured and consume reserve headroom.
    // second_lane_bytes reports optional prefill workspace that can use memory
    // remaining after KV sizing. It contributes to total_bytes() once allocated.
    uint64_t weight_bytes = 0, kv_bytes = 0, workspace_bytes = 0, reserve_bytes = 0;
    uint64_t second_lane_bytes = 0;
    uint64_t total_bytes() const;
    uint32_t context = 0, sessions = 0;
    uint32_t global_kv_pages = 0; // Nonzero when paged_kv is enabled (64 tokens/page).
};
// Host inspection returns the minimum admitted plan. Model::inspection() includes
// a second prefill lane when the device can hold it in addition to the reserve.
ModelInspection inspect_model(const GgufReader&, const ModelOptions& = {});
// Computes the largest shared paged global KV pool (multiple of 64 tokens, capped
// at sessions*context) that fits within available_bytes including reserve_bytes.
uint32_t recommend_paged_kv_pool_tokens(const GgufReader&, const ModelOptions&, uint64_t available_bytes);
void require_memory(const ModelInspection&, uint64_t available_bytes);
void validate_request(uint32_t context, std::span<const uint32_t> prompt, uint32_t max_output);
struct DecodeInput {
    uint32_t session, token;
};
// Projected vision soft-token embeddings for one contiguous image span inside
// tokens passed to Model::prefill_multimodal(). Positions [token_offset,
// token_offset + token_count) bypass Q4 embed_tokens lookup and sqrt(2816)
// scaling, and enable Gemma 4 local-layer bidirectional intra-image attention.
// Boundary tokens (<|image>, <image|>) remain regular causal text tokens.
struct ImageEmbeddingSpan {
    uint32_t token_offset = 0;                // Start index in `tokens` span.
    uint32_t token_count = 0;                 // Number of soft image tokens (> 0).
    uint32_t embedding_dim = 0;               // Width of each embedding row; must equal Model::hidden_dim() (2816).
    const float* host_embeddings = nullptr;   // Host FP32 [token_count, embedding_dim] row-major (set exactly one of host/device).
    const float* device_embeddings = nullptr; // Optional device FP32 [token_count, embedding_dim] row-major.
};
struct GenerationRequest {
    uint32_t session;
    std::span<const uint32_t> prompt;
    uint32_t max_output;
};
struct GenerationResult {
    std::vector<uint32_t> tokens;
    double prefill_seconds = 0, decode_seconds = 0;
    bool stopped_eos = false;
};
// One shared execution workspace: calls must be serialized across sessions.
// All Q4_0/F32 weights stay packed on device; KV defaults to FP16 with native local rings; FP32 requires a named diagnostic.
class Model {
public:
    explicit Model(const GgufReader&, ModelOptions = {});
    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    const ModelInspection& inspection() const;
    struct PagedKvStats {
        bool enabled = false;
        uint32_t page_tokens = kKvPageTokens;
        uint32_t total_pages = 0;
        uint32_t free_pages = 0;
        std::vector<uint32_t> session_pages;
    };
    PagedKvStats paged_kv_stats() const;
    void set_sampling(const SamplingOptions& sampling);
    void set_session_sampling(uint32_t session, const SamplingOptions& sampling);
    SamplingOptions session_sampling(uint32_t session) const;
    void reset(uint32_t session);
    // Capacity of each per-session local sliding-window ring buffer (tokens).
    uint32_t local_cache_capacity() const;
    // Preallocated multimodal atomic staging capacity in tokens (0 when direct-only).
    uint32_t multimodal_staging_capacity() const noexcept;
    // Model hidden dimension (embedding width, 2816 for Gemma 4 26B-A4B).
    uint32_t hidden_dim() const noexcept;
    // Primary HIP execution stream used by prefill/decode (for zero-copy device handoff).
    hipStream_t execution_stream() const noexcept;
    // Returns true iff `position` does not fall strictly inside any [start, end)
    // image span. Used by can_truncate() and prefix-cache callers.
    static bool is_valid_image_boundary(
        uint32_t position,
        std::span<const std::pair<uint32_t, uint32_t>> image_spans) noexcept;
    // Returns true iff truncating session back to new_position preserves every
    // local sliding-window KV entry required to continue cleanly from new_position
    // and does not split any committed image span.
    bool can_truncate(uint32_t session, uint32_t new_position) const;
    // Rewinds a healthy session to new_position (<= position(session)), releasing
    // excess paged global KV pages beyond kv_pages_for_tokens(new_position).
    // Passing retained_prefix_tail (the tokens ending at new_position) keeps penalty
    // history exact when truncating below the rolling recent-token buffer.
    void truncate(uint32_t session, uint32_t new_position,
                  std::span<const uint32_t> retained_prefix_tail = {});
    // Number of successfully consumed tokens, excluding an unconsumed successor.
    uint32_t position(uint32_t session) const;
    bool is_stop(uint32_t token) const noexcept;
    // Appends exactly one target-model token and returns its greedy successor.
    uint32_t step(uint32_t session, uint32_t token);
    // Consumes one token per distinct session in input order (1..configured sessions).
    // Mixed positions are supported. Preflight rejection changes no state; GPU
    // failure invalidates every participating session until reset. Positions commit
    // together after one completion/readback (diagnostic dumps read back separately).
    std::vector<uint32_t> step_batch(std::span<const DecodeInput> inputs);
    // Explicit fixed-length diagnostic: GPU autoregression, EOS suppressed,
    // one readback after all steps. This does not measure streamed token latency.
    std::vector<uint32_t> decode_fixed(uint32_t session,uint32_t input_token,uint32_t steps);
    // Raw [last batch size, vocabulary] logits in the last input order. Valid only
    // after a completed batch, until another execution or any session reset.
    std::vector<float> batch_logits() const;
    // Appends a nonempty prompt using the explicit prefill backend. rocBLAS uses
    // exact Q4-to-FP32 weights and FP32 SGEMM; accumulation order can differ.
    // Chunks contain at most prefill_chunk rows. Runs the LM head only on
    // its last token, then completes once and returns that token's successor.
    // Debug layer dumps still read back per layer; intermediate logits are absent.
    // Validation failures leave the session intact. Execution failures do not
    // advance position and require reset before reusing possibly overwritten KV.
    // A nonempty raw_logits buffer must have one entry per vocabulary token.
    // It receives the final logits before softcap and sampling penalties.
    uint32_t prefill(uint32_t session, std::span<const uint32_t> tokens,
                     std::span<float> raw_logits = {});
    // Appends a nonempty prompt containing zero or more projected image spans.
    // Each image must fit within vision_max_tokens.
    // When image_spans is empty, delegates directly to prefill() (zero overhead,
    // bit-identical to text-only). Image spans are never split across prefill
    // chunks; spans > prefill_chunk (e.g. 1120 soft tokens) execute atomically
    // layer-by-layer without local ring overwrite. Committed image spans are
    // tracked for can_truncate() boundary safety.
    uint32_t prefill_multimodal(uint32_t session,
                                std::span<const uint32_t> tokens,
                                std::span<const ImageEmbeddingSpan> image_spans,
                                std::span<float> raw_logits = {});
    // Samples saved prefill logits at the current session position without appending KV.
    // Invalidates the last forward pass diagnostics.
    uint32_t sample_prefill_logits(uint32_t session, std::span<const float> raw_logits);
    // Resets the session; the final returned output token has not yet entered KV.
    // Reset and prefill each requested session, then decode active rows together.
    std::vector<GenerationResult> generate_batch(std::span<const GenerationRequest> requests);
    GenerationResult generate(uint32_t session, std::span<const uint32_t> prompt,
                              uint32_t max_output);
    // Diagnostic readback; logits are raw, before the monotonic final softcap.
    std::vector<float> logits() const;
    std::vector<float> forward_logits(uint32_t session, uint32_t token);
    // Last post-output-norm hidden vector, the tied LM-head input.
    std::vector<float> final_hidden() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
