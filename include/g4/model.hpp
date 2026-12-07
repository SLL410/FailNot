#pragma once
#include "g4/gguf.hpp"
#include "g4/image.hpp"
#include "g4/kv_format.hpp"
#include "g4/parallel.hpp"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace g4 {
// Explicit experimental prefill; sequential remains the release default.
enum class PrefillBackend { sequential, rocblas, wmma, ggml };
using PrefillLogitSink = std::function<void(std::span<const float>)>;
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
struct MtpOptions {
    uint32_t draft_tokens = 6;     // K drafted tokens per verification round (1..7 default; B_verify = K + 1).
    float min_prob = 0.0f;         // Early-stop drafting when max draft probability < min_prob (0 = disabled).
    bool use_graph = true;         // Capture 1-step / K-step MTP draft forward pass into a HIP Graph.
    bool use_tree = false;         // Use batch=2 depth-parallel Top-2 speculative tree drafting (B_verify <= 8).
};
struct MtpStats {
    bool attached = false;
    uint32_t draft_tokens = 0;         // Configured K.
    uint64_t weight_bytes = 0;         // Device weight bytes of attached MTP assistant.
    uint64_t scratch_bytes = 0;        // Device scratch bytes of attached MTP assistant.
    uint64_t rounds = 0;               // Total speculative draft+verify rounds executed.
    uint64_t drafted_tokens = 0;       // Total tokens drafted across all rounds.
    uint64_t accepted_tokens = 0;      // Total drafted tokens accepted by target verifier.
    uint64_t emitted_tokens = 0;       // Total output tokens produced across MTP rounds.
    double acceptance_rate = 0.0;      // accepted_tokens / drafted_tokens (0 when drafted_tokens == 0).
    double avg_tokens_per_round = 0.0; // emitted_tokens / rounds (0 when rounds == 0).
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
    KvTransform kv_transform = KvTransform::none; // Opt-in Hadamard/BMS KV transform (strictly off by default).
    // Optional shared 64-token paged global KV cache across sessions (layers l%6==5).
    // Local 1024-token sliding-window layers remain fixed per-session rings.
    // kv_pool_tokens==0 defaults to sessions*context; >0 implies paged_kv=true.
    bool paged_kv = false;
    uint32_t kv_pool_tokens = 0;
    bool effective_paged_kv() const { return paged_kv || kv_pool_tokens > 0; }
    // Use native single-tensor k_eq_v global KV storage on architectures where global
    // layers share K and V (e.g. Gemma 4 31B Dense: 50% global KV VRAM & BW reduction).
    // Set false (--no-keqv-kv) to store dual K/V buffers for A/B verification.
    bool keqv_global_kv = true;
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
    // Dynamic vision mode (--vision dynamic): contiguous GPU arena bytes required transiently
    // when an image request arrives (0 = resident/disabled). On Qwen4-35B, prepares up to
    // ~1.55 GiB (1588 MiB) of VMM-backed routed expert planes that remain 100% GPU-resident
    // during text decode and are temporarily lent/restored only during image encoding.
    uint64_t vision_dynamic_borrow_bytes = 0;
    // Hybrid CPU-GPU MoE OOM-guard offload:
    // - auto_offload=true: if worst-case static VRAM exceeds available device memory,
    //   automatically offloads the minimum cold experts/layer to host RAM and logs a WARNING.
    //   If worst-case fits in VRAM, stays 100% GPU-resident with 0 overhead.
    // - offload_experts_per_layer (0..expert_count): explicit override (>0 forces offload).
    // - vram_budget_bytes (0 = actual free VRAM): optional cap for headroom or smaller-GPU simulation.
    // - cpu_threads (0 = auto): thread budget for CPU MoE AVX2/AVX-512 workers.
    // - ple_cache_mib (0 = pure NVMe streaming): optional host RAM cache budget in MiB for
    //   sparse Layer-1 PLE N-gram table streaming (configurable via --ple-cache-mib / G4_PLE_CACHE_MIB).
    bool auto_offload = true;
    bool elastic_offload = true; // Use ROCm VMM shared KV<->Expert slabs when auto_offload triggers.
    uint32_t offload_experts_per_layer = 0;
    uint64_t vram_budget_bytes = 0;
    uint32_t cpu_threads = 0;
    uint64_t ple_cache_mib = 0;
    SamplingOptions sampling{};
    // Optional opt-in DFlash 2 speculative draft checkpoint path (Qwen4-35B-A3B only; empty = OFF, zero overhead).
    std::string dflash2_model_path;
    std::string lora_path;
    float lora_scale = 1.0f;
    // Multi-GPU extension seam (default: ParallelMode::single, zero single-GPU overhead).
    ParallelConfig parallel{};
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
    uint32_t offload_experts_per_layer = 0;   // 0 = 100% GPU-resident.
    uint64_t offload_host_bytes = 0;          // Host RAM held by offloaded experts.
    uint64_t offload_dma_workspace_bytes = 0; // Device DMA double-buffer staging bytes.
    bool auto_offload_triggered = false;
    bool elastic_active = false;
    uint32_t elastic_total_slabs = 0;
    uint32_t elastic_expert_slabs = 0;
    uint32_t elastic_initial_evicted_slabs = 0;
    uint32_t elastic_pages_per_slab = 0;
    uint32_t elastic_experts_per_slab = 0;
    uint32_t elastic_initial_kv_pages = 0;
    std::string elastic_host_mirror_mode;
    std::string cpu_isa;
    uint32_t cpu_threads = 0;
    std::string architecture = "gemma4";
    std::string size_label = "26B-A4B";
    uint32_t block_count = 30;
    uint32_t hidden_dim = 2816;
    uint32_t expert_count = 128;
    uint32_t vocab_size = 262144;
    bool keqv_global_kv = false;
    uint64_t mtp_weight_bytes = 0;
    uint64_t mtp_scratch_bytes = 0;
};
struct MtpInspection {
    uint32_t block_count = 0;
    uint32_t hidden_dim = 0;
    uint32_t backbone_hidden_dim = 0;
    uint32_t ffn_dim = 0;
    uint32_t query_heads = 0;
    uint32_t vocab_size = 0;
    uint32_t tensor_count = 0;
    uint64_t weight_bytes = 0;
    uint64_t weight_arena_bytes = 0; // Exact 256B-aligned device weight slab bytes.
    uint64_t scratch_bytes = 0;      // Exact assistant device scratch slab bytes.
    uint64_t kv_bytes = 0; // Always 0: MTP shares target backbone KV layers.
};
// Compile-time / build-time model family support queries.
bool supports_gemma4_26b() noexcept;
bool supports_gemma4_31b() noexcept;
bool supports_qwen4_35b() noexcept;
// Host-only model-agnostic MTP assistant GGUF detection and validation.
// Dispatches to Gemma 4 26B-A4B (backbone_hidden_dim=2816) or 31B Dense (5376).
bool is_mtp_model(const GgufReader&);
MtpInspection inspect_mtp(const GgufReader&);
// Exact worst-case device VRAM to reserve before target Model construction when attaching MTP
// (aligned assistant weights + assistant scratch slab + target verify workspace, SWA backup & logit buffer).
uint64_t estimate_mtp_reserve_bytes(const MtpInspection&, const ModelOptions&);
// Host inspection returns the minimum admitted plan. Model::inspection() includes
// a second prefill lane when the device can hold it in addition to the reserve.
ModelInspection inspect_model(const GgufReader&, const ModelOptions& = {});
// Computes the largest shared paged global KV pool (multiple of 64 tokens, capped
// at sessions*context) that fits within available_bytes including reserve_bytes.
uint32_t recommend_paged_kv_pool_tokens(const GgufReader&, const ModelOptions&, uint64_t available_bytes);
void require_memory(const ModelInspection&, uint64_t available_bytes);
void validate_request(uint32_t context, std::span<const uint32_t> prompt, uint32_t max_output,
                      std::size_t vocab_size = 262144);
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
    uint32_t embedding_dim = 0;               // Width of each embedding row; must equal Model::hidden_dim() (2816 / 2048).
    const float* host_embeddings = nullptr;   // Host FP32 [token_count, embedding_dim] row-major (set exactly one of host/device).
    const float* device_embeddings = nullptr; // Optional device FP32 [token_count, embedding_dim] row-major.
    MediaKind kind = MediaKind::image;        // Media kind (PR #1 supports image; audio/video fail closed).
    uint32_t grid_t = 1;                      // Temporal grid size (1 for still images).
    uint32_t grid_h = 0;                      // Soft-token spatial grid height (ny; required for Qwen4 3D IMRoPE).
    uint32_t grid_w = 0;                      // Soft-token spatial grid width (nx; required for Qwen4 3D IMRoPE).
};
using MediaEmbeddingSpan = ImageEmbeddingSpan;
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
    struct Impl;

public:
    explicit Model(const GgufReader&, ModelOptions = {});
    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    const ModelInspection& inspection() const;
    // May be queried from a health-check thread while the model is executing.
    bool healthy() const noexcept;
    struct PagedKvStats {
        bool enabled = false;
        uint32_t page_tokens = kKvPageTokens;
        uint32_t total_pages = 0;
        uint32_t free_pages = 0;
        std::vector<uint32_t> session_pages;
    };
    PagedKvStats paged_kv_stats() const;
    struct ElasticStats {
        bool active = false;
        bool pre_mirrored = false;
        uint32_t total_slabs = 0;
        uint32_t expert_slabs = 0;
        uint32_t evicted_slabs = 0;
        uint32_t active_offloaded_experts = 0;
        uint32_t mapped_kv_pages = 0;
        uint32_t max_kv_pages = 0;
        uint64_t evictions = 0;
        uint64_t promotions = 0;
        uint64_t cpu_expert_calls = 0;
    };
    ElasticStats elastic_stats() const;
    struct ExpertCacheStats {
        bool active = false;
        uint64_t placement_gen = 0;
        uint64_t total_swaps = 0;
        uint64_t mirror_verified_swaps = 0;
        uint64_t d2h_snapshot_swaps = 0;
        uint64_t online_enqueued = 0;
        uint64_t online_committed = 0;
        uint64_t online_cancelled = 0;
        uint64_t online_skipped_busy = 0;
        uint64_t online_failed_restored = 0;
        uint64_t online_failed_corrupt = 0;
        uint64_t prefill_routed_assignments = 0;
        uint64_t decode_routed_assignments = 0;
        uint64_t decode_gpu_assignments = 0;
        uint64_t decode_cpu_assignments = 0;
        uint64_t prefill_dma_assignments = 0;
        uint64_t decode_token_layers_total = 0;
        uint64_t decode_token_layers_with_cpu = 0;
        uint64_t h2d_bytes_swap = 0;
        uint64_t d2h_bytes_swap = 0;
        uint64_t h2d_bytes_online = 0;
        uint64_t d2d_bytes_online = 0;
        uint64_t vmm_evict_d2h_bytes = 0;
        uint64_t vmm_promote_h2d_bytes = 0;
        uint64_t online_staging_bytes = 0;
        uint64_t pinned_mirror_bytes = 0;
        uint64_t fixed_expert_bytes = 0;
        uint64_t mapped_kv_bytes = 0;
        uint64_t available_handles = 0;
        uint64_t vmm_cross_layer_swaps = 0;
        uint64_t mailbox_wait_us = 0;
        uint64_t online_commit_us = 0;
        uint64_t rebalance_us = 0;
        bool unhealthy = false;
        std::vector<uint32_t> layer_hot_counts;
    };
    ExpertCacheStats expert_cache_stats() const;
    // Bounded cross-layer handle-priced VMM rebalance at a drained boundary.
    // Returns number of cross-layer group moves performed (0 on non-elastic/non-Qwen4 models).
    uint32_t rebalance_vmm_cross_layer(uint32_t max_moves = 2);
    // Reclaims unused tail KV slabs back into GPU-resident expert slabs when safe.
    // Returns the number of slabs promoted back to GPU.
    uint32_t reclaim_elastic_expert_slabs(bool force = false);
    // Earliest time to reclaim an eligible tail slab, including deadlines that already passed.
    std::optional<std::chrono::steady_clock::time_point> elastic_reclaim_deadline() const noexcept;
    void set_sampling(const SamplingOptions& sampling);
    void set_session_sampling(uint32_t session, const SamplingOptions& sampling);
    SamplingOptions session_sampling(uint32_t session) const;
    void reset(uint32_t session);
    // Capacity of each per-session local sliding-window ring buffer (tokens).
    uint32_t local_cache_capacity() const;
    // Preallocated multimodal atomic staging capacity in tokens (0 when direct-only).
    uint32_t multimodal_staging_capacity() const noexcept;
    // Model hidden dimension (embedding width: 2816 for Gemma 4 26B-A4B, 5376 for Gemma 4 31B Dense).
    uint32_t hidden_dim() const noexcept;
    // Attaches a compatible MTP speculative assistant checkpoint (gemma4-assistant
    // for Gemma 4 26B-A4B or Gemma 4 31B Dense). Throws on mismatched/unsupported models.
    void attach_mtp(const GgufReader& mtp_gguf, const MtpOptions& opts = {});
    bool has_mtp() const noexcept;
    MtpStats mtp_stats() const;
    // Transient GPU arena leasing for --vision dynamic (borrows free VRAM first, then
    // temporarily unmaps & restores up to ~1.55 GiB of VMM-backed MoE expert planes on demand).
    struct VisionArenaStats {
        bool vmm_lender_ready = false;
        uint64_t lender_capacity_bytes = 0;
        uint64_t total_leases = 0;
        uint64_t expert_borrow_leases = 0;
        uint64_t last_borrowed_bytes = 0;
        double last_evict_ms = 0.0;
        double last_restore_ms = 0.0;
    };
    struct VisionArenaLease {
        void* device_ptr = nullptr;
        size_t bytes = 0;
        size_t borrowed_expert_bytes = 0;
        bool active = false;
    };
    class ScopedVisionArena {
    public:
        ScopedVisionArena() noexcept = default;
        ScopedVisionArena(Model& model, VisionArenaLease lease, hipStream_t stream) noexcept
            : impl_(model.impl_), lease_(lease), stream_(stream) {}
        ~ScopedVisionArena() noexcept { reset(); }
        ScopedVisionArena(ScopedVisionArena&& o) noexcept
            : impl_(std::move(o.impl_)), lease_(std::exchange(o.lease_, {})),
              stream_(std::exchange(o.stream_, nullptr)) {}
        ScopedVisionArena& operator=(ScopedVisionArena&& o) noexcept {
            if (this != &o) {
                reset();
                impl_ = std::move(o.impl_);
                lease_ = std::exchange(o.lease_, {});
                stream_ = std::exchange(o.stream_, nullptr);
            }
            return *this;
        }
        ScopedVisionArena(const ScopedVisionArena&) = delete;
        ScopedVisionArena& operator=(const ScopedVisionArena&) = delete;

        void* device_ptr() const noexcept { return lease_.device_ptr; }
        size_t bytes() const noexcept { return lease_.bytes; }
        size_t borrowed_expert_bytes() const noexcept { return lease_.borrowed_expert_bytes; }
        bool active() const noexcept { return lease_.active && lease_.device_ptr != nullptr; }
        void reset() noexcept;

    private:
        std::shared_ptr<Impl> impl_;
        VisionArenaLease lease_{};
        hipStream_t stream_ = nullptr;
    };
    ScopedVisionArena acquire_vision_arena(size_t bytes, hipStream_t stream = nullptr);
    void release_vision_arena(VisionArenaLease& lease, hipStream_t stream = nullptr) noexcept;
    VisionArenaStats vision_arena_stats() const;
    // Primary HIP execution stream used by prefill/decode (for zero-copy device handoff).
    hipStream_t execution_stream() const noexcept;
    // Safe quiescent-point expert cache rebalance: synchronizes all streams and promotes
    // the highest-hit experts into resident GPU slots. No-op when 100% GPU-resident.
    // Returns the number of expert swaps performed.
    uint32_t rebalance_expert_cache();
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
    // Single-session burst decode: consumes `token` and returns 1..max_remaining verified
    // output tokens in one speculative round (or 1 token when MTP is detached/max_remaining==1).
    // Stops immediately after any stop token. All returned tokens except the last have entered KV.
    std::vector<uint32_t> step_burst(uint32_t session, uint32_t token, uint32_t max_remaining);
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
    // Diagnostic for a single WMMA text chunk. Emits one raw vocabulary row
    // per input token in order, before softcap and sampling. The row is borrowed
    // for the duration of the callback. A callback failure requires session reset.
    uint32_t prefill_with_logits(uint32_t session, std::span<const uint32_t> tokens,
                                 const PrefillLogitSink& sink);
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
    std::shared_ptr<Impl> impl_;
};
}
