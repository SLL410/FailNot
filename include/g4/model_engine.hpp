#pragma once

#include "g4/model.hpp"
#include <stdexcept>

namespace g4 {

// Thin internal polymorphic engine interface separating per-model runtimes
// (Gemma 4 26B-A4B MoE vs Gemma 4 31B Dense + MTP) behind the stable Model ABI.
class IModelEngine {
public:
    virtual ~IModelEngine() = default;

    virtual const ModelInspection& inspection() const = 0;
    virtual bool healthy() const noexcept = 0;

    virtual Model::PagedKvStats paged_kv_stats() const = 0;
    virtual Model::ElasticStats elastic_stats() const { return {}; }
    virtual Model::ExpertCacheStats expert_cache_stats() const { return {}; }
    virtual uint32_t rebalance_vmm_cross_layer(uint32_t max_moves = 2) {
        (void)max_moves;
        return 0;
    }
    virtual uint32_t reclaim_elastic_expert_slabs(bool force = false) {
        (void)force;
        return 0;
    }
    virtual std::optional<std::chrono::steady_clock::time_point> elastic_reclaim_deadline() const noexcept {
        return std::nullopt;
    }

    virtual void set_sampling(const SamplingOptions& sampling) = 0;
    virtual void set_session_sampling(uint32_t session, const SamplingOptions& sampling) = 0;
    virtual SamplingOptions session_sampling(uint32_t session) const = 0;

    virtual void reset(uint32_t session) = 0;
    virtual uint32_t local_cache_capacity() const = 0;
    virtual uint32_t multimodal_staging_capacity() const noexcept = 0;
    virtual uint32_t hidden_dim() const noexcept = 0;
    virtual hipStream_t execution_stream() const noexcept = 0;
    virtual uint32_t rebalance_expert_cache() { return 0; }

    virtual bool can_truncate(uint32_t session, uint32_t new_position) const = 0;
    virtual void truncate(uint32_t session, uint32_t new_position,
                          std::span<const uint32_t> retained_prefix_tail = {}) = 0;
    virtual uint32_t position(uint32_t session) const = 0;
    virtual bool is_stop(uint32_t token) const noexcept = 0;

    virtual uint32_t step(uint32_t session, uint32_t token) = 0;
    virtual std::vector<uint32_t> step_burst(uint32_t session, uint32_t token, uint32_t max_remaining) {
        if (max_remaining == 0) return {};
        return {step(session, token)};
    }
    virtual std::vector<uint32_t> step_batch(std::span<const DecodeInput> inputs) = 0;
    virtual std::vector<uint32_t> decode_fixed(uint32_t session, uint32_t input_token, uint32_t steps) = 0;
    virtual std::vector<float> batch_logits() const = 0;

    virtual uint32_t prefill(uint32_t session, std::span<const uint32_t> tokens,
                             std::span<float> raw_logits = {}) = 0;
    virtual uint32_t prefill_with_logits(uint32_t session, std::span<const uint32_t> tokens,
                                         const PrefillLogitSink& sink) = 0;
    virtual uint32_t prefill_multimodal(uint32_t session,
                                        std::span<const uint32_t> tokens,
                                        std::span<const ImageEmbeddingSpan> image_spans,
                                        std::span<float> raw_logits = {}) = 0;
    virtual uint32_t sample_prefill_logits(uint32_t session, std::span<const float> raw_logits) = 0;

    virtual std::vector<GenerationResult> generate_batch(std::span<const GenerationRequest> requests) = 0;
    virtual GenerationResult generate(uint32_t session, std::span<const uint32_t> prompt,
                                      uint32_t max_output) = 0;

    virtual std::vector<float> logits() const = 0;
    virtual std::vector<float> forward_logits(uint32_t session, uint32_t token) = 0;
    virtual std::vector<float> final_hidden() const = 0;

    virtual void attach_mtp(const GgufReader& mtp_gguf, const MtpOptions& opts = {}) {
        (void)mtp_gguf;
        (void)opts;
        throw std::logic_error("MTP assistant is not supported by this model engine");
    }
    virtual bool has_mtp() const noexcept { return false; }
    virtual MtpStats mtp_stats() const { return {}; }

    virtual Model::VisionArenaLease acquire_vision_arena(size_t bytes, hipStream_t stream) {
        (void)stream;
        if (bytes == 0) {
            throw std::invalid_argument("acquire_vision_arena requires bytes > 0");
        }
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && bytes > free_b) {
            throw std::runtime_error(
                "insufficient free VRAM for dynamic vision encoder (need " +
                std::to_string((bytes + (1ull << 20) - 1ull) >> 20) + " MiB, free " +
                std::to_string(free_b >> 20) + " MiB; VMM expert cache borrowing is supported on Qwen4-35B)");
        }
        void* ptr = nullptr;
        const hipError_t err = hipMalloc(&ptr, bytes);
        if (err != hipSuccess || !ptr) {
            throw std::runtime_error(
                std::string("hipMalloc dynamic vision arena failed: ") + hipGetErrorString(err));
        }
        return Model::VisionArenaLease{ptr, bytes, 0u, true};
    }
    virtual void release_vision_arena(Model::VisionArenaLease& lease, hipStream_t stream) noexcept {
        if (!lease.active) return;
        if (stream) (void)hipStreamSynchronize(stream);
        else (void)hipDeviceSynchronize();
        if (lease.device_ptr) (void)hipFree(lease.device_ptr);
        lease = {};
    }
    virtual Model::VisionArenaStats vision_arena_stats() const { return {}; }
};

} // namespace g4
