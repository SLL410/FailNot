#pragma once

#include "g4/gguf.hpp"
#include "g4/kv_format.hpp"
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace g4 {

// Fast architecture detector for Qwen4-35B-A3B MoE checkpoints
// (general.architecture == "qwen4exp"). Pure CPU; no HIP headers required.
inline bool is_qwen4_35b(const GgufReader& r) {
    return r.get_string("general.architecture") == "qwen4exp";
}

// Pure-CPU mirror of PrefillBackend for HIP-free inspection targets (g4_core / g4_inspect).
enum class Qwen4PrefillBackend : int {
    sequential = 0,
    rocblas = 1,
    wmma = 2,
    ggml = 3,
};

struct Qwen4SamplingOptions {
    bool greedy = true;
    float temperature = 0.3f;
    int top_k = 64;
    float top_p = 0.95f;
    float min_p = 0.05f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

struct Qwen4InspectOptions {
    uint32_t context = 200000;
    uint32_t sessions = 4;
    uint64_t reserve_bytes = 256ull << 20;
    std::string diagnostic_name;
    KvFormat kv_format = KvFormat::f16;
    std::optional<KvFormat> kv_k_format;
    std::optional<KvFormat> kv_v_format;
    KvFormat effective_kv_k_format() const noexcept { return kv_k_format.value_or(kv_format); }
    KvFormat effective_kv_v_format() const noexcept { return kv_v_format.value_or(kv_format); }
    KvTransform kv_transform = KvTransform::none;
    bool paged_kv = false;
    uint32_t kv_pool_tokens = 0;
    bool effective_paged_kv() const noexcept { return paged_kv || kv_pool_tokens > 0; }
    Qwen4PrefillBackend prefill_backend = Qwen4PrefillBackend::sequential;
    uint32_t prefill_chunk = 128;
    int prefill_passes = 3;
    int local_attention_splits = 16;
    int global_attention_splits = 32;
    uint32_t vision_max_tokens = 0;
    uint32_t offload_experts_per_layer = 0;
    Qwen4SamplingOptions sampling{};
    std::string lora_path;
    float lora_scale = 1.0f;
};

struct Qwen4Inspection {
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint32_t context = 0;
    uint32_t sessions = 0;
    uint32_t global_kv_pages = 0;
    uint32_t offload_experts_per_layer = 0;
    uint64_t offload_host_bytes = 0;
    std::string architecture = "qwen4exp";
    std::string size_label = "35B-A3B";
    uint32_t block_count = 40;
    uint32_t hidden_dim = 2048;
    uint32_t expert_count = 256;
    uint32_t vocab_size = 248320;
    bool keqv_global_kv = false;

    uint64_t total_bytes() const {
        auto sum = [](uint64_t a, uint64_t b) -> uint64_t {
            if (b > std::numeric_limits<uint64_t>::max() - a) {
                throw std::overflow_error("model memory sum overflow");
            }
            return a + b;
        };
        return sum(sum(weight_bytes, kv_bytes), sum(workspace_bytes, reserve_bytes));
    }
};

// Pure-CPU geometry & sizing constants mirrored from Qwen4-35B GPU headers
// (static_assert-verified in qwen4_35b_model.cpp when HIP is enabled).
namespace qwen4_inspect {

constexpr uint32_t kTrunkLayers         = 40;
constexpr uint32_t kRecurrentLayers     = 30;
constexpr uint32_t kFullAttnLayers      = 10;
constexpr uint32_t kH                   = 2048;
constexpr uint32_t kHcCount             = 4;
constexpr uint32_t kHcDim               = kH * kHcCount; // 8192
constexpr uint32_t kHcLowRank           = 256;
constexpr uint32_t kQH                  = 16;
constexpr uint32_t kKvH                 = 2;
constexpr uint32_t kHeadDim             = 256;
constexpr uint32_t kIdxHeadCount        = 4;
constexpr uint32_t kIdxKeyDim           = 128;
constexpr uint32_t kIdxTopK             = 2048;
constexpr uint32_t kCompressRatio       = 4;
constexpr uint32_t kIdxTopKBlocks       = kIdxTopK / kCompressRatio; // 512
constexpr uint32_t kIdxTailMaxTokens    = kCompressRatio - 1;        // 3
constexpr uint32_t kBlocksPerKvPage     = kKvPageTokens / kCompressRatio; // 16
constexpr uint32_t kRopeDim             = 64;
constexpr double   kRopeBase            = 10000000.0;
constexpr double   kRmsEps              = 1e-6;
constexpr uint32_t kExperts             = 256;
constexpr uint32_t kExpertsUsed         = 8;
constexpr uint32_t kExpertFfn           = 512;
constexpr uint32_t kSharedExpertFfn     = 512;
constexpr uint32_t kSsmConvKernel       = 4;
constexpr uint32_t kSsmStateSize        = 128;
constexpr uint32_t kSsmGroupCount       = 16;
constexpr uint32_t kSsmTimeStepRank     = 32;
constexpr uint32_t kSsmInnerSize        = 4096;
constexpr uint32_t kSsmConvChannels     = 8192;
constexpr uint32_t kFullAttnInterval    = 4;
constexpr uint32_t kPleLayer            = 1;
constexpr uint32_t kPleNgramSize        = 3;
constexpr uint32_t kPleHeadsPerNgram    = 8;
constexpr uint32_t kPleConvKernel       = 4;
constexpr uint32_t kPleDim              = 128;
constexpr uint32_t kVocab               = 248320;
constexpr uint32_t kMaxContext          = 1048576;
constexpr uint32_t kMaxSessions         = 4;
constexpr uint32_t kMaxPenaltyTokens    = 512;
constexpr int      kQsaMaxDecodeSplits  = 32;
constexpr int      kQsaVerifySplits     = 32;
constexpr int      kHcPartialRmsSqSlots = 64;
constexpr size_t   kSampleConfigBytes   = 32; // sizeof(g4::gpu::SampleConfig)
constexpr size_t   kFastMiscPartialBytes = sizeof(float) + sizeof(int32_t) + sizeof(int); // 12
constexpr size_t   kQuantBlasWorkspaceBytes = (48ull << 20) + (16ull << 20); // 64 MiB
constexpr int      kOutputLoraRows      = 32; // kDFlash2MaxBatchTokens

constexpr size_t qsa_align_up(size_t n, size_t align = 256) noexcept {
    return (n + align - 1) & ~(align - 1);
}

constexpr size_t qsa_kv_page_bytes(KvFormat fmt) noexcept {
    return size_t(kKvPageTokens) * kv_token_bytes(fmt, kKvH, kHeadDim);
}

constexpr size_t qsa_bms_stage_bytes() noexcept {
    return 2u * qsa_kv_page_bytes(KvFormat::f32);
}

constexpr size_t qsa_idx_pooled_page_bytes() noexcept {
    return size_t(kBlocksPerKvPage) * size_t(kIdxKeyDim) * sizeof(uint16_t);
}

constexpr size_t qsa_idx_tail_bytes() noexcept {
    return size_t(kIdxTailMaxTokens) * size_t(kIdxKeyDim) * sizeof(float);
}

constexpr size_t kv_bms_page_meta_mu_bytes(uint32_t max_physical_pages) noexcept {
    return size_t(max_physical_pages) * size_t(kKvH) * size_t(kHeadDim) * sizeof(uint16_t);
}

constexpr size_t kv_bms_page_meta_sealed_bytes(uint32_t max_physical_pages) noexcept {
    return size_t(max_physical_pages) * size_t(kKvH) * sizeof(uint8_t);
}

constexpr size_t qsa_decode_attn_workspace_bytes(int max_splits) noexcept {
    const int s = (max_splits < 4) ? 4 : (max_splits > kQsaMaxDecodeSplits ? kQsaMaxDecodeSplits : max_splits);
    return qsa_align_up(size_t(kQH) * size_t(s) * size_t(kHeadDim + 2u) * sizeof(float));
}

constexpr size_t qsa_radix_scratch_bytes() noexcept {
    return qsa_align_up(2048u * sizeof(uint32_t) + 128u * sizeof(uint32_t) + 64u * sizeof(uint32_t));
}

constexpr size_t qsa_prep_scratch_bytes() noexcept {
    return qsa_align_up(size_t(kQH) * sizeof(uint32_t)) +
           qsa_align_up((size_t(kQH) * size_t(kHeadDim) * 2u +
                         size_t(kIdxHeadCount) * size_t(kIdxKeyDim)) * sizeof(float));
}

constexpr size_t qsa_decode_workspace_bytes(uint32_t max_blocks, int max_splits) noexcept {
    const size_t scores_bytes   = qsa_align_up(size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(kIdxTopKBlocks) * sizeof(int32_t));
    const size_t count_bytes    = qsa_align_up(sizeof(uint32_t));
    const size_t radix_bytes    = qsa_radix_scratch_bytes();
    const size_t attn_bytes     = qsa_decode_attn_workspace_bytes(max_splits);
    const size_t prep_bytes     = qsa_prep_scratch_bytes();
    return scores_bytes + selected_bytes + count_bytes + radix_bytes + attn_bytes + prep_bytes;
}

constexpr size_t qsa_prefill_workspace_bytes(int max_tokens, uint32_t max_blocks) noexcept {
    if (max_tokens <= 0) return 0;
    const size_t scores_bytes   = qsa_align_up(size_t(max_tokens) * size_t(max_blocks) * sizeof(float));
    const size_t selected_bytes = qsa_align_up(size_t(max_tokens) * size_t(kIdxTopKBlocks) * sizeof(int32_t));
    const size_t counts_bytes   = qsa_align_up(size_t(max_tokens) * sizeof(uint32_t));
    return scores_bytes + selected_bytes + counts_bytes;
}

constexpr size_t qsa_verify_workspace_bytes(int max_tokens, uint32_t max_blocks) noexcept {
    if (max_tokens <= 0) return 0;
    const size_t base_bytes = qsa_prefill_workspace_bytes(max_tokens, max_blocks);
    const size_t part_o_bytes = qsa_align_up(
        size_t(max_tokens) * size_t(kQH) * size_t(kQsaVerifySplits) * size_t(kHeadDim) * sizeof(float));
    const size_t part_ml_bytes = qsa_align_up(
        size_t(max_tokens) * size_t(kQH) * size_t(kQsaVerifySplits) * 2u * sizeof(float));
    return base_bytes + part_o_bytes + part_ml_bytes;
}

constexpr size_t qsa_batch_decode_workspace_bytes(int max_seqs, uint32_t max_blocks) noexcept {
    if (max_seqs <= 0) return 0;
    const size_t q_bytes     = qsa_align_up(size_t(max_seqs) * size_t(kQH) * size_t(kHeadDim) * sizeof(float));
    const size_t gate_bytes  = qsa_align_up(size_t(max_seqs) * size_t(kQH) * size_t(kHeadDim) * sizeof(float));
    const size_t idx_q_bytes = qsa_align_up(size_t(max_seqs) * size_t(kIdxHeadCount) * size_t(kIdxKeyDim) * sizeof(float));
    return q_bytes + gate_bytes + idx_q_bytes + qsa_verify_workspace_bytes(max_seqs, max_blocks);
}

constexpr size_t moe_prefill_f16_scale_count(int total_assignments, int d_ff) noexcept {
    return (total_assignments > 0 && d_ff > 0)
        ? static_cast<size_t>(total_assignments) * static_cast<size_t>((d_ff + 63) / 64)
        : 0u;
}

constexpr size_t fast_argmax_workspace_bytes(int vocab, int batch) noexcept {
    return static_cast<size_t>((vocab + 2048 - 1) / 2048) * static_cast<size_t>(batch) * kFastMiscPartialBytes;
}

constexpr size_t fast_sample_workspace_bytes(int /*vocab*/, int batch) noexcept {
    return static_cast<size_t>(256) * static_cast<size_t>(4) * static_cast<size_t>(batch) * kFastMiscPartialBytes;
}

} // namespace qwen4_inspect

// Host-only, pure-CPU GGUF validation and exact VRAM inspection for Qwen4-35B-A3B MoE.
// Excludes Shard 2 PLE N-gram table (per_layer_token_embd.weight) and optional L40 MTP
// drafting block from core VRAM weights; budgets compact QSA indexer, full-attention KV,
// O(1) recurrent GDN + Layer-1 PLE conv state, decode/prefill workspaces, and optional LoRA.
// Zero HIP/GPU dependencies; compiles cleanly into g4_core even with G4_ENABLE_HIP=OFF.
Qwen4Inspection inspect_qwen4_35b_cpu(const GgufReader& r,
                                      const Qwen4InspectOptions& o = {});

} // namespace g4
