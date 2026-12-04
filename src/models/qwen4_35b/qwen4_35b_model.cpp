#include "g4/models/qwen4_35b.hpp"
#include "g4/decode_control.hpp"
#include "g4/fast_misc.hpp"
#include "g4/quant/quant_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace g4 {
namespace {

constexpr uint32_t kTrunkLayers = 40;
constexpr uint32_t kRecurrentLayers = 30;
constexpr uint32_t kFullAttnLayers = 10;
constexpr uint32_t kH = 2048;
constexpr uint32_t kHcCount = 4;
constexpr uint32_t kHcDim = kH * kHcCount; // 8192
constexpr uint32_t kHcLowRank = 256;
constexpr uint32_t kQH = 16;
constexpr uint32_t kKvH = 2;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kIdxHeadCount = 4;
constexpr uint32_t kIdxKeyDim = 128;
constexpr uint32_t kIdxTopK = 2048;
constexpr uint32_t kCompressRatio = 4;
constexpr uint32_t kRopeDim = 64;
constexpr double kRopeBase = 10000000.0;
constexpr double kRmsEps = 1e-6;
constexpr uint32_t kExperts = 256;
constexpr uint32_t kExpertsUsed = 8;
constexpr uint32_t kExpertFfn = 512;
constexpr uint32_t kSharedExpertFfn = 512;
constexpr uint32_t kSsmConvKernel = 4;
constexpr uint32_t kSsmStateSize = 128;
constexpr uint32_t kSsmGroupCount = 16;
constexpr uint32_t kSsmTimeStepRank = 32;
constexpr uint32_t kSsmInnerSize = 4096;
constexpr uint32_t kSsmConvChannels = 8192; // q(2048) + k(2048) + v(4096)
constexpr uint32_t kFullAttnInterval = 4;
constexpr uint32_t kPleLayer = 1;
constexpr uint32_t kPleNgramSize = 3;
constexpr uint32_t kPleHeadsPerNgram = 8;
constexpr uint32_t kPleConvKernel = 4;
constexpr uint32_t kPleDim = 128;
constexpr uint32_t kVocab = 248320;
constexpr uint32_t kMaxContext = 1048576;
constexpr uint32_t kMaxSessions = 4;
constexpr uint32_t kMaxPenaltyTokens = 512;

inline bool is_full_attn_layer(uint32_t l) noexcept {
    return (l % kFullAttnInterval) == (kFullAttnInterval - 1u);
}

inline uint64_t plus64(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        throw std::overflow_error("Qwen4-35B model memory sum overflow");
    }
    return a + b;
}

inline uint64_t times64(uint64_t a, uint64_t b) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error("Qwen4-35B model memory product overflow");
    }
    return a * b;
}

inline uint64_t aligned256(uint64_t n) {
    return times64(plus64(n, 255ull) / 256ull, 256ull);
}

void require_uint(const GgufReader& r, const char* key, uint64_t expected) {
    if (r.get_uint(key) != expected) {
        throw std::runtime_error(std::string("unsupported Qwen4-35B metadata: ") + key);
    }
}

void validate_sampling_options_qwen4(const SamplingOptions& s) {
    if (!std::isfinite(s.repeat_penalty) || s.repeat_penalty <= 0.f)
        throw std::invalid_argument("repeat_penalty must be finite and > 0");
    if (!std::isfinite(s.presence_penalty) || s.presence_penalty < -2.f || s.presence_penalty > 2.f)
        throw std::invalid_argument("presence_penalty must be in [-2, 2]");
    if (!std::isfinite(s.frequency_penalty) || s.frequency_penalty < -2.f || s.frequency_penalty > 2.f)
        throw std::invalid_argument("frequency_penalty must be in [-2, 2]");
    if (!s.greedy) {
        if (!std::isfinite(s.temperature) || s.temperature < 0.f)
            throw std::invalid_argument("temperature must be finite and >= 0");
        if (s.top_k < 1 || s.top_k > 128)
            throw std::invalid_argument("top_k must be 1..128");
        if (!std::isfinite(s.top_p) || s.top_p <= 0.f || s.top_p > 1.f)
            throw std::invalid_argument("top_p must be in (0, 1]");
        if (!std::isfinite(s.min_p) || s.min_p < 0.f || s.min_p > 1.f)
            throw std::invalid_argument("min_p must be in [0, 1]");
    }
}

// Parses "blk.<layer>.<tail>" returning true iff it is a block tensor.
bool parse_block_tensor(std::string_view name, uint32_t& layer_out, std::string_view& tail_out) {
    if (!name.starts_with("blk.")) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) return false;
    uint64_t l = 0;
    for (size_t i = 4; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        l = l * 10u + uint64_t(name[i] - '0');
        if (l > 10000u) return false;
    }
    layer_out = static_cast<uint32_t>(l);
    tail_out = name.substr(dot + 1);
    return true;
}

bool is_routed_expert_tail(std::string_view tail) noexcept {
    return tail == "ffn_gate_exps.weight" ||
           tail == "ffn_up_exps.weight" ||
           tail == "ffn_down_exps.weight";
}

// O(1) per-session recurrent GDN + Layer-1 PLE conv state bytes:
//   - GDN recurrent S: 30 * (32 * 128 * 128 * 4 B) = 62,914,560 B (60.000 MiB)
//   - GDN conv1d state: 30 * (3 * 8192 * 4 B)      =  2,949,120 B ( 2.8125 MiB)
//   - L1 PLE dilated conv1d (9 * 8192 * 4 B)       =    294,912 B ( 0.28125 MiB)
//   Total = 66,158,592 B = 63.09375 MiB/session (~63.1 MiB/session).
uint64_t recurrent_and_ple_state_bytes_per_session() {
    const uint64_t gdn_s_layer = aligned256(
        times64(times64(uint64_t(kSsmTimeStepRank), uint64_t(kSsmStateSize) * uint64_t(kSsmStateSize)), 4ull));
    const uint64_t gdn_conv_layer = aligned256(
        times64(times64(uint64_t(kSsmConvKernel - 1u), uint64_t(kSsmConvChannels)), 4ull));
    const uint64_t gdn_total = times64(uint64_t(kRecurrentLayers), plus64(gdn_s_layer, gdn_conv_layer));
    const uint64_t ple_history = uint64_t(kPleConvKernel - 1u) * uint64_t(kPleNgramSize); // 3 * 3 = 9
    const uint64_t ple_conv = aligned256(times64(times64(ple_history, uint64_t(kHcDim)), 4ull));
    return plus64(gdn_total, ple_conv);
}

// Per-page (64 tokens) full-attention KV + compact QSA indexer bytes across all 10 full-attn layers:
//   - Full-attn K (2 * 256): 10 * 64 * kv_token_bytes(k_fmt, 2, 256) (FP16: 10 KiB/tok)
//   - Full-attn V (2 * 256): 10 * 64 * kv_token_bytes(v_fmt, 2, 256) (FP16: 10 KiB/tok)
//   - QSA Indexer raw K (128 FP16 = 256 B/tok/layer):    10 * 64 * 256 B (2.500 KiB/tok)
//   - QSA Indexer pooled K (1 per 4 tok = 64 B/tok/layer): 10 * 16 * 256 B (0.625 KiB/tok)
//   FP16 total = 23.125 KiB/tok = 1,515,520 B per 64-token page (exact multiple of 256 B).
uint64_t full_attn_and_indexer_bytes_per_page(const ModelOptions& o) {
    const uint64_t g_k_page = times64(uint64_t(kKvPageTokens), kv_token_bytes(o.effective_kv_k_format(), kKvH, kHeadDim));
    const uint64_t g_v_page = times64(uint64_t(kKvPageTokens), kv_token_bytes(o.effective_kv_v_format(), kKvH, kHeadDim));
    const uint64_t idx_raw_page = times64(uint64_t(kKvPageTokens), uint64_t(kIdxKeyDim) * 2ull);
    const uint64_t idx_pool_page = times64(uint64_t(kKvPageTokens / kCompressRatio), uint64_t(kIdxKeyDim) * 2ull);
    const uint64_t per_layer_page = plus64(plus64(aligned256(g_k_page), aligned256(g_v_page)),
                                           plus64(aligned256(idx_raw_page), aligned256(idx_pool_page)));
    return times64(uint64_t(kFullAttnLayers), per_layer_page);
}

uint64_t sampling_workspace_bytes_qwen4() {
    const uint64_t configs = aligned256(uint64_t(kMaxSessions) * sizeof(gpu::SampleConfig));
    const uint64_t token_array = aligned256(uint64_t(kMaxSessions) * kMaxPenaltyTokens * sizeof(uint32_t));
    const uint64_t lengths = aligned256(uint64_t(kMaxSessions) * sizeof(uint32_t));
    const uint64_t penalty = aligned256(uint64_t(kMaxSessions) * sizeof(float));
    return plus64(plus64(configs, times64(2ull, token_array)),
                  plus64(lengths, times64(3ull, penalty)));
}

uint64_t decode_workspace_bytes_qwen4(const ModelOptions& o) {
    const uint64_t B = o.sessions;
    auto f32_buf = [&](uint64_t cols) { return aligned256(times64(times64(B, cols), 4ull)); };
    uint64_t bytes = 0;
    // HC streams [B, 8192], normed [B, 8192], mixed/out [B, 2048] x 2, HC lo/inject [B, 260]
    bytes = plus64(bytes, f32_buf(kHcDim));
    bytes = plus64(bytes, f32_buf(kHcDim));
    bytes = plus64(bytes, f32_buf(kH));
    bytes = plus64(bytes, f32_buf(kH));
    bytes = plus64(bytes, f32_buf(kHcLowRank + kHcCount));
    // GDN qkv_gate [B, 12288] / QSA Q+gate [B, 8192], K/V [B, 512] x 2, attn/ssm out [B, 4096]
    bytes = plus64(bytes, f32_buf(12288ull));
    bytes = plus64(bytes, f32_buf(4096ull));
    bytes = plus64(bytes, f32_buf(1024ull));
    // MoE router [B, 256], top-k ids/weights [B, 8] x 2, expert hidden [B, 8 * 512], shared [B, 512] x 2
    bytes = plus64(bytes, f32_buf(kExperts));
    bytes = plus64(bytes, f32_buf(uint64_t(kExpertsUsed) * kExpertFfn));
    bytes = plus64(bytes, f32_buf(uint64_t(kSharedExpertFfn) * 2ull));
    // Output logits [B, 248320] + QSA indexer scores [B, ceil(context / 4)] + top-k scratch
    bytes = plus64(bytes, f32_buf(kVocab));
    const uint64_t max_blocks = (uint64_t(o.context) + kCompressRatio - 1ull) / kCompressRatio;
    bytes = plus64(bytes, f32_buf(max_blocks));
    // Attention split-K partial workspace [B, 16, splits, 258] FP32
    const uint64_t splits = uint64_t(std::max(o.global_attention_splits, 32));
    bytes = plus64(bytes, aligned256(times64(times64(B * uint64_t(kQH), splits), (uint64_t(kHeadDim) + 2ull) * 4ull)));
    return bytes;
}

uint64_t prefill_workspace_bytes_qwen4(const ModelOptions& o) {
    if (o.prefill_backend == PrefillBackend::sequential) return 0ull;
    const uint64_t T = std::min(o.prefill_chunk, o.context);
    auto f32_buf = [&](uint64_t cols) { return aligned256(times64(times64(T, cols), 4ull)); };
    uint64_t bytes = quant::QuantBlas::workspace_bytes; // 64 MiB (48 MiB FP16 tile + 16 MiB hipBLASLt)
    // Chunked prefill activations (HC streams, projections, GDN/QSA, MoE top-8)
    bytes = plus64(bytes, f32_buf(kHcDim));
    bytes = plus64(bytes, f32_buf(kHcDim));
    bytes = plus64(bytes, f32_buf(12288ull));
    bytes = plus64(bytes, f32_buf(4096ull));
    bytes = plus64(bytes, f32_buf(uint64_t(kExpertsUsed) * kExpertFfn));
    bytes = plus64(bytes, f32_buf(uint64_t(kExpertsUsed) * kH));
    return bytes;
}

} // namespace

ModelInspection inspect_qwen4_35b(const GgufReader& r, const ModelOptions& o) {
    if (!o.context || o.context > kMaxContext || !o.sessions || o.sessions > kMaxSessions) {
        throw std::invalid_argument("context must be 1..1048576 and sessions 1..4");
    }
    if (o.vision_max_tokens > 0) {
        throw std::invalid_argument("vision_max_tokens is not supported on Qwen4-35B-A3B (text-only)");
    }
    if (o.prefill_backend == PrefillBackend::ggml) {
        throw std::invalid_argument("ggml prefill is not supported on Qwen4-35B-A3B");
    }
    if (o.prefill_backend != PrefillBackend::sequential &&
        o.prefill_backend != PrefillBackend::rocblas &&
        o.prefill_backend != PrefillBackend::wmma) {
        throw std::invalid_argument("unsupported prefill backend");
    }
    if (!o.prefill_chunk ||
        o.prefill_chunk > (o.prefill_backend == PrefillBackend::wmma ? 1024u : 128u)) {
        throw std::invalid_argument("prefill chunk exceeds the supported backend range");
    }
    if (o.prefill_passes < 1 || o.prefill_passes > 3) {
        throw std::invalid_argument("prefill passes must be 1..3");
    }
    if (o.context != 200000 && o.diagnostic_name.empty()) {
        throw std::invalid_argument("context override requires a named diagnostic");
    }
    if (o.offload_experts_per_layer > kExperts) {
        throw std::invalid_argument("offload_experts_per_layer must be in 0..256");
    }
    const auto kv_k_fmt = o.effective_kv_k_format();
    const auto kv_v_fmt = o.effective_kv_v_format();
    auto valid_kv = [](KvFormat f) {
        return f == KvFormat::f16 || f == KvFormat::f32 || f == KvFormat::q8_0 || f == KvFormat::q4_0;
    };
    if (!valid_kv(kv_k_fmt) || !valid_kv(kv_v_fmt)) {
        throw std::invalid_argument("unsupported KV format");
    }
    validate_sampling_options_qwen4(o.sampling);
    if ((kv_k_fmt == KvFormat::f32 || kv_v_fmt == KvFormat::f32) && o.diagnostic_name.empty()) {
        throw std::invalid_argument("FP32 KV requires a named diagnostic");
    }
    if (o.local_attention_splits < 2 || o.local_attention_splits > 128 ||
        o.global_attention_splits < 2 || o.global_attention_splits > 128) {
        throw std::invalid_argument("attention splits must be 2..128");
    }

    // Strict Qwen4-35B-A3B GGUF metadata validation.
    if (r.get_string("general.architecture") != "qwen4exp") {
        throw std::runtime_error("unsupported architecture for Qwen4-35B-A3B");
    }
    const auto total_blocks = r.get_uint("qwen4exp.block_count");
    const uint64_t nextn_layers = r.get_uint("qwen4exp.nextn_predict_layers").value_or(0u);
    if (!total_blocks || nextn_layers > 1u || *total_blocks < kTrunkLayers ||
        (*total_blocks - nextn_layers) != kTrunkLayers) {
        throw std::runtime_error("unsupported Qwen4-35B block_count / nextn_predict_layers");
    }
    const auto ctx_len = r.get_uint("qwen4exp.context_length");
    if (!ctx_len || *ctx_len < o.context || *ctx_len > kMaxContext) {
        throw std::runtime_error("unsupported Qwen4-35B metadata: qwen4exp.context_length");
    }
    for (auto [k, v] : std::initializer_list<std::pair<const char*, uint64_t>>{
             {"qwen4exp.embedding_length", kH},
             {"qwen4exp.attention.head_count", kQH},
             {"qwen4exp.attention.head_count_kv", kKvH},
             {"qwen4exp.attention.key_length", kHeadDim},
             {"qwen4exp.attention.value_length", kHeadDim},
             {"qwen4exp.rope.dimension_count", kRopeDim},
             {"qwen4exp.expert_count", kExperts},
             {"qwen4exp.expert_used_count", kExpertsUsed},
             {"qwen4exp.expert_feed_forward_length", kExpertFfn},
             {"qwen4exp.expert_shared_feed_forward_length", kSharedExpertFfn},
             {"qwen4exp.ssm.conv_kernel", kSsmConvKernel},
             {"qwen4exp.ssm.state_size", kSsmStateSize},
             {"qwen4exp.ssm.group_count", kSsmGroupCount},
             {"qwen4exp.ssm.time_step_rank", kSsmTimeStepRank},
             {"qwen4exp.ssm.inner_size", kSsmInnerSize},
             {"qwen4exp.full_attention_interval", kFullAttnInterval},
             {"qwen4exp.hyper_connection.count", kHcCount},
             {"qwen4exp.hyper_connection.low_rank", kHcLowRank},
             {"qwen4exp.attention.indexer.head_count", kIdxHeadCount},
             {"qwen4exp.attention.indexer.key_length", kIdxKeyDim},
             {"qwen4exp.attention.indexer.top_k", kIdxTopK},
             {"qwen4exp.embedding_length_per_layer_input", kPleDim},
             {"qwen4exp.ple.ngram_size", kPleNgramSize},
             {"qwen4exp.ple.heads_per_ngram", kPleHeadsPerNgram},
             {"qwen4exp.ple.conv_kernel", kPleConvKernel}}) {
        require_uint(r, k, v);
    }
    for (auto [k, v] : std::initializer_list<std::pair<const char*, double>>{
             {"qwen4exp.rope.freq_base", kRopeBase},
             {"qwen4exp.attention.layer_norm_rms_epsilon", kRmsEps}}) {
        const auto x = r.get_float(k);
        if (!x || !std::isfinite(*x) || std::abs(*x - v) > std::abs(v) * 1e-5) {
            throw std::runtime_error(std::string("unsupported Qwen4-35B metadata: ") + k);
        }
    }
    for (const auto& [key, entry] : r.metadata()) {
        if (key.starts_with("clip.") || key.starts_with("draft.")) {
            throw std::runtime_error("unsupported embedded image/drafting metadata in Qwen4-35B checkpoint");
        }
        (void)entry;
    }

    // Validate recurrent layer pattern (30 GDN + 10 QSA across trunk L0..L39).
    {
        const auto it = r.metadata().find("qwen4exp.attention.recurrent_layers");
        if (it == r.metadata().end()) {
            throw std::runtime_error("missing qwen4exp.attention.recurrent_layers");
        }
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr || arr->values.size() != *total_blocks) {
            throw std::runtime_error("invalid qwen4exp.attention.recurrent_layers length");
        }
        for (uint32_t i = 0; i < kTrunkLayers; ++i) {
            const bool expected_recurrent = !is_full_attn_layer(i);
            const bool ok = std::visit(
                [&](auto x) {
                    using T = decltype(x);
                    if constexpr (std::is_arithmetic_v<T>) {
                        return (double(x) != 0.0) == expected_recurrent;
                    } else {
                        return false;
                    }
                },
                arr->values[i]);
            if (!ok) {
                throw std::runtime_error("unsupported Qwen4-35B recurrent_layers pattern");
            }
        }
    }
    // Validate QSA compression ratios (4 on full-attn trunk layers, 0 on recurrent layers).
    {
        const auto it = r.metadata().find("qwen4exp.attention.compress_ratios");
        if (it == r.metadata().end()) {
            throw std::runtime_error("missing qwen4exp.attention.compress_ratios");
        }
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr || arr->values.size() != *total_blocks) {
            throw std::runtime_error("invalid qwen4exp.attention.compress_ratios length");
        }
        for (uint32_t i = 0; i < kTrunkLayers; ++i) {
            const uint64_t expected_ratio = is_full_attn_layer(i) ? kCompressRatio : 0u;
            const bool ok = std::visit(
                [&](auto x) {
                    using T = decltype(x);
                    if constexpr (std::is_arithmetic_v<T>) {
                        return double(x) == double(expected_ratio);
                    } else {
                        return false;
                    }
                },
                arr->values[i]);
            if (!ok) {
                throw std::runtime_error("unsupported Qwen4-35B compress_ratios pattern");
            }
        }
    }
    // Validate PLE layer placement ([1]).
    {
        const auto it = r.metadata().find("qwen4exp.ple.layers");
        if (it == r.metadata().end()) {
            throw std::runtime_error("missing qwen4exp.ple.layers");
        }
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr || arr->values.size() != 1u) {
            throw std::runtime_error("unsupported qwen4exp.ple.layers (expected [1])");
        }
        const bool ok = std::visit(
            [](auto x) {
                using T = decltype(x);
                if constexpr (std::is_arithmetic_v<T>) {
                    return double(x) == double(kPleLayer);
                } else {
                    return false;
                }
            },
            arr->values[0]);
        if (!ok) {
            throw std::runtime_error("unsupported qwen4exp.ple.layers (expected [1])");
        }
    }

    // Build expected core tensor manifest (5 non-layer VRAM tensors + 40 trunk layers).
    // Mixed Unsloth UD quant dtypes are allowed on matrix weights as long as ggml_type_layout()
    // supports them and packed byte_size matches dimensions.
    std::map<std::string, std::vector<uint64_t>> expected_core;
    auto add = [&](std::string n, std::initializer_list<uint64_t> dims) {
        expected_core.emplace(std::move(n), std::vector<uint64_t>(dims));
    };
    add("token_embd.weight", {kH, kVocab});
    add("output_hc_norm.weight", {kHcDim});
    add("output_hc_down.weight", {kHcDim, kHcLowRank});
    add("output_hc_up.weight", {kHcLowRank, kHcDim});
    add("output.weight", {kH, kVocab});

    for (uint32_t i = 0; i < kTrunkLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        // Hyper-Connections (6 tensors)
        add(p + "hc_attn_norm.weight", {kHcDim});
        add(p + "hc_attn_down_inject.weight", {kHcDim, kHcLowRank + kHcCount});
        add(p + "hc_attn_up.weight", {kHcLowRank, kHcDim});
        add(p + "hc_ffn_norm.weight", {kHcDim});
        add(p + "hc_ffn_down_inject.weight", {kHcDim, kHcLowRank + kHcCount});
        add(p + "hc_ffn_up.weight", {kHcLowRank, kHcDim});

        if (is_full_attn_layer(i)) {
            // Full Attention QSA + Gated GQA (10 tensors)
            add(p + "attn_q.weight", {kH, uint64_t(kQH) * 2ull * kHeadDim});
            add(p + "attn_k.weight", {kH, uint64_t(kKvH) * kHeadDim});
            add(p + "attn_v.weight", {kH, uint64_t(kKvH) * kHeadDim});
            add(p + "attn_output.weight", {uint64_t(kQH) * kHeadDim, kH});
            add(p + "attn_q_norm.weight", {kHeadDim});
            add(p + "attn_k_norm.weight", {kHeadDim});
            add(p + "indexer.q_proj.weight", {kH, uint64_t(kIdxHeadCount) * kIdxKeyDim});
            add(p + "indexer.k_proj.weight", {kH, kIdxKeyDim});
            add(p + "indexer.q_norm.weight", {kIdxKeyDim});
            add(p + "indexer.k_norm.weight", {kIdxKeyDim});
        } else {
            // Recurrent Gated DeltaNet (7 tensors)
            add(p + "attn_qkv_gate.weight", {kH, 12288ull});
            add(p + "ssm_beta_alpha.weight", {kH, uint64_t(kSsmTimeStepRank) * 2ull});
            add(p + "ssm_conv1d.weight", {kSsmConvKernel, kSsmConvChannels});
            add(p + "ssm_a", {kSsmTimeStepRank});
            add(p + "ssm_dt.bias", {kSsmTimeStepRank});
            add(p + "ssm_norm.weight", {kSsmStateSize});
            add(p + "ssm_out.weight", {kSsmInnerSize, kH});
        }

        if (i == kPleLayer) {
            // Layer-1 PLE projections / norms / conv (6 tensors)
            add(p + "ple_key.weight", {kH, kHcDim});
            add(p + "ple_value.weight", {kH, kH});
            add(p + "ple_norm_key.weight", {kHcDim});
            add(p + "ple_norm_query.weight", {kHcDim});
            add(p + "ple_norm_conv.weight", {kHcDim});
            add(p + "ple_conv1d.weight", {kPleConvKernel, kHcDim});
        }

        // MoE + Shared Expert FFN (8 tensors)
        add(p + "ffn_gate_inp.weight", {kH, kExperts});
        add(p + "ffn_gate_exps.weight", {kH, kExpertFfn, kExperts});
        add(p + "ffn_up_exps.weight", {kH, kExpertFfn, kExperts});
        add(p + "ffn_down_exps.weight", {kExpertFfn, kH, kExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kH});
        add(p + "ffn_gate_shexp.weight", {kH, kSharedExpertFfn});
        add(p + "ffn_up_shexp.weight", {kH, kSharedExpertFfn});
        add(p + "ffn_down_shexp.weight", {kSharedExpertFfn, kH});
    }

    ModelInspection out{};
    out.context = o.context;
    out.sessions = o.sessions;
    out.reserve_bytes = o.reserve_bytes;
    out.architecture = "qwen4exp";
    out.size_label = std::string(r.get_string("general.size_label").value_or("35B-A3B"));
    out.block_count = kTrunkLayers;
    out.hidden_dim = kH;
    out.expert_count = kExperts;
    out.vocab_size = kVocab;
    out.keqv_global_kv = false;

    const uint32_t k_off = o.offload_experts_per_layer;
    size_t matched_core = 0;
    bool saw_ple_table = false;

    for (const auto& t : r.tensors()) {
        // Validate GGML type layout & packed payload size on every tensor.
        const TypeLayout layout = ggml_type_layout(t.dtype);
        if (layout.block_elements == 0 || (t.element_count % layout.block_elements) != 0) {
            throw std::runtime_error("invalid Qwen4-35B tensor block alignment: " + std::string(t.name));
        }
        const uint64_t expected_bytes = times64(t.element_count / layout.block_elements, layout.block_bytes);
        if (expected_bytes != t.byte_size) {
            throw std::runtime_error("invalid Qwen4-35B tensor byte size: " + std::string(t.name));
        }

        // Shard 2 PLE N-gram hash table: kept out of VRAM (NVMe streaming / optional --ple-cache-mib).
        if (t.name == "per_layer_token_embd.weight") {
            if (t.dimensions.size() != 2u || t.dimensions[0] != kPleDim || t.dimensions[1] == 0u) {
                throw std::runtime_error("unsupported Qwen4-35B per_layer_token_embd.weight dimensions");
            }
            saw_ple_table = true;
            continue;
        }

        // Optional L40+ MTP block: skipped by default under no-drafting policy.
        uint32_t blk_idx = 0;
        std::string_view blk_tail;
        if (parse_block_tensor(t.name, blk_idx, blk_tail) && blk_idx >= kTrunkLayers) {
            if (blk_idx >= *total_blocks) {
                throw std::runtime_error("unexpected Qwen4-35B block index: " + std::string(t.name));
            }
            continue;
        }

        const auto it = expected_core.find(std::string(t.name));
        if (it == expected_core.end() || it->second != t.dimensions) {
            throw std::runtime_error("unsupported Qwen4-35B tensor layout: " + std::string(t.name));
        }
        ++matched_core;

        if (k_off > 0 && parse_block_tensor(t.name, blk_idx, blk_tail) && is_routed_expert_tail(blk_tail)) {
            const uint64_t per_exp = t.byte_size / kExperts;
            const uint32_t l_res = kExperts - k_off;
            const uint64_t gpu_b = times64(uint64_t(l_res), per_exp);
            const uint64_t host_b = times64(uint64_t(k_off), per_exp);
            if (gpu_b > 0) out.weight_bytes = plus64(out.weight_bytes, aligned256(gpu_b));
            out.offload_host_bytes = plus64(out.offload_host_bytes, host_b);
        } else {
            out.weight_bytes = plus64(out.weight_bytes, aligned256(t.byte_size));
        }
    }

    if (matched_core != expected_core.size()) {
        throw std::runtime_error("missing required Qwen4-35B core tensors: matched " +
                                 std::to_string(matched_core) + " of " +
                                 std::to_string(expected_core.size()));
    }
    if (!saw_ple_table) {
        throw std::runtime_error("missing Qwen4-35B Shard 2 tensor: per_layer_token_embd.weight");
    }

    out.offload_experts_per_layer = k_off;

    // KV + QSA Indexer + O(1) Recurrent GDN + L1 PLE state budget.
    const uint64_t recurrent_ple_total = times64(uint64_t(o.sessions), recurrent_and_ple_state_bytes_per_session());
    if (o.effective_paged_kv()) {
        const uint64_t max_pool_tokens = times64(uint64_t(o.sessions), uint64_t(o.context));
        const uint64_t req_tokens = o.kv_pool_tokens ? uint64_t(o.kv_pool_tokens) : max_pool_tokens;
        if (req_tokens == 0 || req_tokens > max_pool_tokens) {
            throw std::invalid_argument("kv_pool_tokens must be in 1..sessions*context");
        }
        const uint64_t pages = (req_tokens + kKvPageMask) >> kKvPageShift;
        if (pages > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("Qwen4-35B global KV page count overflow");
        }
        out.global_kv_pages = static_cast<uint32_t>(pages);
        const uint64_t global_total = times64(pages, full_attn_and_indexer_bytes_per_page(o));
        const uint64_t pt_bytes = aligned256(times64(
            times64(uint64_t(o.sessions), uint64_t(kv_pages_for_tokens(o.context))), sizeof(int32_t)));
        out.kv_bytes = plus64(plus64(recurrent_ple_total, global_total), pt_bytes);
    } else {
        const uint64_t g_k_layer = aligned256(times64(uint64_t(o.context), kv_token_bytes(kv_k_fmt, kKvH, kHeadDim)));
        const uint64_t g_v_layer = aligned256(times64(uint64_t(o.context), kv_token_bytes(kv_v_fmt, kKvH, kHeadDim)));
        const uint64_t idx_raw_layer = aligned256(times64(uint64_t(o.context), uint64_t(kIdxKeyDim) * 2ull));
        const uint64_t ctx_blocks = (uint64_t(o.context) + kCompressRatio - 1ull) / kCompressRatio;
        const uint64_t idx_pool_layer = aligned256(times64(ctx_blocks, uint64_t(kIdxKeyDim) * 2ull));
        const uint64_t per_sess_global = times64(
            uint64_t(kFullAttnLayers),
            plus64(plus64(g_k_layer, g_v_layer), plus64(idx_raw_layer, idx_pool_layer)));
        out.kv_bytes = plus64(recurrent_ple_total, times64(uint64_t(o.sessions), per_sess_global));
    }

    out.workspace_bytes = plus64(decode_workspace_bytes_qwen4(o), sampling_workspace_bytes_qwen4());
    out.workspace_bytes = plus64(out.workspace_bytes, prefill_workspace_bytes_qwen4(o));
    (void)out.total_bytes();
    return out;
}

uint32_t recommend_paged_kv_pool_tokens_qwen4(const GgufReader& r,
                                              const ModelOptions& o,
                                              uint64_t available_bytes) {
    const uint64_t max_tokens = times64(uint64_t(o.sessions), uint64_t(o.context));
    ModelOptions probe = o;
    probe.paged_kv = true;
    probe.kv_pool_tokens = static_cast<uint32_t>(std::min<uint64_t>(max_tokens, uint64_t(kKvPageTokens)));
    const auto base = inspect_qwen4_35b(r, probe);
    const uint64_t per_page_bytes = full_attn_and_indexer_bytes_per_page(probe);
    const uint64_t fixed_bytes = base.total_bytes() - per_page_bytes;
    if (available_bytes <= fixed_bytes || available_bytes - fixed_bytes < per_page_bytes) {
        throw std::runtime_error("insufficient device memory for even 1 paged Qwen4-35B full-attention KV page");
    }
    const uint64_t max_pages = (max_tokens + kKvPageMask) >> kKvPageShift;
    const uint64_t fit_pages = std::min(max_pages, (available_bytes - fixed_bytes) / per_page_bytes);
    const uint64_t fit_tokens = std::min(max_tokens, times64(fit_pages, uint64_t(kKvPageTokens)));
    return static_cast<uint32_t>(fit_tokens);
}

std::unique_ptr<IModelEngine> make_qwen4_35b_engine(const GgufReader& r, ModelOptions o) {
    (void)r;
    (void)o;
    throw std::runtime_error("Qwen4-35B-A3B GPU engine pending Phase 3B wiring");
}

} // namespace g4
