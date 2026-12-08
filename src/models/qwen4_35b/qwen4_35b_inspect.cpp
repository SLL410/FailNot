#include "g4/models/qwen4_35b_inspect.hpp"
#include "g4/lora.hpp"
#include "g4/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace g4 {
namespace {

using namespace qwen4_inspect;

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

bool resolve_need_f16_qwen4() {
    const char* v = std::getenv("G4_QWEN4_ACT_MODE");
    if (!v || !*v) return true;
    if (std::strcmp(v, "f16") == 0 || std::strcmp(v, "f16_fdot2") == 0) {
        return true;
    }
    if (std::strcmp(v, "fp32") == 0 || std::strcmp(v, "fp32_ref") == 0) {
        return false;
    }
    throw std::invalid_argument(std::string("unsupported G4_QWEN4_ACT_MODE: ") + v +
                                " (expected f16 or fp32)");
}

void require_uint(const GgufReader& r, const char* key, uint64_t expected) {
    if (r.get_uint(key) != expected) {
        throw std::runtime_error(std::string("unsupported Qwen4-35B metadata: ") + key);
    }
}

void validate_sampling_options(const Qwen4SamplingOptions& s) {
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

uint64_t recurrent_and_ple_state_bytes_per_session() {
    const uint64_t gdn_s_layer = aligned256(
        times64(times64(uint64_t(kSsmTimeStepRank), uint64_t(kSsmStateSize) * uint64_t(kSsmStateSize)), sizeof(float)));
    const uint64_t gdn_conv_layer = aligned256(
        times64(times64(uint64_t(kSsmConvKernel - 1u), uint64_t(kSsmConvChannels)), 4ull));
    const uint64_t gdn_total = times64(uint64_t(kRecurrentLayers), plus64(gdn_s_layer, gdn_conv_layer));
    const uint64_t ple_history = uint64_t(kPleConvKernel - 1u) * uint64_t(kPleNgramSize); // 3 * 3 = 9
    const uint64_t ple_conv = aligned256(times64(times64(ple_history, uint64_t(kHcDim)), 4ull));
    const uint64_t qsa_tail = times64(uint64_t(kFullAttnLayers), aligned256(qsa_idx_tail_bytes()));
    return plus64(plus64(gdn_total, ple_conv), qsa_tail);
}

uint64_t paged_kv_pages_for_options(const Qwen4InspectOptions& o) {
    const uint64_t S = uint64_t(o.sessions);
    const uint64_t per_sess_pages = uint64_t(kv_pages_for_tokens(o.context));
    const uint64_t max_pages = times64(S, per_sess_pages);
    const uint64_t max_pool_tokens = times64(S, uint64_t(o.context));
    if (o.kv_pool_tokens == 0u) {
        return max_pages;
    }
    const uint64_t req_tokens = uint64_t(o.kv_pool_tokens);
    if (req_tokens > max_pool_tokens) {
        throw std::invalid_argument("kv_pool_tokens must be in 1..sessions*context");
    }
    const uint64_t base_pages = (req_tokens + kKvPageMask) >> kKvPageShift;
    const uint64_t active_sessions = std::min<uint64_t>(S, req_tokens);
    const uint64_t frag_slack = (active_sessions > 0u) ? (active_sessions - 1u) : 0u;
    return std::min<uint64_t>(max_pages, plus64(base_pages, frag_slack));
}

uint64_t decode_arena_total_bytes(const Qwen4InspectOptions& o, bool need_f16) {
    const uint64_t B = kMaxSessions;
    const uint32_t max_blocks = (o.context + kCompressRatio - 1u) / kCompressRatio;
    const int qsa_decode_splits = std::min<int>(o.global_attention_splits, kQsaMaxDecodeSplits);
    const size_t qsa_decode_ws_bytes = qsa_decode_workspace_bytes(max_blocks, qsa_decode_splits);
    const size_t qsa_batch_decode_ws_bytes = qsa_batch_decode_workspace_bytes(static_cast<int>(B), max_blocks);
    const size_t sample_ws_bytes = std::max<size_t>(
        std::max(fast_argmax_workspace_bytes(int(kVocab), int(B)),
                 fast_sample_workspace_bytes(int(kVocab), int(B))),
        static_cast<size_t>(B) * 192u * (sizeof(float) + sizeof(int32_t)));

    uint64_t off = 0;
    auto take = [&](uint64_t n) { off = plus64(off, aligned256(n)); };
    auto f32_b = [&](uint64_t cols) { take(times64(times64(B, cols), sizeof(float))); };

    take(B * sizeof(uint32_t));                                           // o_tokens
    take(B * sizeof(uint32_t));                                           // o_positions
    take(B * sizeof(uint32_t));                                           // o_sess_ids
    take(B * sizeof(int32_t));                                            // o_next
    take(B * sizeof(int32_t));                                            // o_zero_ids
    f32_b(kH);                                                            // o_embed
    f32_b(kHcDim);                                                        // o_res_hc
    f32_b(kHcDim);                                                        // o_hc_xn
    if (need_f16) take(B * kHcDim * sizeof(uint16_t));                    // o_hc_xn_f16
    f32_b(kHcCount);                                                      // o_hc_inv_rms
    f32_b(kHcLowRank + kHcCount);                                         // o_hc_lo_inject
    f32_b(kHcLowRank);                                                    // o_hc_lo_silu
    f32_b(kHcDim);                                                        // o_hc_gate
    f32_b(kHcCount);                                                      // o_hc_inject
    take(4u * sizeof(uint32_t));                                          // o_hc_grid_bar
    take(uint64_t(kHcPartialRmsSqSlots) * kHcCount * sizeof(float));      // o_hc_rms_sq
    if (need_f16) take(kHcDim * sizeof(uint16_t));                        // o_hc_yf16
    f32_b(kH);                                                            // o_mixed
    if (need_f16) take(B * kH * sizeof(uint16_t));                        // o_mixed_f16
    f32_b(kH);                                                            // o_block_out
    f32_b(kH);                                                            // o_ple_emb
    f32_b(kHcDim);                                                        // o_ple_key
    f32_b(kH);                                                            // o_ple_val
    f32_b(kHcDim);                                                        // o_ple_gated
    f32_b(kHcDim);                                                        // o_ple_normed
    f32_b(12288u);                                                        // o_qkvz
    f32_b(64u);                                                           // o_ba
    f32_b(2048u);                                                         // o_gdn_q
    f32_b(2048u);                                                         // o_gdn_k
    f32_b(4096u);                                                         // o_gdn_v
    f32_b(32u);                                                           // o_gdn_beta
    f32_b(32u);                                                           // o_gdn_gate
    f32_b(4096u);                                                         // o_gdn_o
    f32_b(4096u);                                                         // o_gdn_out
    f32_b(32u * 8u);                                                      // o_gdn_head_sq
    take(B * 32u * sizeof(uint32_t));                                     // o_gdn_head_done
    take(B * 16u * sizeof(uint32_t));                                     // o_gdn_qk_done
    if (need_f16) take(B * kSsmInnerSize * sizeof(uint16_t));             // o_gdn_out_f16
    f32_b(512u);                                                          // o_qsa_k
    f32_b(512u);                                                          // o_qsa_v
    f32_b(4096u);                                                         // o_qsa_q
    f32_b(4096u);                                                         // o_qsa_gate
    f32_b(512u);                                                          // o_qsa_idx_q_raw
    f32_b(128u);                                                          // o_qsa_idx_k_raw
    f32_b(512u);                                                          // o_qsa_idx_q
    f32_b(4096u);                                                         // o_qsa_attn_out
    if (need_f16) take(B * (kQH * kHeadDim) * sizeof(uint16_t));          // o_attn_out_f16
    take(qsa_decode_ws_bytes);                                            // o_qsa_ws
    take(qsa_batch_decode_ws_bytes);                                      // o_qsa_batch_ws
    f32_b(kExperts);                                                      // o_router_logits
    take(B * sizeof(uint32_t));                                           // o_router_done_cnt
    take(4u * sizeof(uint32_t));                                          // o_rtr_shexp_bar
    const uint64_t Assign = B * uint64_t(kExpertsUsed);
    take(Assign * sizeof(int32_t));                                       // o_top_ids
    f32_b(kExpertsUsed);                                                  // o_top_weights
    take((kExperts + 1u) * sizeof(int32_t));                              // o_expert_offsets
    take(Assign * sizeof(int32_t));                                       // o_sorted_tok
    take(Assign * sizeof(float));                                         // o_sorted_weights
    take(Assign * sizeof(int32_t));                                       // o_slot_to_sorted
    take(kExperts * sizeof(int32_t));                                     // o_active_experts
    take(sizeof(int32_t));                                                // o_num_active
    f32_b(uint64_t(kExpertsUsed) * kExpertFfn);                           // o_moe_hidden
    if (need_f16) take(Assign * kExpertFfn * sizeof(uint16_t));           // o_moe_hidden_f16
    take(Assign * kH * sizeof(float));                                    // o_moe_down_out
    f32_b(1u);                                                            // o_shexp_gate_scalar
    f32_b(kSharedExpertFfn);                                              // o_shexp_hidden
    if (need_f16) take(B * kSharedExpertFfn * sizeof(uint16_t));          // o_shexp_hidden_f16
    f32_b(kSharedExpertFfn);                                              // o_shexp_gate_proj
    f32_b(kSharedExpertFfn);                                              // o_shexp_up_proj
    f32_b(kH);                                                            // o_shexp_down_out
    f32_b(kVocab);                                                        // o_logits
    take(sample_ws_bytes);                                                // o_sample_ws
    take(B * kSampleConfigBytes);                                         // o_sample_cfgs
    take(B * kMaxPenaltyTokens * sizeof(uint32_t));                       // o_pen_ids
    take(B * kMaxPenaltyTokens * sizeof(uint32_t));                       // o_pen_counts
    take(B * sizeof(uint32_t));                                           // o_pen_lens
    take(B * sizeof(float));                                              // o_rep_pen
    take(B * sizeof(float));                                              // o_pres_pen
    take(B * sizeof(float));                                              // o_freq_pen
    return off;
}

uint64_t prefill_arena_total_bytes(const Qwen4InspectOptions& o) {
    if (o.prefill_backend == Qwen4PrefillBackend::sequential) return 0ull;
    const uint32_t pf_cap = std::min(o.prefill_chunk, o.context);
    const uint32_t max_blocks = (o.context + kCompressRatio - 1u) / kCompressRatio;

    uint64_t poff = 0;
    auto ptake = [&](uint64_t n) { poff = plus64(poff, aligned256(n)); };
    auto pf32 = [&](uint64_t cols) { ptake(times64(times64(uint64_t(pf_cap), cols), sizeof(float))); };
    auto pf16 = [&](uint64_t cols) { ptake(times64(times64(uint64_t(pf_cap), cols), sizeof(uint16_t))); };

    ptake(uint64_t(pf_cap) * sizeof(uint32_t));                                            // po_tok
    pf32(kH);                                                                              // po_embed
    pf32(kHcDim);                                                                          // po_res_hc
    pf32(kHcDim);                                                                          // po_hc_xn
    pf32(kHcLowRank + kHcCount);                                                           // po_hc_lo_inject
    pf32(kHcLowRank);                                                                      // po_hc_lo_silu
    pf32(kHcDim);                                                                          // po_hc_gate
    pf32(kHcCount);                                                                        // po_hc_inject
    pf32(kH);                                                                              // po_mixed
    pf16(kH);                                                                              // po_mixed_f16
    ptake(uint64_t(pf_cap) * (kH / 32u) * sizeof(quant::BlockQ8_1));                       // po_mixed_q8
    pf32(kH);                                                                              // po_block_out
    pf32(kH);                                                                              // po_ple_emb
    pf32(12288u);                                                                          // po_qkvz
    pf32(64u);                                                                             // po_ba
    pf32(2048u);                                                                           // po_gdn_q
    pf32(2048u);                                                                           // po_gdn_k
    pf32(4096u);                                                                           // po_gdn_v
    pf32(32u);                                                                             // po_gdn_beta
    pf32(32u);                                                                             // po_gdn_gate
    pf32(4096u);                                                                           // po_gdn_o
    pf32(4096u);                                                                           // po_gdn_out
    pf16(kSsmInnerSize);                                                                   // po_gdn_out_f16
    pf32(kExperts);                                                                        // po_router_logits
    ptake(uint64_t(pf_cap) * kExpertsUsed * sizeof(int32_t));                              // po_top_ids
    pf32(kExpertsUsed);                                                                    // po_top_weights
    ptake(uint64_t(kExperts + 1u) * sizeof(int32_t));                                      // po_expert_offsets
    ptake(uint64_t(pf_cap) * kExpertsUsed * sizeof(int32_t));                              // po_sorted_tok
    pf32(kExpertsUsed);                                                                    // po_sorted_weights
    ptake(uint64_t(pf_cap) * kExpertsUsed * sizeof(int32_t));                              // po_slot_to_sorted
    ptake(uint64_t(pf_cap) * kExpertsUsed * (kExpertFfn / 32u) * sizeof(quant::BlockQ8_1)); // po_moe_inter_q8
    pf16(uint64_t(kExpertsUsed) * kExpertFfn);                                             // po_moe_inter_f16
    const size_t pf_moe_scales = moe_prefill_f16_scale_count(
        static_cast<int>(pf_cap * kExpertsUsed), static_cast<int>(kExpertFfn));
    ptake(times64(static_cast<uint64_t>(pf_moe_scales), sizeof(float)));                   // po_moe_inter_scales
    pf32(uint64_t(kExpertsUsed) * kH);                                                     // po_moe_x_or_down
    pf32(uint64_t(kExpertsUsed) * kExpertFfn);                                             // po_moe_gate
    pf32(uint64_t(kExpertsUsed) * kExpertFfn);                                             // po_moe_up
    pf32(1u);                                                                              // po_shexp_gate_scalar
    pf32(kSharedExpertFfn);                                                                // po_shexp_hidden
    pf16(kSharedExpertFfn);                                                                // po_shexp_hidden_f16
    pf32(kSharedExpertFfn);                                                                // po_shexp_gate_proj
    pf32(kSharedExpertFfn);                                                                // po_shexp_up_proj
    pf32(kH);                                                                              // po_shexp_down_out

    const size_t full_qsa_ws = qsa_prefill_workspace_bytes(int(pf_cap), max_blocks);
    const size_t min_qsa_ws = qsa_prefill_workspace_bytes(1, max_blocks);
    const size_t pf_qsa_ws_bytes = std::max(min_qsa_ws, std::min<size_t>(full_qsa_ws, 32ull << 20));
    ptake(pf_qsa_ws_bytes);                                                                // po_qsa_ws
    return poff;
}

const LoraPair& qwen4_lora_output(const LoraFile& adapter) {
    adapter.validate_supported_tensors({"output.weight"});
    const LoraPair* pair = adapter.find_pair("output.weight");
    if (!pair) throw std::invalid_argument("Qwen4 LoRA requires an output.weight pair");
    pair->validate_base_shape(kH, kVocab);
    if (pair->active() && pair->rank_pad() > 256) {
        throw std::invalid_argument("Qwen4 output LoRA requires padded rank <= 256");
    }
    return *pair;
}

} // namespace

Qwen4Inspection inspect_qwen4_35b_cpu(const GgufReader& r, const Qwen4InspectOptions& o) {
    if (!o.context || o.context > kMaxContext || !o.sessions || o.sessions > kMaxSessions) {
        throw std::invalid_argument("context must be 1..1048576 and sessions 1..4");
    }
    if (o.vision_max_tokens > 4096u) {
        throw std::invalid_argument("vision_max_tokens exceeds Qwen4-35B-A3B maximum (4096)");
    }
    if (o.prefill_backend == Qwen4PrefillBackend::ggml) {
        throw std::invalid_argument("ggml prefill is not supported on Qwen4-35B-A3B");
    }
    if (o.prefill_backend != Qwen4PrefillBackend::sequential &&
        o.prefill_backend != Qwen4PrefillBackend::rocblas &&
        o.prefill_backend != Qwen4PrefillBackend::wmma) {
        throw std::invalid_argument("unsupported prefill backend");
    }
    if (!o.prefill_chunk ||
        o.prefill_chunk > ((o.prefill_backend == Qwen4PrefillBackend::wmma ||
                            o.prefill_backend == Qwen4PrefillBackend::rocblas) ? 2048u : 128u)) {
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
    validate_sampling_options(o.sampling);
    if ((kv_k_fmt == KvFormat::f32 || kv_v_fmt == KvFormat::f32) && o.diagnostic_name.empty()) {
        throw std::invalid_argument("FP32 KV requires a named diagnostic");
    }
    if (o.local_attention_splits < 2 || o.local_attention_splits > 128 ||
        o.global_attention_splits < 2 || o.global_attention_splits > 128) {
        throw std::invalid_argument("attention splits must be 2..128");
    }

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
        add(p + "hc_attn_norm.weight", {kHcDim});
        add(p + "hc_attn_down_inject.weight", {kHcDim, kHcLowRank + kHcCount});
        add(p + "hc_attn_up.weight", {kHcLowRank, kHcDim});
        add(p + "hc_ffn_norm.weight", {kHcDim});
        add(p + "hc_ffn_down_inject.weight", {kHcDim, kHcLowRank + kHcCount});
        add(p + "hc_ffn_up.weight", {kHcLowRank, kHcDim});

        if (is_full_attn_layer(i)) {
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
            add(p + "attn_qkv_gate.weight", {kH, 12288ull});
            add(p + "ssm_beta_alpha.weight", {kH, uint64_t(kSsmTimeStepRank) * 2ull});
            add(p + "ssm_conv1d.weight", {kSsmConvKernel, kSsmConvChannels});
            add(p + "ssm_a", {kSsmTimeStepRank});
            add(p + "ssm_dt.bias", {kSsmTimeStepRank});
            add(p + "ssm_norm.weight", {kSsmStateSize});
            add(p + "ssm_out.weight", {kSsmInnerSize, kH});
        }

        if (i == kPleLayer) {
            add(p + "ple_key.weight", {kH, kHcDim});
            add(p + "ple_value.weight", {kH, kH});
            add(p + "ple_norm_key.weight", {kHcDim});
            add(p + "ple_norm_query.weight", {kHcDim});
            add(p + "ple_norm_conv.weight", {kHcDim});
            add(p + "ple_conv1d.weight", {kPleConvKernel, kHcDim});
        }

        add(p + "ffn_gate_inp.weight", {kH, kExperts});
        add(p + "ffn_gate_exps.weight", {kH, kExpertFfn, kExperts});
        add(p + "ffn_up_exps.weight", {kH, kExpertFfn, kExperts});
        add(p + "ffn_down_exps.weight", {kExpertFfn, kH, kExperts});
        add(p + "ffn_gate_inp_shexp.weight", {kH});
        add(p + "ffn_gate_shexp.weight", {kH, kSharedExpertFfn});
        add(p + "ffn_up_shexp.weight", {kH, kSharedExpertFfn});
        add(p + "ffn_down_shexp.weight", {kSharedExpertFfn, kH});
    }

    Qwen4Inspection out{};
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
        const TypeLayout layout = ggml_type_layout(t.dtype);
        if (layout.block_elements == 0 || (t.element_count % layout.block_elements) != 0) {
            throw std::runtime_error("invalid Qwen4-35B tensor block alignment: " + std::string(t.name));
        }
        const uint64_t expected_bytes = times64(t.element_count / layout.block_elements, layout.block_bytes);
        if (expected_bytes != t.byte_size) {
            throw std::runtime_error("invalid Qwen4-35B tensor byte size: " + std::string(t.name));
        }

        if (t.name == "per_layer_token_embd.weight") {
            if (t.dimensions.size() != 2u || t.dimensions[0] != kPleDim || t.dimensions[1] == 0u) {
                throw std::runtime_error("unsupported Qwen4-35B per_layer_token_embd.weight dimensions");
            }
            if (!quant::is_supported_ggml_type(t.dtype)) {
                throw std::runtime_error("unsupported Qwen4-35B per_layer_token_embd.weight dtype id: " +
                                         std::to_string(t.dtype));
            }
            saw_ple_table = true;
            continue;
        }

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
            const uint64_t dev_b = (t.name == "blk.1.ple_conv1d.weight")
                ? times64(t.element_count, sizeof(uint16_t))
                : t.byte_size;
            out.weight_bytes = plus64(out.weight_bytes, aligned256(dev_b));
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

    const bool has_bms = kv_transform_has_bms(o.kv_transform);
    const uint64_t bms_stage_per_session = has_bms
        ? times64(kFullAttnLayers, qsa_bms_stage_bytes()) : 0ull;
    const uint64_t session_state_total = times64(o.sessions, plus64(
        recurrent_and_ple_state_bytes_per_session(), bms_stage_per_session));
    if (o.effective_paged_kv()) {
        const uint64_t pages = paged_kv_pages_for_options(o);
        if (pages > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("Qwen4-35B global KV page count overflow");
        }
        out.global_kv_pages = static_cast<uint32_t>(pages);
        const uint64_t k_layer_bytes = aligned256(times64(pages, qsa_kv_page_bytes(kv_k_fmt)));
        const uint64_t v_layer_bytes = aligned256(times64(pages, qsa_kv_page_bytes(kv_v_fmt)));
        const uint64_t idx_layer_bytes = aligned256(times64(pages, qsa_idx_pooled_page_bytes()));
        const uint64_t bms_mu_bytes = has_bms
            ? aligned256(kv_bms_page_meta_mu_bytes(static_cast<uint32_t>(pages)))
            : 0ull;
        const uint64_t bms_seal_bytes = has_bms
            ? aligned256(kv_bms_page_meta_sealed_bytes(static_cast<uint32_t>(pages)))
            : 0ull;
        const uint64_t per_layer = plus64(
            plus64(plus64(k_layer_bytes, v_layer_bytes), idx_layer_bytes),
            plus64(times64(2u, bms_mu_bytes), bms_seal_bytes));
        const uint64_t global_total = times64(uint64_t(kFullAttnLayers), per_layer);
        const uint64_t pt_bytes = aligned256(times64(
            times64(uint64_t(o.sessions), uint64_t(kv_pages_for_tokens(o.context))), sizeof(int32_t)));
        out.kv_bytes = plus64(plus64(session_state_total, global_total), pt_bytes);
    } else {
        const uint64_t g_k_layer = aligned256(times64(uint64_t(o.context), kv_token_bytes(kv_k_fmt, kKvH, kHeadDim)));
        const uint64_t g_v_layer = aligned256(times64(uint64_t(o.context), kv_token_bytes(kv_v_fmt, kKvH, kHeadDim)));
        const uint64_t ctx_blocks = (uint64_t(o.context) + kCompressRatio - 1ull) / kCompressRatio;
        const uint64_t idx_pool_layer = aligned256(times64(ctx_blocks, uint64_t(kIdxKeyDim) * sizeof(uint16_t)));
        const uint32_t ctx_pages = kv_pages_for_tokens(o.context);
        const uint64_t bms_mu_bytes = has_bms
            ? aligned256(kv_bms_page_meta_mu_bytes(ctx_pages))
            : 0ull;
        const uint64_t bms_seal_bytes = has_bms
            ? aligned256(kv_bms_page_meta_sealed_bytes(ctx_pages))
            : 0ull;
        const uint64_t per_layer = plus64(
            plus64(plus64(g_k_layer, g_v_layer), idx_pool_layer),
            plus64(times64(2u, bms_mu_bytes), bms_seal_bytes));
        const uint64_t per_sess_global = times64(uint64_t(kFullAttnLayers), per_layer);
        out.kv_bytes = plus64(session_state_total, times64(uint64_t(o.sessions), per_sess_global));
    }

    const bool need_f16 = resolve_need_f16_qwen4();
    out.workspace_bytes = decode_arena_total_bytes(o, need_f16);
    if (o.prefill_backend != Qwen4PrefillBackend::sequential) {
        out.workspace_bytes = plus64(out.workspace_bytes, prefill_arena_total_bytes(o));
        out.workspace_bytes = plus64(out.workspace_bytes, kQuantBlasWorkspaceBytes);
    }
    if (!o.lora_path.empty()) {
        const LoraFile adapter(o.lora_path, o.lora_scale, "qwen4exp");
        const auto& pair = qwen4_lora_output(adapter);
        if (pair.active()) {
            out.weight_bytes = plus64(out.weight_bytes, pair.device_bytes());
            out.workspace_bytes = plus64(out.workspace_bytes, pair.z_bytes(kOutputLoraRows));
        }
    }
    (void)out.total_bytes();
    return out;
}

} // namespace g4
