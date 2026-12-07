#include "g4/models/qwen4_35b.hpp"
#include "g4/models/qwen4_dflash2.hpp"
#include "g4/decode_control.hpp"
#include "g4/fast_misc.hpp"
#include "g4/lora.hpp"
#include "g4/quant/dequant_fp16.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/gemv_f16.hpp"
#include "g4/quant/gemv_f16_moe.hpp"
#include "g4/quant/lut_tables.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/quant/soa_repack.hpp"
#include "g4/quant/types.hpp"
#include "qwen4_offload.hpp"
#include "qwen4_cpu_expert.hpp"
#include "g4/cpu_moe_q4.hpp"
#include "qwen4_35b_attn.hpp"
#include "qwen4_35b_kernels.hpp"
#include "qwen4_35b_kv_transform.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <intrin.h>
#endif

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
constexpr float kRmsEpsF = 1e-6f;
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
constexpr uint32_t kPleNumHeads = (kPleNgramSize - 1) * kPleHeadsPerNgram; // 16
constexpr uint32_t kPleConvKernel = 4;
constexpr uint32_t kPleDim = 128;
constexpr uint32_t kVocab = 248320;
constexpr uint32_t kMaxContext = 1048576;
constexpr uint32_t kMaxSessions = 4;
constexpr uint32_t kMaxPenaltyTokens = 512;
constexpr size_t kRecentTokenCapacity = 2048;
constexpr uint32_t kPleIoThreadsDefault = 16;
constexpr uint64_t kUploadStagingBytes = 64ull << 20;

inline uint32_t resolve_ple_io_threads() noexcept {
    if (const char* v = std::getenv("G4_PLE_IO_THREADS"); v && *v) {
        const long parsed = std::strtol(v, nullptr, 10);
        if (parsed >= 1 && parsed <= 32) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return kPleIoThreadsDefault;
}

inline bool is_full_attn_layer(uint32_t l) noexcept {
    return (l % kFullAttnInterval) == (kFullAttnInterval - 1u);
}

inline uint32_t full_attn_layer_index(uint32_t l) noexcept {
    return l / kFullAttnInterval;
}

inline uint32_t recurrent_layer_index(uint32_t l) noexcept {
    return l - (l / kFullAttnInterval);
}

inline bool is_quantized_dtype(quant::GgmlType dt) noexcept {
    return dt != quant::GgmlType::F32 &&
           dt != quant::GgmlType::F16 &&
           dt != quant::GgmlType::BF16;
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

inline void hip_check(hipError_t e, const char* ctx = "HIP") {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("Qwen4-35B ") + ctx + ": " + hipGetErrorString(e));
    }
}

bool env_flag_qwen4(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

uint32_t env_u32_qwen4(const char* name, uint32_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (!end || *end != '\0') return fallback;
    return static_cast<uint32_t>(val);
}

quant::GemvActMode resolve_act_mode_qwen4() {
    const char* v = std::getenv("G4_QWEN4_ACT_MODE");
    if (!v || !*v) return quant::GemvActMode::f16_fdot2;
    if (std::strcmp(v, "f16") == 0 || std::strcmp(v, "f16_fdot2") == 0) {
        return quant::GemvActMode::f16_fdot2;
    }
    if (std::strcmp(v, "fp32") == 0 || std::strcmp(v, "fp32_ref") == 0) {
        return quant::GemvActMode::fp32_ref;
    }
    if (std::strcmp(v, "q8_1") == 0 || std::strcmp(v, "q8_1_dp4a") == 0) {
        return quant::GemvActMode::q8_1_dp4a;
    }
    throw std::invalid_argument(std::string("unsupported G4_QWEN4_ACT_MODE: ") + v +
                                " (expected f16, q8_1, or fp32)");
}

const char* act_mode_name_qwen4(quant::GemvActMode m) noexcept {
    switch (m) {
        case quant::GemvActMode::fp32_ref:  return "fp32";
        case quant::GemvActMode::f16_fdot2: return "f16";
        case quant::GemvActMode::q8_1_dp4a:
        default:                            return "q8_1";
    }
}

bool is_dense_f16_supported_dtype(quant::GgmlType dt) noexcept {
    return quant::is_moe_f16_supported_dtype(dt) ||
           dt == quant::GgmlType::F16 ||
           dt == quant::GgmlType::BF16 ||
           dt == quant::GgmlType::F32;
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

bool resolve_gdn_state_bf16_qwen4() {
    return env_flag_qwen4("G4_QWEN4_GDN_STATE_BF16", false);
}

uint64_t recurrent_and_ple_state_bytes_per_session(bool gdn_state_bf16) {
    const uint64_t gdn_elem_bytes = gdn_state_bf16 ? sizeof(uint16_t) : sizeof(float);
    const uint64_t gdn_s_layer = aligned256(
        times64(times64(uint64_t(kSsmTimeStepRank), uint64_t(kSsmStateSize) * uint64_t(kSsmStateSize)), gdn_elem_bytes));
    const uint64_t gdn_conv_layer = aligned256(
        times64(times64(uint64_t(kSsmConvKernel - 1u), uint64_t(kSsmConvChannels)), 4ull));
    const uint64_t gdn_total = times64(uint64_t(kRecurrentLayers), plus64(gdn_s_layer, gdn_conv_layer));
    const uint64_t ple_history = uint64_t(kPleConvKernel - 1u) * uint64_t(kPleNgramSize); // 3 * 3 = 9
    const uint64_t ple_conv = aligned256(times64(times64(ple_history, uint64_t(kHcDim)), 4ull));
    const uint64_t qsa_tail = times64(uint64_t(kFullAttnLayers), aligned256(qwen4::qsa_idx_tail_bytes()));
    return plus64(plus64(gdn_total, ple_conv), qsa_tail);
}

// Compact QSA KV + pooled indexer cache bytes per 64-token physical page across all 10 full-attn layers:
//   K page + V page + 16 pooled FP16 indexer blocks (4096 B/layer = 0.625 KiB/tok across 10 layers).
// Raw rolling tail (3 x 128 FP32 = 1536 B/layer/session) lives in per-session state_arena_;
// k_raw_optional is not allocated and therefore not counted.
uint64_t full_attn_and_indexer_bytes_per_page(const ModelOptions& o) {
    const uint64_t g_k_page = qwen4::qsa_kv_page_bytes(o.effective_kv_k_format());
    const uint64_t g_v_page = qwen4::qsa_kv_page_bytes(o.effective_kv_v_format());
    const uint64_t idx_pool_page = qwen4::qsa_idx_pooled_page_bytes();
    uint64_t per_layer_page = plus64(plus64(aligned256(g_k_page), aligned256(g_v_page)),
                                     aligned256(idx_pool_page));
    if (kv_transform_has_bms(o.kv_transform)) {
        const uint64_t mu_page = aligned256(qwen4::kv_bms_page_meta_mu_bytes(1u));
        const uint64_t seal_page = aligned256(qwen4::kv_bms_page_meta_sealed_bytes(1u));
        per_layer_page = plus64(per_layer_page, plus64(times64(2u, mu_page), seal_page));
    }
    return times64(uint64_t(kFullAttnLayers), per_layer_page);
}

// Exact physical KV page count accounting for multi-session page fragmentation:
// - When kv_pool_tokens == 0: reserve S * ceil(L / 64) pages so all S sessions can reach L simultaneously.
// - When kv_pool_tokens > 0:  reserve ceil(pool_tokens / 64) + (min(S, pool_tokens) - 1) pages (capped at
//                             S * ceil(L / 64)) so any split of pool_tokens across S sessions never exhausts.
uint64_t paged_kv_pages_for_options_qwen4(const ModelOptions& o) {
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

struct DecodeArenaLayout {
    int qsa_decode_splits = 16;
    size_t qsa_decode_ws_bytes = 0;
    size_t qsa_batch_decode_ws_bytes = 0;
    size_t sample_ws_bytes = 0;
    uint64_t o_tokens = 0;
    uint64_t o_positions = 0;
    uint64_t o_sess_ids = 0;
    uint64_t o_next = 0;
    uint64_t o_zero_ids = 0;
    uint64_t o_embed = 0;
    uint64_t o_res_hc = 0;
    uint64_t o_hc_xn = 0;
    uint64_t o_hc_xn_q8 = 0;
    uint64_t o_hc_xn_f16 = 0;
    uint64_t o_hc_inv_rms = 0;
    uint64_t o_hc_lo_inject = 0;
    uint64_t o_hc_lo_silu = 0;
    uint64_t o_hc_gate = 0;
    uint64_t o_hc_inject = 0;
    uint64_t o_hc_grid_bar = 0;
    uint64_t o_hc_rms_sq = 0;
    uint64_t o_hc_yq8_qs = 0;
    uint64_t o_hc_yq8_d = 0;
    uint64_t o_hc_yf16 = 0;
    uint64_t o_mixed = 0;
    uint64_t o_mixed_q8 = 0;
    uint64_t o_mixed_f16 = 0;
    uint64_t o_block_out = 0;
    uint64_t o_ple_emb = 0;
    uint64_t o_ple_key = 0;
    uint64_t o_ple_val = 0;
    uint64_t o_ple_gated = 0;
    uint64_t o_ple_normed = 0;
    uint64_t o_qkvz = 0;
    uint64_t o_ba = 0;
    uint64_t o_gdn_q = 0;
    uint64_t o_gdn_k = 0;
    uint64_t o_gdn_v = 0;
    uint64_t o_gdn_beta = 0;
    uint64_t o_gdn_gate = 0;
    uint64_t o_gdn_o = 0;
    uint64_t o_gdn_out = 0;
    uint64_t o_gdn_head_sq = 0;
    uint64_t o_gdn_head_done = 0;
    uint64_t o_gdn_qk_done = 0;
    uint64_t o_gdn_out_q8 = 0;
    uint64_t o_gdn_out_f16 = 0;
    uint64_t o_qsa_k = 0;
    uint64_t o_qsa_v = 0;
    uint64_t o_qsa_q = 0;
    uint64_t o_qsa_gate = 0;
    uint64_t o_qsa_idx_q_raw = 0;
    uint64_t o_qsa_idx_k_raw = 0;
    uint64_t o_qsa_idx_q = 0;
    uint64_t o_qsa_attn_out = 0;
    uint64_t o_attn_out_q8 = 0;
    uint64_t o_attn_out_f16 = 0;
    uint64_t o_qsa_ws = 0;
    uint64_t o_qsa_batch_ws = 0;
    uint64_t o_router_logits = 0;
    uint64_t o_router_done_cnt = 0;
    uint64_t o_rtr_shexp_bar = 0;
    uint64_t o_top_ids = 0;
    uint64_t o_top_weights = 0;
    uint64_t o_expert_offsets = 0;
    uint64_t o_sorted_tok = 0;
    uint64_t o_sorted_weights = 0;
    uint64_t o_slot_to_sorted = 0;
    uint64_t o_active_experts = 0;
    uint64_t o_num_active = 0;
    uint64_t o_moe_hidden = 0;
    uint64_t o_moe_hidden_q8 = 0;
    uint64_t o_moe_hidden_f16 = 0;
    uint64_t o_moe_down_out = 0;
    uint64_t o_shexp_gate_scalar = 0;
    uint64_t o_shexp_hidden = 0;
    uint64_t o_shexp_hidden_f16 = 0;
    uint64_t o_shexp_gate_proj = 0;
    uint64_t o_shexp_up_proj = 0;
    uint64_t o_shexp_down_out = 0;
    uint64_t o_logits = 0;
    uint64_t o_sample_ws = 0;
    uint64_t o_sample_cfgs = 0;
    uint64_t o_pen_ids = 0;
    uint64_t o_pen_counts = 0;
    uint64_t o_pen_lens = 0;
    uint64_t o_rep_pen = 0;
    uint64_t o_pres_pen = 0;
    uint64_t o_freq_pen = 0;
    uint64_t total_bytes = 0;
};

DecodeArenaLayout compute_decode_arena_layout(const ModelOptions& o,
                                              quant::GemvActMode act_mode = resolve_act_mode_qwen4()) {
    DecodeArenaLayout L{};
    const bool need_f16 = (act_mode == quant::GemvActMode::f16_fdot2);
    const bool need_q8 = !need_f16;
    const uint64_t B = kMaxSessions;
    const uint32_t max_blocks = (o.context + kCompressRatio - 1u) / kCompressRatio;
    L.qsa_decode_splits = std::min<int>(o.global_attention_splits, qwen4::kQsaMaxDecodeSplits);
    L.qsa_decode_ws_bytes = qwen4::qsa_decode_workspace_bytes(max_blocks, L.qsa_decode_splits);
    L.qsa_batch_decode_ws_bytes = qwen4::qsa_batch_decode_workspace_bytes(static_cast<int>(B), max_blocks);
    L.sample_ws_bytes = std::max<size_t>(
        std::max(gpu::argmax_fast_workspace_bytes(int(kVocab), int(B)),
                 gpu::sample_fast_workspace_bytes(int(kVocab), int(B))),
        static_cast<size_t>(B) * 192u * (sizeof(float) + sizeof(int32_t)));

    uint64_t off = 0;
    auto take = [&](uint64_t n) -> uint64_t {
        const uint64_t p = off;
        off = plus64(off, aligned256(n));
        return p;
    };
    auto f32_b = [&](uint64_t cols) { return take(times64(times64(B, cols), sizeof(float))); };

    L.o_tokens = take(B * sizeof(uint32_t));
    L.o_positions = take(B * sizeof(uint32_t));
    L.o_sess_ids = take(B * sizeof(uint32_t));
    L.o_next = take(B * sizeof(int32_t));
    L.o_zero_ids = take(B * sizeof(int32_t));
    L.o_embed = f32_b(kH);
    L.o_res_hc = f32_b(kHcDim);
    L.o_hc_xn = f32_b(kHcDim);
    if (need_q8) L.o_hc_xn_q8 = take(B * (kHcDim / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_hc_xn_f16 = take(B * kHcDim * sizeof(__half));
    L.o_hc_inv_rms = f32_b(kHcCount);
    L.o_hc_lo_inject = f32_b(kHcLowRank + kHcCount);
    L.o_hc_lo_silu = f32_b(kHcLowRank);
    L.o_hc_gate = f32_b(kHcDim);
    L.o_hc_inject = f32_b(kHcCount);
    L.o_hc_grid_bar = take(4u * sizeof(uint32_t));
    L.o_hc_rms_sq = take(uint64_t(quant::kHcPartialRmsSqSlots) * kHcCount * sizeof(float)); // 1 KiB lock-free partial sq
    if (need_q8) {
        L.o_hc_yq8_qs = take(kHcDim * sizeof(int8_t)); // 8 KiB pre-inv_rms Q8 codes of (res_hc * w_norm)
        L.o_hc_yq8_d  = take((kHcDim / 32u) * sizeof(float)); // 1 KiB FP32 block scales
    }
    if (need_f16) {
        L.o_hc_yf16 = take(kHcDim * sizeof(__half)); // 16 KiB pre-inv_rms FP16 of (res_hc * w_norm)
    }
    L.o_mixed = f32_b(kH);
    if (need_q8) L.o_mixed_q8 = take(B * (kH / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_mixed_f16 = take(B * kH * sizeof(__half));
    L.o_block_out = f32_b(kH);
    L.o_ple_emb = f32_b(kH);
    L.o_ple_key = f32_b(kHcDim);
    L.o_ple_val = f32_b(kH);
    L.o_ple_gated = f32_b(kHcDim);
    L.o_ple_normed = f32_b(kHcDim);
    L.o_qkvz = f32_b(12288u);
    L.o_ba = f32_b(64u);
    L.o_gdn_q = f32_b(2048u);
    L.o_gdn_k = f32_b(2048u);
    L.o_gdn_v = f32_b(4096u);
    L.o_gdn_beta = f32_b(32u);
    L.o_gdn_gate = f32_b(32u);
    L.o_gdn_o = f32_b(4096u);
    L.o_gdn_out = f32_b(4096u);
    L.o_gdn_head_sq = f32_b(32u * 8u);
    L.o_gdn_head_done = take(B * 32u * sizeof(uint32_t));
    L.o_gdn_qk_done = take(B * 16u * sizeof(uint32_t));
    if (need_q8) L.o_gdn_out_q8 = take(B * (kSsmInnerSize / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_gdn_out_f16 = take(B * kSsmInnerSize * sizeof(__half));
    L.o_qsa_k = f32_b(512u);
    L.o_qsa_v = f32_b(512u);
    L.o_qsa_q = f32_b(4096u);
    L.o_qsa_gate = f32_b(4096u);
    L.o_qsa_idx_q_raw = f32_b(512u);
    L.o_qsa_idx_k_raw = f32_b(128u);
    L.o_qsa_idx_q = f32_b(512u);
    L.o_qsa_attn_out = f32_b(4096u);
    if (need_q8) L.o_attn_out_q8 = take(B * (kQH * kHeadDim / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_attn_out_f16 = take(B * (kQH * kHeadDim) * sizeof(__half));
    L.o_qsa_ws = take(L.qsa_decode_ws_bytes);
    L.o_qsa_batch_ws = take(L.qsa_batch_decode_ws_bytes);
    L.o_router_logits = f32_b(kExperts);
    L.o_router_done_cnt = take(B * sizeof(uint32_t));
    L.o_rtr_shexp_bar = take(4u * sizeof(uint32_t));
    const uint64_t Assign = B * uint64_t(kExpertsUsed);
    L.o_top_ids = take(Assign * sizeof(int32_t));
    L.o_top_weights = f32_b(kExpertsUsed);
    L.o_expert_offsets = take((kExperts + 1u) * sizeof(int32_t));
    L.o_sorted_tok = take(Assign * sizeof(int32_t));
    L.o_sorted_weights = take(Assign * sizeof(float));
    L.o_slot_to_sorted = take(Assign * sizeof(int32_t));
    L.o_active_experts = take(kExperts * sizeof(int32_t));
    L.o_num_active = take(sizeof(int32_t));
    L.o_moe_hidden = f32_b(uint64_t(kExpertsUsed) * kExpertFfn);
    if (need_q8) L.o_moe_hidden_q8 = take(Assign * (kExpertFfn / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_moe_hidden_f16 = take(Assign * kExpertFfn * sizeof(__half));
    L.o_moe_down_out = take(Assign * kH * sizeof(float));
    L.o_shexp_gate_scalar = f32_b(1u);
    L.o_shexp_hidden = f32_b(kSharedExpertFfn);
    if (need_f16) L.o_shexp_hidden_f16 = take(B * kSharedExpertFfn * sizeof(__half));
    L.o_shexp_gate_proj = f32_b(kSharedExpertFfn);
    L.o_shexp_up_proj = f32_b(kSharedExpertFfn);
    L.o_shexp_down_out = f32_b(kH);
    L.o_logits = f32_b(kVocab);
    L.o_sample_ws = take(L.sample_ws_bytes);
    L.o_sample_cfgs = take(B * sizeof(gpu::SampleConfig));
    L.o_pen_ids = take(B * kMaxPenaltyTokens * sizeof(uint32_t));
    L.o_pen_counts = take(B * kMaxPenaltyTokens * sizeof(uint32_t));
    L.o_pen_lens = take(B * sizeof(uint32_t));
    L.o_rep_pen = take(B * sizeof(float));
    L.o_pres_pen = take(B * sizeof(float));
    L.o_freq_pen = take(B * sizeof(float));
    L.total_bytes = off;
    return L;
}

struct PrefillArenaLayout {
    uint32_t pf_cap = 0;
    size_t pf_qsa_ws_bytes = 0;
    uint64_t po_tok = 0;
    uint64_t po_embed = 0;
    uint64_t po_res_hc = 0;
    uint64_t po_hc_xn = 0;
    uint64_t po_hc_lo_inject = 0;
    uint64_t po_hc_lo_silu = 0;
    uint64_t po_hc_gate = 0;
    uint64_t po_hc_inject = 0;
    uint64_t po_mixed = 0;
    uint64_t po_mixed_f16 = 0;
    uint64_t po_mixed_q8 = 0;
    uint64_t po_block_out = 0;
    uint64_t po_ple_emb = 0;
    uint64_t po_qkvz = 0;
    uint64_t po_ba = 0;
    uint64_t po_gdn_q = 0;
    uint64_t po_gdn_k = 0;
    uint64_t po_gdn_v = 0;
    uint64_t po_gdn_beta = 0;
    uint64_t po_gdn_gate = 0;
    uint64_t po_gdn_o = 0;
    uint64_t po_gdn_out = 0;
    uint64_t po_gdn_out_f16 = 0;
    uint64_t po_router_logits = 0;
    uint64_t po_top_ids = 0;
    uint64_t po_top_weights = 0;
    uint64_t po_expert_offsets = 0;
    uint64_t po_sorted_tok = 0;
    uint64_t po_sorted_weights = 0;
    uint64_t po_slot_to_sorted = 0;
    uint64_t po_moe_inter_q8 = 0;
    uint64_t po_moe_inter_f16 = 0;
    uint64_t po_moe_inter_scales = 0;
    uint64_t po_moe_x_or_down = 0;
    uint64_t po_moe_gate = 0;
    uint64_t po_moe_up = 0;
    uint64_t po_shexp_gate_scalar = 0;
    uint64_t po_shexp_hidden = 0;
    uint64_t po_shexp_hidden_f16 = 0;
    uint64_t po_shexp_gate_proj = 0;
    uint64_t po_shexp_up_proj = 0;
    uint64_t po_shexp_down_out = 0;
    uint64_t po_qsa_ws = 0;
    uint64_t total_bytes = 0;
};

PrefillArenaLayout compute_prefill_arena_layout(const ModelOptions& o) {
    PrefillArenaLayout P{};
    if (o.prefill_backend == PrefillBackend::sequential) return P;
    P.pf_cap = std::min(o.prefill_chunk, o.context);
    const uint32_t max_blocks = (o.context + kCompressRatio - 1u) / kCompressRatio;

    uint64_t poff = 0;
    auto ptake = [&](uint64_t n) -> uint64_t {
        const uint64_t p = poff;
        poff = plus64(poff, aligned256(n));
        return p;
    };
    auto pf32 = [&](uint64_t cols) { return ptake(times64(times64(uint64_t(P.pf_cap), cols), sizeof(float))); };
    auto pf16 = [&](uint64_t cols) { return ptake(times64(times64(uint64_t(P.pf_cap), cols), sizeof(__half))); };

    P.po_tok = ptake(uint64_t(P.pf_cap) * sizeof(uint32_t));
    P.po_embed = pf32(kH);
    P.po_res_hc = pf32(kHcDim);
    P.po_hc_xn = pf32(kHcDim);
    P.po_hc_lo_inject = pf32(kHcLowRank + kHcCount);
    P.po_hc_lo_silu = pf32(kHcLowRank);
    P.po_hc_gate = pf32(kHcDim);
    P.po_hc_inject = pf32(kHcCount);
    P.po_mixed = pf32(kH);
    P.po_mixed_f16 = pf16(kH);
    P.po_mixed_q8 = ptake(uint64_t(P.pf_cap) * (kH / 32u) * sizeof(quant::BlockQ8_1));
    P.po_block_out = pf32(kH);
    P.po_ple_emb = pf32(kH);
    P.po_qkvz = pf32(12288u);
    P.po_ba = pf32(64u);
    P.po_gdn_q = pf32(2048u);
    P.po_gdn_k = pf32(2048u);
    P.po_gdn_v = pf32(4096u);
    P.po_gdn_beta = pf32(32u);
    P.po_gdn_gate = pf32(32u);
    P.po_gdn_o = pf32(4096u);
    P.po_gdn_out = pf32(4096u);
    P.po_gdn_out_f16 = pf16(kSsmInnerSize);
    P.po_router_logits = pf32(kExperts);
    P.po_top_ids = ptake(uint64_t(P.pf_cap) * kExpertsUsed * sizeof(int32_t));
    P.po_top_weights = pf32(kExpertsUsed);
    P.po_expert_offsets = ptake(uint64_t(kExperts + 1u) * sizeof(int32_t));
    P.po_sorted_tok = ptake(uint64_t(P.pf_cap) * kExpertsUsed * sizeof(int32_t));
    P.po_sorted_weights = pf32(kExpertsUsed);
    P.po_slot_to_sorted = ptake(uint64_t(P.pf_cap) * kExpertsUsed * sizeof(int32_t));
    P.po_moe_inter_q8 = ptake(uint64_t(P.pf_cap) * kExpertsUsed * (kExpertFfn / 32u) * sizeof(quant::BlockQ8_1));
    P.po_moe_inter_f16 = pf16(uint64_t(kExpertsUsed) * kExpertFfn);
    const size_t pf_moe_scales = quant::quant_moe_prefill_f16_scale_count(
        static_cast<int>(P.pf_cap * kExpertsUsed), static_cast<int>(kExpertFfn));
    P.po_moe_inter_scales = ptake(times64(static_cast<uint64_t>(pf_moe_scales), sizeof(float)));
    P.po_moe_x_or_down = pf32(uint64_t(kExpertsUsed) * kH);
    P.po_moe_gate = pf32(uint64_t(kExpertsUsed) * kExpertFfn);
    P.po_moe_up = pf32(uint64_t(kExpertsUsed) * kExpertFfn);
    P.po_shexp_gate_scalar = pf32(1u);
    P.po_shexp_hidden = pf32(kSharedExpertFfn);
    P.po_shexp_hidden_f16 = pf16(kSharedExpertFfn);
    P.po_shexp_gate_proj = pf32(kSharedExpertFfn);
    P.po_shexp_up_proj = pf32(kSharedExpertFfn);
    P.po_shexp_down_out = pf32(kH);

    // Cap QSA prefill workspace at 32 MiB (or exact need if smaller; always >= 1-token workspace).
    const size_t full_qsa_ws = qwen4::qsa_prefill_workspace_bytes(int(P.pf_cap), max_blocks);
    const size_t min_qsa_ws = qwen4::qsa_prefill_workspace_bytes(1, max_blocks);
    P.pf_qsa_ws_bytes = std::max(min_qsa_ws, std::min<size_t>(full_qsa_ws, 32ull << 20));
    P.po_qsa_ws = ptake(P.pf_qsa_ws_bytes);
    P.total_bytes = poff;
    return P;
}

// ============================================================================
// RAII Device / Pinned / Stream / Event / Graph Wrappers
// ============================================================================

struct DevBuffer {
    void* p = nullptr;
    uint64_t bytes = 0;
    DevBuffer() = default;
    explicit DevBuffer(uint64_t n) : bytes(n) {
        if (n) hip_check(hipMalloc(&p, n), "hipMalloc");
    }
    ~DevBuffer() {
        if (p) (void)hipFree(p);
    }
    DevBuffer(DevBuffer&& o) noexcept : p(std::exchange(o.p, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    DevBuffer& operator=(DevBuffer&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipFree(p);
            p = std::exchange(o.p, nullptr);
            bytes = std::exchange(o.bytes, 0);
        }
        return *this;
    }
    DevBuffer(const DevBuffer&) = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;
};

struct PinnedBuffer {
    void* p = nullptr;
    uint64_t bytes = 0;
    PinnedBuffer() = default;
    explicit PinnedBuffer(uint64_t n) : bytes(n) {
        if (n) hip_check(hipHostMalloc(&p, n), "hipHostMalloc");
    }
    ~PinnedBuffer() {
        if (p) (void)hipHostFree(p);
    }
    PinnedBuffer(PinnedBuffer&& o) noexcept : p(std::exchange(o.p, nullptr)), bytes(std::exchange(o.bytes, 0)) {}
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipHostFree(p);
            p = std::exchange(o.p, nullptr);
            bytes = std::exchange(o.bytes, 0);
        }
        return *this;
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

struct CoherentMappedBuffer {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    uint64_t bytes = 0;
    CoherentMappedBuffer() = default;
    explicit CoherentMappedBuffer(uint64_t n) : bytes(n) {
        if (!n) return;
        hipError_t e = hipHostMalloc(&host_ptr, n, hipHostMallocMapped | hipHostMallocCoherent);
        if (e != hipSuccess) {
            hip_check(hipHostMalloc(&host_ptr, n, hipHostMallocMapped), "hipHostMalloc(mapped)");
        }
        std::memset(host_ptr, 0, n);
        hip_check(hipHostGetDevicePointer(&dev_ptr, host_ptr, 0), "hipHostGetDevicePointer");
    }
    ~CoherentMappedBuffer() {
        if (host_ptr) (void)hipHostFree(host_ptr);
    }
    CoherentMappedBuffer(CoherentMappedBuffer&& o) noexcept
        : host_ptr(std::exchange(o.host_ptr, nullptr)),
          dev_ptr(std::exchange(o.dev_ptr, nullptr)),
          bytes(std::exchange(o.bytes, 0)) {}
    CoherentMappedBuffer& operator=(CoherentMappedBuffer&& o) noexcept {
        if (this != &o) {
            if (host_ptr) (void)hipHostFree(host_ptr);
            host_ptr = std::exchange(o.host_ptr, nullptr);
            dev_ptr = std::exchange(o.dev_ptr, nullptr);
            bytes = std::exchange(o.bytes, 0);
        }
        return *this;
    }
    CoherentMappedBuffer(const CoherentMappedBuffer&) = delete;
    CoherentMappedBuffer& operator=(const CoherentMappedBuffer&) = delete;
};

struct HipStreamGuard {
    hipStream_t s = nullptr;
    HipStreamGuard() = default;
    void create(unsigned flags = hipStreamNonBlocking) {
        if (!s) hip_check(hipStreamCreateWithFlags(&s, flags), "hipStreamCreateWithFlags");
    }
    ~HipStreamGuard() {
        if (s) (void)hipStreamDestroy(s);
    }
    HipStreamGuard(const HipStreamGuard&) = delete;
    HipStreamGuard& operator=(const HipStreamGuard&) = delete;
};

struct HipEventGuard {
    hipEvent_t e = nullptr;
    HipEventGuard() = default;
    void create(unsigned flags = hipEventDefault) {
        if (!e) hip_check(hipEventCreateWithFlags(&e, flags), "hipEventCreateWithFlags");
    }
    ~HipEventGuard() {
        if (e) (void)hipEventDestroy(e);
    }
    HipEventGuard(HipEventGuard&& o) noexcept : e(std::exchange(o.e, nullptr)) {}
    HipEventGuard& operator=(HipEventGuard&& o) noexcept {
        if (this != &o) {
            if (e) (void)hipEventDestroy(e);
            e = std::exchange(o.e, nullptr);
        }
        return *this;
    }
    HipEventGuard(const HipEventGuard&) = delete;
    HipEventGuard& operator=(const HipEventGuard&) = delete;
};

struct HipGraphExecGuard {
    hipGraphExec_t exec = nullptr;
    ~HipGraphExecGuard() {
        if (exec) (void)hipGraphExecDestroy(exec);
    }
    void reset() {
        if (exec) {
            (void)hipGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    HipGraphExecGuard() = default;
    HipGraphExecGuard(HipGraphExecGuard&& o) noexcept : exec(std::exchange(o.exec, nullptr)) {}
    HipGraphExecGuard& operator=(HipGraphExecGuard&& o) noexcept {
        if (this != &o) {
            reset();
            exec = std::exchange(o.exec, nullptr);
        }
        return *this;
    }
    HipGraphExecGuard(const HipGraphExecGuard&) = delete;
    HipGraphExecGuard& operator=(const HipGraphExecGuard&) = delete;
};

// ============================================================================
// Shard 2 GGUF Header Offset Resolver (Zero-Mmap POSIX pread Support)
// ============================================================================

uint64_t read_u64_le_stream(std::istream& in) {
    uint64_t v = 0;
    if (!in.read(reinterpret_cast<char*>(&v), 8)) {
        throw std::runtime_error("unexpected EOF parsing GGUF shard header");
    }
    return v;
}

uint32_t read_u32_le_stream(std::istream& in) {
    uint32_t v = 0;
    if (!in.read(reinterpret_cast<char*>(&v), 4)) {
        throw std::runtime_error("unexpected EOF parsing GGUF shard header");
    }
    return v;
}

void skip_gguf_kv_value(std::istream& in, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: in.seekg(1, std::ios::cur); break;
        case 2: case 3: in.seekg(2, std::ios::cur); break;
        case 4: case 5: case 6: in.seekg(4, std::ios::cur); break;
        case 10: case 11: case 12: in.seekg(8, std::ios::cur); break;
        case 8: {
            const uint64_t len = read_u64_le_stream(in);
            in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            break;
        }
        case 9: {
            const uint32_t etype = read_u32_le_stream(in);
            const uint64_t cnt = read_u64_le_stream(in);
            for (uint64_t i = 0; i < cnt; ++i) skip_gguf_kv_value(in, etype);
            break;
        }
        default:
            throw std::runtime_error("unknown GGUF metadata type while locating shard data offset");
    }
    if (!in) throw std::runtime_error("unexpected EOF skipping GGUF metadata value");
}

uint64_t parse_gguf_shard_data_start(const std::filesystem::path& shard_path) {
    std::ifstream in(shard_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open GGUF shard: " + shard_path.string());
    char magic[4]{};
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("invalid GGUF magic in shard: " + shard_path.string());
    }
    const uint32_t version = read_u32_le_stream(in);
    if (version != 3u) throw std::runtime_error("unsupported GGUF version in shard");
    const uint64_t tensor_count = read_u64_le_stream(in);
    const uint64_t kv_count = read_u64_le_stream(in);
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
        const uint64_t klen = read_u64_le_stream(in);
        std::string key(klen, '\0');
        if (!in.read(key.data(), static_cast<std::streamsize>(klen))) {
            throw std::runtime_error("unexpected EOF reading GGUF key");
        }
        const uint32_t vtype = read_u32_le_stream(in);
        if (key == "general.alignment" && vtype == 4u) {
            alignment = read_u32_le_stream(in);
            if (alignment == 0) alignment = 32;
        } else {
            skip_gguf_kv_value(in, vtype);
        }
    }
    for (uint64_t i = 0; i < tensor_count; ++i) {
        const uint64_t nlen = read_u64_le_stream(in);
        in.seekg(static_cast<std::streamoff>(nlen), std::ios::cur);
        const uint32_t ndims = read_u32_le_stream(in);
        in.seekg(static_cast<std::streamoff>(ndims) * 8 + 12, std::ios::cur);
        if (!in) throw std::runtime_error("unexpected EOF skipping GGUF tensor descriptors");
    }
    const uint64_t pos = static_cast<uint64_t>(in.tellg());
    return ((pos + alignment - 1ull) / alignment) * alignment;
}

// ============================================================================
// Bounded 4-Way LRU Hot-Row Cache + 8-Thread Concurrent NVMe PLE Reader
// ============================================================================

class BoundedPleRowCache {
public:
    BoundedPleRowCache() = default;
    explicit BoundedPleRowCache(size_t cache_mib, size_t row_bytes = qwen4::kPleRowBytesIq4Nl) {
        init(cache_mib, row_bytes);
    }

    void init(size_t cache_mib, size_t row_bytes) {
        num_sets_ = 0;
        set_mask_ = 0;
        clock_ = 0;
        row_bytes_ = row_bytes;
        meta_.clear();
        raw_data_.clear();
        hits_ = 0;
        misses_ = 0;
        if (cache_mib == 0 || row_bytes == 0) return;
        const size_t budget_bytes = cache_mib * (1024ull * 1024ull);
        const size_t set_bytes = kWays * (sizeof(Meta) + row_bytes_);
        size_t max_sets = budget_bytes / set_bytes;
        if (max_sets < 1) max_sets = 1;
        size_t pow2_sets = 1;
        while ((pow2_sets << 1) <= max_sets) pow2_sets <<= 1;
        num_sets_ = pow2_sets;
        set_mask_ = pow2_sets - 1;
        meta_.resize(num_sets_ * kWays);
        raw_data_.resize(num_sets_ * kWays * row_bytes_);
    }

    bool enabled() const noexcept { return num_sets_ > 0; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    size_t memory_bytes() const noexcept { return meta_.size() * sizeof(Meta) + raw_data_.size(); }

    bool lookup(int32_t key_id, uint8_t* dst) noexcept {
        if (num_sets_ == 0) {
            ++misses_;
            return false;
        }
        const size_t set = set_index(key_id);
        const size_t base_idx = set * kWays;
        Meta* base = meta_.data() + base_idx;
        for (size_t w = 0; w < kWays; ++w) {
            if (base[w].row_id == key_id) {
                base[w].stamp = ++clock_;
                std::memcpy(dst, raw_data_.data() + (base_idx + w) * row_bytes_, row_bytes_);
                ++hits_;
                return true;
            }
        }
        ++misses_;
        return false;
    }

    void insert(int32_t key_id, const uint8_t* src) noexcept {
        if (num_sets_ == 0) return;
        const size_t set = set_index(key_id);
        const size_t base_idx = set * kWays;
        Meta* base = meta_.data() + base_idx;
        size_t victim = 0;
        uint32_t oldest = std::numeric_limits<uint32_t>::max();
        for (size_t w = 0; w < kWays; ++w) {
            if (base[w].row_id == key_id) {
                base[w].stamp = ++clock_;
                return;
            }
            if (base[w].row_id < 0) {
                victim = w;
                break;
            }
            if (base[w].stamp < oldest) {
                oldest = base[w].stamp;
                victim = w;
            }
        }
        base[victim].row_id = key_id;
        base[victim].stamp = ++clock_;
        std::memcpy(raw_data_.data() + (base_idx + victim) * row_bytes_, src, row_bytes_);
    }

private:
    static constexpr size_t kWays = 4;
    struct Meta {
        int32_t row_id = -1;
        uint32_t stamp = 0;
    };
    size_t set_index(int32_t key_id) const noexcept {
        uint32_t h = static_cast<uint32_t>(key_id);
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        return static_cast<size_t>(h) & set_mask_;
    }
    size_t num_sets_ = 0;
    size_t set_mask_ = 0;
    size_t row_bytes_ = qwen4::kPleRowBytesIq4Nl;
    uint32_t clock_ = 0;
    std::vector<Meta> meta_;
    std::vector<uint8_t> raw_data_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

class AsyncPlePool {
public:
    AsyncPlePool(const std::filesystem::path& shard_path,
                 uint64_t ple_file_offset,
                 uint64_t ple_byte_size,
                 quant::GgmlType ple_dtype)
        : ple_file_offset_(ple_file_offset),
          ple_byte_size_(ple_byte_size),
          ple_dtype_(ple_dtype),
          read_bytes_(qwen4::ple_row_read_bytes(ple_dtype)) {
        if (read_bytes_ == 0 || read_bytes_ > qwen4::kPleMaxReadBytes) {
            throw std::runtime_error("unsupported PLE tensor dtype: " +
                                     std::string(quant::ggml_type_name(ple_dtype)));
        }
#if defined(__linux__) || defined(__unix__)
        fd_ = ::open(shard_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("cannot open PLE Shard 2 for pread: " + shard_path.string());
        }
#elif defined(_WIN32)
        file_handle_ = ::CreateFileW(
            shard_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
            nullptr);
        if (file_handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error(
                "cannot open PLE Shard 2 via CreateFileW (" + shard_path.string() +
                "): win32 error " + std::to_string(::GetLastError()));
        }
#else
        shard_path_ = shard_path;
#endif
        const uint32_t n_threads = resolve_ple_io_threads();
#ifdef _WIN32
        worker_events_.reserve(n_threads);
        try {
            for (uint32_t i = 0; i < n_threads; ++i) {
                HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!ev) {
                    throw std::runtime_error(
                        "cannot create PLE overlapped event: win32 error " +
                        std::to_string(::GetLastError()));
                }
                worker_events_.push_back(ev);
            }
        } catch (...) {
            close_win_handles();
            throw;
        }
#endif
        workers_.reserve(n_threads);
        try {
            for (uint32_t i = 0; i < n_threads; ++i) {
                workers_.emplace_back([this, i]() { worker_loop(i); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++submitted_gen_;
            }
            cv_work_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
#if defined(__linux__) || defined(__unix__)
            if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#elif defined(_WIN32)
            close_win_handles();
#endif
            throw;
        }
    }

    ~AsyncPlePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++submitted_gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
#if defined(__linux__) || defined(__unix__)
        if (fd_ >= 0) ::close(fd_);
#elif defined(_WIN32)
        close_win_handles();
#endif
    }

    AsyncPlePool(const AsyncPlePool&) = delete;
    AsyncPlePool& operator=(const AsyncPlePool&) = delete;

    quant::GgmlType dtype() const noexcept { return ple_dtype_; }
    size_t read_bytes() const noexcept { return read_bytes_; }

    void read_row_sync(int32_t row_id, uint8_t* dst) const {
#ifdef _WIN32
        read_row_impl(row_id, dst, nullptr);
#else
        read_row_impl(row_id, dst);
#endif
    }

    struct MissJob {
        int32_t row_id = 0;
        int32_t dst_slot = 0; // slot index in output (or unique index in prefill)
    };

    struct JobDesc {
        uint64_t gen = 0;
        const MissJob* jobs = nullptr;
        size_t n_jobs = 0;
        uint8_t* raw_out = nullptr;
        float* f32_out = nullptr;
        uint16_t* f16_out = nullptr;
        float* coherent_f32_dst = nullptr;
        size_t coherent_f32_count = 0;
        uint32_t* ready_seq_ptr = nullptr;
        uint32_t* abort_flag_ptr = nullptr;
        uint32_t target_seq = 0;
        // Optional parallel scatter for deduplicated prefill PLE directly into pinned staging.
        const uint64_t* scatter_sorted_u64 = nullptr;
        const uint32_t* scatter_group_off = nullptr;
        float* scatter_f32_dst = nullptr;
    };

    // Launches async parallel pread + IQ4_NL dequantization (F32 and/or F16) with monotonic
    // uint64_t job-generation tracking. Returns the generation ID to pass to wait_done/drain_nothrow.
    // Optionally publishes ready_seq_ptr = target_seq (or abort_flag_ptr = 1 on error) immediately
    // when the final miss completes so GPU coherent spin-wait wakes without mutex contention.
    uint64_t submit_async(const JobDesc& desc) {
        uint64_t gen = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            // Defensive: ensure any prior generation fully drained before reusing shared counters.
            cv_done_.wait(lk, [&]() { return completed_gen_ >= submitted_gen_; });
            gen = ++submitted_gen_;
            cur_ = desc;
            cur_.gen = gen;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store(desc.n_jobs, std::memory_order_relaxed);
            error_flag_.store(false, std::memory_order_relaxed);
            active_workers_ = 0;
            had_error_ = false;
            error_msg_.clear();
            if (desc.n_jobs == 0) {
                if (desc.ready_seq_ptr != nullptr) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    __atomic_store_n(desc.ready_seq_ptr, desc.target_seq, __ATOMIC_RELEASE);
                }
                completed_gen_ = gen;
                return gen;
            }
        }
        cv_work_.notify_all();
        return gen;
    }

    uint64_t submit_async(const MissJob* jobs, size_t n_jobs, uint8_t* raw_out, float* f32_out) {
        JobDesc d{};
        d.jobs = jobs;
        d.n_jobs = n_jobs;
        d.raw_out = raw_out;
        d.f32_out = f32_out;
        return submit_async(d);
    }

    void wait_done(uint64_t gen) {
        if (gen == 0) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return completed_gen_ >= gen; });
        if (had_error_) {
            const std::string msg = error_msg_;
            throw std::runtime_error(msg);
        }
    }

    bool is_done(uint64_t gen) {
        if (gen == 0u) return true;
        std::lock_guard<std::mutex> lk(mu_);
        return completed_gen_ >= gen;
    }

    void drain_nothrow(uint64_t gen) noexcept {
        if (gen == 0) return;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return completed_gen_ >= gen; });
    }

    void drain_all_nothrow() noexcept {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t target = submitted_gen_;
        cv_done_.wait(lk, [&]() { return completed_gen_ >= target; });
    }

private:
#ifdef _WIN32
    void close_win_handles() noexcept {
        for (HANDLE ev : worker_events_) {
            if (ev) ::CloseHandle(ev);
        }
        worker_events_.clear();
        if (file_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file_handle_);
            file_handle_ = INVALID_HANDLE_VALUE;
        }
    }

    void read_row_impl(int32_t row_id, uint8_t* dst, HANDLE io_event) const {
#else
    void read_row_impl(int32_t row_id, uint8_t* dst) const {
#endif
        const uint64_t rel = qwen4::ple_row_byte_offset(ple_dtype_, row_id);
        if (row_id < 0 || rel + read_bytes_ > ple_byte_size_) {
            throw std::out_of_range("PLE row_id out of bounds: " + std::to_string(row_id));
        }
        const uint64_t off = ple_file_offset_ + rel;
#if defined(__linux__) || defined(__unix__)
        size_t done = 0;
        while (done < read_bytes_) {
            const ssize_t n = ::pread(fd_, dst + done, read_bytes_ - done,
                                      static_cast<off_t>(off + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("PLE pread failed: " + std::string(std::strerror(errno)));
            }
            if (n == 0) throw std::runtime_error("PLE pread unexpected EOF");
            done += static_cast<size_t>(n);
        }
#elif defined(_WIN32)
        struct ScopedWinEvent {
            HANDLE h = nullptr;
            bool owned = false;
            explicit ScopedWinEvent(HANDLE borrowed) {
                if (borrowed) {
                    h = borrowed;
                } else {
                    h = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
                    if (!h) {
                        throw std::runtime_error(
                            "PLE CreateEventW failed: win32 error " +
                            std::to_string(::GetLastError()));
                    }
                    owned = true;
                }
            }
            ~ScopedWinEvent() {
                if (owned && h) ::CloseHandle(h);
            }
            ScopedWinEvent(const ScopedWinEvent&) = delete;
            ScopedWinEvent& operator=(const ScopedWinEvent&) = delete;
        };
        ScopedWinEvent ev(io_event);
        size_t done = 0;
        while (done < read_bytes_) {
            if (!::ResetEvent(ev.h)) {
                throw std::runtime_error(
                    "PLE ResetEvent failed: win32 error " + std::to_string(::GetLastError()));
            }
            const uint64_t cur_off = off + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32);
            ov.hEvent = ev.h;
            const DWORD want = static_cast<DWORD>(
                std::min<size_t>(read_bytes_ - done, static_cast<size_t>(1ull << 30)));
            DWORD got = 0;
            const BOOL ok = ::ReadFile(file_handle_, dst + done, want, nullptr, &ov);
            if (!ok) {
                const DWORD err = ::GetLastError();
                if (err == ERROR_HANDLE_EOF) {
                    throw std::runtime_error("PLE ReadFile unexpected EOF");
                }
                if (err != ERROR_IO_PENDING) {
                    throw std::runtime_error(
                        "PLE ReadFile failed: win32 error " + std::to_string(err));
                }
            }
            if (!::GetOverlappedResult(file_handle_, &ov, &got, TRUE)) {
                const DWORD werr = ::GetLastError();
                if (werr == ERROR_HANDLE_EOF) {
                    throw std::runtime_error("PLE ReadFile unexpected EOF");
                }
                throw std::runtime_error(
                    "PLE GetOverlappedResult failed: win32 error " + std::to_string(werr));
            }
            if (got == 0) throw std::runtime_error("PLE ReadFile unexpected EOF");
            done += static_cast<size_t>(got);
        }
#else
        std::ifstream f(shard_path_, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(off));
        if (!f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(read_bytes_))) {
            throw std::runtime_error("PLE read failed");
        }
#endif
    }

    void worker_loop(uint32_t worker_idx) {
#ifndef _WIN32
        (void)worker_idx;
#endif
        uint64_t seen_gen = 0;
        while (true) {
            JobDesc local{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() {
                    return stop_ || (submitted_gen_ != seen_gen && submitted_gen_ != completed_gen_);
                });
                if (stop_) return;
                seen_gen = submitted_gen_;
                if (seen_gen == completed_gen_) continue;
                local = cur_;
                ++active_workers_;
            }
            while (true) {
                const size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (i >= local.n_jobs) break;
                try {
                    const MissJob job = local.jobs[i];
                    uint8_t* raw = local.raw_out + i * read_bytes_;
#ifdef _WIN32
                    read_row_impl(job.row_id, raw, worker_events_[worker_idx]);
#else
                    read_row_impl(job.row_id, raw);
#endif
                    if (local.f16_out != nullptr) {
                        qwen4::dequant_ple_row_f16(
                            ple_dtype_, raw, job.row_id,
                            local.f16_out + static_cast<size_t>(job.dst_slot) * qwen4::kPleHeadDim);
                    }
                    if (local.f32_out != nullptr) {
                        qwen4::dequant_ple_row_f32(
                            ple_dtype_, raw, job.row_id,
                            local.f32_out + static_cast<size_t>(job.dst_slot) * qwen4::kPleHeadDim);
                    }
                    if (local.scatter_f32_dst != nullptr) {
                        float tmp[qwen4::kPleHeadDim];
                        qwen4::dequant_ple_row_f32(ple_dtype_, raw, job.row_id, tmp);
                        const uint32_t u = static_cast<uint32_t>(job.dst_slot);
                        const uint32_t begin = local.scatter_group_off[u];
                        const uint32_t end = local.scatter_group_off[u + 1u];
                        for (uint32_t idx = begin; idx < end; ++idx) {
                            const uint32_t flat_slot = static_cast<uint32_t>(local.scatter_sorted_u64[idx] & 0xFFFFFFFFull);
                            std::memcpy(local.scatter_f32_dst + static_cast<size_t>(flat_slot) * qwen4::kPleHeadDim,
                                        tmp, qwen4::kPleHeadDim * sizeof(float));
                        }
                    }
                } catch (const std::exception& ex) {
                    error_flag_.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!had_error_) {
                        had_error_ = true;
                        error_msg_ = ex.what();
                    }
                } catch (...) {
                    error_flag_.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!had_error_) {
                        had_error_ = true;
                        error_msg_ = "unknown PLE worker exception";
                    }
                }
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    if (local.ready_seq_ptr != nullptr) {
                        if (error_flag_.load(std::memory_order_acquire)) {
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            if (local.abort_flag_ptr != nullptr) {
                                __atomic_store_n(local.abort_flag_ptr, 1u, __ATOMIC_RELEASE);
                            }
                        } else {
                            if (local.coherent_f32_dst != nullptr && local.f32_out != nullptr &&
                                local.coherent_f32_count > 0) {
                                std::memcpy(local.coherent_f32_dst, local.f32_out,
                                            local.coherent_f32_count * sizeof(float));
                            }
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            __atomic_store_n(local.ready_seq_ptr, local.target_seq, __ATOMIC_RELEASE);
                        }
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                --active_workers_;
                if (remaining_.load(std::memory_order_acquire) == 0 && active_workers_ == 0) {
                    if (completed_gen_ < local.gen) {
                        completed_gen_ = local.gen;
                        cv_done_.notify_all();
                    }
                }
            }
        }
    }

    uint64_t ple_file_offset_ = 0;
    uint64_t ple_byte_size_ = 0;
    quant::GgmlType ple_dtype_ = quant::GgmlType::IQ4_NL;
    size_t read_bytes_ = qwen4::kPleRowBytesIq4Nl;
#if defined(__linux__) || defined(__unix__)
    int fd_ = -1;
#elif defined(_WIN32)
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    std::vector<HANDLE> worker_events_;
#else
    std::filesystem::path shard_path_;
#endif
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t submitted_gen_ = 0;
    uint64_t completed_gen_ = 0;
    uint32_t active_workers_ = 0;
    JobDesc cur_{};
    std::atomic<size_t> next_idx_{0};
    std::atomic<size_t> remaining_{0};
    std::atomic<bool> error_flag_{false};
    bool had_error_ = false;
    std::string error_msg_;
};

// RAII scope guard guaranteeing any in-flight PLE worker job is drained (and GPU coherent spin
// unblocked via abort_flag) even if a HIP call or host exception unwinds the stack.
struct PleDrainGuard {
    AsyncPlePool* pool = nullptr;
    uint64_t gen = 0;
    uint32_t* abort_flag = nullptr;
    bool armed = false;

    void arm(AsyncPlePool* p, uint64_t g, uint32_t* af = nullptr) noexcept {
        pool = p;
        gen = g;
        abort_flag = af;
        armed = (p != nullptr && g != 0);
    }
    void disarm() noexcept { armed = false; }
    ~PleDrainGuard() {
        if (armed && pool != nullptr) {
            if (abort_flag != nullptr) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                __atomic_store_n(abort_flag, 1u, __ATOMIC_RELEASE);
            }
            pool->drain_nothrow(gen);
        }
    }
};

// ============================================================================
// Device Weight Structures (Zero Dtype Hardcoding via g4::quant::TensorRef)
// ============================================================================

struct LayerWeightsQwen4 {
    bool is_full_attn = false;
    bool has_ple = false;

    // Hyper-Connections
    const float* hc_attn_norm = nullptr;
    quant::TensorRef hc_attn_down_inject{};
    quant::TensorRef hc_attn_up{};
    const float* hc_ffn_norm = nullptr;
    quant::TensorRef hc_ffn_down_inject{};
    quant::TensorRef hc_ffn_up{};

    // Layer-1 PLE
    quant::TensorRef ple_key{};
    quant::TensorRef ple_value{};
    const float* ple_norm_key = nullptr;
    const float* ple_norm_query = nullptr;
    const float* ple_norm_conv = nullptr;
    const uint16_t* ple_conv1d_f16 = nullptr;

    // Recurrent Gated DeltaNet (30 layers)
    quant::TensorRef attn_qkv_gate{};
    quant::TensorRef ssm_beta_alpha{};
    const float* ssm_conv1d = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_dt_bias = nullptr;
    const float* ssm_norm = nullptr;
    quant::TensorRef ssm_out{};

    // Full Attention QSA + Gated GQA (10 layers)
    quant::TensorRef attn_q{};
    quant::TensorRef attn_k{};
    quant::TensorRef attn_v{};
    quant::TensorRef attn_output{};
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;
    quant::TensorRef indexer_q_proj{};
    quant::TensorRef indexer_k_proj{};
    const float* indexer_q_norm = nullptr;
    const float* indexer_k_norm = nullptr;

    // MoE + Shared Expert FFN
    quant::TensorRef ffn_gate_inp{};
    quant::TensorRef ffn_gate_exps{};
    quant::TensorRef ffn_up_exps{};
    quant::TensorRef ffn_down_exps{};
    const float* ffn_gate_inp_shexp = nullptr;
    quant::TensorRef ffn_gate_shexp{};
    quant::TensorRef ffn_up_shexp{};
    quant::TensorRef ffn_down_shexp{};
};

// ============================================================================
// Profiling Accumulators (Enabled via G4_QWEN4_PROFILE=1 / G4_QWEN4_PROFILE_JSON)
// ============================================================================

struct PrefillProfileStats {
    double hc_us = 0.0;
    double gdn_lin_us = 0.0;
    double gdn_rec_us = 0.0;
    double qsa_lin_us = 0.0;
    double qsa_attn_us = 0.0;
    double router_bucket_us = 0.0;
    double moe_prefill_us = 0.0;
    double shexp_us = 0.0;
    double ple_gpu_us = 0.0;
    double embed_us = 0.0;
    double lm_head_us = 0.0;
    double ple_host_us = 0.0;
    double wall_us = 0.0;
    void reset() noexcept { *this = PrefillProfileStats{}; }
};

struct Qwen4ProfileStats {
    static constexpr size_t kMaxProfileSamples = 65536;

    bool op_profile_enabled = false;
    bool summary_enabled = false;
    std::string json_path;

    bool any_enabled() const noexcept {
        return op_profile_enabled || summary_enabled || !json_path.empty();
    }

    uint64_t decode_steps = 0;
    uint64_t staged_ple_graph_steps = 0;
    double sum_hc_us = 0.0;
    double sum_gdn_lin_us = 0.0;
    double sum_gdn_rec_us = 0.0;
    double sum_qsa_lin_us = 0.0;
    double sum_qsa_attn_us = 0.0;
    double sum_router_us = 0.0;
    double sum_moe_us = 0.0;
    double sum_shexp_us = 0.0;
    double sum_lm_head_us = 0.0;
    double sum_ple_gpu_us = 0.0;
    double sum_embed_us = 0.0;
    double sum_sample_us = 0.0;
    double sum_step_gpu_us = 0.0;
    double sum_step_wall_us = 0.0;

    PrefillProfileStats pf{};

    std::vector<double> ple_stall_wait_us; // GPU-side Layer-1 PLE wait (ring-buffered, only when profiling ON)
    std::vector<double> ple_host_fetch_us; // Host hash + pread + dequant wall time (ring-buffered)
    size_t ple_stall_cursor = 0;
    size_t ple_fetch_cursor = 0;

    void record_ple_stall_us(double us) {
        if (!any_enabled()) return;
        push_ring(ple_stall_wait_us, ple_stall_cursor, us);
    }

    void record_ple_fetch_us(double us) {
        if (!any_enabled()) return;
        push_ring(ple_host_fetch_us, ple_fetch_cursor, us);
    }

    static void push_ring(std::vector<double>& buf, size_t& cursor, double v) {
        if (buf.size() < kMaxProfileSamples) {
            buf.push_back(v);
        } else {
            buf[cursor] = v;
            cursor = (cursor + 1u) % kMaxProfileSamples;
        }
    }

    static double percentile(std::vector<double> v, double p) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const double idx = p * static_cast<double>(v.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(lo + 1, v.size() - 1);
        const double frac = idx - static_cast<double>(lo);
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    }

    static double mean_of(const std::vector<double>& v) {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / static_cast<double>(v.size());
    }
};

struct DFlash2VerifyConfig {
    bool tree = false;
    bool overlap_ple_lookup = false;
    bool large_dense_nt = true;
    float p_min = 0.0f;
    float native_b4_cutoff = 0.0f;
    int tree_nodes = static_cast<int>(kDFlash2BlockSize);
    int tree_block_size = 0;

    bool uses_dynamic_selector() const noexcept { return tree || p_min > 0.0f; }

    int node_budget(int sessions) const noexcept {
        // The shared target LM head and MoE verifier handle up to 32 rows.
        return std::min(tree_nodes, static_cast<int>(kDFlash2MaxBatchTokens) / sessions);
    }
};

DFlash2VerifyConfig read_dflash2_verify_config(const ModelOptions& options) {
    DFlash2VerifyConfig cfg{};
    cfg.tree = env_flag_qwen4("G4_DFLASH2_TREE", false);
    cfg.overlap_ple_lookup = env_flag_qwen4("G4_DFLASH2_PLE_OVERLAP", false);
    cfg.large_dense_nt = env_flag_qwen4("G4_DFLASH2_VERIFY_DENSE_NT", true);
    if (const char* v = std::getenv("G4_DFLASH2_NATIVE_B4_TOK_S"); v && *v) {
        char* end = nullptr;
        cfg.native_b4_cutoff = std::strtof(v, &end);
        if (*end != '\0' || !std::isfinite(cfg.native_b4_cutoff) || cfg.native_b4_cutoff < 0.0f) {
            throw std::invalid_argument("G4_DFLASH2_NATIVE_B4_TOK_S requires a finite nonnegative rate");
        }
    }
    if (const char* v = std::getenv("G4_DFLASH2_P_MIN"); v && *v) {
        char* end = nullptr;
        cfg.p_min = std::strtof(v, &end);
        if (*end != '\0' || !(cfg.p_min >= 0.0f && cfg.p_min <= 1.0f)) {
            throw std::invalid_argument("G4_DFLASH2_P_MIN must be in [0, 1]");
        }
    }
    if (cfg.tree) {
        if (options.kv_transform != KvTransform::none && options.kv_transform != KvTransform::hadamard) {
            throw std::invalid_argument("G4_DFLASH2_TREE requires KV transform none or hadamard");
        }
        if (const char* v = std::getenv("G4_DFLASH2_TREE_NODES"); v && *v) {
            char* end = nullptr;
            const long n = std::strtol(v, &end, 10);
            if (*end != '\0' || n < 2 || n > kDFlash2TreeMaxNodes) {
                throw std::invalid_argument("G4_DFLASH2_TREE_NODES must be in [2, 16]");
            }
            cfg.tree_nodes = static_cast<int>(n);
        }
        if (const char* v = std::getenv("G4_DFLASH2_TREE_K"); v && *v) {
            char* end = nullptr;
            const long k = std::strtol(v, &end, 10);
            if (*end != '\0' || k < 2 || k > static_cast<long>(kDFlash2BlockSize)) {
                throw std::invalid_argument("G4_DFLASH2_TREE_K must be in [2, 8]");
            }
            cfg.tree_block_size = static_cast<int>(k);
        }
    }
    return cfg;
}

struct DFlash2VerifyTreeMetadata {
    int32_t parent[kDFlash2MaxBatchTokens];
    int32_t depth[kDFlash2MaxBatchTokens];
    uint32_t ancestors[kDFlash2MaxBatchTokens];
    int32_t save_slot[kDFlash2MaxBatchTokens];
    int32_t load_slot[kDFlash2MaxBatchTokens];
};

struct DFlash2VerifyArenaLayout {
    uint64_t o_proposals = 0;
    uint64_t o_accept_nodes = 0;
    uint64_t o_tree_meta = 0;
    uint64_t o_tree_k = 0;
    uint64_t o_tree_v = 0;
    uint64_t o_tree_idx_k = 0;
    uint64_t o_tree_branch = 0;
    size_t tree_k_layer_bytes = 0;
    size_t tree_v_layer_bytes = 0;
    size_t tree_idx_k_layer_bytes = 0;
    uint64_t o_tokens = 0;
    uint64_t o_pos0 = 0;
    uint64_t o_sess_ids = 0;
    uint64_t o_n_accept = 0;
    uint64_t o_next = 0;
    uint64_t o_draft_tokens = 0;
    uint64_t o_draft_probs = 0;
    uint64_t o_draft_lm_q8 = 0;
    uint64_t o_draft_lm_f16 = 0;
    uint64_t o_draft_topk_ws = 0;
    uint64_t o_embed = 0;
    uint64_t o_res_hc = 0;
    uint64_t o_hc_xn = 0;
    uint64_t o_hc_xn_q8 = 0;
    uint64_t o_hc_xn_f16 = 0;
    uint64_t o_hc_inv_rms = 0;
    uint64_t o_hc_lo_inject = 0;
    uint64_t o_hc_lo_silu = 0;
    uint64_t o_hc_gate = 0;
    uint64_t o_hc_inject = 0;
    uint64_t o_hc_grid_bar = 0;
    uint64_t o_mixed = 0;
    uint64_t o_mixed_q8 = 0;
    uint64_t o_mixed_f16 = 0;
    uint64_t o_block_out = 0;
    uint64_t o_ple_emb = 0;
    uint64_t o_ple_key = 0;
    uint64_t o_ple_val = 0;
    uint64_t o_ple_gated = 0;
    uint64_t o_ple_normed = 0;
    uint64_t o_qkvz = 0;
    uint64_t o_ba = 0;
    uint64_t o_gdn_q = 0;
    uint64_t o_gdn_o = 0;
    uint64_t o_gdn_out = 0;
    uint64_t o_gdn_out_q8 = 0;
    uint64_t o_gdn_out_f16 = 0;
    uint64_t o_gdn_stash = 0;
    uint64_t o_qsa_k = 0;
    uint64_t o_qsa_v = 0;
    uint64_t o_qsa_q = 0;
    uint64_t o_qsa_gate = 0;
    uint64_t o_qsa_idx_q_raw = 0;
    uint64_t o_qsa_idx_k_raw = 0;
    uint64_t o_qsa_idx_q = 0;
    uint64_t o_qsa_attn_out = 0;
    uint64_t o_attn_out_q8 = 0;
    uint64_t o_attn_out_f16 = 0;
    uint64_t o_qsa_tail_prev = 0;
    uint64_t o_qsa_idx_k_verify = 0;
    uint64_t o_qsa_ws = 0;
    uint64_t o_router_logits = 0;
    uint64_t o_router_done_cnt = 0;
    uint64_t o_rtr_shexp_bar = 0;
    uint64_t o_top_ids = 0;
    uint64_t o_top_weights = 0;
    uint64_t o_expert_offsets = 0;
    uint64_t o_sorted_tok = 0;
    uint64_t o_sorted_weights = 0;
    uint64_t o_slot_to_sorted = 0;
    uint64_t o_active_experts = 0;
    uint64_t o_num_active = 0;
    uint64_t o_moe_inter_f32 = 0;
    uint64_t o_moe_inter_q8 = 0;
    uint64_t o_moe_inter_f16 = 0;
    uint64_t o_moe_down_out = 0;
    uint64_t o_shexp_gate_scalar = 0;
    uint64_t o_shexp_hidden = 0;
    uint64_t o_shexp_hidden_f16 = 0;
    uint64_t o_shexp_down_out = 0;
    uint64_t o_aux_hidden = 0;
    uint64_t o_aux_compact = 0;
    uint64_t o_logits = 0;
    uint64_t o_sample_ws = 0;
    uint64_t o_pf_aux = 0;
    size_t qsa_ws_bytes = 0;
    size_t sample_ws_bytes = 0;
    uint32_t max_sessions = 1;
    uint32_t max_verify_tokens = kDFlash2BlockSize;
    uint32_t max_draft_tokens = kDFlash2DraftTokens;
    uint32_t pf_aux_cap = 0;
    uint64_t total_bytes = 0;
};

DFlash2VerifyArenaLayout compute_dflash2_verify_arena_layout(
    const ModelOptions& o,
    const DFlash2VerifyConfig& cfg,
    quant::GemvActMode act_mode = resolve_act_mode_qwen4()) {
    DFlash2VerifyArenaLayout L{};
    const bool need_f16 = (act_mode == quant::GemvActMode::f16_fdot2);
    const bool need_q8 = !need_f16;
    const uint64_t S = std::clamp<uint64_t>(o.sessions, 1u, kMaxSessions);
    constexpr uint64_t Kmax = kDFlash2BlockSize;     // 8 per session
    uint64_t V = S * Kmax;
    size_t branch_floats = 0;
    if (cfg.tree) {
        for (int batch = 1; batch <= static_cast<int>(S); ++batch) {
            const int nodes = cfg.node_budget(batch);
            V = std::max(V, static_cast<uint64_t>(batch * nodes));
            branch_floats = std::max(branch_floats,
                qwen4::gdn_verify_tree_branch_scratch_floats(batch, (nodes - 1) / 2));
        }
    }
    const uint64_t D = S * kDFlash2DraftTokens;      // 7..28 total draft tokens
    constexpr uint64_t Ktop = kDFlash2SelectorTopK;  // 16
    const uint64_t Assign = V * kExpertsUsed;        // 64..256
    const uint32_t max_blocks = (o.context + kCompressRatio - 1u) / kCompressRatio;
    L.max_sessions = static_cast<uint32_t>(S);
    L.max_verify_tokens = static_cast<uint32_t>(V);
    L.max_draft_tokens = static_cast<uint32_t>(D);
    L.qsa_ws_bytes = qwen4::qsa_verify_workspace_bytes(static_cast<int>(V), max_blocks);
    L.sample_ws_bytes = std::max<size_t>(
        std::max(gpu::argmax_fast_workspace_bytes(static_cast<int>(kVocab), static_cast<int>(V)),
                 gpu::sample_fast_workspace_bytes(static_cast<int>(kVocab), static_cast<int>(V))),
        static_cast<size_t>(V) * 192u * (sizeof(float) + sizeof(int32_t)));
    L.pf_aux_cap = (o.prefill_backend != PrefillBackend::sequential)
        ? std::min<uint32_t>(std::max<uint32_t>(1u, o.prefill_chunk), kDFlash2SlidingWindow)
        : 1u;

    uint64_t off = 0;
    auto alloc = [&](uint64_t n) -> uint64_t {
        const uint64_t cur = off;
        off = plus64(off, aligned256(n));
        return cur;
    };
    if (cfg.uses_dynamic_selector()) {
        L.o_proposals = alloc(S * sizeof(DFlash2Proposal));
        L.o_accept_nodes = alloc(S * Kmax * sizeof(int32_t));
    }
    if (cfg.tree) {
        const int rows = static_cast<int>(V);
        L.tree_k_layer_bytes = qwen4::qsa_tree_ephemeral_k_bytes(o.effective_kv_k_format(), 1, rows);
        L.tree_v_layer_bytes = qwen4::qsa_tree_ephemeral_v_bytes(o.effective_kv_v_format(), 1, rows);
        L.tree_idx_k_layer_bytes = qwen4::qsa_tree_ephemeral_idx_k_bytes(1, rows);
        L.o_tree_k = alloc(qwen4::qsa_tree_ephemeral_kv_bytes(
            o.effective_kv_k_format(), o.effective_kv_v_format(), 1, rows, kFullAttnLayers));
        L.o_tree_v = L.o_tree_k + kFullAttnLayers * L.tree_k_layer_bytes;
        L.o_tree_idx_k = L.o_tree_v + kFullAttnLayers * L.tree_v_layer_bytes;
        L.o_tree_branch = alloc(branch_floats * sizeof(float));
        L.o_tree_meta = alloc(sizeof(DFlash2VerifyTreeMetadata));
    }
    L.o_tokens           = alloc(V * sizeof(uint32_t));
    L.o_pos0             = alloc(S * sizeof(uint32_t));
    L.o_sess_ids         = alloc(S * sizeof(uint32_t));
    L.o_n_accept         = alloc(S * sizeof(int32_t));
    L.o_next             = alloc(V * sizeof(int32_t));
    L.o_draft_tokens     = alloc(D * sizeof(int32_t));
    L.o_draft_probs      = alloc(D * Ktop * sizeof(float));
    if (need_q8) L.o_draft_lm_q8 = alloc(D * (kH / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_draft_lm_f16 = alloc(D * kH * sizeof(__half));
    L.o_draft_topk_ws    = alloc(D * 192u * Ktop * (sizeof(float) + sizeof(int32_t)));
    L.o_embed            = alloc(V * kH * sizeof(float));
    L.o_res_hc           = alloc(V * kHcDim * sizeof(float));
    L.o_hc_xn            = alloc(V * kHcDim * sizeof(float));
    if (need_q8) L.o_hc_xn_q8 = alloc(V * (kHcDim / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_hc_xn_f16 = alloc(V * kHcDim * sizeof(__half));
    L.o_hc_inv_rms       = alloc(V * kHcCount * sizeof(float));
    L.o_hc_lo_inject     = alloc(V * (kHcLowRank + kHcCount) * sizeof(float));
    L.o_hc_lo_silu       = alloc(V * kHcLowRank * sizeof(float));
    L.o_hc_gate          = alloc(V * kHcDim * sizeof(float));
    L.o_hc_inject        = alloc(V * kHcCount * sizeof(float));
    L.o_hc_grid_bar      = alloc(4u * sizeof(uint32_t));
    L.o_mixed            = alloc(V * kH * sizeof(float));
    if (need_q8) L.o_mixed_q8 = alloc(V * (kH / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_mixed_f16 = alloc(V * kH * sizeof(__half));
    L.o_block_out        = alloc(V * kH * sizeof(float));
    L.o_ple_emb          = alloc(V * kH * sizeof(float));
    L.o_ple_key          = alloc(V * kHcDim * sizeof(float));
    L.o_ple_val          = alloc(V * kH * sizeof(float));
    L.o_ple_gated        = alloc(V * kHcDim * sizeof(float));
    L.o_ple_normed       = alloc(V * kHcDim * sizeof(float));
    L.o_qkvz             = alloc(V * 12288ull * sizeof(float));
    L.o_ba               = alloc(V * 64ull * sizeof(float));
    L.o_gdn_q            = alloc(V * 2048ull * sizeof(float));
    L.o_gdn_o            = alloc(V * 4096ull * sizeof(float));
    L.o_gdn_out          = alloc(V * 4096ull * sizeof(float));
    if (need_q8) L.o_gdn_out_q8 = alloc(V * (4096ull / 32ull) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_gdn_out_f16 = alloc(V * 4096ull * sizeof(__half));
    L.o_gdn_stash        = alloc(uint64_t(kRecurrentLayers) *
                                 qwen4::gdn_verify_layer_stash_floats(static_cast<int>(V)) * sizeof(float));
    L.o_qsa_k            = alloc(V * 512ull * sizeof(float));
    L.o_qsa_v            = alloc(V * 512ull * sizeof(float));
    L.o_qsa_q            = alloc(V * 4096ull * sizeof(float));
    L.o_qsa_gate         = alloc(V * 4096ull * sizeof(float));
    L.o_qsa_idx_q_raw    = alloc(V * 512ull * sizeof(float));
    L.o_qsa_idx_k_raw    = alloc(V * 128ull * sizeof(float));
    L.o_qsa_idx_q        = alloc(V * 512ull * sizeof(float));
    L.o_qsa_attn_out     = alloc(V * 4096ull * sizeof(float));
    if (need_q8) L.o_attn_out_q8 = alloc(V * (4096ull / 32ull) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_attn_out_f16 = alloc(V * 4096ull * sizeof(__half));
    L.o_qsa_tail_prev    = alloc(S * uint64_t(kFullAttnLayers) * 3ull * 128ull * sizeof(float));
    L.o_qsa_idx_k_verify = alloc(S * uint64_t(kFullAttnLayers) * Kmax * 128ull * sizeof(float));
    L.o_qsa_ws           = alloc(std::max<uint64_t>(256ull, L.qsa_ws_bytes));
    L.o_router_logits    = alloc(V * kExperts * sizeof(float));
    L.o_router_done_cnt  = alloc(V * sizeof(uint32_t));
    L.o_rtr_shexp_bar    = alloc(4u * sizeof(uint32_t));
    L.o_top_ids          = alloc(Assign * sizeof(int32_t));
    L.o_top_weights      = alloc(Assign * sizeof(float));
    L.o_expert_offsets   = alloc((kExperts + 1u) * sizeof(int32_t));
    L.o_sorted_tok       = alloc(Assign * sizeof(int32_t));
    L.o_sorted_weights   = alloc(Assign * sizeof(float));
    L.o_slot_to_sorted   = alloc(Assign * sizeof(int32_t));
    L.o_active_experts   = alloc(kExperts * sizeof(int32_t));
    L.o_num_active       = alloc(sizeof(int32_t));
    L.o_moe_inter_f32    = alloc(Assign * kExpertFfn * sizeof(float));
    if (need_q8) L.o_moe_inter_q8 = alloc(Assign * (kExpertFfn / 32u) * sizeof(quant::BlockQ8_1));
    if (need_f16) L.o_moe_inter_f16 = alloc(Assign * kExpertFfn * sizeof(__half));
    L.o_moe_down_out     = alloc(Assign * kH * sizeof(float));
    L.o_shexp_gate_scalar = alloc(V * sizeof(float));
    L.o_shexp_hidden     = alloc(V * kSharedExpertFfn * sizeof(float));
    if (need_f16) L.o_shexp_hidden_f16 = alloc(V * kSharedExpertFfn * sizeof(__half));
    L.o_shexp_down_out   = alloc(V * kH * sizeof(float));
    L.o_aux_hidden       = alloc(V * kDFlash2AuxInputDim * sizeof(float));
    L.o_aux_compact      = alloc((S > 1u || cfg.uses_dynamic_selector() ? V : 1u) * kDFlash2AuxInputDim * sizeof(float));
    L.o_logits           = alloc(V * kVocab * sizeof(float));
    L.o_sample_ws        = alloc(std::max<uint64_t>(256ull, L.sample_ws_bytes));
    L.o_pf_aux           = alloc(uint64_t(L.pf_aux_cap) * kDFlash2AuxInputDim * sizeof(float));
    L.total_bytes        = off;
    return L;
}

// Exact lossless CPU target distribution + speculative rejection sampling for DFlash 2
// when non-greedy sampling or logit penalties are active (matches speculative.cpp:1608-1646).
struct DFlash2CpuVerifyResult {
    std::vector<uint32_t> emitted;
    uint32_t accepted_drafts = 0;
    bool stopped_eos = false;
};

template <class IsStopFn>
DFlash2CpuVerifyResult dflash2_verify_logits_cpu(
    const float* logits_all, // [verify_B, kVocab]
    uint32_t verify_B,
    const uint32_t* verify_tokens, // [0]=anchor, [1..k_drafted]=drafts
    uint32_t k_drafted,
    uint32_t max_remaining,
    const int32_t* cand_ids,    // [7, 16]
    const float* draft_probs,   // [7, 16]
    const SamplingOptions& opt,
    const std::vector<uint32_t>& initial_recent,
    IsStopFn&& is_stop_fn,
    uint64_t pos0) {
    DFlash2CpuVerifyResult res{};
    res.emitted.reserve(std::min<uint32_t>(verify_B, max_remaining));

    std::vector<uint32_t> history = initial_recent;
    std::vector<float> row_work(kVocab);
    std::vector<float> target_p(kVocab);
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(kVocab);

    auto apply_penalties_to_row = [&](const float* src_row, std::vector<float>& dst_row) {
        std::memcpy(dst_row.data(), src_row, size_t(kVocab) * sizeof(float));
        for (uint32_t v = 0; v < kVocab; ++v) {
            if (!std::isfinite(dst_row[v])) {
                throw std::runtime_error("nonfinite Qwen4-35B DFlash 2 verify logits");
            }
        }
        if (!opt.has_penalties() || history.empty()) return;
        const size_t win = (opt.repeat_last_n > 0u)
            ? std::min<size_t>(history.size(), opt.repeat_last_n)
            : history.size();
        std::unordered_map<uint32_t, uint32_t> counts;
        counts.reserve(win);
        for (size_t i = history.size() - win; i < history.size(); ++i) {
            counts[history[i]] += 1u;
        }
        uint32_t n = 0;
        for (const auto& [tid, cnt] : counts) {
            if (n >= kMaxPenaltyTokens) break;
            if (tid < kVocab) {
                float x = dst_row[tid];
                if (opt.repeat_penalty != 1.0f) {
                    x = (x > 0.0f) ? (x / opt.repeat_penalty) : (x * opt.repeat_penalty);
                }
                if (opt.presence_penalty != 0.0f) x -= opt.presence_penalty;
                if (opt.frequency_penalty != 0.0f) x -= opt.frequency_penalty * static_cast<float>(cnt);
                dst_row[tid] = x;
            }
            ++n;
        }
    };

    auto compute_target_probs = [&](const std::vector<float>& logits_row, std::vector<float>& probs_out) {
        std::fill(probs_out.begin(), probs_out.end(), 0.0f);
        if (opt.is_greedy()) {
            uint32_t best = 0;
            float best_v = logits_row[0];
            for (uint32_t v = 1; v < kVocab; ++v) {
                if (logits_row[v] > best_v) {
                    best_v = logits_row[v];
                    best = v;
                }
            }
            probs_out[best] = 1.0f;
            return best;
        }
        const float inv_t = 1.0f / std::max(opt.temperature, 1e-6f);
        float max_l = -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < kVocab; ++v) {
            if (logits_row[v] > max_l) max_l = logits_row[v];
        }
        cand.clear();
        const float min_p_thresh = (opt.min_p > 0.0f) ? (std::log(opt.min_p) / inv_t + max_l) : -std::numeric_limits<float>::infinity();
        for (uint32_t v = 0; v < kVocab; ++v) {
            if (logits_row[v] >= min_p_thresh) {
                cand.emplace_back(logits_row[v], v);
            }
        }
        if (cand.empty()) {
            uint32_t best = 0;
            for (uint32_t v = 1; v < kVocab; ++v) {
                if (logits_row[v] > logits_row[best]) best = v;
            }
            cand.emplace_back(logits_row[best], best);
        }
        auto cmp = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        if (opt.top_k > 0 && static_cast<size_t>(opt.top_k) < cand.size()) {
            std::nth_element(cand.begin(), cand.begin() + opt.top_k, cand.end(), cmp);
            cand.resize(static_cast<size_t>(opt.top_k));
        }
        std::sort(cand.begin(), cand.end(), cmp);
        double sum = 0.0;
        for (auto& [val, id] : cand) {
            val = std::exp((val - max_l) * inv_t);
            sum += static_cast<double>(val);
        }
        const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
        for (auto& [val, id] : cand) {
            val = static_cast<float>(static_cast<double>(val) * inv_sum);
        }
        if (opt.top_p > 0.0f && opt.top_p < 1.0f && cand.size() > 1u) {
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += static_cast<double>(cand[i].first);
                keep = i + 1u;
                if (cum >= static_cast<double>(opt.top_p)) break;
            }
            cand.resize(keep);
            double s2 = 0.0;
            for (const auto& [val, id] : cand) s2 += static_cast<double>(val);
            const double inv2 = (s2 > 0.0) ? (1.0 / s2) : 0.0;
            for (auto& [val, id] : cand) val = static_cast<float>(static_cast<double>(val) * inv2);
        }
        for (const auto& [val, id] : cand) {
            probs_out[id] = val;
        }
        return cand[0].second;
    };

    auto sample_from_probs = [](const std::vector<float>& probs, std::mt19937_64& rng) -> uint32_t {
        double sum = 0.0;
        for (uint32_t v = 0; v < kVocab; ++v) sum += static_cast<double>(probs[v]);
        if (!(sum > 0.0)) return 0u;
        std::uniform_real_distribution<double> udist(0.0, sum);
        const double r = udist(rng);
        double cum = 0.0;
        uint32_t last_nz = 0u;
        for (uint32_t v = 0; v < kVocab; ++v) {
            if (probs[v] > 0.0f) {
                last_nz = v;
                cum += static_cast<double>(probs[v]);
                if (cum >= r) return v;
            }
        }
        return last_nz;
    };

    const uint32_t check_n = std::min<uint32_t>(k_drafted, (max_remaining > 0u) ? (max_remaining - 1u) : 0u);
    for (uint32_t i = 0; i < check_n; ++i) {
        history.push_back(verify_tokens[i]);
        apply_penalties_to_row(logits_all + size_t(i) * kVocab, row_work);
        const uint32_t top1 = compute_target_probs(row_work, target_p);
        const uint32_t d_tok = verify_tokens[i + 1u];

        if (opt.is_greedy()) {
            res.emitted.push_back(top1);
            if (is_stop_fn(top1)) {
                res.stopped_eos = true;
                return res;
            }
            if (top1 == d_tok) {
                ++res.accepted_drafts;
                continue;
            }
            return res;
        }

        // Stochastic rejection sampling against sparse top-16 DFlash 2 draft distribution.
        float q_d = 0.0f;
        const int32_t* c_row = cand_ids + size_t(i) * kDFlash2SelectorTopK;
        const float* p_row = draft_probs + size_t(i) * kDFlash2SelectorTopK;
        for (uint32_t k = 0; k < kDFlash2SelectorTopK; ++k) {
            if (c_row[k] == static_cast<int32_t>(d_tok)) {
                q_d = std::max(0.0f, p_row[k]);
                break;
            }
        }
        const float p_d = (d_tok < kVocab) ? target_p[d_tok] : 0.0f;
        std::mt19937_64 rng(opt.seed ^ ((pos0 + i) * 0x9e3779b97f4a7c15ull) ^ 0xD1A542u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const bool accept = (q_d > 0.0f) && (p_d >= q_d || u01(rng) * static_cast<double>(q_d) <= static_cast<double>(p_d));
        if (accept) {
            res.emitted.push_back(d_tok);
            ++res.accepted_drafts;
            if (is_stop_fn(d_tok)) {
                res.stopped_eos = true;
                return res;
            }
        } else {
            // Sample correction token from residual distribution r(v) = max(0, p(v) - q(v)).
            std::vector<float> residual = target_p;
            for (uint32_t k = 0; k < kDFlash2SelectorTopK; ++k) {
                const int32_t cid = c_row[k];
                if (cid >= 0 && static_cast<uint32_t>(cid) < kVocab) {
                    residual[static_cast<uint32_t>(cid)] = std::max(0.0f, residual[static_cast<uint32_t>(cid)] - std::max(0.0f, p_row[k]));
                }
            }
            double rem_sum = 0.0;
            for (uint32_t v = 0; v < kVocab; ++v) rem_sum += static_cast<double>(residual[v]);
            const uint32_t corr = (rem_sum > 1e-12)
                ? sample_from_probs(residual, rng)
                : sample_from_probs(target_p, rng);
            res.emitted.push_back(corr);
            if (is_stop_fn(corr)) res.stopped_eos = true;
            return res;
        }
    }

    // All check_n drafts accepted (or check_n == 0): emit bonus token from row `check_n`.
    if (res.emitted.size() < max_remaining && check_n < verify_B) {
        history.push_back(verify_tokens[check_n]);
        apply_penalties_to_row(logits_all + size_t(check_n) * kVocab, row_work);
        const uint32_t top1 = compute_target_probs(row_work, target_p);
        uint32_t bonus = top1;
        if (!opt.is_greedy()) {
            std::mt19937_64 rng(opt.seed ^ ((pos0 + check_n) * 0x9e3779b97f4a7c15ull) ^ 0xB0405u);
            bonus = sample_from_probs(target_p, rng);
        }
        res.emitted.push_back(bonus);
        if (is_stop_fn(bonus)) res.stopped_eos = true;
    }
    return res;
}

// ============================================================================
// Complete Qwen4-35B-A3B Native GPU Engine
// ============================================================================

constexpr int kOutputLoraRows = static_cast<int>(kDFlash2MaxBatchTokens);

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

class Qwen4_35B_Engine final : public IModelEngine {
public:
    Qwen4_35B_Engine(const GgufReader& r, ModelOptions o)
        : options_(std::move(o)),
          inspection_(inspect_qwen4_35b(r, options_)),
          act_mode_(resolve_act_mode_qwen4()),
          use_graph_(env_flag_qwen4("G4_QWEN4_GRAPH", options_.decode_graph)),
          use_unified_graph_(env_flag_qwen4("G4_QWEN4_UNIFIED_GRAPH", true)),
          use_concurrent_(env_flag_qwen4("G4_QWEN4_CONCURRENT", true)),
          use_qsa_concurrent_(env_flag_qwen4("G4_QWEN4_QSA_CONCURRENT", false)),
          use_qsa_fused_(env_flag_qwen4("G4_QWEN4_QSA_FUSED", true)),
          use_hc_1launch_(env_flag_qwen4("G4_QWEN4_HC_1LAUNCH", true)),
          use_fused_rtr_shexp_(env_flag_qwen4("G4_QWEN4_FUSED_RTR_SHEXP", true)),
          moe_down_prequant_(env_flag_qwen4("G4_QWEN4_MOE_DOWN_PREQUANT", false)),
          moe_prefill_scatter_(env_flag_qwen4("G4_QWEN4_MOE_SCATTER", false)),
          moe_gpu_bucket_(env_flag_qwen4("G4_QWEN4_GPU_BUCKET", true)),
          use_batch_moe_bucket_(env_flag_qwen4("G4_QWEN4_BATCH_MOE_BUCKET", false)),
          // f16_fdot2 verify MoE is 0.0e+00 bit-exact with B=1 and won 5/5 interleaved trials at B=4 (+2.27%).
          use_batch_moe_bucket_f16_(env_flag_qwen4("G4_QWEN4_BATCH_MOE_BUCKET", true)),
          // Default OFF: deterministic k_moe_verify_down_f32_512 preserves 256/256 greedy parity and is
          // 0.05-0.21 ms faster at B=1/2 without GL2C unsafeAtomicAdd contention; opt-in via env=1.
          use_moe_down_gather_(env_flag_qwen4("G4_QWEN4_MOE_DOWN_GATHER", false)),
          gdn_fast_wmma_(env_flag_qwen4("G4_QWEN4_GDN_FAST_WMMA", true)),
          use_moe_pf_f16_(env_flag_qwen4("G4_QWEN4_MOE_PF_F16", true)),
          use_hc_f16_(env_flag_qwen4("G4_QWEN4_HC_F16", true)),
          use_hc_gate_f16_(env_flag_qwen4("G4_QWEN4_HC_GATE_F16", true)),
          use_blas_f16_in_(env_flag_qwen4("G4_QWEN4_BLAS_F16_IN", true)),
          use_router_fp32_(env_flag_qwen4("G4_QWEN4_ROUTER_FP32", true)),
          use_pf_concurrent_shexp_(env_flag_qwen4("G4_QWEN4_PF_CONCURRENT_SHEXP", true)),
          use_output_soa_(env_flag_qwen4("G4_QWEN4_OUTPUT_SOA", true)),
          use_dense_soa_(env_flag_qwen4("G4_QWEN4_DENSE_SOA", true)),
          use_mall_nt_(env_flag_qwen4("G4_QWEN4_MALL_NT", true)),
          use_moe_b1_nt_(env_flag_qwen4("G4_QWEN4_MOE_B1_NT", true)),
          use_moe_iq3s_nt_(env_flag_qwen4("G4_QWEN4_MOE_IQ3S_NT", true)),
          use_ple_fp32_(env_flag_qwen4("G4_QWEN4_PLE_FP32", true)),
          use_mailbox_overlap_(env_flag_qwen4("G4_QWEN4_MAILBOX_OVERLAP", true)),
          online_promo_enabled_(env_flag_qwen4("G4_QWEN4_ONLINE_PROMO", false)),
          decode_snap_steps_(std::max(1u, env_u32_qwen4("G4_QWEN4_EC_SNAP_STEPS", 16u))),
          allres_sample_mask_(env_u32_qwen4("G4_QWEN4_EC_ALLRES_SAMPLE_MASK", 7u)),
          prefill_warm_cap_(env_u32_qwen4("G4_QWEN4_EC_PREFILL_WARM_CAP", 8u)),
          // Opt-in (=1): wins -50..-67 us/tok across 6/6 paired ABBA 5-trial runs (189.43 tok/s short /
          // 181.76 tok/s ctx=2052) and passes all WMMA Gate 3 modes (c=512/1024/2048, ctx=200k),
          // but kept default OFF (=0) because sequential c=128 Case1 KLD is bimodal (0.052..0.159 > 0.10).
          use_hc_epilogue_(env_flag_qwen4("G4_QWEN4_HC_EPILOGUE", false)),
          use_gdn_state_bf16_(resolve_gdn_state_bf16_qwen4()) {
        profile_.op_profile_enabled = env_flag_qwen4("G4_QWEN4_PROFILE", false);
        profile_.summary_enabled = profile_.op_profile_enabled || env_flag_qwen4("G4_QWEN4_PROFILE_SUMMARY", false);
        if (const char* jp = std::getenv("G4_QWEN4_PROFILE_JSON"); jp && *jp) {
            profile_.json_path = jp;
        }
        if (profile_.op_profile_enabled) {
            // Per-op HIP event profiling runs eagerly so each component can be timed cleanly.
            use_graph_ = false;
        }

        // Query GPU constant wall-clock rate for wall_clock64() PLE stall instrumentation.
        {
            int dev = 0;
            int wclk_khz = 0;
            if (hipGetDevice(&dev) == hipSuccess &&
                hipDeviceGetAttribute(&wclk_khz, hipDeviceAttributeWallClockRate, dev) == hipSuccess &&
                wclk_khz > 0) {
                wall_clock_khz_ = static_cast<double>(wclk_khz);
            }
        }

        // Pre-reserve PLE miss & dedup buffers (up to 32 verify tokens x 16 heads) for zero per-step host alloc.
        const size_t ple_reserve_slots = size_t(kDFlash2MaxBatchTokens) * kPleNumHeads;
        ple_miss_jobs_.reserve(ple_reserve_slots);
        ple_miss_raw_.reserve(ple_reserve_slots * qwen4::kPleMaxReadBytes);
        pf_ple_sorted_u64_.reserve(ple_reserve_slots);
        pf_ple_unique_ids_.reserve(ple_reserve_slots);
        pf_ple_unique_group_off_.reserve(ple_reserve_slots + 1u);

        // Check device memory headroom before allocating.
        size_t free_bytes = 0, total_bytes = 0;
        hip_check(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo");
        const uint64_t avail = options_.vram_budget_bytes
            ? std::min<uint64_t>(options_.vram_budget_bytes, static_cast<uint64_t>(free_bytes))
            : static_cast<uint64_t>(free_bytes);
        const uint64_t mtp_bytes = plus64(inspection_.mtp_weight_bytes, inspection_.mtp_scratch_bytes);
        const uint64_t avail_for_backbone = (avail > mtp_bytes) ? (avail - mtp_bytes) : 0ull;
        vision_borrow_target_bytes_ = std::min<uint64_t>(
            options_.vision_dynamic_borrow_bytes, qwen4::VisionExpertLender::kMaxBorrowBytes);
        const bool manual = options_.offload_experts_per_layer != 0;
        const bool automatic = !manual && options_.auto_offload && inspection_.total_bytes() > avail_for_backbone;
        if (manual || automatic) {
            const bool elastic = automatic && options_.elastic_offload && env_flag_qwen4("G4_ELASTIC_OFFLOAD", true);
            if (elastic && !options_.effective_paged_kv()) {
                options_.paged_kv = true;
                inspection_ = inspect_qwen4_35b(r, options_);
            }
            qwen4::ExpertOffload::Strides strides{};
            for (const auto& t : r.tensors()) {
                uint32_t layer;
                std::string_view tail;
                if (parse_block_tensor(t.name, layer, tail) && layer < kTrunkLayers && is_routed_expert_tail(tail))
                    strides[layer][expert_plane(tail)] = t.byte_size / kExperts;
            }
            const bool need_prefill_dma = (options_.prefill_backend != PrefillBackend::sequential);
            offload_ = std::make_unique<qwen4::ExpertOffload>(inspection_, strides, avail_for_backbone,
                options_.offload_experts_per_layer, elastic, automatic, need_prefill_dma,
                qwen4::qsa_kv_page_bytes(options_.effective_kv_k_format()),
                qwen4::qsa_kv_page_bytes(options_.effective_kv_v_format()),
                vision_borrow_target_bytes_);
        }
        require_memory(inspection_, avail_for_backbone);
        if (vision_borrow_target_bytes_ > 0u) {
            int cur_dev = 0;
            hip_check(hipGetDevice(&cur_dev), "hipGetDevice (vision lender)");
            if (offload_ && offload_->elastic()) {
                if (vision_lender_.init(cur_dev)) {
                    const auto fhs = offload_->export_fixed_handles_for_vision();
                    for (const auto& fh : fhs) {
                        vision_lender_.register_external_chunk(fh.va, fh.bytes, fh.handle);
                        if (vision_lender_.capacity_bytes() >= vision_borrow_target_bytes_) break;
                    }
                }
            } else {
                // Always back tail routed-expert planes with VMM handles when --vision dynamic is enabled
                // (0% decode overhead, 0 B host backup until borrowed) so acquire_vision_arena() can fall
                // back to VMM expert borrowing even if free VRAM drops after startup (e.g. graph capture,
                // post-init attach_mtp, or concurrent GPU consumers).
                if (vision_lender_.init(cur_dev)) {
                    vision_lender_want_vmm_planes_ = true;
                }
            }
        }
        if (offload_) {
            const auto hw = std::max(1u, std::thread::hardware_concurrency());
            const unsigned threads = options_.cpu_threads ? options_.cpu_threads :
                std::min(default_cpu_moe_threads(), std::max(1u, hw - 1));
            expert_cpu_ = std::make_unique<CpuMoePool>(threads);
            cpu_batch_ = std::make_unique<qwen4::CpuExpertBatch>();
            inspection_.cpu_threads = expert_cpu_->num_threads();
            inspection_.cpu_isa = cpu_moe_isa_name(expert_cpu_->isa());
        }

        // Ensure vendored IQ/MXFP4 LUT device symbols are initialized before any HIP graph capture.
        (void)quant::get_device_luts();

        stream_.create(hipStreamNonBlocking);
        aux_stream_.create(hipStreamNonBlocking);
        ple_h2d_stream_.create(hipStreamNonBlocking);
        if (offload_) {
            ev_cpu_input_.create(hipEventDisableTiming);
            dma_stream_.create(hipStreamNonBlocking);
            ev_decode_compute_done_.create(hipEventDisableTiming);
            ev_decode_hits_snap_.create(hipEventDisableTiming);
            if (offload_->dma_batch() > 0u) {
                ev_pf_off_ready_.create(hipEventDisableTiming);
                ev_dma_ready_[0].create(hipEventDisableTiming);
                ev_dma_ready_[1].create(hipEventDisableTiming);
                ev_dma_done_[0].create(hipEventDisableTiming);
                ev_dma_done_[1].create(hipEventDisableTiming);
            }
        }
        ev_fork_.create(hipEventDisableTiming);
        ev_join_.create(hipEventDisableTiming);
        ev_l0_done_.create(hipEventDefault);
        ev_ple_h2d_done_.create(hipEventDefault);
        ev_pf_ple_h2d_done_[0].create(hipEventDisableTiming);
        ev_pf_ple_h2d_done_[1].create(hipEventDisableTiming);
        ev_pf_tok_h2d_[0].create(hipEventDisableTiming);
        ev_pf_tok_h2d_[1].create(hipEventDisableTiming);
        ev_ple_consumed_.create(hipEventDisableTiming);
        ev_l1_start_.create(hipEventDefault);
        ev_step_start_.create(hipEventDefault);
        ev_step_end_.create(hipEventDefault);
        if (profile_.op_profile_enabled) {
            pending_op_timings_.reserve(1024u);
            op_ev_pool_.reserve(2048u);
        }

        // Load PLE hash configuration and stop token IDs from GGUF metadata.
        load_ple_config_and_stops(r);

        // Open Shard 2 independently for lock-free 8-thread pread (zero mmap faults).
        init_ple_reader(r);

        // Upload Shard 1 weights via streamed 64 MiB pinned staging + drop_tensor_cache.
        upload_weights(r);
        has_mixed_moe_gate_up_ = std::any_of(layers_.begin(), layers_.end(), [](const auto& layer) {
            return layer.ffn_gate_exps.dtype != layer.ffn_up_exps.dtype;
        });
        if (!options_.lora_path.empty()) {
            const LoraFile adapter(options_.lora_path, options_.lora_scale, "qwen4exp");
            const auto& pair = qwen4_lora_output(adapter);
            if (pair.active()) {
                output_lora_ = LoraDevicePair(pair);
                output_lora_z_ = DevBuffer(pair.z_bytes(kOutputLoraRows));
            }
        }

        // Allocate per-session recurrent GDN + PLE + QSA tail state and full-attention KV/indexer caches.
        allocate_state_and_kv();

        // Allocate decode workspace, sampling workspace, and optional prefill workspace + QuantBlas.
        allocate_workspaces();

        // Initialize per-session tracking state.
        positions_.assign(options_.sessions, 0u);
        rope_pos_.assign(options_.sessions, 0u);
        pending_pool_pos0_.assign(options_.sessions, std::array<uint32_t, 3>{0u, 0u, 0u});
        dflash2_native_only_.fill(false);
        failed_sessions_.assign(options_.sessions, false);
        session_sampling_.assign(options_.sessions, options_.sampling);
        recent_tokens_.resize(options_.sessions);
        for (auto& rt : recent_tokens_) rt.reserve(kRecentTokenCapacity);
        ple_hist_.resize(options_.sessions);
        for (uint32_t s = 0; s < options_.sessions; ++s) {
            reset_session_buffers(s);
        }
        hip_check(hipStreamSynchronize(stream_.s), "init sync");

        if (offload_) {
            init_offload_runtime();
        }
        dflash2_profile_enabled_ = env_flag_qwen4("G4_DFLASH2_PROFILE", false);
        if (!options_.dflash2_model_path.empty()) {
            GgufReader df_reader(options_.dflash2_model_path);
            attach_dflash2_impl(df_reader);
        }
        log_dtype_coverage_summary();
        healthy_.store(true, std::memory_order_release);
    }

    ~Qwen4_35B_Engine() override {
        healthy_.store(false, std::memory_order_release);
        if (h_ple_mailbox_ != nullptr) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            __atomic_store_n(&h_ple_mailbox_->abort_flag, 1u, __ATOMIC_RELEASE);
        }
        signal_offload_mailbox_abort(true);
        if (ple_pool_) ple_pool_->drain_all_nothrow();
        if (stream_.s) (void)hipStreamSynchronize(stream_.s);
        if (aux_stream_.s) (void)hipStreamSynchronize(aux_stream_.s);
        if (dma_stream_.s) (void)hipStreamSynchronize(dma_stream_.s);
        if (ple_h2d_stream_.s) (void)hipStreamSynchronize(ple_h2d_stream_.s);
        vision_lender_.teardown();
        if (offload_) offload_->cancel_pending_promotion(true);
        stop_offload_mailbox_thread();
        free_offload_mailbox();
        dump_profile_if_requested();
        dump_dflash2_profile_if_requested();
    }

    const ModelInspection& inspection() const override { return inspection_; }
    bool healthy() const noexcept override {
        return healthy_.load(std::memory_order_acquire) &&
               !(offload_ && offload_->unhealthy()) &&
               !vision_lender_.unhealthy();
    }

    uint32_t used_kv_pages() const noexcept {
        return (total_kv_pages_ > free_kv_pages_.size())
            ? static_cast<uint32_t>(total_kv_pages_ - free_kv_pages_.size())
            : 0u;
    }

    Model::ElasticStats elastic_stats() const override {
        auto stats = offload_ ? offload_->stats() : Model::ElasticStats{};
        stats.cpu_expert_calls = cpu_expert_calls_.load(std::memory_order_relaxed);
        return stats;
    }
    Model::ExpertCacheStats expert_cache_stats() const override {
        Model::ExpertCacheStats out{};
        if (!offload_) return out;
        const auto t = offload_->telemetry_snapshot();
        out.active = true;
        out.placement_gen = t.placement_gen;
        out.total_swaps = t.total_swaps;
        out.mirror_verified_swaps = t.mirror_verified_swaps;
        out.d2h_snapshot_swaps = t.d2h_snapshot_swaps;
        out.online_enqueued = t.online_enqueued;
        out.online_committed = t.online_committed;
        out.online_cancelled = t.online_cancelled;
        out.online_skipped_busy = t.online_skipped_busy;
        out.online_failed_restored = t.online_failed_restored;
        out.online_failed_corrupt = t.online_failed_corrupt;
        out.prefill_routed_assignments = t.prefill_routed_assignments;
        out.decode_routed_assignments = t.decode_routed_assignments;
        out.decode_gpu_assignments = t.decode_gpu_assignments;
        out.decode_cpu_assignments = t.decode_cpu_assignments;
        out.prefill_dma_assignments = t.prefill_dma_assignments;
        out.decode_token_layers_total = t.decode_token_layers_total;
        out.decode_token_layers_with_cpu = t.decode_token_layers_with_cpu;
        out.h2d_bytes_swap = t.h2d_bytes_swap;
        out.d2h_bytes_swap = t.d2h_bytes_swap;
        out.h2d_bytes_online = t.h2d_bytes_online;
        out.d2d_bytes_online = t.d2d_bytes_online;
        out.vmm_evict_d2h_bytes = t.vmm_evict_d2h_bytes;
        out.vmm_promote_h2d_bytes = t.vmm_promote_h2d_bytes;
        out.online_staging_bytes = t.online_staging_bytes;
        out.pinned_mirror_bytes = t.pinned_mirror_bytes;
        out.fixed_expert_bytes = t.fixed_expert_bytes;
        out.mapped_kv_bytes = t.mapped_kv_bytes;
        out.available_handles = t.available_handles;
        out.vmm_cross_layer_swaps = t.vmm_cross_layer_swaps;
        out.mailbox_wait_us = t.mailbox_wait_us;
        out.online_commit_us = t.online_commit_us;
        out.rebalance_us = t.rebalance_us;
        out.unhealthy = t.unhealthy;
        const auto& hc = offload_->hot_counts();
        out.layer_hot_counts.assign(hc.begin(), hc.end());
        return out;
    }
    std::optional<std::chrono::steady_clock::time_point> elastic_reclaim_deadline() const noexcept override {
        if (!healthy() || !offload_ || !offload_->elastic()) return {};
        return offload_->deadline(used_page_end_, used_kv_pages());
    }
    uint32_t reclaim_elastic_expert_slabs(bool force) override {
        require_no_vision_lease();
        if (!healthy() || !offload_ || !offload_->elastic()) return 0;
        if (!force && !elastic_reclaim_deadline()) return 0;
        try {
            quiesce_offload_streams();
            fold_gpu_offload_hits();
            offload_->cancel_pending_promotion(true);
            const uint32_t promoted = offload_->reclaim(used_page_end_, used_kv_pages(), force);
            if (promoted > 0u) {
                sync_offload_device_tables();
                sync_offload_graph_signature();
            }
            return promoted;
        } catch (...) {
            healthy_.store(false, std::memory_order_release);
            throw;
        }
    }
    uint32_t rebalance_expert_cache() override {
        require_no_vision_lease();
        if (!healthy() || !offload_) return 0;
        try {
            quiesce_offload_streams();
            fold_gpu_offload_hits();
            offload_->cancel_pending_promotion(true);
            const uint32_t swaps = offload_->rebalance();
            if (offload_->unhealthy()) {
                healthy_.store(false, std::memory_order_release);
                throw std::runtime_error("Qwen4-35B expert cache became unhealthy during rebalance");
            }
            if (swaps > 0u) {
                sync_offload_device_tables();
                sync_offload_graph_signature();
            }
            return swaps;
        } catch (...) {
            healthy_.store(false, std::memory_order_release);
            throw;
        }
    }
    uint32_t rebalance_vmm_cross_layer(uint32_t max_moves) override {
        require_no_vision_lease();
        if (!healthy() || !offload_ || !offload_->elastic() || max_moves == 0u) return 0;
        try {
            quiesce_offload_streams();
            fold_gpu_offload_hits();
            offload_->cancel_pending_promotion(true);
            const uint32_t moves = offload_->rebalance_vmm_cross_layer(used_page_end_, max_moves);
            if (offload_->unhealthy()) {
                healthy_.store(false, std::memory_order_release);
                throw std::runtime_error("Qwen4-35B expert cache became unhealthy during VMM cross-layer rebalance");
            }
            if (moves > 0u) {
                sync_offload_device_tables();
                sync_offload_graph_signature();
            }
            return moves;
        } catch (...) {
            healthy_.store(false, std::memory_order_release);
            throw;
        }
    }

    Model::PagedKvStats paged_kv_stats() const override {
        Model::PagedKvStats st{};
        st.enabled = paged_kv_;
        st.page_tokens = kKvPageTokens;
        st.total_pages = total_kv_pages_;
        st.free_pages = static_cast<uint32_t>(free_kv_pages_.size());
        st.session_pages.resize(options_.sessions, 0u);
        if (paged_kv_) {
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                st.session_pages[s] = static_cast<uint32_t>(session_pages_[s].size());
            }
        }
        return st;
    }

    void set_sampling(const SamplingOptions& sampling) override {
        validate_sampling_options_qwen4(sampling);
        for (uint32_t s = 0; s < options_.sessions; ++s) {
            session_sampling_[s] = sampling;
        }
        invalidate_graphs();
    }

    void set_session_sampling(uint32_t session, const SamplingOptions& sampling) override {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        validate_sampling_options_qwen4(sampling);
        session_sampling_[session] = sampling;
        invalidate_graphs();
    }

    SamplingOptions session_sampling(uint32_t session) const override {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        return session_sampling_[session];
    }

    void reset(uint32_t session) override {
        require_healthy();
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        flush_dflash2_async();
        hip_check(hipStreamSynchronize(stream_.s), "reset sync");
        release_session_pages(session);
        reset_session_buffers(session);
        positions_[session] = 0u;
        rope_pos_[session] = 0u;
        pending_pool_pos0_[session] = {0u, 0u, 0u};
        dflash2_native_only_[session] = false;
        failed_sessions_[session] = false;
        recent_tokens_[session].clear();
        ple_hist_[session].reset();
        if (dflash2_) {
            dflash2_->reset_session(static_cast<int>(session));
            pending_draft_[session].clear();
            pending_batch_draft_.clear();
            if (session < dflash2_ema_accept_.size()) dflash2_ema_accept_[session] = 3.0f;
        }
        valid_logits_ = false;
        batch_rows_ = 0u;
        hip_check(hipStreamSynchronize(stream_.s), "reset post-sync");
        if (offload_) {
            const bool any_live = std::any_of(positions_.begin(), positions_.end(), [](uint32_t p) { return p > 0u; });
            if (!any_live) {
                offload_->cancel_pending_promotion(true);
            }
        }
    }

    void attach_mtp(const GgufReader& mtp_gguf, const MtpOptions& opts = {}) override {
        (void)opts;
        require_healthy();
        if (!is_dflash2_model(mtp_gguf)) {
            throw std::invalid_argument(
                "Qwen4-35B-A3B only supports DFlash 2 draft checkpoints (general.architecture='dflash' + selector_hidden.weight)");
        }
        flush_dflash2_async();
        hip_check(hipStreamSynchronize(stream_.s), "attach_dflash2 pre-sync");
        attach_dflash2_impl(mtp_gguf);
    }

    bool has_mtp() const noexcept override { return dflash2_ != nullptr; }

    MtpStats mtp_stats() const override {
        MtpStats s{};
        if (!dflash2_) return s;
        s.attached = true;
        s.draft_tokens = kDFlash2DraftTokens;
        s.weight_bytes = inspection_.mtp_weight_bytes;
        s.scratch_bytes = inspection_.mtp_scratch_bytes;
        s.rounds = dflash2_rounds_;
        s.drafted_tokens = dflash2_drafted_;
        s.accepted_tokens = dflash2_accepted_;
        s.emitted_tokens = dflash2_emitted_;
        s.acceptance_rate = (dflash2_drafted_ > 0u)
            ? static_cast<double>(dflash2_accepted_) / static_cast<double>(dflash2_drafted_)
            : 0.0;
        s.avg_tokens_per_round = (dflash2_rounds_ > 0u)
            ? static_cast<double>(dflash2_emitted_) / static_cast<double>(dflash2_rounds_)
            : 0.0;
        return s;
    }

    uint32_t local_cache_capacity() const override { return 0u; }
    uint32_t multimodal_staging_capacity() const noexcept override { return 0u; }
    uint32_t hidden_dim() const noexcept override { return kH; }
    hipStream_t execution_stream() const noexcept override { return stream_.s; }

    Model::VisionArenaLease acquire_vision_arena(size_t bytes, hipStream_t stream) override {
        require_healthy();
        if (prefill_in_progress_) {
            throw std::logic_error("cannot acquire a dynamic vision arena during Qwen4-35B prefill");
        }
        flush_dflash2_async();
        if (stream_.s) hip_check(hipStreamSynchronize(stream_.s), "vision borrow sync stream");
        if (aux_stream_.s) hip_check(hipStreamSynchronize(aux_stream_.s), "vision borrow sync aux");
        if (dma_stream_.s) hip_check(hipStreamSynchronize(dma_stream_.s), "vision borrow sync dma");
        if (offload_) {
            wait_offload_mailbox_quiescent();
            offload_->cancel_pending_promotion(true);
        }
        const uint64_t cur_gen = offload_ ? offload_->placement_gen() : 0ull;
        const bool force_borrow = env_flag_qwen4("G4_VISION_DYNAMIC_FORCE_BORROW", false);
        try {
            return vision_lender_.acquire(bytes, cur_gen, stream ? stream : stream_.s, force_borrow);
        } catch (...) {
            if (vision_lender_.unhealthy()) {
                healthy_.store(false, std::memory_order_release);
                if (offload_) offload_->mark_unhealthy();
            }
            throw;
        }
    }

    void release_vision_arena(Model::VisionArenaLease& lease, hipStream_t stream) noexcept override {
        if (!lease.active) return;
        const bool ok = vision_lender_.release(stream ? stream : stream_.s);
        lease = {};
        if (!ok) {
            healthy_.store(false, std::memory_order_release);
            if (offload_) offload_->mark_unhealthy();
        }
    }

    Model::VisionArenaStats vision_arena_stats() const override {
        return vision_lender_.stats();
    }

    bool can_truncate(uint32_t session, uint32_t new_position) const override {
        if (session >= options_.sessions || failed_sessions_[session]) return false;
        if (new_position > positions_[session]) return false;
        return (new_position == positions_[session]) || (new_position == 0u);
    }

    void truncate(uint32_t session, uint32_t new_position,
                  std::span<const uint32_t> retained_prefix_tail = {}) override {
        (void)retained_prefix_tail;
        require_healthy();
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("cannot truncate failed session; reset required");
        if (new_position > positions_[session]) throw std::invalid_argument("truncate position exceeds session length");
        if (new_position == positions_[session]) return;
        if (new_position == 0u) {
            reset(session);
            return;
        }
        throw std::logic_error(
            "Qwen4-35B-A3B cannot truncate recurrent GDN/PLE state to non-zero position without a state snapshot");
    }

    uint32_t position(uint32_t session) const override {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        return positions_[session];
    }

    bool is_stop(uint32_t token) const noexcept override {
        return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
    }

    uint32_t step(uint32_t session, uint32_t token) override {
        require_healthy();
        flush_dflash2_async();
        if (dflash2_ && session < pending_draft_.size()) pending_draft_[session].clear();
        return run_decode_single(session, token, /*want_sample=*/true);
    }

    std::vector<uint32_t> step_burst(uint32_t session, uint32_t token, uint32_t max_remaining) override {
        require_healthy();
        if (max_remaining == 0u) return {};
        if (!dflash2_ || (session < options_.sessions &&
                          (dflash2_native_only_[session] || session_needs_custom_rope(session)))) {
            return {step(session, token)};
        }
        return run_dflash2_step_burst(session, token, max_remaining);
    }

    std::vector<uint32_t> step_batch(std::span<const DecodeInput> inputs) override {
        return step_batch_impl(inputs, /*want_logits=*/true);
    }

    std::vector<uint32_t> step_batch_impl(std::span<const DecodeInput> inputs, bool want_logits) {
        require_healthy();
        flush_dflash2_async();
        if (dflash2_) {
            for (const auto& in : inputs) {
                if (in.session < pending_draft_.size()) pending_draft_[in.session].clear();
            }
        }
        if (inputs.empty() || inputs.size() > options_.sessions) {
            throw std::invalid_argument("step_batch size must be in 1..sessions");
        }
        if (inputs.size() == 1u) {
            return {run_decode_single(inputs[0].session, inputs[0].token, /*want_sample=*/true)};
        }
        std::array<bool, kMaxSessions> seen{};
        std::vector<std::pair<uint32_t, uint32_t>> page_reqs;
        page_reqs.reserve(inputs.size());
        for (const auto& in : inputs) {
            if (in.session >= options_.sessions || seen[in.session]) {
                throw std::invalid_argument("duplicate or out-of-range session in step_batch");
            }
            seen[in.session] = true;
            if (failed_sessions_[in.session]) {
                throw std::logic_error("reset failed session before decode");
            }
            if (in.token >= kVocab) throw std::invalid_argument("token ID outside vocabulary");
            if (positions_[in.session] >= options_.context) {
                throw std::invalid_argument("session exceeded configured context");
            }
            page_reqs.emplace_back(in.session, positions_[in.session] + 1u);
        }
        (void)required_kv_pages(page_reqs);

        const int B = static_cast<int>(inputs.size());
        std::array<uint32_t, kMaxSessions> sess_ids{};
        std::array<int32_t, kMaxSessions * kPleNumHeads> row_ids{};
        std::array<qwen4::PleTokenHistory, kMaxSessions> saved_hist{};
        std::array<std::array<uint32_t, 3>, kMaxSessions> step_pool_pos0{};
        bool any_custom_rope = false;
        for (int b = 0; b < B; ++b) {
            const uint32_t s = inputs[b].session;
            sess_ids[b] = s;
            h_sess_ids_[b] = s;
            h_tokens_[b] = inputs[b].token;
            h_positions_[b] = positions_[s];
            const uint32_t rp = rope_pos_[s];
            step_pool_pos0[b] = ((positions_[s] & 3u) == 0u)
                ? std::array<uint32_t, 3>{rp, rp, rp}
                : pending_pool_pos0_[s];
            if (session_needs_custom_rope(s)) any_custom_rope = true;
            saved_hist[b] = ple_hist_[s];
            const int32_t tok_i32 = static_cast<int32_t>(inputs[b].token);
            qwen4::compute_ple_row_ids(&tok_i32, 1, ple_hist_[s], ple_cfg_,
                                       row_ids.data() + static_cast<size_t>(b) * kPleNumHeads);
        }

        const bool all_greedy = all_rows_greedy(sess_ids.data(), B);
        bool any_pen_cfg = false;
        for (int b = 0; b < B; ++b) {
            if (session_sampling_[sess_ids[b]].has_penalties()) {
                any_pen_cfg = true;
                break;
            }
        }
        const bool fast_argmax = !want_logits && all_greedy && !any_pen_cfg &&
            is_lm_head_fused_argmax_supported() &&
            (sample_ws_bytes_ >= static_cast<size_t>(B) * 192u * (sizeof(float) + sizeof(int32_t)));

        valid_logits_ = false;
        batch_rows_ = 0u;
        PleDrainGuard ple_guard;
        try {
            // Deduplicated 16-thread async PLE fetch across all B sessions overlapped with Embed + Layer 0.
            const uint64_t ple_gen = start_ple_fetch_verify(row_ids.data(), B, h_ple_emb_);
            if (ple_gen != 0) ple_guard.arm(ple_pool_.get(), ple_gen);

            // Let the independent n-gram workers fetch while an elastic boundary migrates experts.
            ensure_kv_pages_batch(page_reqs);
            const bool mb_used = offload_decode_path() && offload_mailbox_enabled_;
            const uint64_t mb_cpu_0 = mb_cpu_assign_.load(std::memory_order_relaxed);
            const uint64_t mb_tl_0 = mb_tok_layers_with_cpu_.load(std::memory_order_relaxed);
            eager_step_cpu_assign_ = 0u;
            eager_step_tl_cpu_ = 0u;
            eager_step_counted_routes_ = 0u;
            OffloadMailboxWakeGuard mb_guard(*this, mb_used && offload_->cold_experts() > 0u);

            hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, size_t(B) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch tokens H2D");
            hip_check(hipMemcpyAsync(d_positions_, h_positions_, size_t(B) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch pos H2D");
            hip_check(hipMemcpyAsync(d_sess_ids_, h_sess_ids_, size_t(B) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch sess_ids H2D");
            if (any_custom_rope) {
                ensure_mm_rope_buffers();
                for (int b = 0; b < B; ++b) {
                    const uint32_t s = sess_ids[b];
                    h_dec_rope_pos_[b] = rope_pos_[s];
                    h_dec_pool_pos0_thw_[size_t(b) * 3u + 0u] = step_pool_pos0[b][0];
                    h_dec_pool_pos0_thw_[size_t(b) * 3u + 1u] = step_pool_pos0[b][1];
                    h_dec_pool_pos0_thw_[size_t(b) * 3u + 2u] = step_pool_pos0[b][2];
                }
                hip_check(hipMemcpyAsync(d_dec_rope_pos_, h_dec_rope_pos_.data(),
                                         size_t(B) * sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "batch rope_pos H2D");
                hip_check(hipMemcpyAsync(d_dec_pool_pos0_thw_, h_dec_pool_pos0_thw_.data(),
                                         size_t(B) * 3u * sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "batch pool_pos0 H2D");
            }

            // Record input tokens for penalties and stage sampling configs before Part B graph launch.
            for (int b = 0; b < B; ++b) {
                record_recent_token(sess_ids[b], inputs[b].token);
            }
            const bool any_pen = (!fast_argmax && (!all_greedy || any_pen_cfg))
                ? prepare_sampling_rows(std::span<const uint32_t>(sess_ids.data(), B))
                : false;

            // Embed + Layer 0 (HIP-Graph captured for B=2..4)
            launch_or_capture_batch_a(sess_ids.data(), B);

            // Finish PLE fetch + async H2D + stream wait
            finish_ple_fetch_and_h2d_verify(ple_gen, B, h_ple_emb_, d_ple_emb_);
            ple_guard.disarm();
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "wait ple h2d");

            // PLE + Layers 1..39 + Output HC + LM Head + Sample/Argmax (HIP-Graph captured!)
            launch_or_capture_batch_b(sess_ids.data(), B, want_logits, fast_argmax, any_pen, all_greedy, any_custom_rope);

            hip_check(hipMemcpyAsync(h_next_, d_next_, size_t(B) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "batch next D2H");
            if (mb_used && h_offload_timeout_) {
                *h_offload_timeout_ = 0u;
                hip_check(hipMemcpyAsync(h_offload_timeout_, d_timeout_flag_, sizeof(uint32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "batch offload timeout D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "batch sync");
            if (mb_used && h_offload_timeout_ && *h_offload_timeout_ != 0u) {
                healthy_.store(false, std::memory_order_release);
                throw std::runtime_error("Qwen4-35B offload mailbox failed during batch decode");
            }

            std::vector<uint32_t> out(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                const int32_t chosen = h_next_[b];
                if (chosen < 0 || chosen >= int32_t(kVocab)) {
                    throw std::runtime_error("nonfinite Qwen4-35B batch decode logits");
                }
                out[b] = static_cast<uint32_t>(chosen);
                pending_pool_pos0_[sess_ids[b]] = step_pool_pos0[b];
                positions_[sess_ids[b]] += 1u;
                rope_pos_[sess_ids[b]] += 1u;
            }
            if (want_logits) {
                valid_logits_ = true;
                batch_rows_ = static_cast<uint32_t>(B);
            }
            if (offload_) {
                const uint64_t total_assign = uint64_t(kTrunkLayers) * kExpertsUsed * uint64_t(B);
                const uint64_t cpu_assign = mb_used
                    ? (mb_cpu_assign_.load(std::memory_order_acquire) - mb_cpu_0)
                    : eager_step_cpu_assign_;
                const uint64_t tl_cpu = mb_used
                    ? (mb_tok_layers_with_cpu_.load(std::memory_order_acquire) - mb_tl_0)
                    : eager_step_tl_cpu_;
                const uint64_t gpu_assign = (total_assign > cpu_assign) ? (total_assign - cpu_assign) : 0u;
                offload_->record_decode_routing(gpu_assign, cpu_assign, uint64_t(kTrunkLayers) * uint64_t(B), tl_cpu);
                if (eager_step_counted_routes_ > 0u) {
                    (void)offload_->maybe_age_decode_hits(eager_step_counted_routes_);
                }
                service_expert_cache_boundary();
            }
            return out;
        } catch (...) {
            if (offload_mailbox_enabled_) signal_offload_mailbox_abort(true);
            for (int b = 0; b < B; ++b) {
                ple_hist_[sess_ids[b]] = saved_hist[b];
                failed_sessions_[sess_ids[b]] = true;
            }
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            if (offload_mailbox_enabled_) {
                wait_offload_mailbox_quiescent();
                if (healthy()) signal_offload_mailbox_abort(false);
            }
            throw;
        }
    }

    std::vector<uint32_t> decode_fixed(uint32_t session, uint32_t input_token, uint32_t steps) override {
        require_healthy();
        flush_dflash2_async();
        if (dflash2_ && session < pending_draft_.size()) pending_draft_[session].clear();
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (steps == 0u) throw std::invalid_argument("decode_fixed requires steps > 0");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before decode");
        if (input_token >= kVocab || steps > options_.context - positions_[session]) {
            throw std::invalid_argument("decode_fixed exceeds capacity");
        }
        std::vector<uint32_t> out;
        out.reserve(steps);
        uint32_t tok = input_token;
        for (uint32_t i = 0; i < steps; ++i) {
            tok = run_decode_single(session, tok, /*want_sample=*/true);
            out.push_back(tok);
        }
        return out;
    }

    std::vector<float> batch_logits() const override {
        if (!batch_rows_) throw std::logic_error("no completed batch logits");
        std::vector<float> result(size_t(batch_rows_) * kVocab);
        hip_check(hipMemcpy(result.data(), d_logits_, result.size() * sizeof(float), hipMemcpyDeviceToHost),
                  "batch_logits D2H");
        return result;
    }

    uint32_t prefill(uint32_t session, std::span<const uint32_t> tokens,
                     std::span<float> raw_logits = {}) override {
        return run_prefill_impl(session, tokens, raw_logits, nullptr);
    }

    uint32_t prefill_with_logits(uint32_t session, std::span<const uint32_t> tokens,
                                 const PrefillLogitSink& sink) override {
        if (!sink) throw std::invalid_argument("prefill_with_logits requires a non-null sink");
        return run_prefill_impl(session, tokens, {}, &sink);
    }

    uint32_t prefill_multimodal(uint32_t session,
                                std::span<const uint32_t> tokens,
                                std::span<const ImageEmbeddingSpan> image_spans,
                                std::span<float> raw_logits = {}) override {
        if (image_spans.empty()) {
            return prefill(session, tokens, raw_logits);
        }
        require_healthy();
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before prefill_multimodal");
        if (!raw_logits.empty() && raw_logits.size() != kVocab) {
            throw std::invalid_argument("prefill_multimodal raw_logits must match vocabulary size");
        }
        if (options_.prefill_backend == PrefillBackend::sequential || pf_cap_ == 0u) {
            throw std::invalid_argument(
                "Qwen4-35B-A3B multimodal prefill requires a non-sequential prefill backend (e.g. wmma or rocblas)");
        }
        const uint32_t start = positions_[session];
        validate_request(options_.context - start, tokens, 0, kVocab);
        const uint32_t max_img_tok = options_.vision_max_tokens > 0u ? options_.vision_max_tokens : 4096u;
        for (size_t i = 0; i < image_spans.size(); ++i) {
            const auto& sp = image_spans[i];
            if (sp.kind == MediaKind::audio) {
                throw std::invalid_argument("Qwen4-35B-A3B: audio embeddings are not supported in this build");
            }
            if (sp.kind == MediaKind::video) {
                throw std::invalid_argument("Qwen4-35B-A3B: video embeddings are not supported in this build");
            }
            if (sp.kind != MediaKind::image) {
                throw std::invalid_argument("Qwen4-35B-A3B: unsupported media kind in prefill_multimodal");
            }
            if (sp.token_count == 0u) {
                throw std::invalid_argument("Qwen4-35B-A3B: image span token_count must be > 0");
            }
            if (sp.token_count > max_img_tok) {
                throw std::invalid_argument("Qwen4-35B-A3B: image span token_count exceeds vision_max_tokens");
            }
            if (sp.embedding_dim != kH) {
                throw std::invalid_argument("Qwen4-35B-A3B: image span embedding_dim must equal 2048");
            }
            if ((sp.host_embeddings != nullptr) == (sp.device_embeddings != nullptr)) {
                throw std::invalid_argument(
                    "Qwen4-35B-A3B: image span must set exactly one of host_embeddings or device_embeddings");
            }
            if (sp.token_offset > tokens.size() || sp.token_count > tokens.size() - sp.token_offset) {
                throw std::invalid_argument("Qwen4-35B-A3B: image span out of tokens range");
            }
            if (i > 0u) {
                const auto& prev = image_spans[i - 1u];
                if (prev.token_offset + prev.token_count > sp.token_offset) {
                    throw std::invalid_argument("Qwen4-35B-A3B: image spans must be sorted and non-overlapping");
                }
            }
            if (sp.grid_t != 1u || sp.grid_h == 0u || sp.grid_w == 0u ||
                uint64_t(sp.grid_h) * uint64_t(sp.grid_w) != uint64_t(sp.token_count)) {
                throw std::invalid_argument(
                    "Qwen4-35B-A3B: image span requires grid_t==1, grid_h>0, grid_w>0, and grid_h*grid_w==token_count");
            }
            for (uint32_t k = 0u; k < sp.token_count; ++k) {
                if (tokens[size_t(sp.token_offset) + size_t(k)] != kQwen4ImagePadTokenId) {
                    throw std::invalid_argument(
                        "Qwen4-35B-A3B: image span tokens must all be <|image_pad|> (248056)");
                }
            }
        }
        return run_prefill_impl(session, tokens, raw_logits, nullptr, image_spans);
    }

    uint32_t sample_prefill_logits(uint32_t session, std::span<const float> raw_logits) override {
        require_healthy();
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        const uint32_t pos = positions_[session];
        if (!pos || failed_sessions_[session]) throw std::logic_error("no committed prompt for sampling");
        if (raw_logits.size() != kVocab) throw std::invalid_argument("prefill logits must match vocabulary size");
        valid_logits_ = false;
        batch_rows_ = 0u;
        try {
            const uint32_t sess = session;
            const bool any_pen = prepare_sampling_rows(std::span<const uint32_t>(&sess, 1));
            hip_check(hipMemcpyAsync(d_logits_, raw_logits.data(), raw_logits.size_bytes(),
                                     hipMemcpyHostToDevice, stream_.s), "sample_prefill H2D");
            launch_sampling(1, any_pen, session_sampling_[session].is_greedy(), nullptr, pos - 1u);
            h_next_[0] = -1;
            hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_.s),
                      "sample_prefill D2H");
            hip_check(hipStreamSynchronize(stream_.s), "sample_prefill sync");
            const int32_t chosen = h_next_[0];
            if (chosen < 0 || chosen >= int32_t(kVocab)) throw std::runtime_error("nonfinite Qwen4-35B logits");
            return static_cast<uint32_t>(chosen);
        } catch (...) {
            (void)hipStreamSynchronize(stream_.s);
            throw;
        }
    }

    GenerationResult generate(uint32_t session, std::span<const uint32_t> prompt,
                              uint32_t max_output) override {
        validate_request(options_.context, prompt, max_output, kVocab);
        reset(session);
        GenerationResult result;
        if (!max_output) return result;
        result.tokens.reserve(max_output);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t token = prefill(session, prompt);
        const auto t1 = std::chrono::steady_clock::now();
        result.prefill_seconds = std::chrono::duration<double>(t1 - t0).count();

        result.tokens.push_back(token);
        if (is_stop(token)) {
            result.stopped_eos = true;
            result.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            return result;
        }
        while (result.tokens.size() < max_output) {
            if (dflash2_ && !dflash2_native_only_[session] && !session_needs_custom_rope(session)) {
                const uint32_t max_rem = max_output - static_cast<uint32_t>(result.tokens.size());
                const auto burst = step_burst(session, token, max_rem);
                if (burst.empty()) break;
                for (uint32_t bt : burst) {
                    result.tokens.push_back(bt);
                    token = bt;
                    if (is_stop(bt)) {
                        result.stopped_eos = true;
                        break;
                    }
                    if (result.tokens.size() >= max_output) break;
                }
                if (result.stopped_eos) break;
            } else {
                token = step(session, token);
                result.tokens.push_back(token);
                if (is_stop(token)) {
                    result.stopped_eos = true;
                    break;
                }
            }
        }
        result.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        return result;
    }

    std::vector<GenerationResult> generate_batch(std::span<const GenerationRequest> requests) override {
        require_healthy();
        if (requests.size() == 1u && dflash2_ != nullptr) {
            return {generate(requests[0].session, requests[0].prompt, requests[0].max_output)};
        }
        if (requests.empty() || requests.size() > options_.sessions) {
            throw std::invalid_argument("generation batch exceeds configured sessions");
        }
        std::array<bool, kMaxSessions> seen{};
        for (const auto& req : requests) {
            if (req.session >= options_.sessions || seen[req.session]) {
                throw std::invalid_argument("duplicate or invalid session in generate_batch");
            }
            seen[req.session] = true;
            validate_request(options_.context, req.prompt, req.max_output, kVocab);
        }

        const size_t n = requests.size();
        std::vector<GenerationResult> results(n);
        std::vector<uint32_t> last_tok(n, 0u);
        std::vector<bool> active(n, false);

        for (size_t i = 0; i < n; ++i) {
            const auto& req = requests[i];
            reset(req.session);
            if (req.max_output == 0u) continue;
            results[i].tokens.reserve(req.max_output);
            const auto t0 = std::chrono::steady_clock::now();
            const uint32_t first = prefill(req.session, req.prompt);
            const auto t1 = std::chrono::steady_clock::now();
            results[i].prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
            results[i].tokens.push_back(first);
            last_tok[i] = first;
            if (is_stop(first)) {
                results[i].stopped_eos = true;
            } else if (results[i].tokens.size() < req.max_output) {
                active[i] = true;
            }
        }

        const auto dec_start = std::chrono::steady_clock::now();
        const bool time_dflash2_pilot = dflash2_ && n == kMaxSessions &&
            dflash2_verify_cfg_.native_b4_cutoff > 0.0f &&
            kv_k_fmt_ == KvFormat::f16 && kv_v_fmt_ == KvFormat::f16 &&
            options_.kv_transform == KvTransform::none &&
            std::ranges::all_of(requests, [&](const GenerationRequest& req) {
                const auto& sampling = session_sampling_[req.session];
                return sampling.is_greedy() && !sampling.has_penalties();
            });
        constexpr int kNativePilotRounds = 8;
        constexpr int kNativeReviewRounds = 16;
        auto pilot_start = dec_start;
        uint64_t pilot_start_emitted = dflash2_emitted_;
        int pilot_rounds = 0;
        double chain_rate = 0.0;
        bool initial_pilot = true;
        bool force_ema = time_dflash2_pilot && dflash2_verify_cfg_.tree;
        bool native_only = false;
        std::vector<DecodeInput> step_in;
        std::vector<size_t> step_idx;
        std::vector<uint32_t> step_rem;
        step_in.reserve(n);
        step_idx.reserve(n);
        step_rem.reserve(n);
        while (true) {
            step_in.clear();
            step_idx.clear();
            step_rem.clear();
            for (size_t i = 0; i < n; ++i) {
                if (active[i]) {
                    step_in.push_back(DecodeInput{requests[i].session, last_tok[i]});
                    step_idx.push_back(i);
                    step_rem.push_back(requests[i].max_output - static_cast<uint32_t>(results[i].tokens.size()));
                }
            }
            if (step_in.empty()) break;
            bool any_custom_or_native = false;
            for (const auto& in : step_in) {
                if (dflash2_native_only_[in.session] || session_needs_custom_rope(in.session)) {
                    any_custom_or_native = true;
                    break;
                }
            }
            if (dflash2_ != nullptr && !native_only && !any_custom_or_native) {
                if (step_in.size() == 1u) {
                    const size_t i = step_idx[0];
                    const auto burst = run_dflash2_step_burst(
                        step_in[0].session, step_in[0].token, step_rem[0], force_ema);
                    const auto now = std::chrono::steady_clock::now();
                    const double elapsed = std::chrono::duration<double>(now - dec_start).count();
                    if (burst.empty()) {
                        active[i] = false;
                        continue;
                    }
                    for (uint32_t bt : burst) {
                        results[i].tokens.push_back(bt);
                        last_tok[i] = bt;
                        results[i].decode_seconds = elapsed;
                        if (is_stop(bt)) {
                            results[i].stopped_eos = true;
                            active[i] = false;
                            break;
                        }
                        if (results[i].tokens.size() >= requests[i].max_output) {
                            active[i] = false;
                            break;
                        }
                    }
                } else {
                    const auto bursts = run_dflash2_batch_burst(step_in, step_rem, force_ema);
                    const auto now = std::chrono::steady_clock::now();
                    const double elapsed = std::chrono::duration<double>(now - dec_start).count();
                    for (size_t k = 0; k < step_idx.size(); ++k) {
                        const size_t i = step_idx[k];
                        if (bursts[k].empty()) {
                            active[i] = false;
                            continue;
                        }
                        for (uint32_t bt : bursts[k]) {
                            results[i].tokens.push_back(bt);
                            last_tok[i] = bt;
                            results[i].decode_seconds = elapsed;
                            if (is_stop(bt)) {
                                results[i].stopped_eos = true;
                                active[i] = false;
                                break;
                            }
                            if (results[i].tokens.size() >= requests[i].max_output) {
                                active[i] = false;
                                break;
                            }
                        }
                    }
                    const int window_rounds = initial_pilot ? kNativePilotRounds : kNativeReviewRounds;
                    if (time_dflash2_pilot && step_in.size() == n && ++pilot_rounds == window_rounds &&
                        std::ranges::all_of(active, [](bool live) { return live; })) {
                        const double seconds = std::chrono::duration<double>(now - pilot_start).count();
                        const double rate = static_cast<double>(dflash2_emitted_ - pilot_start_emitted) / seconds;
                        const double cutoff = dflash2_verify_cfg_.native_b4_cutoff;
                        if (!initial_pilot) {
                            native_only = rate < cutoff;
                            if (native_only && dflash2_profile_enabled_) {
                                std::fprintf(stderr, "[Qwen4-DFlash2-Dispatch] selected=native review=%.2f cutoff=%.2f tok/s\n",
                                             rate, cutoff);
                            }
                        } else if (force_ema && rate < cutoff) {
                            chain_rate = rate;
                            force_ema = false;
                            flush_dflash2_async();
                        } else {
                            initial_pilot = false;
                            const bool tried_tree = dflash2_verify_cfg_.tree && !force_ema;
                            const double tree_rate = tried_tree ? rate : 0.0;
                            if (!tried_tree) chain_rate = rate;
                            native_only = std::max(tree_rate, chain_rate) < cutoff;
                            if (dflash2_profile_enabled_) {
                                const char* path = native_only ? "native" : (tried_tree ? "tree" : "chain");
                                std::fprintf(stderr, "[Qwen4-DFlash2-Dispatch] selected=%s chain=%.2f tree=%.2f cutoff=%.2f tok/s\n",
                                             path, chain_rate, tree_rate, cutoff);
                            }
                        }
                        pilot_rounds = 0;
                        pilot_start = std::chrono::steady_clock::now();
                        pilot_start_emitted = dflash2_emitted_;
                    }
                }
                continue;
            }
            if (native_only) {
                // Native steps do not append the target taps to the draft KV ring.
                for (const auto& in : step_in) dflash2_native_only_[in.session] = true;
            }
            const auto next = step_batch_impl(step_in, /*want_logits=*/false);
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - dec_start).count();
            for (size_t k = 0; k < step_idx.size(); ++k) {
                const size_t i = step_idx[k];
                const uint32_t tok = next[k];
                results[i].tokens.push_back(tok);
                last_tok[i] = tok;
                results[i].decode_seconds = elapsed;
                if (is_stop(tok)) {
                    results[i].stopped_eos = true;
                    active[i] = false;
                } else if (results[i].tokens.size() >= requests[i].max_output) {
                    active[i] = false;
                }
            }
        }
        return results;
    }

    std::vector<float> logits() const override {
        if (!valid_logits_) throw std::logic_error("no completed logits available");
        std::vector<float> out(kVocab);
        hip_check(hipMemcpy(out.data(), d_logits_, size_t(kVocab) * sizeof(float), hipMemcpyDeviceToHost),
                  "logits D2H");
        return out;
    }

    std::vector<float> forward_logits(uint32_t session, uint32_t token) override {
        require_healthy();
        flush_dflash2_async();
        if (dflash2_ && session < pending_draft_.size()) pending_draft_[session].clear();
        (void)run_decode_single(session, token, /*want_sample=*/false);
        return logits();
    }

    std::vector<float> final_hidden() const override {
        if (!valid_logits_) throw std::logic_error("no completed hidden state available");
        std::vector<float> out(kH);
        hip_check(hipMemcpy(out.data(), d_mixed_, size_t(kH) * sizeof(float), hipMemcpyDeviceToHost),
                  "final_hidden D2H");
        return out;
    }

private:
    void require_no_vision_lease() const {
        if (vision_lender_.lease_active()) {
            throw std::logic_error(
                "cannot execute Qwen4-35B engine operation while a dynamic vision arena lease is active; "
                "release ScopedVisionArena before invoking model APIs");
        }
    }

    void require_healthy() const {
        if (!healthy()) {
            throw std::logic_error("Qwen4-35B engine is not healthy");
        }
        require_no_vision_lease();
    }

    static constexpr uint32_t kQwen4ImagePadTokenId = 248056u;

    bool session_needs_custom_rope(uint32_t session) const noexcept {
        const uint32_t kv_pos = positions_[session];
        const uint32_t rp = rope_pos_[session];
        if (rp != kv_pos) return true;
        if ((kv_pos & 3u) != 0u) {
            const uint32_t blk0 = kv_pos & ~3u;
            const auto& p0 = pending_pool_pos0_[session];
            if (p0[0] != blk0 || p0[1] != blk0 || p0[2] != blk0) return true;
        }
        return false;
    }

    void sync_1d_rope_to_position(uint32_t session) noexcept {
        const uint32_t p = positions_[session];
        rope_pos_[session] = p;
        const uint32_t blk0 = p & ~3u;
        pending_pool_pos0_[session] = {blk0, blk0, blk0};
    }

    void ensure_mm_rope_buffers() {
        if (d_pf_pos_thw_ != nullptr) return;
        const uint64_t pf_rows = std::max<uint64_t>(1u, pf_cap_);
        const uint64_t pf_pos_bytes = aligned256(pf_rows * 3u * sizeof(uint32_t));
        const uint64_t max_pf_pools = (pf_rows >> 2u) + 2u;
        const uint64_t pf_pool_bytes = aligned256(max_pf_pools * 3u * sizeof(uint32_t));
        const uint64_t dec_rope_bytes = aligned256(uint64_t(kMaxSessions) * sizeof(uint32_t));
        const uint64_t dec_pool_bytes = aligned256(uint64_t(kMaxSessions) * 3u * sizeof(uint32_t));
        const uint64_t total = pf_pos_bytes + pf_pool_bytes + dec_rope_bytes + dec_pool_bytes;
        mm_rope_arena_ = DevBuffer(total);
        auto* base = static_cast<uint8_t*>(mm_rope_arena_.p);
        uint64_t off = 0u;
        d_pf_pos_thw_ = reinterpret_cast<uint32_t*>(base + off); off += pf_pos_bytes;
        d_pf_pool_pos_thw_ = reinterpret_cast<uint32_t*>(base + off); off += pf_pool_bytes;
        d_dec_rope_pos_ = reinterpret_cast<uint32_t*>(base + off); off += dec_rope_bytes;
        d_dec_pool_pos0_thw_ = reinterpret_cast<uint32_t*>(base + off); off += dec_pool_bytes;
    }

    // ========================================================================
    // Initialization Helpers
    // ========================================================================

    static uint64_t scalar_to_u64(const MetadataScalar& sc, const char* key) {
        return std::visit(
            [&](auto x) -> uint64_t {
                using T = decltype(x);
                if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
                    if (x < 0) throw std::runtime_error(std::string("negative integer in ") + key);
                    return static_cast<uint64_t>(x);
                } else {
                    throw std::runtime_error(std::string("non-integer array element in ") + key);
                }
            },
            sc);
    }

    void load_ple_config_and_stops(const GgufReader& r) {
        ple_cfg_.ngram_size = static_cast<int>(r.get_uint("qwen4exp.ple.ngram_size").value_or(kPleNgramSize));
        ple_cfg_.heads_per_ngram = static_cast<int>(r.get_uint("qwen4exp.ple.heads_per_ngram").value_or(kPleHeadsPerNgram));
        ple_cfg_.num_heads = static_cast<int>(kPleNumHeads);
        ple_cfg_.head_dim = static_cast<int>(kPleDim);
        ple_cfg_.ple_eos_id = static_cast<int32_t>(r.get_uint("qwen4exp.ple.eos_token_id").value_or(qwen4::kPleEosTokenId));
        ple_cfg_.ple_image_id = static_cast<int32_t>(r.get_uint("qwen4exp.ple.image_token_id").value_or(qwen4::kPleImageTokenId));

        auto read_u64_arr = [&](const char* key, uint64_t* dst, size_t n) {
            const auto it = r.metadata().find(key);
            if (it == r.metadata().end()) return;
            const auto* arr = std::get_if<MetadataArray>(&it->second.value);
            if (!arr || arr->values.size() < n) {
                throw std::runtime_error(std::string("invalid PLE metadata array length: ") + key);
            }
            for (size_t i = 0; i < n; ++i) dst[i] = scalar_to_u64(arr->values[i], key);
        };
        read_u64_arr("qwen4exp.ple.layer_multipliers", ple_cfg_.multipliers.data(), 3u);
        read_u64_arr("qwen4exp.ple.head_offsets", ple_cfg_.head_offsets.data(), 16u);
        read_u64_arr("qwen4exp.ple.head_vocab_sizes", ple_cfg_.head_vocab_sizes.data(), 16u);

        auto add_stop = [&](uint32_t id) {
            if (id < kVocab && std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) {
                stop_ids_.push_back(id);
            }
        };
        if (const auto eos = r.get_uint("tokenizer.ggml.eos_token_id"); eos.has_value()) {
            add_stop(static_cast<uint32_t>(*eos));
        }
        if (ple_cfg_.ple_eos_id >= 0) {
            add_stop(static_cast<uint32_t>(ple_cfg_.ple_eos_id));
        }
        // Scan tokenizer.ggml.tokens for <|im_end|> and <|endoftext|> if present.
        if (const auto it = r.metadata().find("tokenizer.ggml.tokens"); it != r.metadata().end()) {
            if (const auto* arr = std::get_if<MetadataArray>(&it->second.value)) {
                for (size_t i = 0; i < arr->values.size() && i < kVocab; ++i) {
                    if (const auto* sv = std::get_if<std::string_view>(&arr->values[i])) {
                        if (*sv == "<|im_end|>" || *sv == "<|endoftext|>") {
                            add_stop(static_cast<uint32_t>(i));
                        }
                    }
                }
            }
        }
        if (stop_ids_.empty()) {
            add_stop(static_cast<uint32_t>(qwen4::kDefaultEosTokenId));
            add_stop(static_cast<uint32_t>(qwen4::kPleEosTokenId));
        }
    }

    void init_ple_reader(const GgufReader& r) {
        const TensorInfo* ple_t = r.find_tensor("per_layer_token_embd.weight");
        if (!ple_t) {
            throw std::runtime_error("missing per_layer_token_embd.weight in Qwen4-35B GGUF");
        }
        if (!quant::is_supported_ggml_type(ple_t->dtype)) {
            throw std::runtime_error("unsupported per_layer_token_embd.weight dtype id: " +
                                     std::to_string(ple_t->dtype));
        }
        if (ple_t->shard_index >= r.shard_paths().size()) {
            throw std::runtime_error("invalid shard index for per_layer_token_embd.weight");
        }
        ple_dtype_ = quant::ggml_type_from_u32(ple_t->dtype);
        ple_read_bytes_ = qwen4::ple_row_read_bytes(ple_dtype_);
        ple_blk_elems_ = quant::ggml_block_elements(ple_dtype_);
        if (ple_read_bytes_ == 0 || ple_read_bytes_ > qwen4::kPleMaxReadBytes) {
            throw std::runtime_error("unsupported per_layer_token_embd.weight read size");
        }
        ple_cache_.init(static_cast<size_t>(options_.ple_cache_mib), ple_read_bytes_);

        const auto& shard_path = r.shard_paths()[ple_t->shard_index];
        const uint64_t shard_data_start = (ple_t->shard_index == 0u)
            ? r.data_offset()
            : parse_gguf_shard_data_start(shard_path);
        const uint64_t ple_file_off = plus64(shard_data_start, ple_t->shard_offset);

        ple_pool_ = std::make_unique<AsyncPlePool>(shard_path, ple_file_off, ple_t->byte_size, ple_dtype_);

        // Fail-closed verification: row 0 via our independent pread FD must match GgufReader::read_tensor_at byte-for-byte.
        uint8_t probe_a[qwen4::kPleMaxReadBytes]{};
        uint8_t probe_b[qwen4::kPleMaxReadBytes]{};
        ple_pool_->read_row_sync(0, probe_a);
        r.read_tensor_at(*ple_t, 0, probe_b, ple_read_bytes_);
        if (std::memcmp(probe_a, probe_b, ple_read_bytes_) != 0) {
            throw std::runtime_error("PLE Shard 2 file offset verification mismatch");
        }
    }

    static quant::TensorRef make_tensor_ref(const void* dev_ptr, const TensorInfo& t,
                                            bool is_soa = false, bool allow_null = false) {
        quant::TensorRef ref{};
        ref.ptr = dev_ptr;
        ref.dtype = quant::ggml_type_from_u32(t.dtype);
        if (t.dimensions.size() == 2u) {
            ref.cols = static_cast<int>(t.dimensions[0]);
            ref.rows = static_cast<int>(t.dimensions[1]);
            ref.experts = 1;
        } else if (t.dimensions.size() == 3u) {
            ref.cols = static_cast<int>(t.dimensions[0]);
            ref.rows = static_cast<int>(t.dimensions[1]);
            ref.experts = static_cast<int>(t.dimensions[2]);
        } else {
            throw std::runtime_error("unexpected tensor rank for TensorRef: " + std::string(t.name));
        }
        ref.is_soa = is_soa;
        if (!allow_null || ref.ptr != nullptr) {
            quant::validate_tensor_ref(ref, std::string(t.name).c_str());
        }
        return ref;
    }

    static unsigned expert_plane(std::string_view tail) {
        if (tail == "ffn_gate_exps.weight") return 0;
        return tail == "ffn_up_exps.weight" ? 1 : 2;
    }

    void upload_weights(const GgufReader& r) {
        struct PendingUpload {
            const TensorInfo* info = nullptr;
            uint64_t arena_offset = 0;
            bool is_offloaded_expert = false;
            bool has_arena_slice = false;
            uint32_t layer = 0;
            unsigned plane = 0;
            uint8_t* vmm_dst = nullptr;
        };
        std::array<std::array<uint8_t*, 3>, kTrunkLayers> vmm_expert_ptrs{};
        if (vision_lender_want_vmm_planes_ && !(offload_ && offload_->elastic()) && vision_lender_.vmm_ready()) {
            struct CandPlane {
                uint32_t layer = 0;
                unsigned plane = 0;
                size_t bytes = 0;
            };
            std::vector<CandPlane> cands;
            cands.reserve(kTrunkLayers * 3u);
            for (const auto& t : r.tensors()) {
                uint32_t blk_idx = 0;
                std::string_view tail;
                if (!parse_block_tensor(t.name, blk_idx, tail) || blk_idx >= kTrunkLayers ||
                    !is_routed_expert_tail(tail)) {
                    continue;
                }
                const unsigned plane = expert_plane(tail);
                const size_t gpu_bytes = offload_
                    ? offload_->static_gpu_plane_bytes(blk_idx, plane)
                    : static_cast<size_t>(t.byte_size);
                if (gpu_bytes > 0u) cands.push_back(CandPlane{blk_idx, plane, gpu_bytes});
            }
            std::sort(cands.begin(), cands.end(), [](const CandPlane& a, const CandPlane& b) {
                return (a.layer != b.layer) ? (a.layer > b.layer) : (a.plane > b.plane);
            });
            for (const auto& c : cands) {
                if (vision_lender_.capacity_bytes() >= vision_borrow_target_bytes_) break;
                vmm_expert_ptrs[c.layer][c.plane] = vision_lender_.alloc_expert_plane(c.bytes);
            }
        }
        std::vector<PendingUpload> uploads;
        uploads.reserve(r.tensors().size());
        uint64_t total_bytes = 0;
        for (const auto& t : r.tensors()) {
            if (t.name == "per_layer_token_embd.weight") continue;
            uint32_t blk_idx = 0;
            std::string_view tail;
            if (parse_block_tensor(t.name, blk_idx, tail) && blk_idx >= kTrunkLayers) continue;
            const uint64_t dev_bytes = (blk_idx == kPleLayer && tail == "ple_conv1d.weight")
                ? times64(t.element_count, sizeof(uint16_t))
                : t.byte_size;
            if (offload_ && is_routed_expert_tail(tail)) {
                const unsigned plane = expert_plane(tail);
                if (offload_->elastic()) {
                    uploads.push_back(PendingUpload{&t, 0, true, false, blk_idx, plane, nullptr});
                } else {
                    const size_t gpu_bytes = offload_->static_gpu_plane_bytes(blk_idx, plane);
                    uint8_t* vptr = vmm_expert_ptrs[blk_idx][plane];
                    if (vptr) {
                        uploads.push_back(PendingUpload{&t, 0, true, false, blk_idx, plane, vptr});
                    } else if (gpu_bytes > 0u) {
                        uploads.push_back(PendingUpload{&t, total_bytes, true, true, blk_idx, plane, nullptr});
                        total_bytes = plus64(total_bytes, aligned256(gpu_bytes));
                    } else {
                        uploads.push_back(PendingUpload{&t, 0, true, false, blk_idx, plane, nullptr});
                    }
                }
                continue;
            }
            if (is_routed_expert_tail(tail)) {
                const unsigned plane = expert_plane(tail);
                if (uint8_t* vptr = vmm_expert_ptrs[blk_idx][plane]) {
                    uploads.push_back(PendingUpload{&t, 0, false, false, blk_idx, plane, vptr});
                    continue;
                }
            }
            uploads.push_back(PendingUpload{&t, total_bytes, false, true, 0, 0, nullptr});
            total_bytes = plus64(total_bytes, aligned256(dev_bytes));
        }

        weight_arena_ = DevBuffer(total_bytes);
        PinnedBuffer staging(kUploadStagingBytes);
        DevBuffer tmp_packed;
        const bool allow_soa = (act_mode_ == quant::GemvActMode::q8_1_dp4a ||
                                act_mode_ == quant::GemvActMode::f16_fdot2);
        if ((use_output_soa_ || use_dense_soa_) && allow_soa) {
            tmp_packed = DevBuffer(kUploadStagingBytes);
        }
        uint8_t* base = static_cast<uint8_t*>(weight_arena_.p);

        for (const auto& up : uploads) {
            const TensorInfo& t = *up.info;
            if (up.is_offloaded_expert) {
                uint8_t* dst = nullptr;
                if (offload_->elastic()) {
                    dst = offload_->weight(up.layer, up.plane);
                } else {
                    dst = up.vmm_dst ? up.vmm_dst : (up.has_arena_slice ? (base + up.arena_offset) : nullptr);
                    offload_->set_static_gpu_plane(up.layer, up.plane, dst);
                }
                offload_->upload_expert_tensor(up.layer, up.plane, r, t, staging.p, kUploadStagingBytes, stream_.s);
                bind_weight_tensor(t, dst, false);
                continue;
            }
            uint8_t* dst = up.vmm_dst ? up.vmm_dst : (base + up.arena_offset);
            const bool is_2d = (t.dimensions.size() == 2u);
            const bool is_output = (t.name == "output.weight");
            const bool is_embd = (t.name == "token_embd.weight");
            const int cols = is_2d ? static_cast<int>(t.dimensions[0]) : 0;
            const bool want_q6k_dense_soa = use_dense_soa_ &&
                env_flag_qwen4("G4_QWEN4_Q6K_SOA", !options_.dflash2_model_path.empty());
            const bool is_beta_alpha = (t.name.find("ssm_beta_alpha") != std::string::npos);
            const bool repack_q6k_soa =
                is_2d && !is_embd &&
                allow_soa &&
                (t.dtype == static_cast<uint32_t>(quant::GgmlType::Q6_K)) &&
                quant::soa_q6_K_is_row_local(cols) &&
                (is_output ? use_output_soa_ : want_q6k_dense_soa);
            const bool repack_q8_0_soa =
                is_2d && !is_embd &&
                !(is_beta_alpha && !want_q6k_dense_soa) &&
                (is_output ? use_output_soa_ : use_dense_soa_) &&
                allow_soa &&
                (t.dtype == static_cast<uint32_t>(quant::GgmlType::Q8_0)) &&
                quant::soa_q8_0_is_row_local(cols);

            bool uploaded_soa = false;
            if (repack_q6k_soa || repack_q8_0_soa) {
                // Stream eligible dense Q6_K/Q8_0 weights into lossless 16B-aligned Row-Local SoA
                // directly in weight_arena_ using the transient <=64 MiB staging buffer (0 B extra
                // persistent VRAM, 100% bit-exact!).
                const int total_rows = static_cast<int>(t.dimensions[1]);
                const quant::GgmlType dt = repack_q6k_soa ? quant::GgmlType::Q6_K : quant::GgmlType::Q8_0;
                const uint64_t row_bytes = repack_q6k_soa
                    ? quant::soa_q6_K_row_stride_bytes(cols)
                    : quant::soa_q8_0_row_stride_bytes(cols);
                const int max_chunk_rows = std::max(1, static_cast<int>(kUploadStagingBytes / row_bytes));
                for (int row0 = 0; row0 < total_rows; row0 += max_chunk_rows) {
                    const int chunk_rows = std::min(max_chunk_rows, total_rows - row0);
                    const uint64_t byte_off = times64(static_cast<uint64_t>(row0), row_bytes);
                    const size_t chunk_bytes = static_cast<size_t>(times64(static_cast<uint64_t>(chunk_rows), row_bytes));
                    r.read_tensor_at(t, byte_off, staging.p, chunk_bytes);
                    hip_check(hipMemcpyAsync(tmp_packed.p, staging.p, chunk_bytes,
                                             hipMemcpyHostToDevice, stream_.s), "dense soa packed H2D");
                    quant::TensorRef sub_src{};
                    sub_src.ptr = tmp_packed.p;
                    sub_src.dtype = dt;
                    sub_src.rows = chunk_rows;
                    sub_src.cols = cols;
                    sub_src.experts = 1;
                    if (repack_q6k_soa) {
                        quant::repack_q6_K_to_soa(sub_src, dst + byte_off, stream_.s);
                    } else {
                        quant::repack_q8_0_to_soa(sub_src, dst + byte_off, stream_.s);
                    }
                    hip_check(hipStreamSynchronize(stream_.s), "dense soa repack sync");
                    r.drop_tensor_cache(t, byte_off, chunk_bytes);
                }
                uploaded_soa = true;
                if (is_output) w_output_is_soa_ = true;
            } else if (t.name == "blk.1.ple_conv1d.weight" &&
                       t.dtype != static_cast<uint32_t>(quant::GgmlType::F16)) {
                // Auto-convert blk.1.ple_conv1d.weight (F32/BF16/etc.) -> F16 into VRAM on load.
                if (!quant::is_supported_ggml_type(t.dtype)) {
                    throw std::runtime_error("unsupported ple_conv1d.weight dtype id: " + std::to_string(t.dtype));
                }
                std::vector<uint8_t> raw(static_cast<size_t>(t.byte_size));
                r.read_tensor_at(t, 0, raw.data(), raw.size());
                r.drop_tensor_cache(t, 0, raw.size());
                std::vector<float> tmp_f32(static_cast<size_t>(t.element_count));
                qwen4::dequant_ggml_row_f32(
                    quant::ggml_type_from_u32(t.dtype), raw.data(), tmp_f32.data(),
                    static_cast<int>(t.element_count));
                auto* dst_f16 = static_cast<uint16_t*>(staging.p);
                for (size_t i = 0; i < tmp_f32.size(); ++i) {
                    dst_f16[i] = qwen4::kv_host_f32_to_fp16(tmp_f32[i]);
                }
                const size_t f16_bytes = tmp_f32.size() * sizeof(uint16_t);
                hip_check(hipMemcpyAsync(dst, dst_f16, f16_bytes, hipMemcpyHostToDevice, stream_.s),
                          "ple_conv1d f16 convert H2D");
                hip_check(hipStreamSynchronize(stream_.s), "ple_conv1d f16 sync");
            } else {
                uint64_t off = 0;
                while (off < t.byte_size) {
                    const size_t chunk = static_cast<size_t>(
                        std::min<uint64_t>(kUploadStagingBytes, t.byte_size - off));
                    r.read_tensor_at(t, off, staging.p, chunk);
                    hip_check(hipMemcpyAsync(dst + off, staging.p, chunk, hipMemcpyHostToDevice, stream_.s),
                              "weight H2D");
                    hip_check(hipStreamSynchronize(stream_.s), "weight chunk sync");
                    r.drop_tensor_cache(t, off, chunk);
                    off += chunk;
                }
            }
            bind_weight_tensor(t, dst, uploaded_soa);
        }
    }

    static const float* require_f32_ptr(const TensorInfo& t, const void* dev_ptr) {
        if (t.dtype != static_cast<uint32_t>(quant::GgmlType::F32)) {
            throw std::runtime_error("expected F32 tensor for " + std::string(t.name));
        }
        return static_cast<const float*>(dev_ptr);
    }

    void bind_weight_tensor(const TensorInfo& t, const void* dev_ptr, bool is_soa = false) {
        if (t.name == "token_embd.weight") {
            w_token_embd_ = make_tensor_ref(dev_ptr, t, is_soa);
            return;
        }
        if (t.name == "output_hc_norm.weight") {
            w_output_hc_norm_ = require_f32_ptr(t, dev_ptr);
            return;
        }
        if (t.name == "output_hc_down.weight") {
            w_output_hc_down_ = make_tensor_ref(dev_ptr, t, is_soa);
            return;
        }
        if (t.name == "output_hc_up.weight") {
            w_output_hc_up_ = make_tensor_ref(dev_ptr, t, is_soa);
            return;
        }
        if (t.name == "output.weight") {
            w_output_ = make_tensor_ref(dev_ptr, t, is_soa);
            return;
        }

        uint32_t l = 0;
        std::string_view tail;
        if (!parse_block_tensor(t.name, l, tail) || l >= kTrunkLayers) {
            throw std::runtime_error("unexpected Qwen4-35B tensor during upload: " + std::string(t.name));
        }
        auto& lw = layers_[l];
        lw.is_full_attn = is_full_attn_layer(l);
        lw.has_ple = (l == kPleLayer);

        if (tail == "hc_attn_norm.weight") lw.hc_attn_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "hc_attn_down_inject.weight") lw.hc_attn_down_inject = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "hc_attn_up.weight") lw.hc_attn_up = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "hc_ffn_norm.weight") lw.hc_ffn_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "hc_ffn_down_inject.weight") lw.hc_ffn_down_inject = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "hc_ffn_up.weight") lw.hc_ffn_up = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ple_key.weight") lw.ple_key = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ple_value.weight") lw.ple_value = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ple_norm_key.weight") lw.ple_norm_key = require_f32_ptr(t, dev_ptr);
        else if (tail == "ple_norm_query.weight") lw.ple_norm_query = require_f32_ptr(t, dev_ptr);
        else if (tail == "ple_norm_conv.weight") lw.ple_norm_conv = require_f32_ptr(t, dev_ptr);
        else if (tail == "ple_conv1d.weight") lw.ple_conv1d_f16 = static_cast<const uint16_t*>(dev_ptr);
        else if (tail == "attn_qkv_gate.weight") lw.attn_qkv_gate = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ssm_beta_alpha.weight") lw.ssm_beta_alpha = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ssm_conv1d.weight") lw.ssm_conv1d = require_f32_ptr(t, dev_ptr);
        else if (tail == "ssm_a") lw.ssm_a = require_f32_ptr(t, dev_ptr);
        else if (tail == "ssm_dt.bias") lw.ssm_dt_bias = require_f32_ptr(t, dev_ptr);
        else if (tail == "ssm_norm.weight") lw.ssm_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "ssm_out.weight") lw.ssm_out = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "attn_q.weight") lw.attn_q = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "attn_k.weight") lw.attn_k = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "attn_v.weight") lw.attn_v = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "attn_output.weight") lw.attn_output = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "attn_q_norm.weight") lw.attn_q_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "attn_k_norm.weight") lw.attn_k_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "indexer.q_proj.weight") lw.indexer_q_proj = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "indexer.k_proj.weight") lw.indexer_k_proj = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "indexer.q_norm.weight") lw.indexer_q_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "indexer.k_norm.weight") lw.indexer_k_norm = require_f32_ptr(t, dev_ptr);
        else if (tail == "ffn_gate_inp.weight") lw.ffn_gate_inp = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ffn_gate_exps.weight") lw.ffn_gate_exps = make_tensor_ref(dev_ptr, t, is_soa, offload_ != nullptr && !offload_->elastic());
        else if (tail == "ffn_up_exps.weight") lw.ffn_up_exps = make_tensor_ref(dev_ptr, t, is_soa, offload_ != nullptr && !offload_->elastic());
        else if (tail == "ffn_down_exps.weight") lw.ffn_down_exps = make_tensor_ref(dev_ptr, t, is_soa, offload_ != nullptr && !offload_->elastic());
        else if (tail == "ffn_gate_inp_shexp.weight") lw.ffn_gate_inp_shexp = require_f32_ptr(t, dev_ptr);
        else if (tail == "ffn_gate_shexp.weight") lw.ffn_gate_shexp = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ffn_up_shexp.weight") lw.ffn_up_shexp = make_tensor_ref(dev_ptr, t, is_soa);
        else if (tail == "ffn_down_shexp.weight") lw.ffn_down_shexp = make_tensor_ref(dev_ptr, t, is_soa);
        else throw std::runtime_error("unrecognized Qwen4-35B tensor: " + std::string(t.name));
    }

    void allocate_state_and_kv() {
        // 1. Per-session O(1) recurrent GDN + L1 PLE conv + QSA rolling tail state.
        const uint64_t gdn_elem_bytes = use_gdn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
        gdn_s_layer_bytes_ = aligned256(
            uint64_t(kSsmTimeStepRank) * kSsmStateSize * kSsmStateSize * gdn_elem_bytes);
        gdn_conv_layer_bytes_ = aligned256(
            uint64_t(kSsmConvKernel - 1u) * kSsmConvChannels * sizeof(float));
        ple_conv_state_bytes_ = aligned256(
            uint64_t(qwen4::kPleConvHistory) * kHcDim * sizeof(float));
        qsa_tail_layer_bytes_ = aligned256(qwen4::qsa_idx_tail_bytes());

        session_state_stride_ = plus64(
            plus64(times64(kRecurrentLayers, plus64(gdn_s_layer_bytes_, gdn_conv_layer_bytes_)),
                   ple_conv_state_bytes_),
            times64(kFullAttnLayers, qsa_tail_layer_bytes_));
        state_arena_ = DevBuffer(times64(options_.sessions, session_state_stride_));

        // 2. Full-attention KV + compact QSA pooled indexer cache (+ optional opt-in BMS metadata).
        kv_k_fmt_ = options_.effective_kv_k_format();
        kv_v_fmt_ = options_.effective_kv_v_format();
        paged_kv_ = options_.effective_paged_kv();
        max_blocks_ = (options_.context + kCompressRatio - 1u) / kCompressRatio;
        const bool has_bms = kv_transform_has_bms(options_.kv_transform);
        if (has_bms) {
            bms_stage_arena_ = DevBuffer(times64(options_.sessions,
                times64(kFullAttnLayers, qwen4::qsa_bms_stage_bytes())));
        }

        if (paged_kv_) {
            total_kv_pages_ = inspection_.global_kv_pages;
            page_table_stride_ = kv_pages_for_tokens(options_.context);
            const uint64_t k_layer_bytes = aligned256(times64(total_kv_pages_, qwen4::qsa_kv_page_bytes(kv_k_fmt_)));
            const uint64_t v_layer_bytes = aligned256(times64(total_kv_pages_, qwen4::qsa_kv_page_bytes(kv_v_fmt_)));
            const uint64_t idx_layer_bytes = aligned256(times64(total_kv_pages_, qwen4::qsa_idx_pooled_page_bytes()));
            const uint64_t bms_mu_bytes = has_bms
                ? aligned256(qwen4::kv_bms_page_meta_mu_bytes(total_kv_pages_))
                : 0ull;
            const uint64_t bms_seal_bytes = has_bms
                ? aligned256(qwen4::kv_bms_page_meta_sealed_bytes(total_kv_pages_))
                : 0ull;
            bms_sealed_layer_bytes_ = bms_seal_bytes;
            const uint64_t per_layer_bytes = plus64(
                plus64(plus64(k_layer_bytes, v_layer_bytes), idx_layer_bytes),
                plus64(times64(2u, bms_mu_bytes), bms_seal_bytes));
            const uint64_t pt_bytes = aligned256(
                times64(times64(options_.sessions, page_table_stride_), sizeof(int32_t)));
            const uint64_t kv_total = plus64(times64(kFullAttnLayers, per_layer_bytes), pt_bytes);
            const bool elastic = offload_ && offload_->elastic();
            kv_arena_ = DevBuffer(kv_total - (elastic ? kFullAttnLayers * (k_layer_bytes + v_layer_bytes) : 0));
            uint8_t* ptr = static_cast<uint8_t*>(kv_arena_.p);
            for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                if (elastic) {
                    paged_k_layers_[fa] = offload_->kv(fa, 0);
                    paged_v_layers_[fa] = offload_->kv(fa, 1);
                } else {
                    paged_k_layers_[fa] = ptr;
                    ptr += k_layer_bytes;
                    paged_v_layers_[fa] = ptr;
                    ptr += v_layer_bytes;
                }
                paged_idx_layers_[fa] = reinterpret_cast<uint16_t*>(ptr);
                ptr += idx_layer_bytes;
                if (has_bms) {
                    paged_bms_mu_k_[fa] = reinterpret_cast<uint16_t*>(ptr);
                    ptr += bms_mu_bytes;
                    paged_bms_mu_v_[fa] = reinterpret_cast<uint16_t*>(ptr);
                    ptr += bms_mu_bytes;
                    paged_bms_sealed_[fa] = ptr;
                    ptr += bms_seal_bytes;
                    hip_check(hipMemsetAsync(paged_bms_sealed_[fa], 0, bms_seal_bytes, stream_.s),
                              "zero paged bms_sealed");
                }
            }
            d_page_table_ = reinterpret_cast<int32_t*>(ptr);
            h_page_table_.assign(size_t(options_.sessions) * page_table_stride_, -1);
            hip_check(hipMemcpy(d_page_table_, h_page_table_.data(),
                                h_page_table_.size() * sizeof(int32_t), hipMemcpyHostToDevice),
                      "init page table");
            free_kv_pages_.resize(total_kv_pages_);
            for (uint32_t p = 0; p < total_kv_pages_; ++p) {
                free_kv_pages_[p] = static_cast<int32_t>(total_kv_pages_ - 1u - p);
            }
            if (elastic) std::make_heap(free_kv_pages_.begin(), free_kv_pages_.end(), std::greater<>{});
            session_pages_.resize(options_.sessions);
        } else {
            const uint64_t k_layer_bytes = aligned256(
                times64(options_.context, kv_token_bytes(kv_k_fmt_, kKvH, kHeadDim)));
            const uint64_t v_layer_bytes = aligned256(
                times64(options_.context, kv_token_bytes(kv_v_fmt_, kKvH, kHeadDim)));
            const uint64_t idx_layer_bytes = aligned256(
                times64(max_blocks_, uint64_t(kIdxKeyDim) * sizeof(uint16_t)));
            const uint32_t ctx_pages = kv_pages_for_tokens(options_.context);
            const uint64_t bms_mu_bytes = has_bms
                ? aligned256(qwen4::kv_bms_page_meta_mu_bytes(ctx_pages))
                : 0ull;
            const uint64_t bms_seal_bytes = has_bms
                ? aligned256(qwen4::kv_bms_page_meta_sealed_bytes(ctx_pages))
                : 0ull;
            bms_sealed_layer_bytes_ = bms_seal_bytes;
            const uint64_t per_sess_layer = plus64(
                plus64(plus64(k_layer_bytes, v_layer_bytes), idx_layer_bytes),
                plus64(times64(2u, bms_mu_bytes), bms_seal_bytes));
            const uint64_t kv_total = times64(options_.sessions, times64(kFullAttnLayers, per_sess_layer));
            kv_arena_ = DevBuffer(kv_total);
            uint8_t* ptr = static_cast<uint8_t*>(kv_arena_.p);
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                    linear_k_layers_[s][fa] = ptr;
                    ptr += k_layer_bytes;
                    linear_v_layers_[s][fa] = ptr;
                    ptr += v_layer_bytes;
                    linear_idx_layers_[s][fa] = reinterpret_cast<uint16_t*>(ptr);
                    ptr += idx_layer_bytes;
                    if (has_bms) {
                        linear_bms_mu_k_[s][fa] = reinterpret_cast<uint16_t*>(ptr);
                        ptr += bms_mu_bytes;
                        linear_bms_mu_v_[s][fa] = reinterpret_cast<uint16_t*>(ptr);
                        ptr += bms_mu_bytes;
                        linear_bms_sealed_[s][fa] = ptr;
                        ptr += bms_seal_bytes;
                        hip_check(hipMemsetAsync(linear_bms_sealed_[s][fa], 0, bms_seal_bytes, stream_.s),
                                  "zero linear bms_sealed");
                    }
                }
            }
        }
    }

    void allocate_workspaces() {
        const uint64_t B = kMaxSessions;
        const DecodeArenaLayout L = compute_decode_arena_layout(options_, act_mode_);
        const bool need_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool need_q8 = !need_f16;
        qsa_decode_splits_ = L.qsa_decode_splits;
        qsa_decode_ws_bytes_ = L.qsa_decode_ws_bytes;
        qsa_batch_decode_ws_bytes_ = L.qsa_batch_decode_ws_bytes;
        sample_ws_bytes_ = L.sample_ws_bytes;

        decode_arena_ = DevBuffer(L.total_bytes);
        auto* base = static_cast<uint8_t*>(decode_arena_.p);
        auto ptr_at = [&](uint64_t o) -> void* { return base + o; };

        d_tokens_ = static_cast<uint32_t*>(ptr_at(L.o_tokens));
        d_positions_ = static_cast<uint32_t*>(ptr_at(L.o_positions));
        d_sess_ids_ = static_cast<uint32_t*>(ptr_at(L.o_sess_ids));
        d_next_ = static_cast<int32_t*>(ptr_at(L.o_next));
        d_zero_ids_ = static_cast<int32_t*>(ptr_at(L.o_zero_ids));
        d_embed_ = static_cast<float*>(ptr_at(L.o_embed));
        d_res_hc_ = static_cast<float*>(ptr_at(L.o_res_hc));
        d_hc_xn_ = static_cast<float*>(ptr_at(L.o_hc_xn));
        d_hc_xn_q8_ = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_hc_xn_q8)) : nullptr;
        d_hc_xn_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_hc_xn_f16)) : nullptr;
        d_hc_inv_rms_ = static_cast<float*>(ptr_at(L.o_hc_inv_rms));
        d_hc_lo_inject_ = static_cast<float*>(ptr_at(L.o_hc_lo_inject));
        d_hc_lo_silu_ = static_cast<float*>(ptr_at(L.o_hc_lo_silu));
        d_hc_gate_ = static_cast<float*>(ptr_at(L.o_hc_gate));
        d_hc_inject_ = static_cast<float*>(ptr_at(L.o_hc_inject));
        d_hc_grid_bar_ = static_cast<uint32_t*>(ptr_at(L.o_hc_grid_bar));
        d_hc_rms_sq_ = static_cast<float*>(ptr_at(L.o_hc_rms_sq));
        d_hc_yq8_qs_ = need_q8 ? static_cast<int8_t*>(ptr_at(L.o_hc_yq8_qs)) : nullptr;
        d_hc_yq8_d_ = need_q8 ? static_cast<float*>(ptr_at(L.o_hc_yq8_d)) : nullptr;
        d_hc_yf16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_hc_yf16)) : nullptr;
        d_mixed_ = static_cast<float*>(ptr_at(L.o_mixed));
        d_mixed_q8_ = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_mixed_q8)) : nullptr;
        d_mixed_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_mixed_f16)) : nullptr;
        d_block_out_ = static_cast<float*>(ptr_at(L.o_block_out));
        d_ple_emb_ = static_cast<float*>(ptr_at(L.o_ple_emb));
        d_ple_key_ = static_cast<float*>(ptr_at(L.o_ple_key));
        d_ple_val_ = static_cast<float*>(ptr_at(L.o_ple_val));
        d_ple_gated_ = static_cast<float*>(ptr_at(L.o_ple_gated));
        d_ple_normed_ = static_cast<float*>(ptr_at(L.o_ple_normed));
        d_qkvz_ = static_cast<float*>(ptr_at(L.o_qkvz));
        d_ba_ = static_cast<float*>(ptr_at(L.o_ba));
        d_gdn_q_ = static_cast<float*>(ptr_at(L.o_gdn_q));
        d_gdn_k_ = static_cast<float*>(ptr_at(L.o_gdn_k));
        d_gdn_v_ = static_cast<float*>(ptr_at(L.o_gdn_v));
        d_gdn_beta_ = static_cast<float*>(ptr_at(L.o_gdn_beta));
        d_gdn_gate_ = static_cast<float*>(ptr_at(L.o_gdn_gate));
        d_gdn_o_ = static_cast<float*>(ptr_at(L.o_gdn_o));
        d_gdn_out_ = static_cast<float*>(ptr_at(L.o_gdn_out));
        d_gdn_head_sq_ = static_cast<float*>(ptr_at(L.o_gdn_head_sq));
        d_gdn_head_done_ = static_cast<uint32_t*>(ptr_at(L.o_gdn_head_done));
        d_gdn_qk_done_ = static_cast<uint32_t*>(ptr_at(L.o_gdn_qk_done));
        d_gdn_out_q8_ = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_gdn_out_q8)) : nullptr;
        d_gdn_out_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_gdn_out_f16)) : nullptr;
        d_qsa_k_ = static_cast<float*>(ptr_at(L.o_qsa_k));
        d_qsa_v_ = static_cast<float*>(ptr_at(L.o_qsa_v));
        d_qsa_q_ = static_cast<float*>(ptr_at(L.o_qsa_q));
        d_qsa_gate_ = static_cast<float*>(ptr_at(L.o_qsa_gate));
        d_qsa_idx_q_raw_ = static_cast<float*>(ptr_at(L.o_qsa_idx_q_raw));
        d_qsa_idx_k_raw_ = static_cast<float*>(ptr_at(L.o_qsa_idx_k_raw));
        d_qsa_idx_q_ = static_cast<float*>(ptr_at(L.o_qsa_idx_q));
        d_qsa_attn_out_ = static_cast<float*>(ptr_at(L.o_qsa_attn_out));
        d_attn_out_q8_ = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_attn_out_q8)) : nullptr;
        d_attn_out_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_attn_out_f16)) : nullptr;
        d_qsa_ws_ = ptr_at(L.o_qsa_ws);
        d_qsa_batch_ws_ = ptr_at(L.o_qsa_batch_ws);
        d_router_logits_ = static_cast<float*>(ptr_at(L.o_router_logits));
        d_router_done_cnt_ = static_cast<uint32_t*>(ptr_at(L.o_router_done_cnt));
        d_rtr_shexp_bar_ = static_cast<uint32_t*>(ptr_at(L.o_rtr_shexp_bar));
        d_top_ids_ = static_cast<int32_t*>(ptr_at(L.o_top_ids));
        d_top_weights_ = static_cast<float*>(ptr_at(L.o_top_weights));
        d_expert_offsets_ = static_cast<int32_t*>(ptr_at(L.o_expert_offsets));
        d_sorted_tok_ = static_cast<int32_t*>(ptr_at(L.o_sorted_tok));
        d_sorted_weights_ = static_cast<float*>(ptr_at(L.o_sorted_weights));
        d_slot_to_sorted_ = static_cast<int32_t*>(ptr_at(L.o_slot_to_sorted));
        d_active_experts_ = static_cast<int32_t*>(ptr_at(L.o_active_experts));
        d_num_active_ = static_cast<int32_t*>(ptr_at(L.o_num_active));
        d_moe_hidden_ = static_cast<float*>(ptr_at(L.o_moe_hidden));
        d_moe_hidden_q8_ = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_moe_hidden_q8)) : nullptr;
        d_moe_hidden_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_moe_hidden_f16)) : nullptr;
        d_moe_down_out_ = static_cast<float*>(ptr_at(L.o_moe_down_out));
        d_shexp_gate_scalar_ = static_cast<float*>(ptr_at(L.o_shexp_gate_scalar));
        d_shexp_hidden_ = static_cast<float*>(ptr_at(L.o_shexp_hidden));
        d_shexp_hidden_f16_ = need_f16 ? static_cast<__half*>(ptr_at(L.o_shexp_hidden_f16)) : nullptr;
        d_shexp_gate_proj_ = static_cast<float*>(ptr_at(L.o_shexp_gate_proj));
        d_shexp_up_proj_ = static_cast<float*>(ptr_at(L.o_shexp_up_proj));
        d_shexp_down_out_ = static_cast<float*>(ptr_at(L.o_shexp_down_out));
        d_logits_ = static_cast<float*>(ptr_at(L.o_logits));
        d_sample_ws_ = ptr_at(L.o_sample_ws);
        d_sample_cfgs_ = static_cast<gpu::SampleConfig*>(ptr_at(L.o_sample_cfgs));
        d_pen_ids_ = static_cast<uint32_t*>(ptr_at(L.o_pen_ids));
        d_pen_counts_ = static_cast<uint32_t*>(ptr_at(L.o_pen_counts));
        d_pen_lens_ = static_cast<uint32_t*>(ptr_at(L.o_pen_lens));
        d_rep_pen_ = static_cast<float*>(ptr_at(L.o_rep_pen));
        d_pres_pen_ = static_cast<float*>(ptr_at(L.o_pres_pen));
        d_freq_pen_ = static_cast<float*>(ptr_at(L.o_freq_pen));

        hip_check(hipMemsetAsync(d_zero_ids_, 0, B * sizeof(int32_t), stream_.s), "zero d_zero_ids");
        hip_check(hipMemsetAsync(d_hc_grid_bar_, 0, 4u * sizeof(uint32_t), stream_.s), "zero d_hc_grid_bar");
        hip_check(hipMemsetAsync(d_hc_rms_sq_, 0,
                                 size_t(quant::kHcPartialRmsSqSlots) * kHcCount * sizeof(float), stream_.s),
                  "zero d_hc_rms_sq");
        hip_check(hipMemsetAsync(d_router_done_cnt_, 0, B * sizeof(uint32_t), stream_.s), "zero d_router_done_cnt");
        hip_check(hipMemsetAsync(d_rtr_shexp_bar_, 0, 4u * sizeof(uint32_t), stream_.s), "zero d_rtr_shexp_bar");
        hip_check(hipMemsetAsync(d_gdn_head_sq_, 0, B * 32u * 8u * sizeof(float), stream_.s), "zero d_gdn_head_sq");
        hip_check(hipMemsetAsync(d_gdn_head_done_, 0, B * 32u * sizeof(uint32_t), stream_.s), "zero d_gdn_head_done");
        hip_check(hipMemsetAsync(d_gdn_qk_done_, 0, B * 16u * sizeof(uint32_t), stream_.s), "zero d_gdn_qk_done");
        qwen4::qsa_decode_workspace_init(d_qsa_ws_, qsa_decode_ws_bytes_, max_blocks_, qsa_decode_splits_, stream_.s);

        // Pinned host staging for decode tokens, positions, session IDs, next IDs, and PLE embeddings.
        const uint64_t h_off_tok = 0;
        const uint64_t h_off_pos = aligned256(B * sizeof(uint32_t));
        const uint64_t h_off_sid = plus64(h_off_pos, aligned256(B * sizeof(uint32_t)));
        const uint64_t h_off_next = plus64(h_off_sid, aligned256(B * sizeof(uint32_t)));
        const uint64_t h_off_ple = plus64(h_off_next, aligned256(B * sizeof(int32_t)));
        const uint64_t h_total = plus64(h_off_ple, aligned256(B * kH * sizeof(float)));
        decode_pinned_ = PinnedBuffer(h_total);
        auto* hbase = static_cast<uint8_t*>(decode_pinned_.p);
        h_tokens_ = reinterpret_cast<uint32_t*>(hbase + h_off_tok);
        h_positions_ = reinterpret_cast<uint32_t*>(hbase + h_off_pos);
        h_sess_ids_ = reinterpret_cast<uint32_t*>(hbase + h_off_sid);
        h_next_ = reinterpret_cast<int32_t*>(hbase + h_off_next);
        h_ple_emb_ = reinterpret_cast<float*>(hbase + h_off_ple);

        // A staged graph can still combine both decode parts when host PLE is ready.
        bool coherent_ple = env_flag_qwen4("G4_QWEN4_PLE_COHERENT", true);
#ifdef _WIN32
        coherent_ple = coherent_ple && qwen4::query_coherent_mailbox_supported();
#endif
        if (use_unified_graph_ && coherent_ple && !profile_.op_profile_enabled) {
            ple_mailbox_buf_ = CoherentMappedBuffer(sizeof(qwen4::PleCoherentMailbox));
            h_ple_mailbox_ = static_cast<qwen4::PleCoherentMailbox*>(ple_mailbox_buf_.host_ptr);
            d_ple_mailbox_ = static_cast<qwen4::PleCoherentMailbox*>(ple_mailbox_buf_.dev_ptr);
        } else if (use_unified_graph_ && use_graph_) {
            ev_staged_ple_fork_.create(hipEventDisableTiming);
        }

        // Prefill workspace + QuantBlas (when prefill_backend != sequential).
        if (options_.prefill_backend != PrefillBackend::sequential) {
            const PrefillArenaLayout P = compute_prefill_arena_layout(options_);
            pf_cap_ = P.pf_cap;
            pf_qsa_ws_bytes_ = P.pf_qsa_ws_bytes;
            quant_blas_ = std::make_unique<quant::QuantBlas>();
            const bool default_fast_1pass = (options_.prefill_passes == 1);
            quant_blas_->set_fast_mode(env_flag_qwen4("G4_QWEN4_BLAS_FAST", default_fast_1pass));

            prefill_arena_ = DevBuffer(P.total_bytes);
            auto* pbase = static_cast<uint8_t*>(prefill_arena_.p);
            auto pptr = [&](uint64_t o) -> void* { return pbase + o; };

            pf_tokens_ = static_cast<uint32_t*>(pptr(P.po_tok));
            pf_embed_ = static_cast<float*>(pptr(P.po_embed));
            pf_res_hc_ = static_cast<float*>(pptr(P.po_res_hc));
            pf_hc_xn_ = static_cast<float*>(pptr(P.po_hc_xn));
            pf_hc_xn_f16_ = reinterpret_cast<__half*>(pf_hc_xn_);
            pf_hc_lo_inject_ = static_cast<float*>(pptr(P.po_hc_lo_inject));
            pf_hc_lo_silu_ = static_cast<float*>(pptr(P.po_hc_lo_silu));
            pf_hc_lo_f16_ = reinterpret_cast<__half*>(pf_hc_lo_silu_);
            pf_hc_gate_ = static_cast<float*>(pptr(P.po_hc_gate));
            pf_hc_gate_f16_ = reinterpret_cast<__half*>(pf_hc_gate_);
            pf_hc_inject_ = static_cast<float*>(pptr(P.po_hc_inject));
            pf_mixed_ = static_cast<float*>(pptr(P.po_mixed));
            pf_mixed_f16_ = static_cast<__half*>(pptr(P.po_mixed_f16));
            pf_mixed_q8_ = static_cast<quant::BlockQ8_1*>(pptr(P.po_mixed_q8));
            pf_block_out_ = static_cast<float*>(pptr(P.po_block_out));
            pf_ple_emb_ = static_cast<float*>(pptr(P.po_ple_emb));
            pf_qkvz_ = static_cast<float*>(pptr(P.po_qkvz));
            pf_ba_ = static_cast<float*>(pptr(P.po_ba));
            pf_gdn_q_ = static_cast<float*>(pptr(P.po_gdn_q));
            pf_gdn_k_ = static_cast<float*>(pptr(P.po_gdn_k));
            pf_gdn_v_ = static_cast<float*>(pptr(P.po_gdn_v));
            pf_gdn_beta_ = static_cast<float*>(pptr(P.po_gdn_beta));
            pf_gdn_gate_ = static_cast<float*>(pptr(P.po_gdn_gate));
            pf_gdn_o_ = static_cast<float*>(pptr(P.po_gdn_o));
            pf_gdn_out_ = static_cast<float*>(pptr(P.po_gdn_out));
            pf_gdn_out_f16_ = static_cast<__half*>(pptr(P.po_gdn_out_f16));
            pf_router_logits_ = static_cast<float*>(pptr(P.po_router_logits));
            pf_top_ids_ = static_cast<int32_t*>(pptr(P.po_top_ids));
            pf_top_weights_ = static_cast<float*>(pptr(P.po_top_weights));
            pf_expert_offsets_ = static_cast<int32_t*>(pptr(P.po_expert_offsets));
            pf_sorted_tok_ = static_cast<int32_t*>(pptr(P.po_sorted_tok));
            pf_sorted_weights_ = static_cast<float*>(pptr(P.po_sorted_weights));
            pf_slot_to_sorted_ = static_cast<int32_t*>(pptr(P.po_slot_to_sorted));
            pf_moe_inter_q8_ = static_cast<quant::BlockQ8_1*>(pptr(P.po_moe_inter_q8));
            pf_moe_inter_f16_ = static_cast<__half*>(pptr(P.po_moe_inter_f16));
            pf_moe_inter_scales_ = static_cast<float*>(pptr(P.po_moe_inter_scales));
            pf_moe_x_or_down_ = static_cast<float*>(pptr(P.po_moe_x_or_down));
            pf_moe_gate_ = static_cast<float*>(pptr(P.po_moe_gate));
            pf_moe_up_ = static_cast<float*>(pptr(P.po_moe_up));
            pf_shexp_gate_scalar_ = static_cast<float*>(pptr(P.po_shexp_gate_scalar));
            pf_shexp_hidden_ = static_cast<float*>(pptr(P.po_shexp_hidden));
            pf_shexp_hidden_f16_ = static_cast<__half*>(pptr(P.po_shexp_hidden_f16));
            pf_shexp_gate_proj_ = static_cast<float*>(pptr(P.po_shexp_gate_proj));
            pf_shexp_up_proj_ = static_cast<float*>(pptr(P.po_shexp_up_proj));
            pf_shexp_down_out_ = static_cast<float*>(pptr(P.po_shexp_down_out));
            pf_qsa_ws_ = pptr(P.po_qsa_ws);

            // Pinned host staging for double-buffered prefill tokens & PLE embeddings + MoE router host bucketing.
            const uint64_t hp_tok0 = 0;
            const uint64_t hp_tok1 = aligned256(uint64_t(pf_cap_) * sizeof(uint32_t));
            const uint64_t hp_ple0 = plus64(hp_tok1, aligned256(uint64_t(pf_cap_) * sizeof(uint32_t)));
            const uint64_t hp_ple1 = plus64(hp_ple0, aligned256(uint64_t(pf_cap_) * kH * sizeof(float)));
            const uint64_t hp_ids = plus64(hp_ple1, aligned256(uint64_t(pf_cap_) * kH * sizeof(float)));
            const uint64_t hp_w = plus64(hp_ids, aligned256(uint64_t(pf_cap_) * kExpertsUsed * sizeof(int32_t)));
            const uint64_t hp_total = plus64(hp_w, aligned256(uint64_t(pf_cap_) * kExpertsUsed * sizeof(float)));
            prefill_pinned_ = PinnedBuffer(hp_total);
            auto* hpbase = static_cast<uint8_t*>(prefill_pinned_.p);
            h_pf_tokens_[0] = reinterpret_cast<uint32_t*>(hpbase + hp_tok0);
            h_pf_tokens_[1] = reinterpret_cast<uint32_t*>(hpbase + hp_tok1);
            h_pf_ple_emb_[0] = reinterpret_cast<float*>(hpbase + hp_ple0);
            h_pf_ple_emb_[1] = reinterpret_cast<float*>(hpbase + hp_ple1);
            h_pf_top_ids_ = reinterpret_cast<int32_t*>(hpbase + hp_ids);
            h_pf_top_weights_ = reinterpret_cast<float*>(hpbase + hp_w);
        }

        if (offload_) {
            const uint64_t meta_bytes = qwen4::ExpertOffload::offload_meta_device_bytes();
            offload_meta_arena_ = DevBuffer(meta_bytes);
            auto* mbase = static_cast<uint8_t*>(offload_meta_arena_.p);
            uint64_t moff = 0;
            d_perm_ = reinterpret_cast<int32_t*>(mbase + moff);
            moff += aligned256(size_t(kTrunkLayers) * kExperts * sizeof(int32_t));
            d_expert_hits_ = reinterpret_cast<uint32_t*>(mbase + moff);
            moff += aligned256(size_t(kTrunkLayers) * kExperts * sizeof(uint32_t));
            d_hot_count_ = reinterpret_cast<uint32_t*>(mbase + moff);
            moff += aligned256(size_t(kTrunkLayers) * sizeof(uint32_t));
            d_has_cold_ = reinterpret_cast<uint32_t*>(mbase + moff);
            moff += aligned256(size_t(kTrunkLayers) * sizeof(uint32_t));
            d_perm_ids_ = reinterpret_cast<int32_t*>(mbase + moff);
            moff += aligned256(32u * sizeof(int32_t));
            auto* scalars = reinterpret_cast<uint32_t*>(mbase + moff);
            d_step_seq_ = scalars;
            d_timeout_flag_ = scalars + 16;
            moff += aligned256(64u * sizeof(uint32_t));
            d_cold_outputs_ = reinterpret_cast<float*>(mbase + moff);

            offload_ctrl_pinned_ = PinnedBuffer(aligned256(sizeof(uint32_t)) + aligned256((kExperts + 1u) * sizeof(int32_t)));
            auto* hcbase = static_cast<uint8_t*>(offload_ctrl_pinned_.p);
            h_offload_timeout_ = reinterpret_cast<uint32_t*>(hcbase);
            h_pf_cold_offsets_ = reinterpret_cast<int32_t*>(hcbase + aligned256(sizeof(uint32_t)));
            *h_offload_timeout_ = 0u;

            // §1 Double-buffered 40x256 prefill & decode logical route counters + HIP-graph-safe ctrl blocks.
            const uint64_t bank_bytes = aligned256(size_t(qwen4::kRouteCounterTotalElems) * sizeof(uint32_t));
            const uint64_t ctrl_bytes = aligned256(sizeof(qwen4::RouteCounterCtrl));
            route_counter_arena_ = DevBuffer(2u * bank_bytes + 2u * ctrl_bytes);
            auto* rbase = static_cast<uint8_t*>(route_counter_arena_.p);
            d_decode_hits_banks_ = reinterpret_cast<uint32_t*>(rbase);
            d_prefill_hits_banks_ = reinterpret_cast<uint32_t*>(rbase + bank_bytes);
            d_decode_route_ctrl_ = reinterpret_cast<qwen4::RouteCounterCtrl*>(rbase + 2u * bank_bytes);
            d_prefill_route_ctrl_ = reinterpret_cast<qwen4::RouteCounterCtrl*>(rbase + 2u * bank_bytes + ctrl_bytes);

            const uint64_t snap_bytes = aligned256(size_t(qwen4::kRouteCounterBankElems) * sizeof(uint32_t));
            const uint64_t perm_row_bytes = aligned256(size_t(kExperts) * sizeof(int32_t));
            route_ctrl_pinned_ = PinnedBuffer(2u * snap_bytes + 2u * ctrl_bytes + perm_row_bytes);
            auto* hrbase = static_cast<uint8_t*>(route_ctrl_pinned_.p);
            h_decode_hits_snap_ = reinterpret_cast<uint32_t*>(hrbase);
            h_prefill_hits_snap_ = reinterpret_cast<uint32_t*>(hrbase + snap_bytes);
            h_decode_route_ctrl_ = reinterpret_cast<qwen4::RouteCounterCtrl*>(hrbase + 2u * snap_bytes);
            h_prefill_route_ctrl_ = reinterpret_cast<qwen4::RouteCounterCtrl*>(hrbase + 2u * snap_bytes + ctrl_bytes);
            h_online_perm_row_ = reinterpret_cast<int32_t*>(hrbase + 2u * snap_bytes + 2u * ctrl_bytes);
            std::memset(hrbase, 0, route_ctrl_pinned_.bytes);

            if (offload_->dma_batch() > 0u && offload_->staging_bytes() > 0u) {
                pf_stage_arena_ = DevBuffer(offload_->staging_bytes());
                auto* sbase = static_cast<uint8_t*>(pf_stage_arena_.p);
                uint64_t soff = 0;
                for (int b = 0; b < 2; ++b) {
                    for (unsigned p = 0; p < 3u; ++p) {
                        d_pf_stage_[b][p] = sbase + soff;
                        soff += aligned256(size_t(offload_->dma_batch()) * offload_->max_plane_stride(p));
                    }
                }
            }
        }
    }

    // ========================================================================
    // Per-Session State Pointers & Paged KV Management
    // ========================================================================

    uint8_t* session_state_base(uint32_t session) const noexcept {
        return static_cast<uint8_t*>(state_arena_.p) + uint64_t(session) * session_state_stride_;
    }

    float* session_gdn_ssm(uint32_t session, uint32_t recr_idx) const noexcept {
        if (use_gdn_state_bf16_) return nullptr;
        const uint64_t off = uint64_t(recr_idx) * (gdn_s_layer_bytes_ + gdn_conv_layer_bytes_);
        return reinterpret_cast<float*>(session_state_base(session) + off);
    }

    uint16_t* session_gdn_ssm_bf16(uint32_t session, uint32_t recr_idx) const noexcept {
        if (!use_gdn_state_bf16_) return nullptr;
        const uint64_t off = uint64_t(recr_idx) * (gdn_s_layer_bytes_ + gdn_conv_layer_bytes_);
        return reinterpret_cast<uint16_t*>(session_state_base(session) + off);
    }

    float* session_gdn_conv(uint32_t session, uint32_t recr_idx) const noexcept {
        const uint64_t off = uint64_t(recr_idx) * (gdn_s_layer_bytes_ + gdn_conv_layer_bytes_) + gdn_s_layer_bytes_;
        return reinterpret_cast<float*>(session_state_base(session) + off);
    }

    float* session_ple_conv(uint32_t session) const noexcept {
        const uint64_t off = uint64_t(kRecurrentLayers) * (gdn_s_layer_bytes_ + gdn_conv_layer_bytes_);
        return reinterpret_cast<float*>(session_state_base(session) + off);
    }

    float* session_qsa_tail(uint32_t session, uint32_t fa_idx) const noexcept {
        const uint64_t off = uint64_t(kRecurrentLayers) * (gdn_s_layer_bytes_ + gdn_conv_layer_bytes_) +
                             ple_conv_state_bytes_ + uint64_t(fa_idx) * qsa_tail_layer_bytes_;
        return reinterpret_cast<float*>(session_state_base(session) + off);
    }

    void reset_session_buffers(uint32_t session) {
        hip_check(hipMemsetAsync(session_state_base(session), 0, session_state_stride_, stream_.s),
                  "zero session state");
        if (!paged_kv_ && kv_transform_has_bms(options_.kv_transform) && bms_sealed_layer_bytes_ > 0) {
            for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                hip_check(hipMemsetAsync(linear_bms_sealed_[session][fa], 0, bms_sealed_layer_bytes_, stream_.s),
                          "zero linear bms_sealed");
            }
        }
    }

    qwen4::QsaKvCacheView make_kv_view(uint32_t session, uint32_t fa_idx) const noexcept {
        qwen4::QsaKvCacheView v{};
        v.k_fmt = kv_k_fmt_;
        v.v_fmt = kv_v_fmt_;
        v.kv_transform = options_.kv_transform;
        const bool has_bms = kv_transform_has_bms(options_.kv_transform);
        if (has_bms) {
            const size_t layer = size_t(session) * kFullAttnLayers + fa_idx;
            v.bms_stage = static_cast<float*>(bms_stage_arena_.p) +
                layer * (qwen4::qsa_bms_stage_bytes() / sizeof(float));
        }
        if (paged_kv_) {
            v.cache_k = paged_k_layers_[fa_idx];
            v.cache_v = paged_v_layers_[fa_idx];
            v.page_table = d_page_table_;
            v.page_table_stride = page_table_stride_;
            v.session_id = session;
            v.capacity_tokens = options_.context;
            if (has_bms) {
                v.bms_mu_k = paged_bms_mu_k_[fa_idx];
                v.bms_mu_v = paged_bms_mu_v_[fa_idx];
                v.bms_sealed = paged_bms_sealed_[fa_idx];
            }
        } else {
            v.cache_k = linear_k_layers_[session][fa_idx];
            v.cache_v = linear_v_layers_[session][fa_idx];
            v.page_table = nullptr;
            v.page_table_stride = 0;
            v.session_id = 0;
            v.capacity_tokens = options_.context;
            if (has_bms) {
                v.bms_mu_k = linear_bms_mu_k_[session][fa_idx];
                v.bms_mu_v = linear_bms_mu_v_[session][fa_idx];
                v.bms_sealed = linear_bms_sealed_[session][fa_idx];
            }
        }
        return v;
    }

    qwen4::QsaIndexerCacheView make_idx_view(uint32_t session, uint32_t fa_idx) const noexcept {
        qwen4::QsaIndexerCacheView v{};
        v.tail_k_raw = session_qsa_tail(session, fa_idx);
        v.k_raw_optional = nullptr;
        if (paged_kv_) {
            v.k_pooled = paged_idx_layers_[fa_idx];
            v.page_table = d_page_table_;
            v.page_table_stride = page_table_stride_;
            v.session_id = session;
            v.capacity_blocks = max_blocks_;
        } else {
            v.k_pooled = linear_idx_layers_[session][fa_idx];
            v.page_table = nullptr;
            v.page_table_stride = 0;
            v.session_id = 0;
            v.capacity_blocks = max_blocks_;
        }
        return v;
    }

    void recycle_page(int32_t page) {
        free_kv_pages_.push_back(page);
        if (offload_ && offload_->elastic())
            std::push_heap(free_kv_pages_.begin(), free_kv_pages_.end(), std::greater<>{});
    }
    void update_used_page_end() {
        if (!offload_ || !offload_->elastic()) return;
        used_page_end_ = 0;
        for (const auto& row : session_pages_)
            for (int32_t p : row) used_page_end_ = std::max(used_page_end_, uint32_t(p + 1));
    }

    void release_session_pages(uint32_t session) {
        if (!paged_kv_) return;
        auto& pages = session_pages_[session];
        if (pages.empty()) return;
        if (kv_transform_has_bms(options_.kv_transform)) {
            const int32_t* dev_row = d_page_table_ + size_t(session) * page_table_stride_;
            const uint32_t n_lp = static_cast<uint32_t>(pages.size());
            for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                qwen4::qsa_bms_clear_session_sealed(paged_bms_sealed_[fa], dev_row, n_lp, stream_.s);
            }
        }
        for (int32_t phys : pages) {
            recycle_page(phys);
        }
        pages.clear();
        update_used_page_end();
        int32_t* row = h_page_table_.data() + size_t(session) * page_table_stride_;
        std::fill(row, row + page_table_stride_, -1);
        hip_check(hipMemcpyAsync(d_page_table_ + size_t(session) * page_table_stride_,
                                 row, size_t(page_table_stride_) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_.s), "clear page table");
    }

    void release_trailing_kv_pages(uint32_t session, uint32_t new_pos) {
        if (!paged_kv_) return;
        const size_t keep_pages = kv_pages_for_tokens(new_pos);
        auto& pages = session_pages_[session];
        if (pages.size() <= keep_pages) return;
        if (kv_transform_has_bms(options_.kv_transform)) {
            const int32_t* dev_row = d_page_table_ + size_t(session) * page_table_stride_ + keep_pages;
            const uint32_t n_drop = static_cast<uint32_t>(pages.size() - keep_pages);
            for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                qwen4::qsa_bms_clear_session_sealed(paged_bms_sealed_[fa], dev_row, n_drop, stream_.s);
            }
        }
        int32_t* row = h_page_table_.data() + size_t(session) * page_table_stride_;
        const size_t old_n = pages.size();
        for (size_t lp = old_n; lp > keep_pages; --lp) {
            recycle_page(pages.back());
            pages.pop_back();
            row[lp - 1u] = -1;
        }
        update_used_page_end();
        hip_check(hipMemcpyAsync(d_page_table_ + size_t(session) * page_table_stride_ + keep_pages,
                                 row + keep_pages, (old_n - keep_pages) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_.s), "release trailing pages");
    }

    size_t required_kv_pages(std::span<const std::pair<uint32_t, uint32_t>> reqs) const {
        if (!paged_kv_) return 0;
        size_t need_total = 0;
        for (auto [s, target_tokens] : reqs) {
            const size_t need_pages = kv_pages_for_tokens(target_tokens);
            if (need_pages > session_pages_[s].size()) {
                need_total += need_pages - session_pages_[s].size();
            }
        }
        if (need_total > free_kv_pages_.size()) {
            throw std::runtime_error("Qwen4-35B paged KV pool exhausted (need " +
                                     std::to_string(need_total) + " pages, free " +
                                     std::to_string(free_kv_pages_.size()) + ")");
        }
        return need_total;
    }

    void ensure_kv_pages_batch(std::span<const std::pair<uint32_t, uint32_t>> reqs) {
        const size_t need_total = required_kv_pages(reqs);
        if (!need_total) return;
        const bool elastic = offload_ && offload_->elastic();
        if (elastic) {
            const auto required = uint32_t(total_kv_pages_ - free_kv_pages_.size() + need_total);
            if (required > offload_->mapped_pages()) {
                try {
                    quiesce_offload_streams();
                    fold_gpu_offload_hits();
                    offload_->cancel_pending_promotion(true);
                    offload_->ensure_pages(required);
                    sync_offload_device_tables();
                    sync_offload_graph_signature();
                } catch (...) {
                    healthy_.store(false, std::memory_order_release);
                    throw;
                }
            }
        }
        for (auto [s, target_tokens] : reqs) {
            const size_t need_pages = kv_pages_for_tokens(target_tokens);
            auto& pages = session_pages_[s];
            const size_t old_n = pages.size();
            if (need_pages <= old_n) continue;
            int32_t* row = h_page_table_.data() + size_t(s) * page_table_stride_;
            for (size_t lp = old_n; lp < need_pages; ++lp) {
                if (elastic) std::pop_heap(free_kv_pages_.begin(), free_kv_pages_.end(), std::greater<>{});
                const int32_t phys = free_kv_pages_.back();
                if (elastic) used_page_end_ = std::max(used_page_end_, uint32_t(phys + 1));
                free_kv_pages_.pop_back();
                pages.push_back(phys);
                row[lp] = phys;
            }
            hip_check(hipMemcpyAsync(d_page_table_ + size_t(s) * page_table_stride_ + old_n,
                                     row + old_n, (need_pages - old_n) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_.s), "update page table");
        }
    }

    // ========================================================================
    // PLE Async Fetch (Decode & Prefill Chunk-Wide Deduplication)
    // ========================================================================

    int32_t ple_cache_key(int32_t row_id) const noexcept {
        return (ple_blk_elems_ > qwen4::kPleHeadDim) ? (row_id >> 1) : row_id;
    }

    uint64_t start_ple_fetch_decode(const int32_t* row_ids, int B, float* h_ple_out) {
        if (profile_.any_enabled()) {
            ple_fetch_t0_ = std::chrono::steady_clock::now();
        }
        const int total_rows = B * int(kPleNumHeads);
        ple_miss_jobs_.clear();
        if (ple_cache_.enabled()) {
            uint8_t raw[qwen4::kPleMaxReadBytes];
            for (int i = 0; i < total_rows; ++i) {
                if (ple_cache_.lookup(ple_cache_key(row_ids[i]), raw)) {
                    qwen4::dequant_ple_row_f32(
                        ple_dtype_, raw, row_ids[i], h_ple_out + size_t(i) * qwen4::kPleHeadDim);
                } else {
                    ple_miss_jobs_.push_back(AsyncPlePool::MissJob{row_ids[i], i});
                }
            }
        } else {
            for (int i = 0; i < total_rows; ++i) {
                ple_miss_jobs_.push_back(AsyncPlePool::MissJob{row_ids[i], i});
            }
        }
        ple_miss_raw_.resize(ple_miss_jobs_.size() * ple_read_bytes_);
        return ple_pool_->submit_async(ple_miss_jobs_.data(), ple_miss_jobs_.size(),
                                       ple_miss_raw_.data(), h_ple_out);
    }

    void finish_ple_fetch_decode(uint64_t ple_gen, int B) {
        ple_pool_->wait_done(ple_gen);
        if (ple_cache_.enabled() && !ple_miss_jobs_.empty()) {
            for (size_t i = 0; i < ple_miss_jobs_.size(); ++i) {
                ple_cache_.insert(ple_cache_key(ple_miss_jobs_[i].row_id),
                                  ple_miss_raw_.data() + i * ple_read_bytes_);
            }
        }
        if (B == 1 && profile_.any_enabled()) {
            const auto t1 = std::chrono::steady_clock::now();
            profile_.record_ple_fetch_us(
                std::chrono::duration<double, std::micro>(t1 - ple_fetch_t0_).count());
        }
    }

    void finish_ple_fetch_and_h2d_decode(uint64_t ple_gen, int B, const float* h_ple_out, float* d_ple_out) {
        finish_ple_fetch_decode(ple_gen, B);
        hip_check(hipMemcpyAsync(d_ple_out, h_ple_out, size_t(B) * kH * sizeof(float),
                                 hipMemcpyHostToDevice, ple_h2d_stream_.s), "PLE decode H2D");
        hip_check(hipEventRecord(ev_ple_h2d_done_.e, ple_h2d_stream_.s), "record ple_h2d_done");
    }

    // Phase 5A coherent host-mapped PLE fetch for B=1 Unified Single-Stage hipGraph.
    // Writes 16x128 FP32 rows into h_ple_mailbox_->emb_f32 and publishes ready_seq = step_seq
    // (or abort_flag = 1 on I/O error) with system-visible release semantics.
    uint64_t start_ple_fetch_decode_coherent(const int32_t* row_ids, uint32_t step_seq) {
        const bool prof = profile_.any_enabled();
        if (prof) {
            ple_fetch_t0_ = std::chrono::steady_clock::now();
        }
        __atomic_store_n(&h_ple_mailbox_->abort_flag, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&h_ple_mailbox_->aborted_observed, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&h_ple_mailbox_->stall_cycles, 0ull, __ATOMIC_RELAXED);
        __atomic_store_n(&h_ple_mailbox_->record_stall, prof ? 1u : 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&h_ple_mailbox_->expected_seq, step_seq, __ATOMIC_RELEASE);

        ple_miss_jobs_.clear();
        if (ple_cache_.enabled()) {
            uint8_t raw[qwen4::kPleMaxReadBytes];
            for (int i = 0; i < int(kPleNumHeads); ++i) {
                if (ple_cache_.lookup(ple_cache_key(row_ids[i]), raw)) {
                    qwen4::dequant_ple_row_f32(
                        ple_dtype_, raw, row_ids[i],
                        h_ple_f32_staging_.data() + size_t(i) * qwen4::kPleHeadDim);
                } else {
                    ple_miss_jobs_.push_back(AsyncPlePool::MissJob{row_ids[i], i});
                }
            }
        } else {
            for (int i = 0; i < int(kPleNumHeads); ++i) {
                ple_miss_jobs_.push_back(AsyncPlePool::MissJob{row_ids[i], i});
            }
        }

        if (ple_miss_jobs_.empty()) {
            std::memcpy(h_ple_mailbox_->emb_f32, h_ple_f32_staging_.data(),
                        h_ple_f32_staging_.size() * sizeof(float));
            std::atomic_thread_fence(std::memory_order_seq_cst);
            __atomic_store_n(&h_ple_mailbox_->ready_seq, step_seq, __ATOMIC_RELEASE);
            if (prof) {
                const auto t1 = std::chrono::steady_clock::now();
                profile_.record_ple_fetch_us(
                    std::chrono::duration<double, std::micro>(t1 - ple_fetch_t0_).count());
            }
            return 0;
        }

        ple_miss_raw_.resize(ple_miss_jobs_.size() * ple_read_bytes_);
        AsyncPlePool::JobDesc desc{};
        desc.jobs = ple_miss_jobs_.data();
        desc.n_jobs = ple_miss_jobs_.size();
        desc.raw_out = ple_miss_raw_.data();
        desc.f32_out = h_ple_f32_staging_.data();
        desc.coherent_f32_dst = h_ple_mailbox_->emb_f32;
        desc.coherent_f32_count = h_ple_f32_staging_.size();
        desc.ready_seq_ptr = &h_ple_mailbox_->ready_seq;
        desc.abort_flag_ptr = &h_ple_mailbox_->abort_flag;
        desc.target_seq = step_seq;
        return ple_pool_->submit_async(desc);
    }

    void finish_ple_fetch_decode_coherent(uint64_t ple_gen) {
        if (ple_gen == 0) return;
        ple_pool_->wait_done(ple_gen);
        if (ple_cache_.enabled() && !ple_miss_jobs_.empty()) {
            for (size_t i = 0; i < ple_miss_jobs_.size(); ++i) {
                ple_cache_.insert(ple_cache_key(ple_miss_jobs_[i].row_id),
                                  ple_miss_raw_.data() + i * ple_read_bytes_);
            }
        }
        if (profile_.any_enabled()) {
            const auto t1 = std::chrono::steady_clock::now();
            profile_.record_ple_fetch_us(
                std::chrono::duration<double, std::micro>(t1 - ple_fetch_t0_).count());
        }
    }

    // Chunk-wide deduplicated async PLE fetch for prefill T tokens with parallel 8-thread scatter
    // directly into double-buffered pinned h_pf_ple_emb_[slot].
    uint64_t start_ple_fetch_prefill(const int32_t* row_ids, int T, int slot, bool slot_h2d_pending) {
        const size_t total = static_cast<size_t>(T) * kPleNumHeads;
        pf_ple_sorted_u64_.resize(total);
        for (size_t i = 0; i < total; ++i) {
            pf_ple_sorted_u64_[i] =
                (static_cast<uint64_t>(static_cast<uint32_t>(row_ids[i])) << 32u) |
                static_cast<uint64_t>(static_cast<uint32_t>(i));
        }
        std::sort(pf_ple_sorted_u64_.begin(), pf_ple_sorted_u64_.end());

        pf_ple_unique_ids_.clear();
        pf_ple_unique_group_off_.clear();
        for (size_t i = 0; i < total; ) {
            const int32_t rid = static_cast<int32_t>(pf_ple_sorted_u64_[i] >> 32u);
            pf_ple_unique_ids_.push_back(rid);
            pf_ple_unique_group_off_.push_back(static_cast<uint32_t>(i));
            while (i < total && static_cast<int32_t>(pf_ple_sorted_u64_[i] >> 32u) == rid) ++i;
        }
        pf_ple_unique_group_off_.push_back(static_cast<uint32_t>(total));

        // Ensure any H2D from 2 chunks ago reading h_pf_ple_emb_[slot] has finished before writing it.
        if (slot_h2d_pending) {
            hip_check(hipEventSynchronize(ev_pf_ple_h2d_done_[slot].e), "wait prev slot ple h2d");
        }

        float* dst_slot_buf = h_pf_ple_emb_[slot];
        const size_t U = pf_ple_unique_ids_.size();
        ple_miss_jobs_.clear();
        if (ple_cache_.enabled()) {
            uint8_t raw[qwen4::kPleMaxReadBytes];
            float tmp[qwen4::kPleHeadDim];
            for (size_t u = 0; u < U; ++u) {
                const int32_t rid = pf_ple_unique_ids_[u];
                if (ple_cache_.lookup(ple_cache_key(rid), raw)) {
                    qwen4::dequant_ple_row_f32(ple_dtype_, raw, rid, tmp);
                    const uint32_t begin = pf_ple_unique_group_off_[u];
                    const uint32_t end = pf_ple_unique_group_off_[u + 1u];
                    for (uint32_t idx = begin; idx < end; ++idx) {
                        const uint32_t flat_slot = static_cast<uint32_t>(pf_ple_sorted_u64_[idx] & 0xFFFFFFFFull);
                        std::memcpy(dst_slot_buf + static_cast<size_t>(flat_slot) * qwen4::kPleHeadDim,
                                    tmp, qwen4::kPleHeadDim * sizeof(float));
                    }
                } else {
                    ple_miss_jobs_.push_back(AsyncPlePool::MissJob{rid, static_cast<int32_t>(u)});
                }
            }
        } else {
            ple_miss_jobs_.reserve(U);
            for (size_t u = 0; u < U; ++u) {
                ple_miss_jobs_.push_back(AsyncPlePool::MissJob{pf_ple_unique_ids_[u], static_cast<int32_t>(u)});
            }
        }
        if (ple_miss_jobs_.empty()) return 0;
        ple_miss_raw_.resize(ple_miss_jobs_.size() * ple_read_bytes_);
        AsyncPlePool::JobDesc desc{};
        desc.jobs = ple_miss_jobs_.data();
        desc.n_jobs = ple_miss_jobs_.size();
        desc.raw_out = ple_miss_raw_.data();
        desc.scatter_sorted_u64 = pf_ple_sorted_u64_.data();
        desc.scatter_group_off = pf_ple_unique_group_off_.data();
        desc.scatter_f32_dst = dst_slot_buf;
        return ple_pool_->submit_async(desc);
    }

    void finish_ple_fetch_and_h2d_prefill(uint64_t ple_gen, int T, int slot, bool prev_ple_consumed_pending) {
        if (ple_gen != 0) {
            ple_pool_->wait_done(ple_gen);
            if (ple_cache_.enabled() && !ple_miss_jobs_.empty()) {
                for (size_t i = 0; i < ple_miss_jobs_.size(); ++i) {
                    ple_cache_.insert(ple_cache_key(ple_miss_jobs_[i].row_id),
                                      ple_miss_raw_.data() + i * ple_read_bytes_);
                }
            }
        }
        // Ensure previous chunk's Layer-1 ple_forward on stream_.s finished reading pf_ple_emb_ before H2D overwrites it.
        if (prev_ple_consumed_pending) {
            hip_check(hipStreamWaitEvent(ple_h2d_stream_.s, ev_ple_consumed_.e, 0), "ple h2d wait consumed");
        }
        hip_check(hipMemcpyAsync(pf_ple_emb_, h_pf_ple_emb_[slot],
                                 static_cast<size_t>(T) * kH * sizeof(float),
                                 hipMemcpyHostToDevice, ple_h2d_stream_.s), "PLE prefill H2D");
        hip_check(hipEventRecord(ev_pf_ple_h2d_done_[slot].e, ple_h2d_stream_.s), "record prefill ple_h2d_done");
    }

    // ========================================================================
    // Scratch View Helpers
    // ========================================================================

    qwen4::HcMixScratch decode_hc_scratch() const noexcept {
        return qwen4::HcMixScratch{d_hc_xn_, d_hc_xn_q8_, d_hc_lo_inject_, d_hc_lo_silu_, d_hc_gate_, d_hc_xn_f16_};
    }

    qwen4::PleForwardScratch decode_ple_scratch() const noexcept {
        return qwen4::PleForwardScratch{d_ple_key_, d_ple_val_, d_ple_gated_, d_ple_normed_};
    }

    qwen4::GdnStepScratch decode_gdn_scratch(quant::BlockQ8_1* out_q8_opt = nullptr) const noexcept {
        return qwen4::GdnStepScratch{
            d_gdn_q_, d_gdn_k_, d_gdn_v_, d_gdn_beta_, d_gdn_gate_, d_gdn_o_,
            d_gdn_head_sq_, d_gdn_head_done_, out_q8_opt, d_gdn_qk_done_};
    }

    qwen4::SharedExpertScratch decode_shexp_scratch() const noexcept {
        return qwen4::SharedExpertScratch{
            d_zero_ids_, d_shexp_gate_scalar_, d_shexp_hidden_,
            d_shexp_gate_proj_, d_shexp_up_proj_, d_shexp_down_out_};
    }

    qwen4::HcMixScratch prefill_hc_scratch() const noexcept {
        return qwen4::HcMixScratch{pf_hc_xn_, nullptr, pf_hc_lo_inject_, pf_hc_lo_silu_, pf_hc_gate_};
    }

    qwen4::PleForwardScratch prefill_ple_scratch() const noexcept {
        // PLE runs before Layer-1 hc_attn: pf_hc_xn, pf_mixed, pf_hc_gate, pf_qkvz are completely dead and disjoint.
        return qwen4::PleForwardScratch{pf_hc_xn_, pf_mixed_, pf_hc_gate_, pf_qkvz_};
    }

    qwen4::GdnStepScratch prefill_gdn_scratch() const noexcept {
        return qwen4::GdnStepScratch{pf_gdn_q_, pf_gdn_k_, pf_gdn_v_, pf_gdn_beta_, pf_gdn_gate_, pf_gdn_o_};
    }

    qwen4::SharedExpertScratch prefill_shexp_scratch() const noexcept {
        return qwen4::SharedExpertScratch{
            nullptr, pf_shexp_gate_scalar_, pf_shexp_hidden_,
            pf_shexp_gate_proj_, pf_shexp_up_proj_, pf_shexp_down_out_};
    }

    // ========================================================================
    // Sampling & Penalty State Helpers
    // ========================================================================

    void record_recent_tokens(uint32_t session, std::span<const uint32_t> tokens) {
        auto& history = recent_tokens_[session];
        tokens = tokens.last(std::min(tokens.size(), kRecentTokenCapacity));
        const size_t keep = kRecentTokenCapacity - tokens.size();
        if (history.size() > keep) {
            history.erase(history.begin(), history.end() - keep);
        }
        history.insert(history.end(), tokens.begin(), tokens.end());
    }

    void record_recent_token(uint32_t session, uint32_t token) {
        record_recent_tokens(session, std::span(&token, 1));
    }

    bool all_rows_greedy(const uint32_t* sessions, int B) const noexcept {
        for (int b = 0; b < B; ++b) {
            if (!session_sampling_[sessions[b]].is_greedy()) return false;
        }
        return true;
    }

    bool prepare_sampling_rows(std::span<const uint32_t> sessions) {
        const int B = static_cast<int>(sessions.size());
        std::array<gpu::SampleConfig, kMaxSessions> cfgs{};
        std::array<uint32_t, kMaxSessions> pen_lens{};
        std::array<float, kMaxSessions> rep_pen{};
        std::array<float, kMaxSessions> pres_pen{};
        std::array<float, kMaxSessions> freq_pen{};
        std::vector<uint32_t> pen_ids(size_t(B) * kMaxPenaltyTokens, 0u);
        std::vector<uint32_t> pen_counts(size_t(B) * kMaxPenaltyTokens, 0u);
        bool any_pen = false;

        for (int b = 0; b < B; ++b) {
            const uint32_t s = sessions[b];
            const auto& opt = session_sampling_[s];
            gpu::SampleConfig c{};
            c.temperature = opt.is_greedy() ? 0.0f : opt.temperature;
            c.top_k = opt.is_greedy() ? 1 : opt.top_k;
            c.top_p = opt.top_p;
            c.min_p = opt.min_p;
            c.softcap = 0.0f; // NO Gemma softcap for Qwen4-35B-A3B!
            c.seed = opt.seed;
            cfgs[b] = c;

            rep_pen[b] = opt.repeat_penalty;
            pres_pen[b] = opt.presence_penalty;
            freq_pen[b] = opt.frequency_penalty;

            if (opt.has_penalties() && !recent_tokens_[s].empty()) {
                const auto& hist = recent_tokens_[s];
                const size_t win = (opt.repeat_last_n > 0u)
                    ? std::min<size_t>(hist.size(), opt.repeat_last_n)
                    : hist.size();
                std::unordered_map<uint32_t, uint32_t> counts;
                counts.reserve(std::min<size_t>(win, kMaxPenaltyTokens));
                for (size_t i = hist.size() - win; i < hist.size(); ++i) {
                    counts[hist[i]] += 1u;
                }
                uint32_t n = 0;
                for (const auto& [tid, cnt] : counts) {
                    if (n >= kMaxPenaltyTokens) break;
                    pen_ids[size_t(b) * kMaxPenaltyTokens + n] = tid;
                    pen_counts[size_t(b) * kMaxPenaltyTokens + n] = cnt;
                    ++n;
                }
                pen_lens[b] = n;
                if (n > 0) any_pen = true;
            }
        }

        hip_check(hipMemcpyAsync(d_sample_cfgs_, cfgs.data(), size_t(B) * sizeof(gpu::SampleConfig),
                                 hipMemcpyHostToDevice, stream_.s), "sample cfgs H2D");
        if (any_pen) {
            hip_check(hipMemcpyAsync(d_pen_ids_, pen_ids.data(), pen_ids.size() * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "pen ids H2D");
            hip_check(hipMemcpyAsync(d_pen_counts_, pen_counts.data(), pen_counts.size() * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "pen counts H2D");
            hip_check(hipMemcpyAsync(d_pen_lens_, pen_lens.data(), size_t(B) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "pen lens H2D");
            hip_check(hipMemcpyAsync(d_rep_pen_, rep_pen.data(), size_t(B) * sizeof(float),
                                     hipMemcpyHostToDevice, stream_.s), "rep pen H2D");
            hip_check(hipMemcpyAsync(d_pres_pen_, pres_pen.data(), size_t(B) * sizeof(float),
                                     hipMemcpyHostToDevice, stream_.s), "pres pen H2D");
            hip_check(hipMemcpyAsync(d_freq_pen_, freq_pen.data(), size_t(B) * sizeof(float),
                                     hipMemcpyHostToDevice, stream_.s), "freq pen H2D");
        }
        return any_pen;
    }

    void launch_sampling(int B, bool any_pen, bool all_greedy,
                         const uint32_t* dev_positions, uint32_t single_position) {
        if (any_pen) {
            gpu::apply_logit_penalties_batch(d_logits_, int(kVocab), B,
                                             d_pen_ids_, d_pen_counts_, d_pen_lens_,
                                             int(kMaxPenaltyTokens),
                                             d_rep_pen_, d_pres_pen_, d_freq_pen_,
                                             0.0f, stream_.s);
        }
        if (all_greedy) {
            if (B == 1) {
                gpu::argmax_fast_checked(d_logits_, int(kVocab), d_next_,
                                         d_sample_ws_, sample_ws_bytes_, nullptr, 0.0f, stream_.s);
            } else {
                gpu::argmax_batch_fast_checked(d_logits_, int(kVocab), d_next_, B,
                                               d_sample_ws_, sample_ws_bytes_, nullptr, 0.0f, stream_.s);
            }
        } else {
            gpu::sample_batch_fast_checked_per_row(d_logits_, int(kVocab), d_next_, B,
                                                   dev_positions, single_position,
                                                   d_sample_ws_, sample_ws_bytes_,
                                                   d_sample_cfgs_, stream_.s);
        }
    }

    // ========================================================================
    // B=1 Decode Execution (2-Graph Split + L0-Overlapped PLE + Per-Op Profile)
    // ========================================================================

    hipEvent_t acquire_op_event() {
        const size_t idx = op_ev_used_++;
        if (idx >= op_ev_pool_.size()) {
            op_ev_pool_.emplace_back();
            op_ev_pool_.back().create(hipEventDefault);
        }
        return op_ev_pool_[idx].e;
    }

    void flush_op_timings() {
        for (const auto& rec : pending_op_timings_) {
            float ms = 0.0f;
            hip_check(hipEventElapsedTime(&ms, rec.ev_a, rec.ev_b), "op_ev_elapsed");
            *rec.bucket_us += static_cast<double>(ms) * 1000.0;
        }
        pending_op_timings_.clear();
        op_ev_used_ = 0u;
    }

    void discard_op_timings() noexcept {
        pending_op_timings_.clear();
        op_ev_used_ = 0u;
    }

    template <class Fn>
    void timed_op(double& bucket_us, Fn&& fn) {
        if (!profile_.op_profile_enabled) {
            fn();
            return;
        }
        hipEvent_t ev_a = acquire_op_event();
        hipEvent_t ev_b = acquire_op_event();
        hip_check(hipEventRecord(ev_a, stream_.s), "op_ev_a");
        fn();
        hip_check(hipEventRecord(ev_b, stream_.s), "op_ev_b");
        pending_op_timings_.push_back(PendingOpTiming{&bucket_us, ev_a, ev_b});
    }

    bool moe_use_nt(quant::GgmlType dt, int batch = 2) const noexcept {
        if (!use_mall_nt_) return false;
        if (batch <= 1 && !use_moe_b1_nt_) return false;
        if (dt == quant::GgmlType::IQ3_S) return use_moe_iq3s_nt_;
        return true;
    }

    void decode_linear_maybe_q8(const quant::TensorRef& w,
                                const float* x_f32,
                                const quant::BlockQ8_1* x_q8,
                                float* y,
                                int B,
                                bool non_temporal = false,
                                const __half* x_f16 = nullptr) const {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            if (x_f16 != nullptr && is_dense_f16_supported_dtype(w.dtype)) {
                quant::quant_gemv_decode_f16(w, x_f16, y, B, stream_.s, false, 0, non_temporal);
            } else {
                quant::quant_gemv_decode(w, x_f32, y, B, stream_.s, false, quant::GemvActMode::fp32_ref);
            }
        } else if (act_mode_ == quant::GemvActMode::q8_1_dp4a &&
                   x_q8 != nullptr &&
                   is_quantized_dtype(w.dtype)) {
            quant::quant_gemv_decode_q8_1(w, x_q8, y, B, stream_.s, false, 0, non_temporal);
        } else {
            quant::quant_gemv_decode(w, x_f32, y, B, stream_.s, false, act_mode_);
        }
    }

    static bool is_hc_down_fast_dtype(const quant::TensorRef& w) noexcept {
        if (w.dtype == quant::GgmlType::Q8_0) {
            if ((w.cols % 32) != 0) return false;
            return !w.is_soa || quant::soa_q8_0_is_row_local(w.cols);
        }
        if ((w.cols % 256) != 0) return false;
        if (w.dtype == quant::GgmlType::Q6_K) return true;
        if (w.dtype == quant::GgmlType::Q5_K && !w.is_soa) return true;
        if (w.dtype == quant::GgmlType::Q4_K && !w.is_soa) return true;
        return false;
    }

    static bool is_hc_up_fast_dtype(const quant::TensorRef& w) noexcept {
        if (w.dtype == quant::GgmlType::BF16 && !w.is_soa && w.cols == int(kHcLowRank)) {
            return true;
        }
        return is_hc_down_fast_dtype(w);
    }

    bool is_hc_1launch_supported(const quant::TensorRef& w_down, const quant::TensorRef& w_up) const noexcept {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            return qwen4::hc_is_f16_supported(w_down, w_up);
        }
        return (act_mode_ == quant::GemvActMode::q8_1_dp4a) &&
               is_hc_down_fast_dtype(w_down) &&
               is_hc_up_fast_dtype(w_up);
    }

    bool is_hc_rmssq_supported(const quant::TensorRef& w_down, const quant::TensorRef& w_up) const noexcept {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            return qwen4::hc_is_f16_supported(w_down, w_up);
        }
        return is_hc_1launch_supported(w_down, w_up) &&
               w_down.dtype != quant::GgmlType::Q5_K &&
               w_down.dtype != quant::GgmlType::Q4_K;
    }

    bool is_gdn_pair_supported(const quant::TensorRef& w_qkvg, const quant::TensorRef& w_ba) const noexcept {
        if (act_mode_ != quant::GemvActMode::q8_1_dp4a &&
            act_mode_ != quant::GemvActMode::f16_fdot2) return false;
        if (w_ba.dtype != quant::GgmlType::Q8_0) return false;
        if (w_qkvg.dtype == quant::GgmlType::Q6_K) return (w_qkvg.is_soa == w_ba.is_soa);
        if (w_qkvg.dtype == quant::GgmlType::Q5_K || w_qkvg.dtype == quant::GgmlType::Q4_K) return !w_qkvg.is_soa;
        if (w_qkvg.dtype == quant::GgmlType::Q8_0) return true;
        return false;
    }

    bool is_qsa_qkv_fused_supported(const LayerWeightsQwen4& lw) const noexcept {
        return (act_mode_ == quant::GemvActMode::q8_1_dp4a ||
                act_mode_ == quant::GemvActMode::f16_fdot2) &&
               lw.attn_q.dtype == quant::GgmlType::Q8_0 &&
               lw.attn_k.dtype == quant::GgmlType::Q8_0 &&
               lw.attn_v.dtype == quant::GgmlType::Q8_0 &&
               lw.attn_q.is_soa == lw.attn_k.is_soa &&
               lw.attn_q.is_soa == lw.attn_v.is_soa &&
               lw.attn_q.cols == lw.attn_k.cols &&
               lw.attn_q.cols == lw.attn_v.cols;
    }

    bool is_shexp_fused_supported(const LayerWeightsQwen4& lw) const noexcept {
        return (act_mode_ == quant::GemvActMode::q8_1_dp4a ||
                act_mode_ == quant::GemvActMode::f16_fdot2) &&
               is_hc_down_fast_dtype(lw.ffn_gate_shexp) &&
               is_hc_down_fast_dtype(lw.ffn_up_shexp) &&
               is_hc_down_fast_dtype(lw.ffn_down_shexp) &&
               lw.ffn_gate_shexp.rows == int(kSharedExpertFfn) &&
               lw.ffn_gate_shexp.cols == int(kH) &&
               lw.ffn_up_shexp.rows == int(kSharedExpertFfn) &&
               lw.ffn_up_shexp.cols == int(kH) &&
               lw.ffn_down_shexp.rows == int(kH) &&
               lw.ffn_down_shexp.cols == int(kSharedExpertFfn);
    }

    bool is_lm_head_fused_argmax_supported() const noexcept {
        if ((act_mode_ != quant::GemvActMode::q8_1_dp4a &&
             act_mode_ != quant::GemvActMode::f16_fdot2) ||
            w_output_.cols != int(kH)) return false;
        const auto dt = w_output_.dtype;
        return dt == quant::GgmlType::Q6_K ||
               dt == quant::GgmlType::Q8_0 ||
               dt == quant::GgmlType::Q5_K ||
               dt == quant::GgmlType::Q4_K;
    }

    bool is_lm_head_fused_topk_supported() const noexcept {
        return is_lm_head_fused_argmax_supported();
    }

    bool is_moe_epilogue_supported(quant::GgmlType dt) const noexcept {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            return quant::is_moe_f16_supported_dtype(dt);
        }
        return is_moe_epilogue_fast_dtype(dt);
    }

    void log_dtype_coverage_summary() const {
        int hc_fast = 0, gdn_pair = 0, qsa_qkv = 0, shexp_fast = 0, moe_epi = 0;
        for (uint32_t l = 0; l < kTrunkLayers; ++l) {
            const auto& lw = layers_[l];
            if (is_hc_1launch_supported(lw.hc_attn_down_inject, lw.hc_attn_up)) ++hc_fast;
            if (is_hc_1launch_supported(lw.hc_ffn_down_inject, lw.hc_ffn_up)) ++hc_fast;
            if (!lw.is_full_attn) {
                if (is_gdn_pair_supported(lw.attn_qkv_gate, lw.ssm_beta_alpha)) ++gdn_pair;
            } else {
                if (is_qsa_qkv_fused_supported(lw)) ++qsa_qkv;
            }
            if (is_shexp_fused_supported(lw)) ++shexp_fast;
            if (is_moe_epilogue_supported(lw.ffn_down_exps.dtype)) ++moe_epi;
        }
        if (is_hc_1launch_supported(w_output_hc_down_, w_output_hc_up_)) ++hc_fast;

        std::string df_str;
        if (dflash2_) {
            df_str = std::string(" dflash2=") + quant::ggml_type_name(dflash2_->inspection().primary_weight_dtype);
        }
        std::fprintf(
            stderr,
            "[Qwen4-DtypeCoverage] act=%s ple=%s(threads=%u) embd=%s lm_head=%s%s "
            "hc_1launch=%d/81 gdn_pair=%d/30 qsa_qkv=%d/10 shexp=%d/40 moe_epi=%d/40 "
            "(L0:qkvg=%s,ssm_o=%s,hc_up=%s,moe_g=%s,moe_d=%s,shexp=%s L3:q=%s,o=%s)%s\n",
            act_mode_name_qwen4(act_mode_),
            quant::ggml_type_name(ple_dtype_),
            resolve_ple_io_threads(),
            quant::ggml_type_name(w_token_embd_.dtype),
            quant::ggml_type_name(w_output_.dtype),
            w_output_is_soa_ ? "+soa" : "",
            hc_fast, gdn_pair, qsa_qkv, shexp_fast, moe_epi,
            quant::ggml_type_name(layers_[0].attn_qkv_gate.dtype),
            quant::ggml_type_name(layers_[0].ssm_out.dtype),
            quant::ggml_type_name(layers_[0].hc_attn_up.dtype),
            quant::ggml_type_name(layers_[0].ffn_gate_exps.dtype),
            quant::ggml_type_name(layers_[0].ffn_down_exps.dtype),
            quant::ggml_type_name(layers_[0].ffn_gate_shexp.dtype),
            quant::ggml_type_name(layers_[3].attn_q.dtype),
            quant::ggml_type_name(layers_[3].attn_output.dtype),
            df_str.c_str());
    }

    quant::LoraOutputEpilogue project_output_lora(const float* x_f32, int rows, hipStream_t stream) const {
        if (!output_lora_.active()) return {};
        auto* z = static_cast<float*>(output_lora_z_.p);
        lora_project_a(output_lora_, x_f32, z, rows, stream);
        return output_lora_.epilogue(z);
    }

    void apply_output_lora(const float* x_f32, float* logits, int rows, hipStream_t stream) const {
        const auto lora = project_output_lora(x_f32, rows, stream);
        if (lora.lora_b) lora_add_b(output_lora_, lora.z, logits, rows, stream);
    }

    void decode_lm_head_argmax(const float* x_f32, const quant::BlockQ8_1* x_q8,
                               int32_t* ids, void* workspace, int rows,
                               const __half* x_f16 = nullptr) const {
        const auto lora = project_output_lora(x_f32, rows, stream_.s);
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            quant::quant_gemv_decode_lm_head_f16_argmax(
                w_output_, x_f16, ids, workspace, rows, stream_.s, use_mall_nt_,
                lora.lora_b ? &lora : nullptr);
        } else {
            quant::quant_gemv_decode_lm_head_q8_1_argmax(
                w_output_, x_q8, ids, workspace, rows, stream_.s, use_mall_nt_,
                lora.lora_b ? &lora : nullptr);
        }
    }

    void decode_lm_head(const float* x_f32,
                        const quant::BlockQ8_1* x_q8,
                        float* logits_out,
                        int B,
                        const __half* x_f16 = nullptr) const {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            const __half* f16_ptr = x_f16;
            if (f16_ptr == nullptr) {
                quant::quant_f32_to_f16_vec(x_f32, d_mixed_f16_, B, int(kH), stream_.s);
                f16_ptr = d_mixed_f16_;
            }
            if (is_dense_f16_supported_dtype(w_output_.dtype)) {
                quant::quant_gemv_decode_f16(
                    w_output_, f16_ptr, logits_out, B, stream_.s, false, 0, false);
            } else {
                quant::quant_gemv_decode(
                    w_output_, x_f32, logits_out, B, stream_.s, false, quant::GemvActMode::fp32_ref);
            }
        } else if (w_output_is_soa_ && w_output_.dtype == quant::GgmlType::Q6_K) {
            const quant::BlockQ8_1* q8_ptr = x_q8;
            if (q8_ptr == nullptr) {
                quant::quant_q8_1_vec(x_f32, d_mixed_q8_, B, int(kH), stream_.s);
                q8_ptr = d_mixed_q8_;
            }
            // Keep Q6_K lm_head at NT=0 (gfx1100 slc/dlc regresses +96 us on Q6_K with zero GDN MALL gain).
            quant::quant_gemv_decode_q6_K_soa_q8_1(
                w_output_, q8_ptr, logits_out, B, stream_.s, false, 0, false);
        } else {
            decode_linear_maybe_q8(w_output_, x_f32, x_q8, logits_out, B, false);
        }
        apply_output_lora(x_f32, logits_out, B, stream_.s);
    }

    struct FfnHandoff {
        bool combine_pending = false;
        const float* bo2_opt = nullptr;
        float* rms_sq_ready = nullptr;
    };

    struct DecodePartBGraph {
        HipGraphExecGuard graph;
        FfnHandoff handoff;
    };

    static bool is_moe_epilogue_fast_dtype(quant::GgmlType dt) noexcept {
        return dt == quant::GgmlType::IQ3_XXS ||
               dt == quant::GgmlType::IQ3_S   ||
               dt == quant::GgmlType::IQ4_XS  ||
               dt == quant::GgmlType::Q4_K    ||
               dt == quant::GgmlType::Q5_K    ||
               dt == quant::GgmlType::IQ2_XXS ||
               dt == quant::GgmlType::IQ2_XS  ||
               dt == quant::GgmlType::IQ2_S;
    }

    static bool is_simd_q8_cpu_dtype(quant::GgmlType dt) noexcept {
        return dt == quant::GgmlType::Q4_K ||
               dt == quant::GgmlType::Q5_K ||
               dt == quant::GgmlType::IQ4_XS ||
               dt == quant::GgmlType::IQ3_XXS ||
               dt == quant::GgmlType::IQ3_S;
    }

    bool online_promo_active() const noexcept {
        return online_promo_enabled_ && offload_ != nullptr && dflash2_ == nullptr;
    }

    uint32_t* active_route_hits_banks() const noexcept {
        if (!offload_) return nullptr;
        return in_prefill_phase_ ? d_prefill_hits_banks_ : d_decode_hits_banks_;
    }

    const qwen4::RouteCounterCtrl* active_route_ctrl() const noexcept {
        if (!offload_) return nullptr;
        return in_prefill_phase_ ? d_prefill_route_ctrl_ : d_decode_route_ctrl_;
    }

    uint64_t compute_offload_cold_mask() const noexcept {
        if (!offload_) return 0u;
        uint64_t mask = 0u;
        for (uint32_t l = 0; l < kTrunkLayers; ++l) {
            if (offload_->cold_count(l) > 0u) mask |= (uint64_t(1u) << l);
        }
        return mask;
    }

    uint64_t compute_offload_perm_mask() const noexcept {
        if (!offload_) return 0u;
        uint64_t mask = 0u;
        for (uint32_t l = 0; l < kTrunkLayers; ++l) {
            if (offload_->layer_permuted(l)) mask |= (uint64_t(1u) << l);
        }
        return mask;
    }

    void update_decode_route_sample_mask() {
        if (!offload_ || !d_decode_route_ctrl_ || !h_decode_route_ctrl_) return;
        const uint32_t desired = offload_decode_path() ? 0u : allres_sample_mask_;
        if (h_decode_route_ctrl_->sample_mask != desired) {
            h_decode_route_ctrl_->sample_mask = desired;
            hip_check(hipMemcpyAsync(&d_decode_route_ctrl_->sample_mask,
                                     &h_decode_route_ctrl_->sample_mask,
                                     sizeof(uint32_t), hipMemcpyHostToDevice, stream_.s),
                      "update decode route sample_mask");
        }
    }

    void sync_offload_graph_signature() {
        if (!offload_) return;
        const uint64_t cm = compute_offload_cold_mask();
        const uint64_t pm = compute_offload_perm_mask();
        if (cm != offload_graph_cold_mask_ || pm != offload_graph_perm_mask_) {
            offload_graph_cold_mask_ = cm;
            offload_graph_perm_mask_ = pm;
            invalidate_graphs();
            update_decode_route_sample_mask();
        }
    }

    bool offload_decode_path() const noexcept {
        return offload_ && (offload_->cold_experts() > 0u || offload_->any_permuted());
    }

    uint64_t eager_decode_layer_mask() const noexcept {
        return offload_mailbox_enabled_ ? 0u : offload_graph_cold_mask_;
    }

    bool decode_graphs_enabled() const noexcept {
        return use_graph_ && !has_mixed_moe_gate_up_ &&
               !(in_prefill_phase_ && offload_);
    }

    uint32_t decode_part_b_graph_end() const noexcept {
        const uint64_t cold_in_part_b = eager_decode_layer_mask() & ~uint64_t{1};
        return cold_in_part_b == 0u ? kTrunkLayers : uint32_t(std::countr_zero(cold_in_part_b));
    }

    void signal_offload_mailbox_abort(bool abort_val) noexcept {
        if (!h_offload_mailbox_) return;
        const uint32_t v = abort_val ? 1u : 0u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (uint32_t l = 0; l < kTrunkLayers; ++l) {
            __atomic_store_n(&h_offload_mailbox_[l].abort_flag, v, __ATOMIC_RELEASE);
        }
    }

    struct OffloadMailboxWakeGuard {
        Qwen4_35B_Engine& eng;
        bool armed;
        OffloadMailboxWakeGuard(Qwen4_35B_Engine& e, bool should_arm) noexcept
            : eng(e), armed(should_arm && e.offload_mailbox_enabled_ && e.mb_thread_.joinable()) {
            if (armed) {
                eng.mb_active_.store(true, std::memory_order_seq_cst);
                if (eng.mb_sleeping_.load(std::memory_order_seq_cst) > 0u) {
                    std::lock_guard<std::mutex> lk(eng.mb_mu_);
                    eng.mb_cv_.notify_all();
                }
            }
        }
        ~OffloadMailboxWakeGuard() {
            if (armed) eng.mb_active_.store(false, std::memory_order_seq_cst);
        }
        OffloadMailboxWakeGuard(const OffloadMailboxWakeGuard&) = delete;
        OffloadMailboxWakeGuard& operator=(const OffloadMailboxWakeGuard&) = delete;
    };

    void wait_offload_mailbox_quiescent() noexcept {
        if (!offload_mailbox_enabled_ || !h_offload_mailbox_ || !mb_thread_.joinable()) return;
        OffloadMailboxWakeGuard wake(*this, true);
        while (!mb_stop_.load(std::memory_order_acquire)) {
            bool pending = mb_busy_.load(std::memory_order_seq_cst);
            if (!pending) {
                for (uint32_t l = 0; l < kTrunkLayers; ++l) {
                    const uint32_t req = __atomic_load_n(&h_offload_mailbox_[l].req_seq, __ATOMIC_SEQ_CST);
                    const uint32_t done = __atomic_load_n(&h_offload_mailbox_[l].done_seq, __ATOMIC_SEQ_CST);
                    if (req != done) {
                        pending = true;
                        break;
                    }
                }
            }
            if (!pending && !mb_busy_.load(std::memory_order_seq_cst)) break;
            std::this_thread::yield();
        }
    }

    void quiesce_offload_streams() {
        if (stream_.s) hip_check(hipStreamSynchronize(stream_.s), "offload quiesce stream");
        if (aux_stream_.s) hip_check(hipStreamSynchronize(aux_stream_.s), "offload quiesce aux_stream");
        if (dma_stream_.s) hip_check(hipStreamSynchronize(dma_stream_.s), "offload quiesce dma_stream");
        pf_dma_buf_used_[0] = false;
        pf_dma_buf_used_[1] = false;
        wait_offload_mailbox_quiescent();
    }

    void sync_offload_device_tables() {
        if (!offload_ || !d_perm_ || !d_hot_count_) return;
        std::array<int32_t, kTrunkLayers * kExperts> flat_perm{};
        for (uint32_t l = 0; l < kTrunkLayers; ++l) {
            const auto& p = offload_->perm(l);
            std::memcpy(flat_perm.data() + size_t(l) * kExperts, p.data(), kExperts * sizeof(int32_t));
        }
        hip_check(hipMemcpy(d_perm_, flat_perm.data(), flat_perm.size() * sizeof(int32_t),
                            hipMemcpyHostToDevice), "sync offload perm");
        const auto& hc = offload_->hot_counts();
        hip_check(hipMemcpy(d_hot_count_, hc.data(), hc.size() * sizeof(uint32_t),
                            hipMemcpyHostToDevice), "sync offload hot_count");
    }

    void fold_gpu_offload_hits() {
        if (!offload_ || !d_decode_hits_banks_ || !h_decode_hits_snap_) return;
        if (decode_hits_snap_recorded_) {
            hip_check(hipEventSynchronize(ev_decode_hits_snap_.e), "fold pending decode snap");
            const uint64_t added = offload_->fold_decode_gpu_hits(h_decode_hits_snap_);
            if (added > 0u) (void)offload_->maybe_age_decode_hits(added);
            decode_hits_snap_recorded_ = false;
        }
        for (uint32_t bank = 0u; bank < 2u; ++bank) {
            const uint32_t* src = d_decode_hits_banks_ + size_t(bank) * qwen4::kRouteCounterBankElems;
            hip_check(hipMemcpy(h_decode_hits_snap_, src,
                                size_t(qwen4::kRouteCounterBankElems) * sizeof(uint32_t),
                                hipMemcpyDeviceToHost),
                      "read offload decode hits bank");
            const uint64_t added = offload_->fold_decode_gpu_hits(h_decode_hits_snap_);
            if (added > 0u) (void)offload_->maybe_age_decode_hits(added);
        }
        hip_check(hipMemsetAsync(d_decode_hits_banks_, 0,
                                 size_t(qwen4::kRouteCounterTotalElems) * sizeof(uint32_t),
                                 stream_.s),
                  "zero offload decode hits banks");
        decode_snap_step_accum_ = 0u;
    }

    void finish_prefill_expert_cache() {
        if (!offload_ || !d_prefill_hits_banks_ || !h_prefill_hits_snap_) return;
        hip_check(hipMemcpy(h_prefill_hits_snap_, d_prefill_hits_banks_,
                            size_t(qwen4::kRouteCounterBankElems) * sizeof(uint32_t),
                            hipMemcpyDeviceToHost),
                  "read prefill hits bank");
        hip_check(hipMemsetAsync(d_prefill_hits_banks_, 0,
                                 size_t(qwen4::kRouteCounterBankElems) * sizeof(uint32_t),
                                 stream_.s),
                  "zero prefill hits bank");
        (void)offload_->fold_prefill_gpu_hits(h_prefill_hits_snap_);
        if (offload_->cold_experts() > 0u && online_promo_active()) {
            (void)offload_->enqueue_prefill_warm_candidates(prefill_warm_cap_);
        }
    }

    void service_expert_cache_boundary() {
        if (!offload_ || !healthy() || dflash2_) return;

        // 1. Poll any completed async decode counter snapshot (non-blocking!).
        if (decode_hits_snap_recorded_) {
            const hipError_t q = hipEventQuery(ev_decode_hits_snap_.e);
            if (q == hipSuccess) {
                const uint64_t added = offload_->fold_decode_gpu_hits(h_decode_hits_snap_);
                if (added > 0u) {
                    (void)offload_->maybe_age_decode_hits(added);
                }
                decode_hits_snap_recorded_ = false;
            } else if (q != hipErrorNotReady) {
                hip_check(q, "poll decode hits snapshot");
            }
        }

        // 2. Schedule event-ordered async bank flip + D2H + zero every decode_snap_steps_.
        decode_snap_step_accum_ += 1u;
        if (!decode_hits_snap_recorded_ && decode_snap_step_accum_ >= decode_snap_steps_) {
            decode_snap_step_accum_ = 0u;
            const uint32_t drained_bank = decode_active_bank_;
            decode_active_bank_ ^= 1u;
            h_decode_route_ctrl_->active_bank = decode_active_bank_;
            hip_check(hipMemcpyAsync(&d_decode_route_ctrl_->active_bank,
                                     &h_decode_route_ctrl_->active_bank,
                                     sizeof(uint32_t), hipMemcpyHostToDevice, stream_.s),
                      "flip decode route bank");
            hip_check(hipEventRecord(ev_decode_compute_done_.e, stream_.s), "rec decode compute done");
            hip_check(hipStreamWaitEvent(dma_stream_.s, ev_decode_compute_done_.e, 0), "dma wait decode compute");
            const uint32_t* bank_ptr =
                d_decode_hits_banks_ + size_t(drained_bank) * qwen4::kRouteCounterBankElems;
            hip_check(hipMemcpyAsync(h_decode_hits_snap_, bank_ptr,
                                     size_t(qwen4::kRouteCounterBankElems) * sizeof(uint32_t),
                                     hipMemcpyDeviceToHost, dma_stream_.s),
                      "async decode hits D2H");
            qwen4::moe_route_counter_zero_bank(d_decode_hits_banks_, drained_bank,
                                               qwen4::kRouteCounterBankElems, dma_stream_.s);
            hip_check(hipEventRecord(ev_decode_hits_snap_.e, dma_stream_.s), "rec decode hits snap");
            decode_hits_snap_recorded_ = true;
        }

        // 3. Bounded online promotion state machine (1 in-flight, same-layer victim).
        if (!online_promo_active() || offload_->cold_experts() == 0u) return;

        const auto poll = offload_->poll_online_promotion();
        if (poll == qwen4::OnlinePollStatus::ready_to_commit) {
            // Drain old GPU readers and mailbox worker before D2D commit and host mirror mutation.
            if (stream_.s) hip_check(hipStreamSynchronize(stream_.s), "online commit stream drain");
            if (aux_stream_.s) hip_check(hipStreamSynchronize(aux_stream_.s), "online commit aux drain");
            wait_offload_mailbox_quiescent();

            bool committed = false;
            try {
                committed = offload_->commit_online_promotion(
                    stream_.s,
                    [this](unsigned layer, const int32_t* perm_row, uint32_t hot) {
                        (void)hot;
                        std::memcpy(h_online_perm_row_, perm_row, size_t(kExperts) * sizeof(int32_t));
                        hip_check(hipMemcpyAsync(d_perm_ + size_t(layer) * kExperts,
                                                 h_online_perm_row_,
                                                 size_t(kExperts) * sizeof(int32_t),
                                                 hipMemcpyHostToDevice, stream_.s),
                                  "online commit perm H2D");
                    });
            } catch (...) {
                if (offload_->unhealthy()) {
                    healthy_.store(false, std::memory_order_release);
                }
                throw;
            }
            if (offload_->unhealthy()) {
                healthy_.store(false, std::memory_order_release);
                throw std::runtime_error("Qwen4-35B expert cache became unhealthy during online promotion");
            }
            if (committed) {
                sync_offload_graph_signature();
            }
        } else if (poll == qwen4::OnlinePollStatus::none ||
                   poll == qwen4::OnlinePollStatus::stale_cancelled) {
            auto cand = offload_->pop_promotion_candidate();
            if (!cand) {
                cand = offload_->select_promotion_candidate();
            }
            if (cand) {
                if (offload_->online_staging_ready() || offload_->reserve_online_staging()) {
                    (void)offload_->try_begin_online_promotion(*cand, dma_stream_.s);
                }
            }
        }
    }

    void free_offload_mailbox() noexcept {
        if (h_offload_mailbox_) {
            (void)hipHostFree(h_offload_mailbox_);
            h_offload_mailbox_ = nullptr;
            d_offload_mailbox_ = nullptr;
        }
        offload_mailbox_enabled_ = false;
    }

    void stop_offload_mailbox_thread() noexcept {
        if (!mb_thread_.joinable()) return;
        mb_stop_.store(true, std::memory_order_seq_cst);
        {
            std::lock_guard<std::mutex> lk(mb_mu_);
            mb_cv_.notify_all();
        }
        mb_thread_.join();
    }

    bool probe_offload_mailbox() noexcept {
        if (!h_offload_mailbox_ || !d_offload_mailbox_ || !d_block_out_ || !d_step_seq_) return false;
        try {
            auto* mb = h_offload_mailbox_;
            std::memset(mb, 0, sizeof(qwen4::Qwen4OffloadMailboxLayer));
            const uint32_t one = 1u;
            const uint32_t zero = 0u;
            hip_check(hipMemcpy(d_step_seq_, &one, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe seq");
            hip_check(hipMemcpy(d_has_cold_, &one, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe has_cold");
            hip_check(hipMemcpy(d_timeout_flag_, &zero, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe timeout");
            hip_check(hipMemsetAsync(d_cold_outputs_, 0, size_t(kH) * sizeof(float), stream_.s), "mb probe zero out");

            // 1. Probe CPU -> GPU coherent release/acquire + output payload visibility.
            mb->cold_count = 1u;
            mb->cold_slots[0] = 0;
            std::jthread responder([mb]() {
                std::this_thread::sleep_for(std::chrono::microseconds(150));
                mb->output_f32[0] = 1.25f;
                mb->completed_count = 1u;
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&mb->done_seq, 1u, __ATOMIC_RELEASE);
            });
            qwen4::moe_offload_mailbox_wait_copy(
                d_has_cold_, d_step_seq_, d_offload_mailbox_, d_cold_outputs_, d_timeout_flag_,
                1, int(kH), stream_.s, /*max_spins=*/25000000ull);
            const hipError_t sync_err = hipStreamSynchronize(stream_.s);
            responder.join();
            if (sync_err != hipSuccess) return false;

            uint32_t to_val = 1u;
            float out0 = 0.0f;
            hip_check(hipMemcpy(&to_val, d_timeout_flag_, sizeof(uint32_t), hipMemcpyDeviceToHost), "mb probe rd to");
            hip_check(hipMemcpy(&out0, d_cold_outputs_, sizeof(float), hipMemcpyDeviceToHost), "mb probe rd out");
            if (to_val != 0u || out0 != 1.25f) return false;

            // 2. Probe GPU -> CPU coherent dispatch release/acquire visibility.
            std::array<int32_t, kExpertsUsed> probe_ids{};
            probe_ids.fill(int32_t(kExperts - 1u));
            hip_check(hipMemcpy(d_top_ids_, probe_ids.data(), probe_ids.size() * sizeof(int32_t),
                                hipMemcpyHostToDevice), "mb probe ids");
            hip_check(hipMemsetAsync(d_mixed_, 0, size_t(kH) * sizeof(float), stream_.s), "mb probe mixed");
            hip_check(hipMemcpy(d_hot_count_, &zero, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe hot0");
            qwen4::moe_offload_mailbox_dispatch(
                d_top_ids_, d_mixed_, nullptr,
                d_perm_, d_hot_count_, nullptr, d_perm_ids_, d_has_cold_,
                d_step_seq_, d_offload_mailbox_, 1, int(kH), stream_.s, d_timeout_flag_);
            hip_check(hipStreamSynchronize(stream_.s), "mb probe dispatch sync");
            const uint32_t seen_req = __atomic_load_n(&mb->req_seq, __ATOMIC_ACQUIRE);
            const uint32_t seen_cnt = mb->cold_count;

            // Clean up all probe state before starting persistent poller thread.
            std::memset(mb, 0, sizeof(qwen4::Qwen4OffloadMailboxLayer));
            hip_check(hipMemcpy(d_step_seq_, &zero, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe rst seq");
            hip_check(hipMemcpy(d_has_cold_, &zero, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe rst cold");
            hip_check(hipMemcpy(d_timeout_flag_, &zero, sizeof(uint32_t), hipMemcpyHostToDevice), "mb probe rst to");
            hip_check(hipMemsetAsync(d_cold_outputs_, 0, size_t(kH) * sizeof(float), stream_.s), "mb probe rst out");
            hip_check(hipStreamSynchronize(stream_.s), "mb probe rst sync");
            sync_offload_device_tables();
            return seen_req == 1u && seen_cnt == kExpertsUsed;
        } catch (...) {
            return false;
        }
    }

    void start_offload_mailbox_thread() {
        mb_stop_.store(false, std::memory_order_seq_cst);
        mb_active_.store(false, std::memory_order_seq_cst);
        mb_busy_.store(false, std::memory_order_seq_cst);
        mb_sleeping_.store(0u, std::memory_order_seq_cst);
        mb_thread_ = std::thread([this]() {
            std::array<uint32_t, kTrunkLayers> seen{};
            uint32_t hint = 0u;
            int idle_spins = 0;
            const bool q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
            const bool f16_round = (act_mode_ == quant::GemvActMode::f16_fdot2);
            while (!mb_stop_.load(std::memory_order_acquire)) {
                bool any = false;
                for (uint32_t step = 0u; step < kTrunkLayers; ++step) {
                    const uint32_t l = (hint + step) % kTrunkLayers;
                    auto& mb = h_offload_mailbox_[l];
                    const uint32_t seq = __atomic_load_n(&mb.req_seq, __ATOMIC_ACQUIRE);
                    if (seq != seen[l]) {
                        mb_busy_.store(true, std::memory_order_seq_cst);
                        seen[l] = seq;
                        hint = (l + 1u) % kTrunkLayers;
                        any = true;
                        idle_spins = 0;

                        const int batch = static_cast<int>(std::clamp<uint32_t>(mb.batch, 1u, 4u));
                        const uint32_t cnt = std::min<uint32_t>(mb.cold_count, 4u * kExpertsUsed);
                        const bool has_q8 = (mb.has_q8 != 0u);
                        const auto& lw = layers_[l];
                        auto& cb = *cpu_batch_;
                        int valid = 0;
                        for (uint32_t m = 0u; m < cnt; ++m) {
                            const int32_t phys = mb.cold_phys[m];
                            const int32_t slot = mb.cold_slots[m];
                            if (phys < 0 || phys >= int32_t(kExperts) || slot < 0 || slot >= batch * int(kExpertsUsed)) break;
                            const uint8_t* gp = offload_->host_expert_ptr(l, unsigned(phys), 0u);
                            const uint8_t* up = offload_->host_expert_ptr(l, unsigned(phys), 1u);
                            const uint8_t* dp = offload_->host_expert_ptr(l, unsigned(phys), 2u);
                            if (!gp || !up || !dp) break;
                            cb.gate_ptrs[size_t(valid)] = gp;
                            cb.up_ptrs[size_t(valid)] = up;
                            cb.down_ptrs[size_t(valid)] = dp;
                            cb.slots[size_t(valid)] = slot;
                            ++valid;
                        }
                        const size_t n_floats = size_t(batch) * kH;
                        mb.completed_count = 0u;
                        if (valid > 0 && uint32_t(valid) == cnt) {
                            const auto mb_t0 = std::chrono::steady_clock::now();
                            const bool need_f32_copy = !q8 || !has_q8 ||
                                (lw.ffn_gate_exps.dtype != lw.ffn_up_exps.dtype) ||
                                !is_simd_q8_cpu_dtype(lw.ffn_gate_exps.dtype);
                            const float* in_f32_ptr = mb.input_f32;
                            if (need_f32_copy) {
                                std::memcpy(mb_in_f32_.data(), mb.input_f32, n_floats * sizeof(float));
                                in_f32_ptr = mb_in_f32_.data();
                            }
                            cb.evaluate_resolved(
                                *expert_cpu_,
                                lw.ffn_gate_exps.dtype, lw.ffn_up_exps.dtype, lw.ffn_down_exps.dtype,
                                valid, batch, in_f32_ptr, has_q8 ? mb.input_q8 : nullptr,
                                mb_out_f32_.data(), q8, moe_down_prequant_, true, f16_round);
                            std::memcpy(mb.output_f32, mb_out_f32_.data(), size_t(valid) * kH * sizeof(float));
                            mb.completed_count = static_cast<uint32_t>(valid);
                            const auto mb_t1 = std::chrono::steady_clock::now();
                            const uint64_t wait_us = static_cast<uint64_t>(
                                std::chrono::duration_cast<std::chrono::microseconds>(mb_t1 - mb_t0).count());
                            offload_->add_mailbox_wait_us(wait_us);
                            uint32_t row_mask = 0u;
                            for (int m = 0; m < valid; ++m) {
                                row_mask |= (1u << (static_cast<uint32_t>(cb.slots[size_t(m)]) / kExpertsUsed));
                            }
                            const uint64_t tl_cpu = static_cast<uint64_t>(__builtin_popcount(row_mask));
                            mb_cpu_assign_.fetch_add(uint64_t(valid), std::memory_order_relaxed);
                            mb_tok_layers_with_cpu_.fetch_add(tl_cpu, std::memory_order_relaxed);
                            cpu_expert_calls_.fetch_add(uint64_t(valid), std::memory_order_relaxed);
                        }
                        std::atomic_thread_fence(std::memory_order_release);
                        __atomic_store_n(&mb.done_seq, seq, __ATOMIC_RELEASE);
                        mb_busy_.store(false, std::memory_order_seq_cst);
                        break;
                    }
                }
                if (!any) {
                    if (mb_active_.load(std::memory_order_acquire)) {
                        idle_spins = 0;
                    } else if (++idle_spins > 80000) {
                        std::unique_lock<std::mutex> lk(mb_mu_);
                        mb_sleeping_.store(1u, std::memory_order_seq_cst);
                        mb_cv_.wait(lk, [this]() {
                            return mb_stop_.load(std::memory_order_seq_cst) ||
                                   mb_active_.load(std::memory_order_seq_cst);
                        });
                        mb_sleeping_.store(0u, std::memory_order_seq_cst);
                        idle_spins = 0;
                        continue;
                    }
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
                    __builtin_ia32_pause();
#elif defined(_MSC_VER) && defined(_M_X64)
                    _mm_pause();
#else
                    std::this_thread::yield();
#endif
                }
            }
        });
    }

    void init_offload_runtime() {
        hip_check(hipMemsetAsync(offload_meta_arena_.p, 0, offload_meta_arena_.bytes, stream_.s), "zero offload meta");
        hip_check(hipMemsetAsync(route_counter_arena_.p, 0, route_counter_arena_.bytes, stream_.s), "zero route counters");
        hip_check(hipStreamSynchronize(stream_.s), "zero offload meta sync");
        decode_active_bank_ = 0u;
        decode_hits_snap_recorded_ = false;
        decode_snap_step_accum_ = 0u;
        *h_decode_route_ctrl_ = qwen4::RouteCounterCtrl{
            0u, 1u, offload_decode_path() ? 0u : allres_sample_mask_, 0u};
        *h_prefill_route_ctrl_ = qwen4::RouteCounterCtrl{0u, 1u, 0u, 0u};
        hip_check(hipMemcpy(d_decode_route_ctrl_, h_decode_route_ctrl_,
                            sizeof(qwen4::RouteCounterCtrl), hipMemcpyHostToDevice),
                  "init decode route ctrl");
        hip_check(hipMemcpy(d_prefill_route_ctrl_, h_prefill_route_ctrl_,
                            sizeof(qwen4::RouteCounterCtrl), hipMemcpyHostToDevice),
                  "init prefill route ctrl");
        offload_graph_cold_mask_ = compute_offload_cold_mask();
        offload_graph_perm_mask_ = compute_offload_perm_mask();
        sync_offload_device_tables();
        const bool want_mb = env_flag_qwen4("G4_QWEN4_OFFLOAD_MAILBOX", true);
        if (want_mb && qwen4::query_coherent_mailbox_supported()) {
            const size_t mb_bytes = size_t(kTrunkLayers) * sizeof(qwen4::Qwen4OffloadMailboxLayer);
            void* host_p = nullptr;
            if (hipHostMalloc(&host_p, mb_bytes, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess && host_p) {
                void* dev_p = nullptr;
                if (hipHostGetDevicePointer(&dev_p, host_p, 0) == hipSuccess && dev_p) {
                    std::memset(host_p, 0, mb_bytes);
                    h_offload_mailbox_ = static_cast<qwen4::Qwen4OffloadMailboxLayer*>(host_p);
                    d_offload_mailbox_ = static_cast<qwen4::Qwen4OffloadMailboxLayer*>(dev_p);
                    if (probe_offload_mailbox()) {
                        offload_mailbox_enabled_ = true;
                        start_offload_mailbox_thread();
                    } else {
                        free_offload_mailbox();
                    }
                } else {
                    (void)hipHostFree(host_p);
                }
            }
        }
        std::cerr << "[FailNot Offload Qwen4] cpu_isa=" << inspection_.cpu_isa
                  << " threads=" << inspection_.cpu_threads
                  << " mailbox=" << (offload_mailbox_enabled_ ? "coherent-graph" : "eager-pinned")
                  << " mode=" << (offload_->elastic() ? (offload_->pre_mirrored() ? "elastic-pre-mirrored" : "elastic-lazy-d2h") : "static-host")
                  << " prefill_dma_batch=" << offload_->dma_batch() << "\n";
    }

    void reduce_offload_experts(quant::TensorRef down, float* hidden, const float* top_weights,
                                float* out, int batch, bool prequant, bool already_packed,
                                bool all_cold, const float* cold_outputs) {
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2) &&
                             quant::is_moe_f16_supported_dtype(down.dtype);
        if (all_cold) {
            // Static all-cold layers have no resident tensor. Masked slots never read this pointer.
            if (!down.ptr) down.ptr = d_cold_outputs_;
            if (!prequant && !use_f16) {
                hip_check(hipMemsetAsync(hidden, 0, size_t(batch) * kExpertsUsed * kExpertFfn * sizeof(float),
                                         stream_.s), "zero masked MoE hidden");
            }
        }
        const bool down_nt = moe_use_nt(down.dtype, batch);
        if (use_f16) {
            if (!already_packed && !all_cold) {
                quant::quant_f32_to_f16_vec(hidden, d_moe_hidden_f16_, batch * int(kExpertsUsed), int(kExpertFfn), stream_.s);
            }
            quant::quant_moe_down_weighted_sum_f16(down, d_moe_hidden_f16_, d_perm_ids_, top_weights,
                out, batch, kExpertsUsed, stream_.s, false, down_nt, nullptr, cold_outputs);
        } else if (prequant) {
            if (!already_packed && !all_cold) {
                quant::quant_q8_1_vec(hidden, d_moe_hidden_q8_, batch * int(kExpertsUsed), int(kExpertFfn), stream_.s);
            }
            quant::quant_moe_down_weighted_sum_q8_1_nt(down, d_moe_hidden_q8_, d_perm_ids_, top_weights,
                out, batch, kExpertsUsed, down_nt, stream_.s, false, cold_outputs);
        } else {
            const auto safe_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                ? quant::GemvActMode::fp32_ref : act_mode_;
            quant::quant_moe_down_weighted_sum(down, hidden, d_perm_ids_, top_weights,
                out, batch, kExpertsUsed, stream_.s, false, safe_mode, down_nt, nullptr, cold_outputs);
        }
    }

    void emit_decode_moe_mailbox(uint32_t l, const LayerWeightsQwen4& lw, int B, bool use_q8,
                                 bool overlap_shexp = false) {
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool can_gate_up_f16 = use_f16 && lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
            quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype);
        const bool fused_moe_f16 = can_gate_up_f16 && quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype);
        const bool can_gate_up_q8 = use_q8 && lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
            is_quantized_dtype(lw.ffn_gate_exps.dtype);
        const bool prequant = moe_down_prequant_ && use_q8 && is_quantized_dtype(lw.ffn_down_exps.dtype);
        const bool fused_moe_q8 = prequant && can_gate_up_q8 && ((kExpertFfn % 32u) == 0u);
        const bool gate_up_nt = moe_use_nt(lw.ffn_gate_exps.dtype, B);
        const quant::BlockQ8_1* mb_q8 = can_gate_up_q8 ? d_mixed_q8_ : nullptr;
        qwen4::moe_offload_mailbox_dispatch(
            d_top_ids_, d_mixed_, mb_q8, d_perm_ + size_t(l) * kExperts, d_hot_count_ + l,
            active_route_hits_banks(), d_perm_ids_, d_has_cold_ + l,
            d_step_seq_, d_offload_mailbox_ + l, B, int(kH), stream_.s, d_timeout_flag_,
            active_route_ctrl(), qwen4::kRouteCounterBankElems, l * kExperts);

        if (overlap_shexp) {
            // Overlap SharedExp GPU execution on stream_.s with CPU cold expert evaluation!
            if (use_f16) {
                qwen4::shared_expert_decode_fused_f16(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                    d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                    B, stream_.s, /*add_residual=*/false, use_mall_nt_);
            } else {
                qwen4::shared_expert_decode_fused_q8_0(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                    d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                    B, stream_.s, /*add_residual=*/false, use_mall_nt_);
            }
        }

        const bool all_cold = !offload_->elastic() && offload_->hot_count(l) == 0u;
        if (!all_cold) {
            if (can_gate_up_f16) {
                quant::quant_moe_gate_up_silu_f16(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_f16_, d_perm_ids_,
                    fused_moe_f16 ? nullptr : d_moe_hidden_, B, kExpertsUsed, stream_.s,
                    fused_moe_f16 ? d_moe_hidden_f16_ : nullptr, gate_up_nt);
            } else if (can_gate_up_q8) {
                quant::quant_moe_gate_up_silu_q8_1_nt(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_, d_perm_ids_,
                    fused_moe_q8 ? nullptr : d_moe_hidden_, B, kExpertsUsed, gate_up_nt, stream_.s,
                    fused_moe_q8 ? d_moe_hidden_q8_ : nullptr);
            } else {
                const auto safe_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_, d_perm_ids_,
                    d_moe_hidden_, B, kExpertsUsed, stream_.s, safe_mode);
            }
        }
        qwen4::moe_offload_mailbox_wait_copy(d_has_cold_ + l, d_step_seq_, d_offload_mailbox_ + l,
            d_cold_outputs_, d_timeout_flag_, B, int(kH), stream_.s);
        reduce_offload_experts(lw.ffn_down_exps, d_moe_hidden_, d_top_weights_, d_block_out_,
                              B, prequant, use_f16 ? fused_moe_f16 : fused_moe_q8, all_cold, d_cold_outputs_);
    }

    void run_cpu_gpu_experts_on(uint32_t l, const LayerWeightsQwen4& w, int batch,
                                const float* x_dev, const quant::BlockQ8_1* x_q8_opt,
                                const int32_t* top_ids_dev, const float* top_weights_dev,
                                float* hidden_dev, float* out_dev, bool prequant_down,
                                const __half* x_f16_opt = nullptr,
                                bool is_prefill = false) {
        wait_offload_mailbox_quiescent();
        auto& h = *cpu_batch_;
        auto* xf = h.xfer;
        const unsigned hot = offload_->hot_count(l);
        auto gate = w.ffn_gate_exps, up = w.ffn_up_exps, down = w.ffn_down_exps;
        const bool q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
        const bool f16_round = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool can_gate_up_f16 = f16_round && gate.dtype == up.dtype &&
            quant::is_moe_f16_supported_dtype(gate.dtype);
        const bool fused_moe_f16 = can_gate_up_f16 && quant::is_moe_f16_supported_dtype(down.dtype);
        const bool can_packed_q8 = q8 && (x_q8_opt != nullptr) &&
            gate.dtype == up.dtype && is_quantized_dtype(gate.dtype);
        const bool prequant = q8 && prequant_down && is_quantized_dtype(down.dtype);
        const bool fused_moe_q8 = prequant && can_packed_q8 && ((kExpertFfn % 32u) == 0u);

        qwen4::moe_offload_remap_and_count(
            top_ids_dev, d_perm_ + size_t(l) * kExperts, d_hot_count_ + l, nullptr,
            d_perm_ids_, batch * int(kExpertsUsed), int(kExperts), stream_.s);
        auto read = [&](auto* dst, const auto* src, size_t count) {
            hip_check(hipMemcpyAsync(dst, src, sizeof(*dst) * count, hipMemcpyDeviceToHost, stream_.s),
                      "CPU expert inputs");
        };
        read(xf->ids, top_ids_dev, size_t(batch) * kExpertsUsed);
        read(xf->input, x_dev, size_t(batch) * kH);
        if (can_packed_q8) read(xf->packed, x_q8_opt, size_t(batch) * (kH / 32u));
        hip_check(hipEventRecord(ev_cpu_input_.e, stream_.s), "CPU expert input fence");

        if (hot > 0u) {
            gate.experts = up.experts = down.experts = int(hot);
            if (can_gate_up_f16) {
                const __half* x_f16 = x_f16_opt;
                if (x_f16 == nullptr) {
                    quant::quant_f32_to_f16_vec(x_dev, d_mixed_f16_, batch, int(kH), stream_.s);
                    x_f16 = d_mixed_f16_;
                }
                quant::quant_moe_gate_up_silu_f16(gate, up, x_f16, d_perm_ids_,
                    fused_moe_f16 ? nullptr : hidden_dev, batch, kExpertsUsed, stream_.s,
                    fused_moe_f16 ? d_moe_hidden_f16_ : nullptr, moe_use_nt(gate.dtype, batch));
            } else if (can_packed_q8) {
                quant::quant_moe_gate_up_silu_q8_1_nt(gate, up, x_q8_opt, d_perm_ids_,
                    fused_moe_q8 ? nullptr : hidden_dev, batch, kExpertsUsed, moe_use_nt(gate.dtype, batch), stream_.s,
                    fused_moe_q8 ? d_moe_hidden_q8_ : nullptr);
            } else {
                const auto safe_mode = f16_round ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_moe_gate_up_silu(gate, up, x_dev, d_perm_ids_, hidden_dev, batch,
                                              kExpertsUsed, stream_.s, safe_mode);
            }
        }
        hip_check(hipEventSynchronize(ev_cpu_input_.e), "wait for CPU expert inputs");
        const int cold = h.prepare_and_evaluate(
            *expert_cpu_, *offload_, l, gate.dtype, up.dtype, down.dtype,
            batch, q8, prequant, can_packed_q8, f16_round, /*record_hits=*/!is_prefill);
        cpu_expert_calls_.fetch_add(uint64_t(cold), std::memory_order_relaxed);
        if (!is_prefill) {
            uint32_t row_mask = 0u;
            for (int m = 0; m < cold; ++m) {
                row_mask |= (1u << (static_cast<uint32_t>(h.slots[size_t(m)]) / kExpertsUsed));
            }
            eager_step_cpu_assign_ += static_cast<uint64_t>(cold);
            eager_step_tl_cpu_ += static_cast<uint64_t>(__builtin_popcount(row_mask));
            eager_step_counted_routes_ += static_cast<uint64_t>(batch) * kExpertsUsed;
        }
        if (cold > 0) {
            hip_check(hipMemcpyAsync(d_cold_outputs_, xf->output, size_t(batch) * kExpertsUsed * kH * sizeof(float),
                                     hipMemcpyHostToDevice, stream_.s), "CPU expert results");
        }
        reduce_offload_experts(down, hidden_dev, top_weights_dev, out_dev, batch, prequant,
                              f16_round ? fused_moe_f16 : fused_moe_q8, hot == 0u, cold > 0 ? d_cold_outputs_ : nullptr);
    }

    void run_prefill_bucketed_offload(uint32_t l, const LayerWeightsQwen4& lw, int T,
                                      int total_assign, bool use_moe_f16) {
        const uint32_t hot = offload_->hot_count(l);
        const uint32_t cold_slots = kExperts - hot;
        const uint32_t batch_cap = std::max(1u, offload_->dma_batch());
        const bool want_q8_wmma = (total_assign >= 64) && (total_assign >= int(kExperts) * 8);
        const bool want_mt96 = (total_assign >= int(kExperts) * 28);
        auto f16_hint = [want_mt96](uint32_t m) -> int {
            return want_mt96 ? int(m * 28u) : 1;
        };
        auto q8_hint = [want_q8_wmma, want_mt96](uint32_t m) -> int {
            if (!want_q8_wmma) return 1;
            if (want_mt96) return std::max(64, int(m * 28u));
            return std::max(64, int(m * 8u));
        };

        // Snapshot cold CSR offsets asynchronously on dma_stream_ while GPU executes hot slice.
        hip_check(hipEventRecord(ev_pf_off_ready_.e, stream_.s), "pf cold off rec");
        hip_check(hipStreamWaitEvent(dma_stream_.s, ev_pf_off_ready_.e, 0), "pf cold off wait");
        hip_check(hipMemcpyAsync(h_pf_cold_offsets_, pf_expert_offsets_ + hot,
                                 size_t(cold_slots + 1u) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, dma_stream_.s), "pf cold off D2H");

        if (!use_moe_f16) {
            quant::quant_q8_1_vec(pf_mixed_, pf_mixed_q8_, T, kH, stream_.s);
        }

        if (hot > 0u) {
            auto hg = lw.ffn_gate_exps; hg.experts = int(hot);
            auto hu = lw.ffn_up_exps;   hu.experts = int(hot);
            auto hd = lw.ffn_down_exps; hd.experts = int(hot);
            if (use_moe_f16) {
                const int hh = f16_hint(hot);
                quant::quant_moe_prefill_gate_up_silu_f16(
                    hg, hu, pf_mixed_f16_, pf_expert_offsets_, pf_sorted_tok_,
                    pf_moe_inter_f16_, pf_moe_inter_scales_, T, hh, stream_.s);
                if (moe_prefill_scatter_) {
                    quant::quant_moe_prefill_down_f16(
                        hd, pf_moe_inter_f16_, pf_moe_inter_scales_,
                        pf_expert_offsets_, pf_block_out_, hh, stream_.s,
                        pf_sorted_tok_, pf_sorted_weights_, T, /*zero_scatter_out=*/true);
                } else {
                    quant::quant_moe_prefill_down_f16(
                        hd, pf_moe_inter_f16_, pf_moe_inter_scales_,
                        pf_expert_offsets_, pf_moe_x_or_down_, hh, stream_.s);
                }
            } else {
                const int qh = q8_hint(hot);
                quant::quant_moe_prefill_gate_up_silu(
                    hg, hu, pf_mixed_q8_, pf_expert_offsets_, pf_sorted_tok_,
                    nullptr, pf_moe_inter_q8_, T, qh, stream_.s);
                if (moe_prefill_scatter_) {
                    quant::quant_moe_prefill_down(
                        hd, pf_moe_inter_q8_, pf_expert_offsets_,
                        pf_block_out_, qh, stream_.s,
                        pf_sorted_tok_, pf_sorted_weights_, T, /*zero_scatter_out=*/true);
                } else {
                    quant::quant_moe_prefill_down(
                        hd, pf_moe_inter_q8_, pf_expert_offsets_,
                        pf_moe_x_or_down_, qh, stream_.s);
                }
            }
        }

        hip_check(hipStreamSynchronize(dma_stream_.s), "pf cold off sync");
        const uint64_t dma_served =
            (h_pf_cold_offsets_[cold_slots] >= h_pf_cold_offsets_[0])
            ? static_cast<uint64_t>(h_pf_cold_offsets_[cold_slots] - h_pf_cold_offsets_[0])
            : 0ull;
        offload_->record_prefill_routing(static_cast<uint64_t>(total_assign), dma_served);

        struct ColdChunk { uint32_t e0; uint32_t count; };
        std::vector<ColdChunk> chunks;
        chunks.reserve((cold_slots + batch_cap - 1u) / batch_cap);
        for (uint32_t e = hot; e < kExperts;) {
            while (e < kExperts && h_pf_cold_offsets_[e - hot] == h_pf_cold_offsets_[e - hot + 1u]) {
                ++e;
            }
            if (e >= kExperts) break;
            const uint32_t e0 = e;
            uint32_t e_end = std::min<uint32_t>(kExperts, e0 + batch_cap);
            while (e_end > e0 + 1u &&
                   h_pf_cold_offsets_[e_end - 1u - hot] == h_pf_cold_offsets_[e_end - hot]) {
                --e_end;
            }
            chunks.push_back(ColdChunk{e0, e_end - e0});
            e = e_end;
        }

        // Double-buffered async H2D staging on dma_stream_ overlapped with GPU MoE execution on stream_.
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const int buf = static_cast<int>(ci & 1u);
            const uint32_t e0 = chunks[ci].e0;
            const uint32_t m = chunks[ci].count;
            if (pf_dma_buf_used_[buf]) {
                hip_check(hipStreamWaitEvent(dma_stream_.s, ev_dma_done_[buf].e, 0), "pf dma reuse wait");
            }
            for (unsigned p = 0; p < 3u; ++p) {
                const size_t stride = offload_->plane_stride(l, p);
                uint32_t k = 0;
                while (k < m) {
                    const uint32_t phys0 = e0 + k;
                    if (h_pf_cold_offsets_[phys0 - hot] == h_pf_cold_offsets_[phys0 - hot + 1u]) {
                        ++k;
                        continue;
                    }
                    const uint8_t* base_src = offload_->host_expert_ptr(l, phys0, p);
                    if (!base_src) {
                        throw std::runtime_error("Qwen4 prefill DMA: missing host mirror for cold expert");
                    }
                    uint32_t run = 1u;
                    while (k + run < m) {
                        const uint32_t pn = e0 + k + run;
                        if (h_pf_cold_offsets_[pn - hot] == h_pf_cold_offsets_[pn - hot + 1u]) break;
                        const uint8_t* next_src = offload_->host_expert_ptr(l, pn, p);
                        if (next_src != base_src + size_t(run) * stride) break;
                        ++run;
                    }
                    hip_check(hipMemcpyAsync(d_pf_stage_[buf][p] + size_t(k) * stride,
                                             base_src, size_t(run) * stride,
                                             hipMemcpyHostToDevice, dma_stream_.s), "pf cold expert H2D");
                    k += run;
                }
            }
            hip_check(hipEventRecord(ev_dma_ready_[buf].e, dma_stream_.s), "pf dma ready rec");
            hip_check(hipStreamWaitEvent(stream_.s, ev_dma_ready_[buf].e, 0), "pf dma ready wait");

            auto sg = lw.ffn_gate_exps; sg.ptr = d_pf_stage_[buf][0]; sg.experts = int(m);
            auto su = lw.ffn_up_exps;   su.ptr = d_pf_stage_[buf][1]; su.experts = int(m);
            auto sd = lw.ffn_down_exps; sd.ptr = d_pf_stage_[buf][2]; sd.experts = int(m);
            const int32_t* off_slice = pf_expert_offsets_ + e0;
            const bool zero_out = (hot == 0u && ci == 0u);
            if (use_moe_f16) {
                const int ch = f16_hint(m);
                quant::quant_moe_prefill_gate_up_silu_f16(
                    sg, su, pf_mixed_f16_, off_slice, pf_sorted_tok_,
                    pf_moe_inter_f16_, pf_moe_inter_scales_, T, ch, stream_.s);
                if (moe_prefill_scatter_) {
                    quant::quant_moe_prefill_down_f16(
                        sd, pf_moe_inter_f16_, pf_moe_inter_scales_,
                        off_slice, pf_block_out_, ch, stream_.s,
                        pf_sorted_tok_, pf_sorted_weights_, T, zero_out);
                } else {
                    quant::quant_moe_prefill_down_f16(
                        sd, pf_moe_inter_f16_, pf_moe_inter_scales_,
                        off_slice, pf_moe_x_or_down_, ch, stream_.s);
                }
            } else {
                const int qh = q8_hint(m);
                quant::quant_moe_prefill_gate_up_silu(
                    sg, su, pf_mixed_q8_, off_slice, pf_sorted_tok_,
                    nullptr, pf_moe_inter_q8_, T, qh, stream_.s);
                if (moe_prefill_scatter_) {
                    quant::quant_moe_prefill_down(
                        sd, pf_moe_inter_q8_, off_slice,
                        pf_block_out_, qh, stream_.s,
                        pf_sorted_tok_, pf_sorted_weights_, T, zero_out);
                } else {
                    quant::quant_moe_prefill_down(
                        sd, pf_moe_inter_q8_, off_slice,
                        pf_moe_x_or_down_, qh, stream_.s);
                }
            }
            hip_check(hipEventRecord(ev_dma_done_[buf].e, stream_.s), "pf dma done rec");
            pf_dma_buf_used_[buf] = true;
        }

        if (moe_prefill_scatter_ && hot == 0u && chunks.empty()) {
            hip_check(hipMemsetAsync(pf_block_out_, 0, size_t(T) * kH * sizeof(float), stream_.s),
                      "pf zero empty all-cold out");
        }
        if (!moe_prefill_scatter_) {
            qwen4::moe_gather_weighted_sum(
                pf_moe_x_or_down_, pf_slot_to_sorted_, pf_top_weights_,
                pf_block_out_, T, kExpertsUsed, kH, stream_.s);
        }
    }

    FfnHandoff emit_decode_layer_single(uint32_t l, uint32_t session,
                                        const FfnHandoff& prev,
                                        bool defer_ffn_combine,
                                        const float* next_hc_norm_opt,
                                        bool custom_rope = false) {
        const auto& lw = layers_[l];
        const auto hc_sc = decode_hc_scratch();
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
        quant::BlockQ8_1* mixed_q8_opt = use_q8 ? d_mixed_q8_ : nullptr;
        __half* mixed_f16_opt = use_f16 ? d_mixed_f16_ : nullptr;
        uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
        const bool can_hc_epi_base = use_hc_epilogue_ && use_hc_1launch_ && (use_q8 || use_f16);

        // 1. Attention HC mix (Phase-0-free single-barrier when prev FFN epilogue ran,
        //    else 1-launch fused with previous layer's FFN dual-residual combine when pending!)
        timed_op(profile_.sum_hc_us, [&]() {
            if (use_f16) {
                if (prev.rms_sq_ready != nullptr) {
                    qwen4::hc_mix_from_res_rmssq_decode_f16(
                        d_res_hc_, prev.rms_sq_ready, d_hc_yf16_,
                        lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                        d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
                } else {
                    qwen4::hc_combine_norm_mix_decode_f16(
                        d_res_hc_,
                        prev.combine_pending ? d_block_out_ : nullptr,
                        prev.combine_pending ? prev.bo2_opt : nullptr,
                        prev.combine_pending ? d_hc_inject_ : nullptr,
                        lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                        d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
                }
            } else if (prev.rms_sq_ready != nullptr) {
                qwen4::hc_mix_from_res_rmssq_decode_q8_0(
                    d_res_hc_, prev.rms_sq_ready, d_hc_yq8_qs_, d_hc_yq8_d_,
                    lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                    d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
            } else {
                qwen4::hc_combine_norm_mix_decode_q8_0(
                    d_res_hc_,
                    prev.combine_pending ? d_block_out_ : nullptr,
                    prev.combine_pending ? prev.bo2_opt : nullptr,
                    prev.combine_pending ? d_hc_inject_ : nullptr,
                    lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                    d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
            }
        });

        const bool ffn_hc_rmssq = is_hc_rmssq_supported(lw.hc_ffn_down_inject, lw.hc_ffn_up);
        bool attn_epi_done = false;

        // 2. Token mixer: Gated DeltaNet (30 layers) or QSA + Gated GQA (10 layers)
        if (!lw.is_full_attn) {
            const uint32_t ridx = recurrent_layer_index(l);
            const bool want_gdn_q8 = use_q8 && is_quantized_dtype(lw.ssm_out.dtype);
            const bool want_gdn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.ssm_out.dtype);
            timed_op(profile_.sum_gdn_lin_us, [&]() {
                if (is_gdn_pair_supported(lw.attn_qkv_gate, lw.ssm_beta_alpha)) {
                    // Generalized 1-launch GDN pair across {Q4_K, Q5_K, Q6_K, Q8_0} x Q8_0 (NT=0 for Q6_K).
                    if (use_f16) {
                        quant::quant_gemv_decode_pair_f16(
                            lw.attn_qkv_gate, lw.ssm_beta_alpha, d_mixed_f16_, d_qkvz_, d_ba_, 1, stream_.s, false);
                    } else {
                        quant::quant_gemv_decode_pair_q8_1(
                            lw.attn_qkv_gate, lw.ssm_beta_alpha, d_mixed_q8_, d_qkvz_, d_ba_, 1, stream_.s, false);
                    }
                } else {
                    decode_linear_maybe_q8(lw.attn_qkv_gate, d_mixed_, mixed_q8_opt, d_qkvz_, 1, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.ssm_beta_alpha, d_mixed_, mixed_q8_opt, d_ba_, 1,
                                           use_mall_nt_ && lw.ssm_beta_alpha.dtype == quant::GgmlType::Q8_0,
                                           mixed_f16_opt);
                }
            });
            timed_op(profile_.sum_gdn_rec_us, [&]() {
                qwen4::gdn_step_forward(d_qkvz_, d_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                        session_gdn_conv(session, ridx), session_gdn_ssm(session, ridx),
                                        d_gdn_out_, decode_gdn_scratch(want_gdn_q8 ? d_gdn_out_q8_ : nullptr),
                                        1, 1, kRmsEpsF, stream_.s, session_gdn_ssm_bf16(session, ridx),
                                        want_gdn_f16 ? d_gdn_out_f16_ : nullptr);
            });
            const bool use_ssm_epi =
                can_hc_epi_base && ffn_hc_rmssq &&
                (use_f16 ? want_gdn_f16 : want_gdn_q8) &&
                (lw.ssm_out.dtype == quant::GgmlType::Q8_0);
            timed_op(profile_.sum_gdn_lin_us, [&]() {
                if (use_ssm_epi) {
                    if (use_f16) {
                        quant::HcF16Epilogue epi{d_res_hc_, d_hc_inject_, nullptr, lw.hc_ffn_norm,
                                                 d_hc_rms_sq_, d_hc_yf16_};
                        quant::quant_gemv_decode_f16(
                            lw.ssm_out, d_gdn_out_f16_, nullptr, 1, stream_.s, false, 0, use_mall_nt_, &epi);
                    } else {
                        quant::HcCombineEpilogue epi{d_res_hc_, d_hc_inject_, nullptr, lw.hc_ffn_norm,
                                                     d_hc_rms_sq_, d_hc_yq8_qs_, d_hc_yq8_d_};
                        quant::quant_gemv_decode_q8_1(
                            lw.ssm_out, d_gdn_out_q8_, nullptr, 1, stream_.s, false, 0, use_mall_nt_, &epi);
                    }
                } else {
                    decode_linear_maybe_q8(lw.ssm_out, d_gdn_out_, want_gdn_q8 ? d_gdn_out_q8_ : nullptr, d_block_out_, 1,
                                           use_mall_nt_ && lw.ssm_out.dtype == quant::GgmlType::Q8_0,
                                           want_gdn_f16 ? d_gdn_out_f16_ : nullptr);
                }
            });
            attn_epi_done = use_ssm_epi;
        } else {
            const uint32_t fa = full_attn_layer_index(l);
            const auto kv_view = make_kv_view(session, fa);
            const auto idx_view = make_idx_view(session, fa);
            const bool want_attn_q8 = use_q8 && is_quantized_dtype(lw.attn_output.dtype);
            const bool want_attn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.attn_output.dtype);
            const bool can_qsa_qkv = is_qsa_qkv_fused_supported(lw);
            const bool can_idx_bf16 =
                lw.indexer_q_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_k_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_q_proj.cols == lw.indexer_k_proj.cols &&
                (lw.indexer_q_proj.cols % 8) == 0;
            const bool can_qsa_qkv_idx_fused =
                use_qsa_fused_ && can_qsa_qkv && can_idx_bf16 &&
                lw.attn_q.cols == lw.attn_k.cols &&
                lw.attn_q.cols == lw.attn_v.cols &&
                lw.attn_q.cols == lw.indexer_q_proj.cols &&
                (lw.attn_q.cols % 32) == 0;
            if (can_qsa_qkv_idx_fused) {
                timed_op(profile_.sum_qsa_lin_us, [&]() {
                    if (use_f16) {
                        qwen4::qsa_qkv_and_idx_decode_f16_bf16(
                            lw.attn_q, lw.attn_k, lw.attn_v,
                            lw.indexer_q_proj, lw.indexer_k_proj,
                            d_mixed_, d_mixed_f16_,
                            d_qkvz_, d_qsa_k_, d_qsa_v_,
                            d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, 1, stream_.s);
                    } else {
                        qwen4::qsa_qkv_and_idx_decode_q8_0_bf16(
                            lw.attn_q, lw.attn_k, lw.attn_v,
                            lw.indexer_q_proj, lw.indexer_k_proj,
                            d_mixed_, d_mixed_q8_,
                            d_qkvz_, d_qsa_k_, d_qsa_v_,
                            d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, 1, stream_.s);
                    }
                });
            } else if (!profile_.op_profile_enabled && use_qsa_concurrent_ && can_qsa_qkv && can_idx_bf16) {
                // Multi-stream concurrency inside hipGraph: BF16 indexer QK || Q8_0 QKV!
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "qsa fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "qsa aux wait");
                qwen4::qsa_idx_qk_proj_bf16_decode(
                    lw.indexer_q_proj, lw.indexer_k_proj, d_mixed_,
                    d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, 1, aux_stream_.s);
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "qsa join rec");
                if (use_f16) {
                    quant::quant_gemv_decode_q8_0_qkv_f16(
                        lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_f16_, d_qkvz_, d_qsa_k_, d_qsa_v_, 1, stream_.s, use_mall_nt_);
                } else {
                    quant::quant_gemv_decode_q8_0_qkv(
                        lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_q8_, d_qkvz_, d_qsa_k_, d_qsa_v_, 1, stream_.s, use_mall_nt_);
                }
                hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "qsa join wait");
            } else {
                timed_op(profile_.sum_qsa_lin_us, [&]() {
                    if (can_qsa_qkv) {
                        if (use_f16) {
                            quant::quant_gemv_decode_q8_0_qkv_f16(
                                lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_f16_, d_qkvz_, d_qsa_k_, d_qsa_v_, 1, stream_.s, use_mall_nt_);
                        } else {
                            quant::quant_gemv_decode_q8_0_qkv(
                                lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_q8_, d_qkvz_, d_qsa_k_, d_qsa_v_, 1, stream_.s, use_mall_nt_);
                        }
                    } else {
                        decode_linear_maybe_q8(lw.attn_q, d_mixed_, mixed_q8_opt, d_qkvz_, 1, false, mixed_f16_opt);
                        decode_linear_maybe_q8(lw.attn_k, d_mixed_, mixed_q8_opt, d_qsa_k_, 1, false, mixed_f16_opt);
                        decode_linear_maybe_q8(lw.attn_v, d_mixed_, mixed_q8_opt, d_qsa_v_, 1, false, mixed_f16_opt);
                    }
                    if (can_idx_bf16) {
                        qwen4::qsa_idx_qk_proj_bf16_decode(
                            lw.indexer_q_proj, lw.indexer_k_proj, d_mixed_,
                            d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, 1, stream_.s);
                    } else {
                        decode_linear_maybe_q8(lw.indexer_q_proj, d_mixed_, mixed_q8_opt, d_qsa_idx_q_raw_, 1, false, mixed_f16_opt);
                        decode_linear_maybe_q8(lw.indexer_k_proj, d_mixed_, mixed_q8_opt, d_qsa_idx_k_raw_, 1, false, mixed_f16_opt);
                    }
                });
            }
            timed_op(profile_.sum_qsa_attn_us, [&]() {
                const uint32_t* d_rope_opt = custom_rope ? d_dec_rope_pos_ : nullptr;
                const uint32_t* d_pool0_opt = custom_rope ? d_dec_pool_pos0_thw_ : nullptr;
                if (use_qsa_fused_) {
                    qwen4::qsa_prep_select_and_attn_decode(
                        d_qkvz_, d_qsa_k_, d_qsa_v_, lw.attn_q_norm, lw.attn_k_norm,
                        kv_view,
                        d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, lw.indexer_q_norm, lw.indexer_k_norm,
                        idx_view, d_positions_, max_blocks_, d_qsa_attn_out_,
                        d_qsa_ws_, qsa_decode_ws_bytes_, qsa_decode_splits_, stream_.s,
                        want_attn_q8 ? d_attn_out_q8_ : nullptr,
                        want_attn_f16 ? d_attn_out_f16_ : nullptr,
                        d_rope_opt, d_pool0_opt);
                } else {
                    qwen4::qsa_qkv_prep_and_store_decode(
                        d_qkvz_, d_qsa_k_, d_qsa_v_, lw.attn_q_norm, lw.attn_k_norm,
                        d_qsa_q_, d_qsa_gate_, kv_view,
                        d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, lw.indexer_q_norm, lw.indexer_k_norm,
                        d_qsa_idx_q_, &idx_view, d_positions_, stream_.s,
                        d_rope_opt, d_pool0_opt);
                    qwen4::qsa_decode_select_and_attn(
                        d_qsa_q_, d_qsa_gate_, d_qsa_idx_q_, kv_view, idx_view,
                        d_positions_, max_blocks_, d_qsa_attn_out_,
                        d_qsa_ws_, qsa_decode_ws_bytes_, qsa_decode_splits_, stream_.s,
                        want_attn_q8 ? d_attn_out_q8_ : nullptr,
                        want_attn_f16 ? d_attn_out_f16_ : nullptr);
                }
            });
            const bool use_attn_o_epi =
                can_hc_epi_base && ffn_hc_rmssq &&
                (use_f16 ? want_attn_f16 : want_attn_q8) &&
                (lw.attn_output.dtype == quant::GgmlType::Q8_0);
            timed_op(profile_.sum_qsa_lin_us, [&]() {
                if (use_attn_o_epi) {
                    if (use_f16) {
                        quant::HcF16Epilogue epi{d_res_hc_, d_hc_inject_, nullptr, lw.hc_ffn_norm,
                                                 d_hc_rms_sq_, d_hc_yf16_};
                        quant::quant_gemv_decode_f16(
                            lw.attn_output, d_attn_out_f16_, nullptr, 1, stream_.s, false, 0, use_mall_nt_, &epi);
                    } else {
                        quant::HcCombineEpilogue epi{d_res_hc_, d_hc_inject_, nullptr, lw.hc_ffn_norm,
                                                     d_hc_rms_sq_, d_hc_yq8_qs_, d_hc_yq8_d_};
                        quant::quant_gemv_decode_q8_1(
                            lw.attn_output, d_attn_out_q8_, nullptr, 1, stream_.s, false, 0, use_mall_nt_, &epi);
                    }
                } else {
                    decode_linear_maybe_q8(lw.attn_output, d_qsa_attn_out_,
                                           want_attn_q8 ? d_attn_out_q8_ : nullptr, d_block_out_, 1,
                                           use_mall_nt_ && lw.attn_output.dtype == quant::GgmlType::Q8_0,
                                           want_attn_f16 ? d_attn_out_f16_ : nullptr);
                }
            });

            attn_epi_done = use_attn_o_epi;
        }

        // 3. FFN HC mix (Phase-0-free single-barrier when ssm_out/attn_output ran HC epilogue!)
        timed_op(profile_.sum_hc_us, [&]() {
            if (use_f16) {
                if (attn_epi_done) {
                    qwen4::hc_mix_from_res_rmssq_decode_f16(
                        d_res_hc_, d_hc_rms_sq_, d_hc_yf16_,
                        lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                        d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
                } else {
                    qwen4::hc_combine_norm_mix_decode_f16(
                        d_res_hc_, d_block_out_, nullptr, d_hc_inject_,
                        lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                        d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
                }
            } else if (attn_epi_done) {
                qwen4::hc_mix_from_res_rmssq_decode_q8_0(
                    d_res_hc_, d_hc_rms_sq_, d_hc_yq8_qs_, d_hc_yq8_d_,
                    lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                    d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
            } else {
                qwen4::hc_combine_norm_mix_decode_q8_0(
                    d_res_hc_, d_block_out_, nullptr, d_hc_inject_,
                    lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                    d_mixed_, d_hc_inject_, hc_sc, hc_bar, 1, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
            }
        });

        // 4-6. FFN: Super-Fused 1-Launch Router+SharedExp (128x256 -> d_shexp_down_out_ + top_ids/weights)
        //      OR Concurrent SharedExp (aux_stream_) || Router + MoE-8 (stream_)!
        const bool off_active = (offload_ != nullptr);
        const bool off_path = offload_decode_path();
        const unsigned cold_count = off_active ? offload_->cold_count(l) : 0u;
        const bool layer_perm = off_active && offload_->layer_permuted(l);
        const bool use_mailbox_layer = off_path && offload_mailbox_enabled_ && (cold_count > 0u);
        const bool use_eager_layer = off_active && !use_mailbox_layer && (cold_count > 0u);
        const bool use_remap_zero_cold = off_path && (cold_count == 0u) && layer_perm;

        const bool can_shexp_fused = is_shexp_fused_supported(lw);
        const bool can_rtr_f32 =
            lw.ffn_gate_inp.dtype == quant::GgmlType::F32 &&
            lw.ffn_gate_inp.rows == int(kExperts) &&
            lw.ffn_gate_inp.cols == int(kH);
        const bool mailbox_overlap =
            use_mailbox_overlap_ && use_mailbox_layer && !profile_.op_profile_enabled &&
            can_shexp_fused && can_rtr_f32;
        const bool fused_rtr_shexp =
            (!mailbox_overlap && !profile_.op_profile_enabled && use_fused_rtr_shexp_ && can_shexp_fused && can_rtr_f32);
        const bool concurrent_shexp =
            (!mailbox_overlap && !fused_rtr_shexp && !profile_.op_profile_enabled && use_concurrent_ && can_shexp_fused);
        // P1 fix: in use_f16 mode, require gate==up & f16-supported gate/up/down so FP32 fallback NEVER runs with use_ffn_epi==true.
        const bool can_moe_epi_dtype = use_f16
            ? (lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
               quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype) &&
               quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype) &&
               is_moe_epilogue_supported(lw.ffn_down_exps.dtype))
            : (!moe_down_prequant_ && is_moe_epilogue_fast_dtype(lw.ffn_down_exps.dtype));
        const bool profile_shexp_first =
            (profile_.op_profile_enabled && can_hc_epi_base && can_shexp_fused && can_moe_epi_dtype);
        const float* ffn_bo2_opt = nullptr;

        // Single-count routing invariant: count in router ONLY when neither mailbox, eager decode CPU, nor zero-cold remap counts.
        const bool count_in_router = off_active && !use_mailbox_layer && !use_remap_zero_cold &&
            (!use_eager_layer || in_prefill_phase_);
        uint32_t* rtr_hits_banks = count_in_router ? active_route_hits_banks() : nullptr;
        const qwen4::RouteCounterCtrl* rtr_ctrl = count_in_router ? active_route_ctrl() : nullptr;
        const uint32_t rtr_bank_stride = count_in_router ? qwen4::kRouteCounterBankElems : 0u;
        const uint32_t rtr_layer_off = count_in_router ? (l * kExperts) : 0u;

        if (fused_rtr_shexp) {
            if (use_f16) {
                qwen4::moe_router_and_shexp_decode_f16(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                    d_router_logits_, d_top_ids_, d_top_weights_,
                    d_shexp_gate_scalar_, d_shexp_hidden_f16_, d_shexp_down_out_,
                    d_rtr_shexp_bar_, d_router_done_cnt_, stream_.s, use_mall_nt_, 1,
                    rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            } else {
                qwen4::moe_router_and_shexp_decode_q8_0(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                    d_router_logits_, d_top_ids_, d_top_weights_,
                    d_shexp_gate_scalar_, d_shexp_hidden_, d_shexp_down_out_,
                    d_rtr_shexp_bar_, d_router_done_cnt_, stream_.s, use_mall_nt_, 1,
                    rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            }
            ffn_bo2_opt = d_shexp_down_out_;
        } else {
            if (concurrent_shexp) {
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "ffn fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "ffn aux wait");
                if (use_f16) {
                    qwen4::shared_expert_decode_fused_f16(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                        d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                        1, aux_stream_.s, /*add_residual=*/false, use_mall_nt_);
                } else {
                    qwen4::shared_expert_decode_fused_q8_0(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                        d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                        1, aux_stream_.s, /*add_residual=*/false, use_mall_nt_);
                }
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "ffn join rec");
                ffn_bo2_opt = d_shexp_down_out_;
            } else if (profile_shexp_first) {
                // Run SharedExp before MoE-8 during op profiling so MoE-8 down can profile the real HC epilogue!
                timed_op(profile_.sum_shexp_us, [&]() {
                    if (use_f16) {
                        qwen4::shared_expert_decode_fused_f16(
                            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                            lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                            d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                            1, stream_.s, /*add_residual=*/false, use_mall_nt_);
                    } else {
                        qwen4::shared_expert_decode_fused_q8_0(
                            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                            lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                            d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                            1, stream_.s, /*add_residual=*/false, use_mall_nt_);
                    }
                });
                ffn_bo2_opt = d_shexp_down_out_;
            }

            // 4. Fused 1-launch MoE Router (256 CTAs -> top-8 softmax + renorm)
            timed_op(profile_.sum_router_us, [&]() {
                if (can_rtr_f32) {
                    qwen4::moe_router_f32_fused_decode(
                        static_cast<const float*>(lw.ffn_gate_inp.ptr), d_mixed_,
                        d_top_ids_, d_top_weights_, d_router_logits_,
                        1, kExperts, kH, kExpertsUsed, stream_.s, d_router_done_cnt_, use_mall_nt_,
                        rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
                } else {
                    const auto rtr_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                    quant::quant_gemv_decode(lw.ffn_gate_inp, d_mixed_, d_router_logits_, 1, stream_.s, false, rtr_mode);
                    qwen4::moe_router_softmax_topk(d_router_logits_, d_top_ids_, d_top_weights_, 1, kExperts, kExpertsUsed, stream_.s,
                                                   rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
                }
            });
            if (mailbox_overlap) {
                ffn_bo2_opt = d_shexp_down_out_;
            }
        }

        // 5. Routed MoE Top-8 (+ optional fused HC combine + partial rms_sq + y epilogue!)
        const bool use_ffn_epi =
            !off_path && (cold_count == 0u) && can_hc_epi_base && can_moe_epi_dtype &&
            (fused_rtr_shexp || profile_shexp_first);
        const bool emit_ffn_next_y = use_ffn_epi && defer_ffn_combine && (next_hc_norm_opt != nullptr);
        float* ffn_rms_sq_out = emit_ffn_next_y ? d_hc_rms_sq_ : nullptr;

        timed_op(profile_.sum_moe_us, [&]() {
            if (use_mailbox_layer) {
                emit_decode_moe_mailbox(l, lw, 1, use_q8, mailbox_overlap);
                return;
            }
            if (use_eager_layer) {
                run_cpu_gpu_experts_on(l, lw, 1, d_mixed_, use_q8 ? d_mixed_q8_ : nullptr,
                                       d_top_ids_, d_top_weights_, d_moe_hidden_, d_block_out_, moe_down_prequant_,
                                       mixed_f16_opt, /*is_prefill=*/in_prefill_phase_);
                return;
            }
            const int32_t* ids_ptr = d_top_ids_;
            if (use_remap_zero_cold) {
                qwen4::moe_offload_remap_and_count(
                    d_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                    active_route_hits_banks(), d_perm_ids_,
                    int(kExpertsUsed), int(kExperts), stream_.s,
                    active_route_ctrl(), qwen4::kRouteCounterBankElems, l * kExperts);
                ids_ptr = d_perm_ids_;
            }
            const bool gate_up_nt = moe_use_nt(lw.ffn_gate_exps.dtype, 1);
            const bool down_nt = moe_use_nt(lw.ffn_down_exps.dtype, 1);
            if (use_f16) {
                const bool can_gate_up_f16 = lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                    quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype);
                const bool can_down_f16 = quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype);
                if (can_gate_up_f16 && can_down_f16) {
                    quant::quant_moe_gate_up_silu_f16(
                        lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_f16_, ids_ptr,
                        nullptr, 1, kExpertsUsed, stream_.s, d_moe_hidden_f16_, gate_up_nt);
                    if (use_ffn_epi) {
                        quant::HcF16Epilogue epi{
                            d_res_hc_, d_hc_inject_, ffn_bo2_opt,
                            emit_ffn_next_y ? next_hc_norm_opt : nullptr,
                            ffn_rms_sq_out,
                            emit_ffn_next_y ? d_hc_yf16_ : nullptr};
                        quant::quant_moe_down_weighted_sum_f16(
                            lw.ffn_down_exps, d_moe_hidden_f16_, ids_ptr, d_top_weights_,
                            nullptr, 1, kExpertsUsed, stream_.s, false, down_nt, &epi);
                    } else {
                        quant::quant_moe_down_weighted_sum_f16(
                            lw.ffn_down_exps, d_moe_hidden_f16_, ids_ptr, d_top_weights_,
                            d_block_out_, 1, kExpertsUsed, stream_.s, false, down_nt);
                    }
                } else {
                    quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_, ids_ptr,
                                                  d_moe_hidden_, 1, kExpertsUsed, stream_.s, quant::GemvActMode::fp32_ref);
                    quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, d_moe_hidden_, ids_ptr, d_top_weights_,
                                                       d_block_out_, 1, kExpertsUsed, stream_.s, false, quant::GemvActMode::fp32_ref, down_nt);
                }
                return;
            }
            const bool can_gate_up_q8 = use_q8 &&
                lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                is_quantized_dtype(lw.ffn_gate_exps.dtype);
            const bool can_down_q8 = use_q8 && is_quantized_dtype(lw.ffn_down_exps.dtype);
            const bool fused_moe_q8 = moe_down_prequant_ && can_gate_up_q8 && can_down_q8 && ((kExpertFfn % 32u) == 0u);
            if (fused_moe_q8) {
                quant::quant_moe_gate_up_silu_q8_1_nt(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_, ids_ptr,
                                                      nullptr, 1, kExpertsUsed, gate_up_nt, stream_.s, d_moe_hidden_q8_);
                quant::quant_moe_down_weighted_sum_q8_1_nt(lw.ffn_down_exps, d_moe_hidden_q8_, ids_ptr, d_top_weights_,
                                                           d_block_out_, 1, kExpertsUsed, down_nt, stream_.s, false);
            } else {
                if (can_gate_up_q8) {
                    quant::quant_moe_gate_up_silu_q8_1_nt(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_, ids_ptr,
                                                          d_moe_hidden_, 1, kExpertsUsed, gate_up_nt, stream_.s);
                } else {
                    quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_, ids_ptr,
                                                  d_moe_hidden_, 1, kExpertsUsed, stream_.s, act_mode_);
                }
                if (moe_down_prequant_ && can_down_q8) {
                    quant::quant_q8_1_vec(d_moe_hidden_, d_moe_hidden_q8_, int(kExpertsUsed), int(kExpertFfn), stream_.s);
                    quant::quant_moe_down_weighted_sum_q8_1_nt(lw.ffn_down_exps, d_moe_hidden_q8_, ids_ptr, d_top_weights_,
                                                               d_block_out_, 1, kExpertsUsed, down_nt, stream_.s, false);
                } else if (use_ffn_epi) {
                    quant::HcCombineEpilogue epi{
                        d_res_hc_, d_hc_inject_, ffn_bo2_opt,
                        emit_ffn_next_y ? next_hc_norm_opt : nullptr,
                        ffn_rms_sq_out,
                        emit_ffn_next_y ? d_hc_yq8_qs_ : nullptr,
                        emit_ffn_next_y ? d_hc_yq8_d_ : nullptr};
                    quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, d_moe_hidden_, ids_ptr, d_top_weights_,
                                                       nullptr, 1, kExpertsUsed, stream_.s, false, act_mode_, down_nt, &epi);
                } else {
                    quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, d_moe_hidden_, ids_ptr, d_top_weights_,
                                                       d_block_out_, 1, kExpertsUsed, stream_.s, false, act_mode_, down_nt);
                }
            }
        });

        // 6. Join concurrent SharedExp (or run sequentially when profiling / fallback)
        if (fused_rtr_shexp || profile_shexp_first || mailbox_overlap) {
            // SharedExp already computed into d_shexp_down_out_!
        } else if (concurrent_shexp) {
            hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "ffn join wait");
        } else {
            timed_op(profile_.sum_shexp_us, [&]() {
                if (can_shexp_fused) {
                    if (use_f16) {
                        qwen4::shared_expert_decode_fused_f16(
                            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                            lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                            d_block_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                            1, stream_.s, /*add_residual=*/true, use_mall_nt_);
                    } else {
                        qwen4::shared_expert_decode_fused_q8_0(
                            lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                            lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                            d_block_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                            1, stream_.s, /*add_residual=*/true, use_mall_nt_);
                    }
                } else {
                    const auto shexp_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                    qwen4::shared_expert_gate_swiglu_add(lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                                                         lw.ffn_gate_inp_shexp, d_mixed_, d_block_out_,
                                                         decode_shexp_scratch(), 1, stream_.s, nullptr, shexp_mode);
                }
            });
        }

        // 7. FFN HC combine (already absorbed into MoE down when use_ffn_epi == true!)
        if (use_ffn_epi) {
            return FfnHandoff{/*combine_pending=*/false, nullptr, ffn_rms_sq_out};
        }
        if (!defer_ffn_combine) {
            timed_op(profile_.sum_hc_us, [&]() {
                qwen4::hc_combine_inplace(d_res_hc_, d_block_out_, d_hc_inject_,
                                          1, kHcCount, kH, stream_.s, ffn_bo2_opt);
            });
            return FfnHandoff{};
        }
        return FfnHandoff{/*combine_pending=*/true, ffn_bo2_opt, nullptr};
    }

    void emit_decode_part_a(uint32_t session) {
        if (offload_) {
            qwen4::moe_route_counter_advance_step(
                in_prefill_phase_ ? d_prefill_route_ctrl_ : d_decode_route_ctrl_, stream_.s);
        }
        if (offload_decode_path() && offload_mailbox_enabled_) {
            qwen4::moe_offload_increment_step(d_step_seq_, stream_.s);
        }
        timed_op(profile_.sum_embed_us, [&]() {
            quant::quant_embed_lookup(w_token_embd_, d_tokens_, d_embed_, 1, 1.0f, stream_.s);
            qwen4::hc_init_from_embed(d_embed_, d_res_hc_, 1, kHcCount, kH, stream_.s);
        });
        // Layer 0 FFN combine MUST complete before Layer 1 PLE runs on d_res_hc_ (next_hc_norm_opt=nullptr)!
        (void)emit_decode_layer_single(0u, session,
                                       FfnHandoff{},
                                       /*defer_ffn_combine=*/false,
                                       /*next_hc_norm_opt=*/nullptr);
    }

    void emit_decode_ple_single(uint32_t session, bool use_f16) {
        // Layer 1 PLE runs right before Layer 1 hc_attn and modifies d_res_hc_.
        timed_op(profile_.sum_ple_gpu_us, [&]() {
            const auto& l1 = layers_[kPleLayer];
            const bool ple_use_fp32_bf16 = use_ple_fp32_ &&
                (l1.ple_key.dtype == quant::GgmlType::BF16 || l1.ple_value.dtype == quant::GgmlType::BF16);
            if (use_f16 && !ple_use_fp32_bf16 && is_dense_f16_supported_dtype(l1.ple_key.dtype) &&
                is_dense_f16_supported_dtype(l1.ple_value.dtype)) {
                const auto sc = decode_ple_scratch();
                quant::quant_f32_to_f16_vec(d_ple_emb_, d_mixed_f16_, 1, int(kH), stream_.s);
                quant::quant_gemv_decode_f16(l1.ple_key, d_mixed_f16_, sc.key_proj, 1, stream_.s, false, 0, false);
                quant::quant_gemv_decode_f16(l1.ple_value, d_mixed_f16_, sc.val_proj, 1, stream_.s, false, 0, false);
                qwen4::ple_gate_and_conv_norm(sc.key_proj, sc.val_proj, d_res_hc_,
                                              l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                              sc.gated, sc.normed, 1, kHcCount, kH, kRmsEpsF, stream_.s);
                qwen4::ple_dilated_conv1d_silu_add(sc.normed, sc.gated, l1.ple_conv1d_f16,
                                                   session_ple_conv(session), d_res_hc_,
                                                   1, kHcDim, stream_.s, /*write_back_state=*/true);
            } else {
                const auto ple_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                qwen4::ple_forward(d_ple_emb_, l1.ple_key, l1.ple_value,
                                   l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                   l1.ple_conv1d_f16, session_ple_conv(session), d_res_hc_,
                                   decode_ple_scratch(), 1, kHcCount, kH, kRmsEpsF,
                                   stream_.s, nullptr, ple_mode);
            }
        });
    }

    FfnHandoff emit_decode_part_b(uint32_t session, bool want_logits, bool want_sample, bool any_pen,
                                  bool greedy, bool custom_rope, uint32_t first_layer = 1u,
                                  uint32_t end_layer = kTrunkLayers,
                                  FfnHandoff handoff = {false, nullptr, nullptr}) {
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        if (first_layer == kPleLayer) emit_decode_ple_single(session, use_f16);
        for (uint32_t l = first_layer; l < end_layer; ++l) {
            const bool defer_combine = (l + 1u < kTrunkLayers) || want_logits;
            const float* next_hc_norm = nullptr;
            if (l + 1u < kTrunkLayers) {
                if (is_hc_rmssq_supported(layers_[l + 1u].hc_attn_down_inject, layers_[l + 1u].hc_attn_up)) {
                    next_hc_norm = layers_[l + 1u].hc_attn_norm;
                }
            } else if (want_logits) {
                if (is_hc_rmssq_supported(w_output_hc_down_, w_output_hc_up_)) {
                    next_hc_norm = w_output_hc_norm_;
                }
            }
            handoff = emit_decode_layer_single(l, session, handoff, defer_combine, defer_combine ? next_hc_norm : nullptr, custom_rope);
        }
        if (end_layer != kTrunkLayers) return handoff;
        if (want_logits) {
            const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
            uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
            timed_op(profile_.sum_hc_us, [&]() {
                if (use_f16) {
                    if (handoff.rms_sq_ready != nullptr) {
                        qwen4::hc_mix_from_res_rmssq_decode_f16(
                            d_res_hc_, handoff.rms_sq_ready, d_hc_yf16_,
                            w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                            d_mixed_, nullptr, decode_hc_scratch(), hc_bar, 1, kHcCount, kH, kHcLowRank,
                            kRmsEpsF, stream_.s, d_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
                    } else {
                        qwen4::hc_combine_norm_mix_decode_f16(
                            d_res_hc_, handoff.combine_pending ? d_block_out_ : nullptr,
                            handoff.combine_pending ? handoff.bo2_opt : nullptr,
                            handoff.combine_pending ? d_hc_inject_ : nullptr,
                            w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                            d_mixed_, nullptr, decode_hc_scratch(), hc_bar, 1, kHcCount, kH, kHcLowRank,
                            kRmsEpsF, stream_.s, d_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
                    }
                } else if (handoff.rms_sq_ready != nullptr) {
                    qwen4::hc_mix_from_res_rmssq_decode_q8_0(
                        d_res_hc_, handoff.rms_sq_ready, d_hc_yq8_qs_, d_hc_yq8_d_,
                        w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                        d_mixed_, nullptr, decode_hc_scratch(), hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, nullptr, act_mode_, use_q8 ? d_mixed_q8_ : nullptr, use_mall_nt_);
                } else {
                    qwen4::hc_combine_norm_mix_decode_q8_0(
                        d_res_hc_, handoff.combine_pending ? d_block_out_ : nullptr,
                        handoff.combine_pending ? handoff.bo2_opt : nullptr,
                        handoff.combine_pending ? d_hc_inject_ : nullptr,
                        w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                        d_mixed_, nullptr, decode_hc_scratch(), hc_bar, 1, kHcCount, kH, kHcLowRank,
                        kRmsEpsF, stream_.s, nullptr, act_mode_, use_q8 ? d_mixed_q8_ : nullptr, use_mall_nt_);
                }
            });
            timed_op(profile_.sum_lm_head_us, [&]() {
                decode_lm_head(d_mixed_, use_q8 ? d_mixed_q8_ : nullptr, d_logits_, 1,
                               use_f16 ? d_mixed_f16_ : nullptr);
            });
            if (want_sample) {
                timed_op(profile_.sum_sample_us, [&]() {
                    launch_sampling(1, any_pen, greedy, d_positions_, 0u);
                });
            }
        }
        return handoff;
    }

    void invalidate_graphs() {
        for (auto& g : graph_a_) g.reset();
        graph_b_.clear();
        graph_unified_.clear();
        batch_graph_a_.clear();
        batch_graph_b_.clear();
        verify_graph_a_.clear();
        verify_graph_b_.clear();
        commit_graph_.clear();
    }

    static uint32_t make_graph_b_key(uint32_t session, bool offload_path, bool want_logits,
                                     bool want_sample, bool any_pen, bool greedy,
                                     bool custom_rope = false) noexcept {
        return (session << 6u) |
               (custom_rope ? 32u : 0u) |
               (offload_path ? 16u : 0u) |
               (want_logits ? 8u : 0u) |
               (want_sample ? 4u : 0u) |
               (any_pen ? 2u : 0u) |
               (greedy ? 1u : 0u);
    }

    void emit_decode_unified(uint32_t session, bool want_logits, bool want_sample,
                             bool any_pen, bool greedy, bool custom_rope, bool staged_ple) {
        if (staged_ple) {
            hip_check(hipEventRecord(ev_staged_ple_fork_.e, stream_.s), "staged PLE fork");
            hip_check(hipStreamWaitEvent(ple_h2d_stream_.s, ev_staged_ple_fork_.e, 0), "staged PLE wait");
            hip_check(hipMemcpyAsync(d_ple_emb_, h_ple_emb_, size_t(kH) * sizeof(float),
                                     hipMemcpyHostToDevice, ple_h2d_stream_.s), "staged PLE H2D");
            hip_check(hipEventRecord(ev_ple_h2d_done_.e, ple_h2d_stream_.s), "staged PLE ready");
        }
        emit_decode_part_a(session);
        if (staged_ple) {
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "staged PLE join");
        } else {
            qwen4::ple_wait_and_load_f32(d_ple_mailbox_, d_ple_emb_, stream_.s);
        }
        emit_decode_part_b(session, want_logits, want_sample, any_pen, greedy, custom_rope);
    }

    void launch_or_capture_unified(uint32_t session, bool want_logits, bool want_sample,
                                   bool any_pen, bool greedy, bool custom_rope, bool staged_ple = false) {
        if (!decode_graphs_enabled() || eager_decode_layer_mask() != 0u) {
            emit_decode_unified(session, want_logits, want_sample, any_pen, greedy, custom_rope, staged_ple);
            return;
        }
        const uint32_t key = make_graph_b_key(session, offload_decode_path(), want_logits, want_sample,
                                              any_pen, greedy, custom_rope);
        auto& g = graph_unified_[key];
        if (!g.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture unified");
            emit_decode_unified(session, want_logits, want_sample, any_pen, greedy, custom_rope, staged_ple);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture unified");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate unified graph");
            g.exec = exec;
        }
        hip_check(hipGraphLaunch(g.exec, stream_.s), "launch unified graph");
    }

    void launch_or_capture_part_a(uint32_t session) {
        if (!decode_graphs_enabled() || (eager_decode_layer_mask() & 1u) != 0u) {
            emit_decode_part_a(session);
            return;
        }
        const size_t slot = size_t(session) + (offload_decode_path() ? size_t(kMaxSessions) : 0u);
        auto& g = graph_a_[slot];
        if (!g.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture A");
            emit_decode_part_a(session);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture A");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate graph A");
            g.exec = exec;
        }
        hip_check(hipGraphLaunch(g.exec, stream_.s), "launch graph A");
    }

    void launch_or_capture_part_b(uint32_t session, bool want_logits, bool want_sample,
                                  bool any_pen, bool greedy, bool custom_rope = false) {
        const uint32_t graph_end = decode_part_b_graph_end();
        if (!decode_graphs_enabled() || graph_end == 1u) {
            emit_decode_part_b(session, want_logits, want_sample, any_pen, greedy, custom_rope);
            return;
        }
        const uint32_t key = make_graph_b_key(session, offload_decode_path(), want_logits, want_sample, any_pen, greedy, custom_rope);
        auto& g = graph_b_[key];
        if (!g.graph.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture B");
            g.handoff = emit_decode_part_b(session, want_logits, want_sample, any_pen, greedy,
                                            custom_rope, 1u, graph_end);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture B");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate graph B");
            g.graph.exec = exec;
        }
        hip_check(hipGraphLaunch(g.graph.exec, stream_.s), "launch graph B");
        if (graph_end < kTrunkLayers) {
            emit_decode_part_b(session, want_logits, want_sample, any_pen, greedy, custom_rope,
                               graph_end, kTrunkLayers, g.handoff);
        }
    }

    uint32_t run_decode_single(uint32_t session, uint32_t token, bool want_sample,
                               bool want_logits = true) {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before decode");
        if (token >= kVocab) throw std::invalid_argument("token ID outside vocabulary");
        if (positions_[session] >= options_.context) {
            throw std::invalid_argument("session exceeded configured context");
        }
        const std::pair<uint32_t, uint32_t> page_req{session, positions_[session] + 1u};
        (void)required_kv_pages(std::span(&page_req, 1));

        const qwen4::PleTokenHistory saved_hist = ple_hist_[session];
        int32_t row_ids[kPleNumHeads]{};
        const int32_t tok_i32 = static_cast<int32_t>(token);
        qwen4::compute_ple_row_ids(&tok_i32, 1, ple_hist_[session], ple_cfg_, row_ids);

        valid_logits_ = false;
        batch_rows_ = 0u;
        const bool prof = profile_.any_enabled();
        const auto wall_t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool run_unified = use_unified_graph_ && !profile_.op_profile_enabled &&
                                 h_ple_mailbox_ != nullptr && eager_decode_layer_mask() == 0u;
        PleDrainGuard ple_guard;
        try {
            const bool greedy = session_sampling_[session].is_greedy();
            bool any_pen = false;
            if (want_logits && want_sample) {
                record_recent_token(session, token);
                const auto& sopt = session_sampling_[session];
                if (!greedy || sopt.has_penalties()) {
                    any_pen = prepare_sampling_rows(std::span<const uint32_t>(&session, 1));
                }
            } else {
                record_recent_token(session, token);
            }

            h_tokens_[0] = token;
            h_positions_[0] = positions_[session];
            const uint32_t cur_rp = rope_pos_[session];
            const std::array<uint32_t, 3> step_pool_pos0 = ((positions_[session] & 3u) == 0u)
                ? std::array<uint32_t, 3>{cur_rp, cur_rp, cur_rp}
                : pending_pool_pos0_[session];
            const bool custom_rope = session_needs_custom_rope(session);
            auto upload_single_custom_rope = [&]() {
                if (!custom_rope) return;
                ensure_mm_rope_buffers();
                h_dec_rope_pos_[0] = cur_rp;
                h_dec_pool_pos0_thw_[0] = step_pool_pos0[0];
                h_dec_pool_pos0_thw_[1] = step_pool_pos0[1];
                h_dec_pool_pos0_thw_[2] = step_pool_pos0[2];
                hip_check(hipMemcpyAsync(d_dec_rope_pos_, h_dec_rope_pos_.data(), sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode rope_pos H2D");
                hip_check(hipMemcpyAsync(d_dec_pool_pos0_thw_, h_dec_pool_pos0_thw_.data(),
                                         3u * sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode pool_pos0 H2D");
            };
            const uint64_t mb_cpu_0 = mb_cpu_assign_.load(std::memory_order_relaxed);
            const uint64_t mb_tl_0 = mb_tok_layers_with_cpu_.load(std::memory_order_relaxed);
            eager_step_cpu_assign_ = 0u;
            eager_step_tl_cpu_ = 0u;
            eager_step_counted_routes_ = 0u;
            bool step_mb_used = false;

            if (run_unified) {
                // Phase 5A Single-Stage Unified hipGraph + Coherent Pinned Poll PLE:
                // 1. Kick off async 8-thread NVMe PLE fetch into coherent pinned FP32 mailbox.
                const uint32_t step_seq = ++ple_step_seq_;
                const uint64_t ple_gen = start_ple_fetch_decode_coherent(row_ids, step_seq);
                if (ple_gen != 0) {
                    ple_guard.arm(ple_pool_.get(), ple_gen, &h_ple_mailbox_->abort_flag);
                }

                ensure_kv_pages_batch(std::span(&page_req, 1));
                const bool mb_used = offload_decode_path() && offload_mailbox_enabled_;
                step_mb_used = mb_used;
                OffloadMailboxWakeGuard mb_guard(*this, mb_used && offload_->cold_experts() > 0u);

                // 2. Upload token + position and launch ONE unified graph (Embed -> L0 -> PLE poll -> L1..L39 -> Sample).
                hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode tok H2D");
                hip_check(hipMemcpyAsync(d_positions_, h_positions_, sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode pos H2D");
                upload_single_custom_rope();
                if (prof) {
                    hip_check(hipEventRecord(ev_step_start_.e, stream_.s), "ev_step_start");
                }
                launch_or_capture_unified(session, want_logits, want_sample, any_pen, greedy, custom_rope);
                if (prof) {
                    hip_check(hipEventRecord(ev_step_end_.e, stream_.s), "ev_step_end");
                }
                if (want_logits && want_sample) {
                    h_next_[0] = -1;
                    hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "decode next D2H");
                }
                if (mb_used && h_offload_timeout_) {
                    *h_offload_timeout_ = 0u;
                    hip_check(hipMemcpyAsync(h_offload_timeout_, d_timeout_flag_, sizeof(uint32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "decode offload timeout D2H");
                }

                // 3. Complete PLE worker join + optional cache insertion in parallel with GPU L0..L39!
                if (ple_gen != 0) {
                    finish_ple_fetch_decode_coherent(ple_gen);
                    ple_guard.disarm();
                }

                // 4. Wait for the single unified graph + next-token D2H to finish.
                hip_check(hipStreamSynchronize(stream_.s), "decode unified sync");

                if (__atomic_load_n(&h_ple_mailbox_->aborted_observed, __ATOMIC_ACQUIRE) != 0u) {
                    throw std::runtime_error("Qwen4-35B PLE coherent poll aborted");
                }
                if (mb_used && h_offload_timeout_ && *h_offload_timeout_ != 0u) {
                    healthy_.store(false, std::memory_order_release);
                    throw std::runtime_error("Qwen4-35B offload mailbox failed during decode");
                }

                if (prof) {
                    const uint64_t stall_cyc =
                        __atomic_load_n(&h_ple_mailbox_->stall_cycles, __ATOMIC_ACQUIRE);
                    const double stall_us =
                        (wall_clock_khz_ > 0.0) ? (static_cast<double>(stall_cyc) * 1000.0 / wall_clock_khz_) : 0.0;
                    profile_.record_ple_stall_us(stall_us);
                    float step_ms = 0.0f;
                    if (want_logits && hipEventElapsedTime(&step_ms, ev_step_start_.e, ev_step_end_.e) == hipSuccess) {
                        const auto wall_t1 = std::chrono::steady_clock::now();
                        profile_.decode_steps += 1u;
                        profile_.sum_step_gpu_us += static_cast<double>(step_ms) * 1000.0;
                        profile_.sum_step_wall_us +=
                            std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count();
                    }
                }
            } else {
                // Preserve layer 0 overlap when PLE rows are still outstanding.
                const uint64_t ple_gen = start_ple_fetch_decode(row_ids, 1, h_ple_emb_);
                ple_guard.arm(ple_pool_.get(), ple_gen);

                ensure_kv_pages_batch(std::span(&page_req, 1));
                const bool mb_used = offload_decode_path() && offload_mailbox_enabled_;
                step_mb_used = mb_used;
                OffloadMailboxWakeGuard mb_guard(*this, mb_used && offload_->cold_experts() > 0u);
                hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode tok H2D");
                hip_check(hipMemcpyAsync(d_positions_, h_positions_, sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "decode pos H2D");
                upload_single_custom_rope();

                if (prof) {
                    hip_check(hipEventRecord(ev_step_start_.e, stream_.s), "ev_step_start");
                }
                const bool staged_ple = ev_staged_ple_fork_.e && decode_graphs_enabled() &&
                                        eager_decode_layer_mask() == 0u && ple_pool_->is_done(ple_gen);
                if (staged_ple) {
                    finish_ple_fetch_decode(ple_gen, 1);
                    ple_guard.disarm();
                    launch_or_capture_unified(session, want_logits, want_sample, any_pen, greedy,
                                              custom_rope, /*staged_ple=*/true);
                } else {
                    launch_or_capture_part_a(session);
                    if (prof) {
                        hip_check(hipEventRecord(ev_l0_done_.e, stream_.s), "ev_l0_done");
                    }
                    finish_ple_fetch_and_h2d_decode(ple_gen, 1, h_ple_emb_, d_ple_emb_);
                    ple_guard.disarm();
                    hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "wait ple_h2d_done");
                    if (prof) {
                        hip_check(hipEventRecord(ev_l1_start_.e, stream_.s), "ev_l1_start");
                    }
                    launch_or_capture_part_b(session, want_logits, want_sample, any_pen, greedy, custom_rope);
                }
                if (prof) {
                    hip_check(hipEventRecord(ev_step_end_.e, stream_.s), "ev_step_end");
                }

                if (want_logits && want_sample) {
                    h_next_[0] = -1;
                    hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "decode next D2H");
                }
                if (mb_used && h_offload_timeout_) {
                    *h_offload_timeout_ = 0u;
                    hip_check(hipMemcpyAsync(h_offload_timeout_, d_timeout_flag_, sizeof(uint32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "decode offload timeout D2H");
                }
                hip_check(hipStreamSynchronize(stream_.s), "decode sync");
                if (mb_used && h_offload_timeout_ && *h_offload_timeout_ != 0u) {
                    healthy_.store(false, std::memory_order_release);
                    throw std::runtime_error("Qwen4-35B offload mailbox failed during decode");
                }

                if (prof) {
                    const auto wall_t1 = std::chrono::steady_clock::now();
                    if (profile_.op_profile_enabled) {
                        flush_op_timings();
                    }
                    float stall_ms = 0.0f, step_ms = 0.0f;
                    if (staged_ple) {
                        ++profile_.staged_ple_graph_steps;
                        profile_.record_ple_stall_us(0.0);
                    } else if (hipEventElapsedTime(&stall_ms, ev_l0_done_.e, ev_l1_start_.e) == hipSuccess) {
                        profile_.record_ple_stall_us(std::max(0.0, static_cast<double>(stall_ms) * 1000.0));
                    }
                    if (want_logits && hipEventElapsedTime(&step_ms, ev_step_start_.e, ev_step_end_.e) == hipSuccess) {
                        profile_.decode_steps += 1u;
                        profile_.sum_step_gpu_us += static_cast<double>(step_ms) * 1000.0;
                        profile_.sum_step_wall_us +=
                            std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count();
                    }
                }
            }

            uint32_t chosen_u32 = 0u;
            if (want_logits && want_sample) {
                const int32_t chosen = h_next_[0];
                if (chosen < 0 || chosen >= int32_t(kVocab)) {
                    throw std::runtime_error("nonfinite Qwen4-35B decode logits");
                }
                chosen_u32 = static_cast<uint32_t>(chosen);
            }

            pending_pool_pos0_[session] = step_pool_pos0;
            positions_[session] += 1u;
            rope_pos_[session] += 1u;
            if (want_logits) {
                valid_logits_ = true;
                batch_rows_ = 1u;
            }
            if (offload_) {
                const uint64_t total_assign = uint64_t(kTrunkLayers) * kExpertsUsed;
                const uint64_t cpu_assign = step_mb_used
                    ? (mb_cpu_assign_.load(std::memory_order_acquire) - mb_cpu_0)
                    : eager_step_cpu_assign_;
                const uint64_t tl_cpu = step_mb_used
                    ? (mb_tok_layers_with_cpu_.load(std::memory_order_acquire) - mb_tl_0)
                    : eager_step_tl_cpu_;
                if (in_prefill_phase_) {
                    offload_->record_prefill_routing(total_assign, 0u);
                } else {
                    const uint64_t gpu_assign = (total_assign > cpu_assign) ? (total_assign - cpu_assign) : 0u;
                    offload_->record_decode_routing(gpu_assign, cpu_assign, uint64_t(kTrunkLayers), tl_cpu);
                    if (eager_step_counted_routes_ > 0u) {
                        (void)offload_->maybe_age_decode_hits(eager_step_counted_routes_);
                    }
                    service_expert_cache_boundary();
                }
            }
            return chosen_u32;
        } catch (...) {
            discard_op_timings();
            if (run_unified && h_ple_mailbox_ != nullptr) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                __atomic_store_n(&h_ple_mailbox_->abort_flag, 1u, __ATOMIC_RELEASE);
            }
            if (offload_mailbox_enabled_) signal_offload_mailbox_abort(true);
            ple_hist_[session] = saved_hist;
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            if (offload_mailbox_enabled_) {
                wait_offload_mailbox_quiescent();
                if (healthy()) signal_offload_mailbox_abort(false);
            }
            throw;
        }
    }

    // ========================================================================
    // Multi-Session B=2..4 Decode Helpers (HIP-Graph Captured + Bucketed MoE)
    // ========================================================================

    static uint32_t pack_batch_sessions_key(const uint32_t* sess_ids, int B) noexcept {
        uint32_t k = static_cast<uint32_t>(B);
        for (int b = 0; b < B; ++b) {
            k |= (sess_ids[b] & 0xFu) << (4u * static_cast<uint32_t>(b + 1));
        }
        return k;
    }

    void emit_batch_part_a(const uint32_t* sess_ids, int B) {
        if (offload_) {
            qwen4::moe_route_counter_advance_step(d_decode_route_ctrl_, stream_.s);
        }
        if (offload_decode_path() && offload_mailbox_enabled_) {
            qwen4::moe_offload_increment_step(d_step_seq_, stream_.s);
        }
        quant::quant_embed_lookup(w_token_embd_, d_tokens_, d_embed_, B, 1.0f, stream_.s);
        qwen4::hc_init_from_embed(d_embed_, d_res_hc_, B, kHcCount, kH, stream_.s);
        // Layer 0 FFN combine MUST complete before Layer 1 PLE runs on d_res_hc_.
        (void)run_decode_layer_batch(0u, sess_ids, B, FfnHandoff{}, /*defer_ffn_combine=*/false);
    }

    FfnHandoff emit_batch_part_b(const uint32_t* sess_ids, int B, bool want_logits, bool fast_argmax,
                                 bool any_pen, bool all_greedy, bool custom_rope, uint32_t first_layer = 1u,
                                 uint32_t end_layer = kTrunkLayers,
                                 FfnHandoff handoff = {false, nullptr, nullptr}) {
        for (uint32_t l = first_layer; l < end_layer; ++l) {
            if (l == kPleLayer) {
                run_ple_decode_batch(sess_ids, B);
            }
            const bool defer_combine = true;
            handoff = run_decode_layer_batch(l, sess_ids, B, handoff, defer_combine, custom_rope);
        }
        if (end_layer != kTrunkLayers) return handoff;
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
        uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
        if (use_f16) {
            qwen4::hc_combine_norm_mix_decode_f16(
                d_res_hc_,
                handoff.combine_pending ? d_block_out_ : nullptr,
                handoff.combine_pending ? handoff.bo2_opt : nullptr,
                handoff.combine_pending ? d_hc_inject_ : nullptr,
                w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                d_mixed_, nullptr, decode_hc_scratch(), hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, d_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
        } else {
            qwen4::hc_combine_norm_mix_decode_q8_0(
                d_res_hc_,
                handoff.combine_pending ? d_block_out_ : nullptr,
                handoff.combine_pending ? handoff.bo2_opt : nullptr,
                handoff.combine_pending ? d_hc_inject_ : nullptr,
                w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                d_mixed_, nullptr, decode_hc_scratch(), hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, nullptr, act_mode_, use_q8 ? d_mixed_q8_ : nullptr, use_mall_nt_);
        }
        if (fast_argmax) {
            decode_lm_head_argmax(d_mixed_, d_mixed_q8_, d_next_, d_sample_ws_, B,
                                  use_f16 ? d_mixed_f16_ : nullptr);
        } else {
            decode_lm_head(d_mixed_, use_q8 ? d_mixed_q8_ : nullptr, d_logits_, B,
                           use_f16 ? d_mixed_f16_ : nullptr);
            launch_sampling(B, any_pen, all_greedy, d_positions_, 0u);
        }
        (void)want_logits;
        return handoff;
    }

    void launch_or_capture_batch_a(const uint32_t* sess_ids, int B) {
        if (!decode_graphs_enabled() || (eager_decode_layer_mask() & 1u) != 0u) {
            emit_batch_part_a(sess_ids, B);
            return;
        }
        const uint32_t key = pack_batch_sessions_key(sess_ids, B) |
                             (offload_decode_path() ? (1u << 24u) : 0u);
        auto& g = batch_graph_a_[key];
        if (!g.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture batch A");
            emit_batch_part_a(sess_ids, B);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture batch A");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate batch graph A");
            g.exec = exec;
        }
        hip_check(hipGraphLaunch(g.exec, stream_.s), "launch batch graph A");
    }

    void launch_or_capture_batch_b(const uint32_t* sess_ids, int B, bool want_logits,
                                   bool fast_argmax, bool any_pen, bool all_greedy, bool custom_rope = false) {
        const uint32_t graph_end = decode_part_b_graph_end();
        if (!decode_graphs_enabled() || graph_end == 1u) {
            emit_batch_part_b(sess_ids, B, want_logits, fast_argmax, any_pen, all_greedy, custom_rope);
            return;
        }
        const uint64_t packed = pack_batch_sessions_key(sess_ids, B);
        const uint64_t key = (packed << 6u) |
                             (custom_rope ? 32u : 0u) |
                             (offload_decode_path() ? 16u : 0u) |
                             (want_logits ? 8u : 0u) |
                             (fast_argmax ? 4u : 0u) |
                             (any_pen ? 2u : 0u) |
                             (all_greedy ? 1u : 0u);
        auto& g = batch_graph_b_[key];
        if (!g.graph.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture batch B");
            g.handoff = emit_batch_part_b(sess_ids, B, want_logits, fast_argmax, any_pen, all_greedy,
                                           custom_rope, 1u, graph_end);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture batch B");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate batch graph B");
            g.graph.exec = exec;
        }
        hip_check(hipGraphLaunch(g.graph.exec, stream_.s), "launch batch graph B");
        if (graph_end < kTrunkLayers) {
            emit_batch_part_b(sess_ids, B, want_logits, fast_argmax, any_pen, all_greedy,
                              custom_rope, graph_end, kTrunkLayers, g.handoff);
        }
    }

    void run_ple_decode_batch(const uint32_t* sess_ids, int B) {
        const auto& l1 = layers_[kPleLayer];
        const auto sc = decode_ple_scratch();
        const bool ple_use_fp32_bf16 = use_ple_fp32_ &&
            (l1.ple_key.dtype == quant::GgmlType::BF16 || l1.ple_value.dtype == quant::GgmlType::BF16);
        if (act_mode_ == quant::GemvActMode::f16_fdot2 && !ple_use_fp32_bf16 &&
            is_dense_f16_supported_dtype(l1.ple_key.dtype) && is_dense_f16_supported_dtype(l1.ple_value.dtype)) {
            quant::quant_f32_to_f16_vec(d_ple_emb_, d_mixed_f16_, B, int(kH), stream_.s);
            quant::quant_gemv_decode_f16(l1.ple_key, d_mixed_f16_, sc.key_proj, B, stream_.s, false, 0, false);
            quant::quant_gemv_decode_f16(l1.ple_value, d_mixed_f16_, sc.val_proj, B, stream_.s, false, 0, false);
        } else if (act_mode_ == quant::GemvActMode::q8_1_dp4a &&
                   is_quantized_dtype(l1.ple_key.dtype) && is_quantized_dtype(l1.ple_value.dtype)) {
            quant::quant_q8_1_vec(d_ple_emb_, d_mixed_q8_, B, int(kH), stream_.s);
            quant::quant_gemv_decode_q8_1(l1.ple_key, d_mixed_q8_, sc.key_proj, B, stream_.s, false, 0, false);
            quant::quant_gemv_decode_q8_1(l1.ple_value, d_mixed_q8_, sc.val_proj, B, stream_.s, false, 0, false);
        } else {
            const auto safe_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                ? quant::GemvActMode::fp32_ref : act_mode_;
            quant::quant_gemv_decode(l1.ple_key, d_ple_emb_, sc.key_proj, B, stream_.s, false, safe_mode);
            quant::quant_gemv_decode(l1.ple_value, d_ple_emb_, sc.val_proj, B, stream_.s, false, safe_mode);
        }
        qwen4::ple_gate_and_conv_norm(sc.key_proj, sc.val_proj, d_res_hc_,
                                      l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                      sc.gated, sc.normed, B, kHcCount, kH, kRmsEpsF, stream_.s);
        qwen4::ple_dilated_conv1d_silu_add_batch_sessions(
            sc.normed, sc.gated, l1.ple_conv1d_f16,
            session_ple_conv(0), session_state_stride_ / sizeof(float),
            d_sess_ids_, d_res_hc_, B, kHcDim, stream_.s, /*write_back_state=*/true);
        (void)sess_ids;
    }

    FfnHandoff run_decode_layer_batch(uint32_t l, const uint32_t* sess_ids, int B,
                                      const FfnHandoff& prev, bool defer_ffn_combine,
                                      bool custom_rope = false) {
        const auto& lw = layers_[l];
        const auto hc_sc = decode_hc_scratch();
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
        quant::BlockQ8_1* mixed_q8_opt = use_q8 ? d_mixed_q8_ : nullptr;
        __half* mixed_f16_opt = use_f16 ? d_mixed_f16_ : nullptr;
        uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;

        // 1. Attention HC (1-launch 64x512 super-fused for B=2/4 across Q4_K..BF16, fusing prev FFN combine!)
        if (use_f16) {
            qwen4::hc_combine_norm_mix_decode_f16(
                d_res_hc_,
                prev.combine_pending ? d_block_out_ : nullptr,
                prev.combine_pending ? prev.bo2_opt : nullptr,
                prev.combine_pending ? d_hc_inject_ : nullptr,
                lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                d_mixed_, d_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
        } else {
            qwen4::hc_combine_norm_mix_decode_q8_0(
                d_res_hc_,
                prev.combine_pending ? d_block_out_ : nullptr,
                prev.combine_pending ? prev.bo2_opt : nullptr,
                prev.combine_pending ? d_hc_inject_ : nullptr,
                lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                d_mixed_, d_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
        }

        // 2. Token mixer: Gated DeltaNet (30L) or QSA + Gated GQA (10L)
        if (!lw.is_full_attn) {
            const uint32_t ridx = recurrent_layer_index(l);
            const bool want_gdn_q8 = use_q8 && is_quantized_dtype(lw.ssm_out.dtype);
            const bool want_gdn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.ssm_out.dtype);
            if (is_gdn_pair_supported(lw.attn_qkv_gate, lw.ssm_beta_alpha)) {
                if (use_f16) {
                    quant::quant_gemv_decode_pair_f16(
                        lw.attn_qkv_gate, lw.ssm_beta_alpha, d_mixed_f16_, d_qkvz_, d_ba_, B, stream_.s, false);
                } else {
                    quant::quant_gemv_decode_pair_q8_1(
                        lw.attn_qkv_gate, lw.ssm_beta_alpha, d_mixed_q8_, d_qkvz_, d_ba_, B, stream_.s, false);
                }
            } else {
                decode_linear_maybe_q8(lw.attn_qkv_gate, d_mixed_, mixed_q8_opt, d_qkvz_, B, false, mixed_f16_opt);
                decode_linear_maybe_q8(lw.ssm_beta_alpha, d_mixed_, mixed_q8_opt, d_ba_, B,
                                       use_mall_nt_ && lw.ssm_beta_alpha.dtype == quant::GgmlType::Q8_0,
                                       mixed_f16_opt);
            }
            const size_t ssm_elem_bytes = use_gdn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
            qwen4::gdn_step_forward_batch_sessions(
                d_qkvz_, d_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                session_gdn_conv(0, ridx), session_state_stride_ / sizeof(float),
                session_gdn_ssm(0, ridx), session_gdn_ssm_bf16(0, ridx),
                session_state_stride_ / ssm_elem_bytes,
                d_sess_ids_, d_gdn_out_, decode_gdn_scratch(want_gdn_q8 ? d_gdn_out_q8_ : nullptr),
                B, kRmsEpsF, stream_.s, want_gdn_f16 ? d_gdn_out_f16_ : nullptr);
            decode_linear_maybe_q8(lw.ssm_out, d_gdn_out_, want_gdn_q8 ? d_gdn_out_q8_ : nullptr, d_block_out_, B,
                                   use_mall_nt_ && lw.ssm_out.dtype == quant::GgmlType::Q8_0,
                                   want_gdn_f16 ? d_gdn_out_f16_ : nullptr);
        } else {
            const uint32_t fa = full_attn_layer_index(l);
            const bool want_attn_q8 = use_q8 && is_quantized_dtype(lw.attn_output.dtype);
            const bool want_attn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.attn_output.dtype);
            const bool can_qsa_qkv = is_qsa_qkv_fused_supported(lw);
            const bool can_idx_bf16 =
                lw.indexer_q_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_k_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_q_proj.cols == lw.indexer_k_proj.cols &&
                (lw.indexer_q_proj.cols % 8) == 0;
            const bool can_qsa_qkv_idx_fused =
                use_qsa_fused_ && can_qsa_qkv && can_idx_bf16 &&
                lw.attn_q.cols == lw.attn_k.cols &&
                lw.attn_q.cols == lw.attn_v.cols &&
                lw.attn_q.cols == lw.indexer_q_proj.cols &&
                (lw.attn_q.cols % 32) == 0;
            if (can_qsa_qkv_idx_fused) {
                if (use_f16) {
                    qwen4::qsa_qkv_and_idx_decode_f16_bf16(
                        lw.attn_q, lw.attn_k, lw.attn_v,
                        lw.indexer_q_proj, lw.indexer_k_proj,
                        d_mixed_, d_mixed_f16_,
                        d_qkvz_, d_qsa_k_, d_qsa_v_,
                        d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, B, stream_.s);
                } else {
                    qwen4::qsa_qkv_and_idx_decode_q8_0_bf16(
                        lw.attn_q, lw.attn_k, lw.attn_v,
                        lw.indexer_q_proj, lw.indexer_k_proj,
                        d_mixed_, d_mixed_q8_,
                        d_qkvz_, d_qsa_k_, d_qsa_v_,
                        d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, B, stream_.s);
                }
            } else if (use_concurrent_ && can_qsa_qkv && can_idx_bf16) {
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "batch qsa fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "batch qsa aux wait");
                qwen4::qsa_idx_qk_proj_bf16_decode(
                    lw.indexer_q_proj, lw.indexer_k_proj, d_mixed_,
                    d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, B, aux_stream_.s);
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "batch qsa join rec");
                if (use_f16) {
                    quant::quant_gemv_decode_q8_0_qkv_f16(
                        lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_f16_, d_qkvz_, d_qsa_k_, d_qsa_v_, B, stream_.s, use_mall_nt_);
                } else {
                    quant::quant_gemv_decode_q8_0_qkv(
                        lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_q8_, d_qkvz_, d_qsa_k_, d_qsa_v_, B, stream_.s, use_mall_nt_);
                }
                hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "batch qsa join wait");
            } else {
                if (can_qsa_qkv) {
                    if (use_f16) {
                        quant::quant_gemv_decode_q8_0_qkv_f16(
                            lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_f16_, d_qkvz_, d_qsa_k_, d_qsa_v_, B, stream_.s, use_mall_nt_);
                    } else {
                        quant::quant_gemv_decode_q8_0_qkv(
                            lw.attn_q, lw.attn_k, lw.attn_v, d_mixed_q8_, d_qkvz_, d_qsa_k_, d_qsa_v_, B, stream_.s, use_mall_nt_);
                    }
                } else {
                    decode_linear_maybe_q8(lw.attn_q, d_mixed_, mixed_q8_opt, d_qkvz_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.attn_k, d_mixed_, mixed_q8_opt, d_qsa_k_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.attn_v, d_mixed_, mixed_q8_opt, d_qsa_v_, B, false, mixed_f16_opt);
                }
                if (can_idx_bf16) {
                    qwen4::qsa_idx_qk_proj_bf16_decode(
                        lw.indexer_q_proj, lw.indexer_k_proj, d_mixed_,
                        d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, B, stream_.s);
                } else {
                    decode_linear_maybe_q8(lw.indexer_q_proj, d_mixed_, mixed_q8_opt, d_qsa_idx_q_raw_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.indexer_k_proj, d_mixed_, mixed_q8_opt, d_qsa_idx_k_raw_, B, false, mixed_f16_opt);
                }
            }
            const bool use_qsa_batch_sess = paged_kv_ && !kv_transform_has_bms(options_.kv_transform);
            if (use_qsa_batch_sess) {
                const auto kv_view = make_kv_view(0, fa);
                const auto idx_view = make_idx_view(0, fa);
                qwen4::qsa_prep_select_and_attn_decode_batch_sessions(
                    d_qkvz_, d_qsa_k_, d_qsa_v_, lw.attn_q_norm, lw.attn_k_norm,
                    kv_view,
                    d_qsa_idx_q_raw_, d_qsa_idx_k_raw_, lw.indexer_q_norm, lw.indexer_k_norm,
                    idx_view, session_state_stride_ / sizeof(float),
                    d_sess_ids_, d_positions_, max_blocks_, B,
                    d_qsa_attn_out_, d_qsa_batch_ws_, qsa_batch_decode_ws_bytes_, stream_.s,
                    want_attn_q8 ? d_attn_out_q8_ : nullptr,
                    want_attn_f16 ? d_attn_out_f16_ : nullptr,
                    custom_rope ? d_dec_rope_pos_ : nullptr,
                    custom_rope ? d_dec_pool_pos0_thw_ : nullptr);
            } else {
                for (int b = 0; b < B; ++b) {
                    const uint32_t s = sess_ids[b];
                    const auto kv_view = make_kv_view(s, fa);
                    const auto idx_view = make_idx_view(s, fa);
                    quant::BlockQ8_1* b_attn_q8 = want_attn_q8 ? (d_attn_out_q8_ + size_t(b) * (kQH * kHeadDim / 32u)) : nullptr;
                    __half* b_attn_f16 = want_attn_f16 ? (d_attn_out_f16_ + size_t(b) * (kQH * kHeadDim)) : nullptr;
                    const uint32_t* b_rope_opt = custom_rope ? (d_dec_rope_pos_ + b) : nullptr;
                    const uint32_t* b_pool0_opt = custom_rope ? (d_dec_pool_pos0_thw_ + size_t(b) * 3u) : nullptr;
                    if (use_qsa_fused_) {
                        qwen4::qsa_prep_select_and_attn_decode(
                            d_qkvz_ + size_t(b) * 8192u,
                            d_qsa_k_ + size_t(b) * 512u,
                            d_qsa_v_ + size_t(b) * 512u,
                            lw.attn_q_norm, lw.attn_k_norm,
                            kv_view,
                            d_qsa_idx_q_raw_ + size_t(b) * 512u,
                            d_qsa_idx_k_raw_ + size_t(b) * 128u,
                            lw.indexer_q_norm, lw.indexer_k_norm,
                            idx_view, d_positions_ + b, max_blocks_,
                            d_qsa_attn_out_ + size_t(b) * 4096u,
                            d_qsa_ws_, qsa_decode_ws_bytes_, qsa_decode_splits_, stream_.s,
                            b_attn_q8, b_attn_f16, b_rope_opt, b_pool0_opt);
                    } else {
                        qwen4::qsa_qkv_prep_and_store_decode(
                            d_qkvz_ + size_t(b) * 8192u,
                            d_qsa_k_ + size_t(b) * 512u,
                            d_qsa_v_ + size_t(b) * 512u,
                            lw.attn_q_norm, lw.attn_k_norm,
                            d_qsa_q_ + size_t(b) * 4096u,
                            d_qsa_gate_ + size_t(b) * 4096u,
                            kv_view,
                            d_qsa_idx_q_raw_ + size_t(b) * 512u,
                            d_qsa_idx_k_raw_ + size_t(b) * 128u,
                            lw.indexer_q_norm, lw.indexer_k_norm,
                            d_qsa_idx_q_ + size_t(b) * 512u,
                            &idx_view, d_positions_ + b, stream_.s, b_rope_opt, b_pool0_opt);
                        qwen4::qsa_decode_select_and_attn(
                            d_qsa_q_ + size_t(b) * 4096u,
                            d_qsa_gate_ + size_t(b) * 4096u,
                            d_qsa_idx_q_ + size_t(b) * 512u,
                            kv_view, idx_view, d_positions_ + b, max_blocks_,
                            d_qsa_attn_out_ + size_t(b) * 4096u,
                            d_qsa_ws_, qsa_decode_ws_bytes_, qsa_decode_splits_, stream_.s,
                            b_attn_q8, b_attn_f16);
                    }
                }
            }
            decode_linear_maybe_q8(lw.attn_output, d_qsa_attn_out_,
                                   want_attn_q8 ? d_attn_out_q8_ : nullptr, d_block_out_, B,
                                   use_mall_nt_ && lw.attn_output.dtype == quant::GgmlType::Q8_0,
                                   want_attn_f16 ? d_attn_out_f16_ : nullptr);
        }

        // 3. FFN HC (1-launch 64x512 super-fused combine + norm + mix across Q4_K..BF16!)
        if (use_f16) {
            qwen4::hc_combine_norm_mix_decode_f16(
                d_res_hc_, d_block_out_, nullptr, d_hc_inject_,
                lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                d_mixed_, d_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, d_hc_xn_f16_);
        } else {
            qwen4::hc_combine_norm_mix_decode_q8_0(
                d_res_hc_, d_block_out_, nullptr, d_hc_inject_,
                lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                d_mixed_, d_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
        }

        // 4. FFN Router + Shared Expert (1-launch 128x256 super-fused for B=2/4 across Q4_K..Q8_0!)
        const bool off_active = (offload_ != nullptr);
        const bool off_path = offload_decode_path();
        const unsigned cold_count = off_active ? offload_->cold_count(l) : 0u;
        const bool layer_perm = off_active && offload_->layer_permuted(l);
        const bool use_mailbox_layer = off_path && offload_mailbox_enabled_ && (cold_count > 0u);
        const bool use_eager_layer = off_active && !use_mailbox_layer && (cold_count > 0u);
        const bool use_remap_zero_cold = off_path && (cold_count == 0u) && layer_perm;

        const bool can_shexp_fused = is_shexp_fused_supported(lw);
        const bool can_rtr_f32 =
            lw.ffn_gate_inp.dtype == quant::GgmlType::F32 &&
            lw.ffn_gate_inp.rows == int(kExperts) &&
            lw.ffn_gate_inp.cols == int(kH);
        const bool mailbox_overlap =
            use_mailbox_overlap_ && use_mailbox_layer && can_shexp_fused && can_rtr_f32;
        const bool fused_rtr_shexp = (!mailbox_overlap && use_fused_rtr_shexp_ && can_shexp_fused && can_rtr_f32);
        const bool concurrent_shexp = (!mailbox_overlap && !fused_rtr_shexp && use_concurrent_ && can_shexp_fused);
        const float* ffn_bo2_opt = nullptr;

        const bool count_in_router = off_active && !use_mailbox_layer && !use_eager_layer && !use_remap_zero_cold;
        uint32_t* rtr_hits_banks = count_in_router ? d_decode_hits_banks_ : nullptr;
        const qwen4::RouteCounterCtrl* rtr_ctrl = count_in_router ? d_decode_route_ctrl_ : nullptr;
        const uint32_t rtr_bank_stride = count_in_router ? qwen4::kRouteCounterBankElems : 0u;
        const uint32_t rtr_layer_off = count_in_router ? (l * kExperts) : 0u;

        if (fused_rtr_shexp) {
            if (use_f16) {
                qwen4::moe_router_and_shexp_decode_f16(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                    d_router_logits_, d_top_ids_, d_top_weights_,
                    d_shexp_gate_scalar_, d_shexp_hidden_f16_, d_shexp_down_out_,
                    d_rtr_shexp_bar_, d_router_done_cnt_, stream_.s, use_mall_nt_, B,
                    rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            } else {
                qwen4::moe_router_and_shexp_decode_q8_0(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                    d_router_logits_, d_top_ids_, d_top_weights_,
                    d_shexp_gate_scalar_, d_shexp_hidden_, d_shexp_down_out_,
                    d_rtr_shexp_bar_, d_router_done_cnt_, stream_.s, use_mall_nt_, B,
                    rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            }
            ffn_bo2_opt = d_shexp_down_out_;
        } else {
            if (concurrent_shexp) {
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "batch ffn fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "batch ffn aux wait");
                if (use_f16) {
                    qwen4::shared_expert_decode_fused_f16(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                        d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                        B, aux_stream_.s, /*add_residual=*/false, use_mall_nt_);
                } else {
                    qwen4::shared_expert_decode_fused_q8_0(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                        d_shexp_down_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                        B, aux_stream_.s, /*add_residual=*/false, use_mall_nt_);
                }
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "batch ffn join rec");
                ffn_bo2_opt = d_shexp_down_out_;
            }
            if (can_rtr_f32) {
                qwen4::moe_router_f32_fused_decode(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr), d_mixed_,
                    d_top_ids_, d_top_weights_, d_router_logits_,
                    B, kExperts, kH, kExpertsUsed, stream_.s, d_router_done_cnt_, use_mall_nt_,
                    rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            } else {
                const auto rtr_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_gemv_decode(lw.ffn_gate_inp, d_mixed_, d_router_logits_, B, stream_.s, false, rtr_mode);
                qwen4::moe_router_softmax_topk(d_router_logits_, d_top_ids_, d_top_weights_, B, kExperts, kExpertsUsed, stream_.s,
                                               rtr_hits_banks, rtr_ctrl, rtr_bank_stride, rtr_layer_off);
            }
            if (mailbox_overlap) {
                ffn_bo2_opt = d_shexp_down_out_;
            }
        }
        if (use_mailbox_layer) {
            emit_decode_moe_mailbox(l, lw, B, use_q8, mailbox_overlap);
        } else if (use_eager_layer) {
            run_cpu_gpu_experts_on(l, lw, B, d_mixed_, use_q8 ? d_mixed_q8_ : nullptr,
                                   d_top_ids_, d_top_weights_, d_moe_hidden_, d_block_out_, moe_down_prequant_,
                                   mixed_f16_opt);
        } else {
            const int32_t* ids_ptr = d_top_ids_;
            if (use_remap_zero_cold) {
                qwen4::moe_offload_remap_and_count(
                    d_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                    d_decode_hits_banks_, d_perm_ids_,
                    B * int(kExpertsUsed), int(kExperts), stream_.s,
                    d_decode_route_ctrl_, qwen4::kRouteCounterBankElems, l * kExperts);
                ids_ptr = d_perm_ids_;
            }
            const bool gate_up_nt = moe_use_nt(lw.ffn_gate_exps.dtype, B);
            const bool down_nt = moe_use_nt(lw.ffn_down_exps.dtype, B);
            if (use_f16) {
                const bool can_gate_up_f16 = lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                    quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype);
                const bool can_down_f16 = quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype);
                const bool can_bucket_f16 = !off_path && use_batch_moe_bucket_f16_ && moe_gpu_bucket_ &&
                    can_gate_up_f16 && can_down_f16 && B >= 3;
                if (can_bucket_f16) {
                    const int total_assign = B * static_cast<int>(kExpertsUsed);
                    const int max_active = std::min<int>(total_assign, static_cast<int>(kExperts));
                    qwen4::moe_build_buckets_gpu(
                        ids_ptr, d_top_weights_, d_expert_offsets_, d_sorted_tok_,
                        nullptr, d_slot_to_sorted_,
                        B, kExperts, kExpertsUsed, stream_.s,
                        d_active_experts_, d_num_active_);
                    quant::quant_moe_verify_gate_up_silu_f16(
                        lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_f16_,
                        d_expert_offsets_, d_sorted_tok_,
                        d_active_experts_, d_num_active_,
                        nullptr, max_active, stream_.s,
                        d_moe_hidden_f16_, gate_up_nt);
                    quant::quant_moe_verify_down_f16(
                        lw.ffn_down_exps, d_moe_hidden_f16_, d_expert_offsets_,
                        d_active_experts_, d_num_active_,
                        d_moe_down_out_, max_active, stream_.s, down_nt);
                    qwen4::moe_gather_weighted_sum(
                        d_moe_down_out_, d_slot_to_sorted_, d_top_weights_,
                        d_block_out_, B, kExpertsUsed, kH, stream_.s);
                } else if (can_gate_up_f16 && can_down_f16) {
                    quant::quant_moe_gate_up_silu_f16(
                        lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_f16_, ids_ptr,
                        nullptr, B, kExpertsUsed, stream_.s, d_moe_hidden_f16_, gate_up_nt);
                    quant::quant_moe_down_weighted_sum_f16(
                        lw.ffn_down_exps, d_moe_hidden_f16_, ids_ptr, d_top_weights_,
                        d_block_out_, B, kExpertsUsed, stream_.s, false, down_nt);
                } else {
                    quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_, ids_ptr,
                                                  d_moe_hidden_, B, kExpertsUsed, stream_.s, quant::GemvActMode::fp32_ref);
                    quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, d_moe_hidden_, ids_ptr, d_top_weights_,
                                                       d_block_out_, B, kExpertsUsed, stream_.s, false, quant::GemvActMode::fp32_ref, down_nt);
                }
            } else {
                const bool can_gate_up_q8 = use_q8 &&
                    lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                    is_quantized_dtype(lw.ffn_gate_exps.dtype);
                const bool can_down_q8 = use_q8 && is_quantized_dtype(lw.ffn_down_exps.dtype);
                // The bucketed reduction changes greedy tokens when the native batch reaches three or four rows.
                const bool can_bucket_q8 = !off_path && use_batch_moe_bucket_ && moe_gpu_bucket_ &&
                    can_gate_up_q8 && can_down_q8;
                const bool fused_moe_q8 = moe_down_prequant_ && can_gate_up_q8 && can_down_q8 && ((kExpertFfn % 32u) == 0u);
                if (can_bucket_q8) {
                    const int total_assign = B * static_cast<int>(kExpertsUsed);
                    const int max_active = std::min<int>(total_assign, static_cast<int>(kExperts));
                    if (use_moe_down_gather_ && is_moe_down_gather_dtype(lw.ffn_down_exps.dtype)) {
                        qwen4::moe_build_buckets_gpu(
                            ids_ptr, d_top_weights_, d_expert_offsets_, d_sorted_tok_,
                            d_sorted_weights_, nullptr,
                            B, kExperts, kExpertsUsed, stream_.s,
                            d_active_experts_, d_num_active_,
                            d_block_out_, B * static_cast<int>(kH));
                        quant::quant_moe_verify_gate_up_silu(
                            lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_,
                            d_expert_offsets_, d_sorted_tok_,
                            d_active_experts_, d_num_active_,
                            d_moe_hidden_, max_active, stream_.s);
                        quant::quant_moe_verify_down_gather_f32(
                            lw.ffn_down_exps, d_moe_hidden_, d_expert_offsets_,
                            d_sorted_tok_, d_sorted_weights_,
                            d_active_experts_, d_num_active_,
                            d_block_out_, B, max_active, /*zero_out=*/false, stream_.s);
                    } else {
                        qwen4::moe_build_buckets_gpu(
                            ids_ptr, d_top_weights_, d_expert_offsets_, d_sorted_tok_,
                            nullptr, d_slot_to_sorted_,
                            B, kExperts, kExpertsUsed, stream_.s,
                            d_active_experts_, d_num_active_);
                        quant::quant_moe_verify_gate_up_silu(
                            lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_,
                            d_expert_offsets_, d_sorted_tok_,
                            d_active_experts_, d_num_active_,
                            d_moe_hidden_, max_active, stream_.s);
                        quant::quant_moe_verify_down_f32(
                            lw.ffn_down_exps, d_moe_hidden_, d_expert_offsets_,
                            d_active_experts_, d_num_active_,
                            d_moe_down_out_, max_active, stream_.s);
                        qwen4::moe_gather_weighted_sum(
                            d_moe_down_out_, d_slot_to_sorted_, d_top_weights_,
                            d_block_out_, B, kExpertsUsed, kH, stream_.s);
                    }
                } else if (fused_moe_q8) {
                    quant::quant_moe_gate_up_silu_q8_1_nt(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_, ids_ptr,
                                                          nullptr, B, kExpertsUsed, gate_up_nt, stream_.s, d_moe_hidden_q8_);
                    quant::quant_moe_down_weighted_sum_q8_1_nt(lw.ffn_down_exps, d_moe_hidden_q8_, ids_ptr, d_top_weights_,
                                                               d_block_out_, B, kExpertsUsed, down_nt, stream_.s, false);
                } else {
                    if (can_gate_up_q8) {
                        quant::quant_moe_gate_up_silu_q8_1_nt(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_q8_, ids_ptr,
                                                              d_moe_hidden_, B, kExpertsUsed, gate_up_nt, stream_.s);
                    } else {
                        quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, d_mixed_, ids_ptr,
                                                      d_moe_hidden_, B, kExpertsUsed, stream_.s, act_mode_);
                    }
                    if (moe_down_prequant_ && can_down_q8) {
                        quant::quant_q8_1_vec(d_moe_hidden_, d_moe_hidden_q8_, B * int(kExpertsUsed), int(kExpertFfn), stream_.s);
                        quant::quant_moe_down_weighted_sum_q8_1_nt(lw.ffn_down_exps, d_moe_hidden_q8_, ids_ptr, d_top_weights_,
                                                                   d_block_out_, B, kExpertsUsed, down_nt, stream_.s, false);
                    } else {
                        quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, d_moe_hidden_, ids_ptr, d_top_weights_,
                                                           d_block_out_, B, kExpertsUsed, stream_.s, false, act_mode_, down_nt);
                    }
                }
            }
        }
        if (fused_rtr_shexp || mailbox_overlap) {
            // SharedExp already computed into d_shexp_down_out_!
        } else if (concurrent_shexp) {
            hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "batch ffn join wait");
        } else if (can_shexp_fused) {
            if (use_f16) {
                qwen4::shared_expert_decode_fused_f16(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_f16_,
                    d_block_out_, d_shexp_gate_scalar_, d_shexp_hidden_f16_,
                    B, stream_.s, /*add_residual=*/true, use_mall_nt_);
            } else {
                qwen4::shared_expert_decode_fused_q8_0(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, d_mixed_, d_mixed_q8_,
                    d_block_out_, d_shexp_gate_scalar_, d_shexp_hidden_,
                    B, stream_.s, /*add_residual=*/true, use_mall_nt_);
            }
        } else {
            const auto shexp_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
            qwen4::shared_expert_gate_swiglu_add(lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                                                 lw.ffn_gate_inp_shexp, d_mixed_, d_block_out_,
                                                 decode_shexp_scratch(), B, stream_.s, nullptr, shexp_mode);
        }
        if (!defer_ffn_combine) {
            qwen4::hc_combine_inplace(d_res_hc_, d_block_out_, d_hc_inject_,
                                      B, kHcCount, kH, stream_.s, ffn_bo2_opt);
            return FfnHandoff{};
        }
        return FfnHandoff{/*combine_pending=*/true, ffn_bo2_opt, nullptr};
    }

    // ========================================================================
    // Prefill Execution (Sequential & Chunked QuantBlas + Bucketed MoE)
    // ========================================================================

    void linear_prefill(const quant::TensorRef& w, const float* x, float* y, int T, int expert_idx = 0) {
        if (T <= 4 || !quant_blas_) {
            if (act_mode_ == quant::GemvActMode::f16_fdot2 &&
                T <= 4 && is_dense_f16_supported_dtype(w.dtype) && w.cols <= int(kSsmInnerSize) && pf_gdn_out_f16_) {
                quant::quant_f32_to_f16_vec(x, pf_gdn_out_f16_, T, w.cols, stream_.s);
                quant::quant_gemv_decode_f16(w, pf_gdn_out_f16_, y, T, stream_.s, false, expert_idx, false);
            } else {
                const auto safe_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                    ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_gemv_decode(w, x, y, T, stream_.s, false, safe_mode, expert_idx);
            }
        } else {
            quant_blas_->enqueue(w, x, y, T, stream_.s, expert_idx, 0.0f);
        }
    }

    // Phase 5B Ultra-Prefill FP16-X Hyper-Connection mix:
    //   [optional hc_grouped_rmsnorm_f16_prefill] -> gemm_f16_in(w_down) ->
    //   hc_silu_scale_to_f16_prefill -> gemm_f16_in_f16_out(w_up) ->
    //   hc_sigmoid_mix_f16_prefill (emitting mixed_f32_out and/or mixed_f16_opt in 1 pass).
    void run_hc_mix_prefill_f16(bool norm_ready,
                                const float* w_norm,
                                const quant::TensorRef& w_down,
                                const quant::TensorRef& w_up,
                                float* mixed_f32_out,
                                __half* mixed_f16_opt,
                                float* inject_out,
                                int T) {
        if (!norm_ready) {
            qwen4::hc_grouped_rmsnorm_f16_prefill(pf_res_hc_, w_norm, pf_hc_xn_f16_,
                                                  T, kHcCount, kH, kRmsEpsF, stream_.s);
        }
        quant_blas_->gemm_f16_in(w_down, pf_hc_xn_f16_, pf_hc_lo_inject_, T, stream_.s);
        qwen4::hc_silu_scale_to_f16_prefill(pf_hc_lo_inject_, pf_hc_lo_f16_, inject_out,
                                            T, kHcLowRank, kHcCount, stream_.s);
        if (use_hc_gate_f16_) {
            quant_blas_->gemm_f16_in_f16_out(w_up, pf_hc_lo_f16_, pf_hc_gate_f16_, T, stream_.s);
            qwen4::hc_sigmoid_mix_f16_prefill(pf_hc_xn_f16_, pf_hc_gate_f16_,
                                              mixed_f32_out, mixed_f16_opt,
                                              T, kHcCount, kH, stream_.s);
        } else {
            quant_blas_->gemm_f16_in(w_up, pf_hc_lo_f16_, pf_hc_gate_, T, stream_.s);
            qwen4::hc_sigmoid_mix_f16_prefill(pf_hc_xn_f16_, pf_hc_gate_,
                                              mixed_f32_out, mixed_f16_opt,
                                              T, kHcCount, kH, stream_.s);
        }
    }

    static int dflash2_attention_slot(uint32_t layer) {
        const auto tap = std::find(kDFlash2TargetLayers.begin(), kDFlash2TargetLayers.end(), layer);
        return tap == kDFlash2TargetLayers.end() ? -1 : static_cast<int>(tap - kDFlash2TargetLayers.begin());
    }

    void capture_dflash2_attention_input(const float* mixed, float* aux, int slot, int rows) {
        // The draft consumes attn_mix.cur in target-layer order for each token.
        static_assert(kH == kDFlash2Hidden);
        hip_check(hipMemcpy2DAsync(aux + size_t(slot) * kH, kDFlash2AuxInputDim * sizeof(float),
                                   mixed, kH * sizeof(float), kH * sizeof(float), rows,
                                   hipMemcpyDeviceToDevice, stream_.s), "capture DFlash2 attention input");
    }

    void run_prefill_layer(uint32_t l, uint32_t session, uint32_t start_pos, int T,
                           bool attn_norm_ready, const float* next_hc_norm_opt,
                           int dflash2_capture_offset = -1,
                           const uint32_t* d_pos_thw_opt = nullptr,
                           const uint32_t* d_pool_pos_thw_opt = nullptr) {
        const auto& lw = layers_[l];
        const auto hc_sc = prefill_hc_scratch();
        const int dflash2_slot = dflash2_capture_offset >= 0 ? dflash2_attention_slot(l) : -1;
        const bool use_ultra_pf = (T > 4 && quant_blas_ != nullptr && quant_blas_->skip_lo());
        // Below T=64, [T, 8192] FP32 HC activations fit in L2 cache (<2 MiB) so FP32 HC has zero
        // DRAM penalty while preserving full FP32 precision on short prompts.
        const bool use_hc_f16 = use_ultra_pf && use_hc_f16_ && (T >= 64);
        const bool use_blas_f16 = use_ultra_pf && use_blas_f16_in_;
        // Match gemv_decode.hip WMMA-vs-dp4a crossover (total_assignments >= experts * 8 => T >= 256):
        // below 8 tokens/expert average, dp4a avoids 16-row WMMA zero-padding waste and preserves exact decode parity.
        const bool use_moe_f16 = use_ultra_pf && use_moe_pf_f16_ &&
            (static_cast<uint64_t>(T) * kExpertsUsed >= uint64_t(kExperts) * 8u);

        // 1. Attention HC mix (uses pre-computed norm when fused from previous layer)
        timed_op(profile_.pf.hc_us, [&]() {
            if (use_hc_f16) {
                run_hc_mix_prefill_f16(attn_norm_ready, lw.hc_attn_norm,
                                       lw.hc_attn_down_inject, lw.hc_attn_up,
                                       (!use_blas_f16 || dflash2_slot >= 0) ? pf_mixed_ : nullptr,
                                       use_blas_f16 ? pf_mixed_f16_ : nullptr,
                                       pf_hc_inject_, T);
            } else if (T <= 4 && act_mode_ == quant::GemvActMode::f16_fdot2) {
                uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
                qwen4::hc_combine_norm_mix_decode_f16(
                    pf_res_hc_, nullptr, nullptr, nullptr,
                    lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                    pf_mixed_, pf_hc_inject_, decode_hc_scratch(), hc_bar, T, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, pf_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
            } else {
                const auto pf_hc_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                    ? quant::GemvActMode::q8_1_dp4a : act_mode_;
                if (attn_norm_ready) {
                    qwen4::hc_mix_from_norm_forward(lw.hc_attn_down_inject, lw.hc_attn_up,
                                                    pf_mixed_, pf_hc_inject_, hc_sc, T, kHcCount, kH, kHcLowRank,
                                                    stream_.s, quant_blas_.get(), pf_hc_mode, nullptr);
                } else {
                    qwen4::hc_mix_forward(pf_res_hc_, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                                          pf_mixed_, pf_hc_inject_, hc_sc, T, kHcCount, kH, kHcLowRank,
                                          kRmsEpsF, stream_.s, quant_blas_.get(), pf_hc_mode, nullptr);
                }
                if (use_blas_f16) {
                    quant::convert_f32_to_f16_vec(pf_mixed_, pf_mixed_f16_, T * int(kH), stream_.s);
                }
            }
        });

        if (dflash2_slot >= 0) {
            capture_dflash2_attention_input(pf_mixed_ + size_t(dflash2_capture_offset) * kH,
                                            dv_pf_aux_, dflash2_slot, T - dflash2_capture_offset);
        }

        // 2. Token mixer: Gated DeltaNet or QSA + Gated GQA
        if (!lw.is_full_attn) {
            const uint32_t ridx = recurrent_layer_index(l);
            if (use_blas_f16) {
                timed_op(profile_.pf.gdn_lin_us, [&]() {
                    quant_blas_->gemm_f16_in(lw.attn_qkv_gate, pf_mixed_f16_, pf_qkvz_, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.ssm_beta_alpha, pf_mixed_f16_, pf_ba_, T, stream_.s);
                });
                timed_op(profile_.pf.gdn_rec_us, [&]() {
                    auto gdn_sc = prefill_gdn_scratch();
                    gdn_sc.fast_f16_wmma = gdn_fast_wmma_;
                    gdn_sc.out_f16_opt = pf_gdn_out_f16_;
                    qwen4::gdn_step_forward(pf_qkvz_, pf_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                            session_gdn_conv(session, ridx), session_gdn_ssm(session, ridx),
                                            nullptr, gdn_sc, 1, T, kRmsEpsF, stream_.s,
                                            session_gdn_ssm_bf16(session, ridx));
                });
                timed_op(profile_.pf.gdn_lin_us, [&]() {
                    quant_blas_->gemm_f16_in(lw.ssm_out, pf_gdn_out_f16_, pf_block_out_, T, stream_.s);
                });
            } else {
                timed_op(profile_.pf.gdn_lin_us, [&]() {
                    linear_prefill(lw.attn_qkv_gate, pf_mixed_, pf_qkvz_, T);
                    linear_prefill(lw.ssm_beta_alpha, pf_mixed_, pf_ba_, T);
                });
                timed_op(profile_.pf.gdn_rec_us, [&]() {
                    auto gdn_sc = prefill_gdn_scratch();
                    gdn_sc.fast_f16_wmma = use_ultra_pf && gdn_fast_wmma_;
                    qwen4::gdn_step_forward(pf_qkvz_, pf_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                            session_gdn_conv(session, ridx), session_gdn_ssm(session, ridx),
                                            pf_gdn_out_, gdn_sc, 1, T, kRmsEpsF, stream_.s,
                                            session_gdn_ssm_bf16(session, ridx));
                });
                timed_op(profile_.pf.gdn_lin_us, [&]() {
                    linear_prefill(lw.ssm_out, pf_gdn_out_, pf_block_out_, T);
                });
            }
        } else {
            const uint32_t fa = full_attn_layer_index(l);
            const auto kv_view = make_kv_view(session, fa);
            const auto idx_view = make_idx_view(session, fa);

            // Disjoint staging pointers inside prefill scratch buffers (q != out && gate != out
            // guaranteed so Dual-Half WMMA dense prefill takes the zero-workspace fast path!):
            //   q_gate_raw  -> pf_qkvz_    [T, 8192]
            //   k_in        -> pf_gdn_q_   [T, 512]
            //   v_in        -> pf_gdn_q_ + T*512  [T, 512]
            //   idx_q_raw   -> pf_gdn_q_ + T*1024 [T, 512]
            //   idx_k_raw   -> pf_gdn_q_ + T*1536 [T, 128]
            //   q_out       -> pf_gdn_v_   [T, 4096]
            //   gate_out    -> pf_gdn_o_   [T, 4096]
            //   idx_q_out   -> pf_gdn_k_   [T, 512]
            //   attn_out    -> pf_gdn_out_ [T, 4096]
            float* q_gate_raw = pf_qkvz_;
            float* k_in = pf_gdn_q_;
            float* v_in = pf_gdn_q_ + static_cast<size_t>(T) * 512u;
            float* idx_q_raw = pf_gdn_q_ + static_cast<size_t>(T) * 1024u;
            float* idx_k_raw = pf_gdn_q_ + static_cast<size_t>(T) * 1536u;
            float* q_out = pf_gdn_v_;
            float* gate_out = pf_gdn_o_;
            float* idx_q_out = pf_gdn_k_;
            float* attn_out = pf_gdn_out_;

            timed_op(profile_.pf.qsa_lin_us, [&]() {
                if (use_blas_f16) {
                    quant_blas_->gemm_f16_in(lw.attn_q, pf_mixed_f16_, q_gate_raw, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.attn_k, pf_mixed_f16_, k_in, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.attn_v, pf_mixed_f16_, v_in, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.indexer_q_proj, pf_mixed_f16_, idx_q_raw, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.indexer_k_proj, pf_mixed_f16_, idx_k_raw, T, stream_.s);
                } else {
                    linear_prefill(lw.attn_q, pf_mixed_, q_gate_raw, T);
                    linear_prefill(lw.attn_k, pf_mixed_, k_in, T);
                    linear_prefill(lw.attn_v, pf_mixed_, v_in, T);
                    linear_prefill(lw.indexer_q_proj, pf_mixed_, idx_q_raw, T);
                    linear_prefill(lw.indexer_k_proj, pf_mixed_, idx_k_raw, T);
                }
            });

            timed_op(profile_.pf.qsa_attn_us, [&]() {
                if (kv_transform_has_bms(kv_view.kv_transform)) {
                    qwen4::qsa_bms_prefill(
                        q_gate_raw, k_in, v_in, lw.attn_q_norm, lw.attn_k_norm,
                        q_out, gate_out, kv_view, idx_q_raw, idx_k_raw,
                        lw.indexer_q_norm, lw.indexer_k_norm, idx_q_out, idx_view,
                        start_pos, T, attn_out, pf_qsa_ws_, pf_qsa_ws_bytes_, stream_.s,
                        d_pos_thw_opt, d_pool_pos_thw_opt);
                    return;
                }
                qwen4::qsa_qkv_prep_and_store_prefill(
                    q_gate_raw, k_in, v_in, lw.attn_q_norm, lw.attn_k_norm,
                    q_out, gate_out, kv_view,
                    idx_q_raw, idx_k_raw, lw.indexer_q_norm, lw.indexer_k_norm,
                    idx_q_out, &idx_view, start_pos, T, stream_.s,
                    d_pos_thw_opt, d_pool_pos_thw_opt);

                const uint32_t end_blocks = (start_pos + static_cast<uint32_t>(T)) / kCompressRatio;
                if (end_blocks <= qwen4::kQsaTopKBlocks ||
                    qwen4::qsa_prefill_workspace_bytes(T, end_blocks) <= pf_qsa_ws_bytes_) {
                    qwen4::qsa_prefill_attn(q_out, gate_out, idx_q_out, kv_view, idx_view,
                                            start_pos, T, attn_out, pf_qsa_ws_, pf_qsa_ws_bytes_, stream_.s);
                } else {
                    // Sub-batch queries so workspace stays strictly within pf_qsa_ws_bytes_.
                    const size_t per_tok_bytes =
                        static_cast<size_t>(end_blocks) * sizeof(float) +
                        static_cast<size_t>(qwen4::kQsaTopKBlocks) * sizeof(int32_t) +
                        sizeof(uint32_t) + 1024u;
                    int sub_max = std::max(1, static_cast<int>(pf_qsa_ws_bytes_ / per_tok_bytes));
                    while (sub_max > 1 &&
                           qwen4::qsa_prefill_workspace_bytes(sub_max, end_blocks) > pf_qsa_ws_bytes_) {
                        sub_max /= 2;
                    }
                    for (int off = 0; off < T; off += sub_max) {
                        const int sub = std::min(sub_max, T - off);
                        qwen4::qsa_prefill_attn(
                            q_out + static_cast<size_t>(off) * 4096u,
                            gate_out + static_cast<size_t>(off) * 4096u,
                            idx_q_out + static_cast<size_t>(off) * 512u,
                            kv_view, idx_view, start_pos + static_cast<uint32_t>(off), sub,
                            attn_out + static_cast<size_t>(off) * 4096u,
                            pf_qsa_ws_, pf_qsa_ws_bytes_, stream_.s);
                    }
                }
            });
            timed_op(profile_.pf.qsa_lin_us, [&]() {
                if (use_blas_f16) {
                    quant::convert_f32_to_f16_vec(attn_out, pf_gdn_out_f16_,
                                                  T * static_cast<int>(kQH * kHeadDim), stream_.s);
                    quant_blas_->gemm_f16_in(lw.attn_output, pf_gdn_out_f16_, pf_block_out_, T, stream_.s);
                } else {
                    linear_prefill(lw.attn_output, attn_out, pf_block_out_, T);
                }
            });
        }

        // 3. Fused Attention HC combine + FFN HC grouped RMSNorm + FFN HC mix
        timed_op(profile_.pf.hc_us, [&]() {
            if (use_hc_f16) {
                qwen4::hc_combine_and_norm_f16_prefill(pf_res_hc_, pf_block_out_, pf_hc_inject_,
                                                       lw.hc_ffn_norm, pf_hc_xn_f16_,
                                                       T, kHcCount, kH, kRmsEpsF, stream_.s);
                // Emit BOTH pf_mixed_ (FP32 for shared_expert_gate_scalar/fallback) AND
                // pf_mixed_f16_ (FP16 for Router, MoE_pf, and SharedExp gate/up) in one pass!
                run_hc_mix_prefill_f16(/*norm_ready=*/true, lw.hc_ffn_norm,
                                       lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                       pf_mixed_, (use_blas_f16 || use_moe_f16) ? pf_mixed_f16_ : nullptr,
                                       pf_hc_inject_, T);
            } else if (T <= 4 && act_mode_ == quant::GemvActMode::f16_fdot2) {
                uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
                qwen4::hc_combine_norm_mix_decode_f16(
                    pf_res_hc_, pf_block_out_, nullptr, pf_hc_inject_,
                    lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                    pf_mixed_, pf_hc_inject_, decode_hc_scratch(), hc_bar, T, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, pf_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
            } else {
                const auto pf_hc_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                    ? quant::GemvActMode::q8_1_dp4a : act_mode_;
                qwen4::hc_combine_and_norm_q8_1(pf_res_hc_, pf_block_out_, pf_hc_inject_,
                                                lw.hc_ffn_norm, hc_sc.xn, nullptr,
                                                T, kHcCount, kH, kRmsEpsF, stream_.s);
                qwen4::hc_mix_from_norm_forward(lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                                pf_mixed_, pf_hc_inject_, hc_sc, T, kHcCount, kH, kHcLowRank,
                                                stream_.s, quant_blas_.get(), pf_hc_mode, nullptr);
                if (use_blas_f16 || use_moe_f16) {
                    quant::convert_f32_to_f16_vec(pf_mixed_, pf_mixed_f16_, T * int(kH), stream_.s);
                }
            }
        });

        // 4. MoE Router + Single-Launch Zero-Sync GPU-Bucketed Routed MoE
        //    When not op-profiling, fork SharedExp onto aux_stream_ right after Router's QuantBlas
        //    call so SharedExp (14-26 ms) overlaps with MoE_pf's imbalanced expert tail!
        const bool can_bucketed_moe =
            (T > 4) &&
            (act_mode_ != quant::GemvActMode::fp32_ref) &&
            (lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype);
        const bool pf_concurrent_shexp =
            (!profile_.op_profile_enabled) &&
            use_concurrent_ &&
            use_pf_concurrent_shexp_ &&
            use_blas_f16 &&
            can_bucketed_moe &&
            moe_gpu_bucket_;

        timed_op(profile_.pf.router_bucket_us, [&]() {
            if (use_router_fp32_ && lw.ffn_gate_inp.dtype == quant::GgmlType::F32 && ((kH & 3u) == 0u)) {
                qwen4::moe_router_f32_prefill_tiled(
                    reinterpret_cast<const float*>(lw.ffn_gate_inp.expert_ptr()),
                    pf_mixed_, pf_router_logits_, T, int(kExperts), int(kH),
                    stream_.s);
            } else if (use_blas_f16) {
                quant_blas_->gemm_f16_in(lw.ffn_gate_inp, pf_mixed_f16_, pf_router_logits_, T, stream_.s);
            } else {
                linear_prefill(lw.ffn_gate_inp, pf_mixed_, pf_router_logits_, T);
            }
            if (pf_concurrent_shexp) {
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "pf shexp fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "pf shexp aux wait");
                qwen4::shared_expert_gate_scalar(lw.ffn_gate_inp_shexp, pf_mixed_, pf_shexp_gate_scalar_,
                                                 T, kH, aux_stream_.s);
                quant_blas_->gemm_f16_in(lw.ffn_gate_shexp, pf_mixed_f16_, pf_shexp_gate_proj_, T, aux_stream_.s);
                quant_blas_->gemm_f16_in(lw.ffn_up_shexp, pf_mixed_f16_, pf_shexp_up_proj_, T, aux_stream_.s);
                qwen4::shared_expert_swiglu(pf_shexp_gate_proj_, pf_shexp_up_proj_, pf_shexp_hidden_,
                                            T, kSharedExpertFfn, aux_stream_.s);
                quant::convert_f32_to_f16_vec(pf_shexp_hidden_, pf_shexp_hidden_f16_,
                                              T * static_cast<int>(kSharedExpertFfn), aux_stream_.s);
                quant_blas_->gemm_f16_in(lw.ffn_down_shexp, pf_shexp_hidden_f16_, pf_shexp_down_out_, T, aux_stream_.s);
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "pf shexp join rec");
            }
            qwen4::moe_router_softmax_topk(
                pf_router_logits_, pf_top_ids_, pf_top_weights_, T,
                kExperts, kExpertsUsed, stream_.s,
                offload_ ? d_prefill_hits_banks_ : nullptr,
                offload_ ? d_prefill_route_ctrl_ : nullptr,
                qwen4::kRouteCounterBankElems,
                l * kExperts);
        });

        if (T <= 4) {
            timed_op(profile_.pf.moe_prefill_us, [&]() {
                if (offload_) {
                    offload_->record_prefill_routing(static_cast<uint64_t>(T) * kExpertsUsed, 0u);
                }
                if (offload_ && offload_->cold_count(l) > 0u) {
                    run_cpu_gpu_experts_on(l, lw, T, pf_mixed_, nullptr,
                                           pf_top_ids_, pf_top_weights_, pf_moe_gate_, pf_block_out_,
                                           /*prequant_down=*/false, nullptr, /*is_prefill=*/true);
                    return;
                }
                if (offload_) {
                    qwen4::moe_offload_remap_and_count(
                        pf_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                        nullptr, pf_top_ids_,
                        T * int(kExpertsUsed), int(kExperts), stream_.s);
                }
                if (act_mode_ == quant::GemvActMode::f16_fdot2 &&
                    lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                    quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype) &&
                    quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype)) {
                    quant::quant_moe_gate_up_silu_f16(lw.ffn_gate_exps, lw.ffn_up_exps, pf_mixed_f16_, pf_top_ids_,
                                                      nullptr, T, kExpertsUsed, stream_.s, d_moe_hidden_f16_,
                                                      moe_use_nt(lw.ffn_gate_exps.dtype, T));
                    quant::quant_moe_down_weighted_sum_f16(lw.ffn_down_exps, d_moe_hidden_f16_, pf_top_ids_, pf_top_weights_,
                                                           pf_block_out_, T, kExpertsUsed, stream_.s, false,
                                                           moe_use_nt(lw.ffn_down_exps.dtype, T));
                } else {
                    const auto safe_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                        ? quant::GemvActMode::fp32_ref : act_mode_;
                    quant::quant_moe_gate_up_silu(lw.ffn_gate_exps, lw.ffn_up_exps, pf_mixed_, pf_top_ids_,
                                                  pf_moe_gate_, T, kExpertsUsed, stream_.s, safe_mode);
                    quant::quant_moe_down_weighted_sum(lw.ffn_down_exps, pf_moe_gate_, pf_top_ids_, pf_top_weights_,
                                                       pf_block_out_, T, kExpertsUsed, stream_.s, false, safe_mode);
                }
            });
        } else if (can_bucketed_moe) {
            const int total_assign = T * int(kExpertsUsed);
            if (offload_) {
                qwen4::moe_offload_remap_and_count(
                    pf_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                    nullptr, pf_top_ids_,
                    total_assign, int(kExperts), stream_.s);
            }
            if (moe_gpu_bucket_) {
                timed_op(profile_.pf.router_bucket_us, [&]() {
                    qwen4::moe_build_buckets_gpu(
                        pf_top_ids_, pf_top_weights_, pf_expert_offsets_, pf_sorted_tok_,
                        moe_prefill_scatter_ ? pf_sorted_weights_ : nullptr,
                        moe_prefill_scatter_ ? nullptr : pf_slot_to_sorted_,
                        T, kExperts, kExpertsUsed, stream_.s);
                });
            } else {
                hip_check(hipMemcpyAsync(h_pf_top_ids_, pf_top_ids_, size_t(total_assign) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "prefill top_ids D2H");
                hip_check(hipMemcpyAsync(h_pf_top_weights_, pf_top_weights_, size_t(total_assign) * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_.s), "prefill top_weights D2H");
                hip_check(hipStreamSynchronize(stream_.s), "prefill router sync");
                const auto buckets = qwen4::build_moe_buckets(h_pf_top_ids_, h_pf_top_weights_,
                                                              T, int(kExperts), int(kExpertsUsed));
                hip_check(hipMemcpyAsync(pf_expert_offsets_, buckets.expert_offsets.data(),
                                         size_t(kExperts + 1u) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_.s), "prefill offsets H2D");
                hip_check(hipMemcpyAsync(pf_sorted_tok_, buckets.sorted_token_ids.data(),
                                         size_t(total_assign) * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream_.s), "prefill sorted_tok H2D");
                if (moe_prefill_scatter_) {
                    hip_check(hipMemcpyAsync(pf_sorted_weights_, buckets.sorted_weights.data(),
                                             size_t(total_assign) * sizeof(float),
                                             hipMemcpyHostToDevice, stream_.s), "prefill sorted_wt H2D");
                } else {
                    hip_check(hipMemcpyAsync(pf_slot_to_sorted_, buckets.token_slot_to_sorted.data(),
                                             size_t(total_assign) * sizeof(int32_t),
                                             hipMemcpyHostToDevice, stream_.s), "prefill slot_to_sorted H2D");
                }
            }
            timed_op(profile_.pf.moe_prefill_us, [&]() {
                if (offload_ && offload_->cold_count(l) > 0u) {
                    run_prefill_bucketed_offload(l, lw, T, total_assign, use_moe_f16);
                    return;
                }
                if (offload_) {
                    offload_->record_prefill_routing(static_cast<uint64_t>(total_assign), 0u);
                }
                if (use_moe_f16) {
                    quant::quant_moe_prefill_gate_up_silu_f16(
                        lw.ffn_gate_exps, lw.ffn_up_exps, pf_mixed_f16_,
                        pf_expert_offsets_, pf_sorted_tok_,
                        pf_moe_inter_f16_, pf_moe_inter_scales_,
                        T, total_assign, stream_.s);
                    if (moe_prefill_scatter_) {
                        quant::quant_moe_prefill_down_f16(
                            lw.ffn_down_exps, pf_moe_inter_f16_, pf_moe_inter_scales_,
                            pf_expert_offsets_, pf_block_out_, total_assign, stream_.s,
                            pf_sorted_tok_, pf_sorted_weights_, T, /*zero_scatter_out=*/true);
                    } else {
                        quant::quant_moe_prefill_down_f16(
                            lw.ffn_down_exps, pf_moe_inter_f16_, pf_moe_inter_scales_,
                            pf_expert_offsets_, pf_moe_x_or_down_, total_assign, stream_.s);
                        qwen4::moe_gather_weighted_sum(
                            pf_moe_x_or_down_, pf_slot_to_sorted_, pf_top_weights_,
                            pf_block_out_, T, kExpertsUsed, kH, stream_.s);
                    }
                } else {
                    quant::quant_q8_1_vec(pf_mixed_, pf_mixed_q8_, T, kH, stream_.s);
                    quant::quant_moe_prefill_gate_up_silu(
                        lw.ffn_gate_exps, lw.ffn_up_exps, pf_mixed_q8_,
                        pf_expert_offsets_, pf_sorted_tok_,
                        nullptr, pf_moe_inter_q8_,
                        T, total_assign, stream_.s);
                    if (moe_prefill_scatter_) {
                        quant::quant_moe_prefill_down(
                            lw.ffn_down_exps, pf_moe_inter_q8_, pf_expert_offsets_,
                            pf_block_out_, total_assign, stream_.s,
                            pf_sorted_tok_, pf_sorted_weights_, T, /*zero_scatter_out=*/true);
                    } else {
                        quant::quant_moe_prefill_down(
                            lw.ffn_down_exps, pf_moe_inter_q8_, pf_expert_offsets_,
                            pf_moe_x_or_down_, total_assign, stream_.s);
                        qwen4::moe_gather_weighted_sum(
                            pf_moe_x_or_down_, pf_slot_to_sorted_, pf_top_weights_,
                            pf_block_out_, T, kExpertsUsed, kH, stream_.s);
                    }
                }
            });
        } else {
            // FP32 reference / mixed-dtype fallback using host bucketing + QuantBlas.
            const int total_assign = T * int(kExpertsUsed);
            if (offload_) {
                qwen4::moe_offload_remap_and_count(
                    pf_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                    nullptr, pf_top_ids_,
                    total_assign, int(kExperts), stream_.s);
            }
            hip_check(hipMemcpyAsync(h_pf_top_ids_, pf_top_ids_, size_t(total_assign) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "prefill top_ids D2H");
            hip_check(hipMemcpyAsync(h_pf_top_weights_, pf_top_weights_, size_t(total_assign) * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_.s), "prefill top_weights D2H");
            hip_check(hipStreamSynchronize(stream_.s), "prefill router sync");

            const auto buckets = qwen4::build_moe_buckets(h_pf_top_ids_, h_pf_top_weights_,
                                                          T, int(kExperts), int(kExpertsUsed));
            hip_check(hipMemcpyAsync(pf_sorted_tok_, buckets.sorted_token_ids.data(),
                                     size_t(total_assign) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_.s), "prefill sorted_tok H2D");
            hip_check(hipMemcpyAsync(pf_slot_to_sorted_, buckets.token_slot_to_sorted.data(),
                                     size_t(total_assign) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_.s), "prefill slot_to_sorted H2D");

            const uint32_t hot = offload_ ? offload_->hot_count(l) : kExperts;
            if (offload_) {
                uint64_t dma_served = 0u;
                for (int32_t e : buckets.active_experts) {
                    if (uint32_t(e) >= hot) {
                        dma_served += static_cast<uint64_t>(
                            buckets.expert_offsets[static_cast<size_t>(e) + 1] -
                            buckets.expert_offsets[static_cast<size_t>(e)]);
                    }
                }
                offload_->record_prefill_routing(static_cast<uint64_t>(total_assign), dma_served);
            }
            timed_op(profile_.pf.moe_prefill_us, [&]() {
                qwen4::moe_gather_tokens(pf_mixed_, pf_sorted_tok_, pf_moe_x_or_down_, total_assign, kH, stream_.s);
                for (int32_t e : buckets.active_experts) {
                    const int start = buckets.expert_offsets[static_cast<size_t>(e)];
                    const int cnt = buckets.expert_offsets[static_cast<size_t>(e) + 1] - start;
                    const float* x_e = pf_moe_x_or_down_ + static_cast<size_t>(start) * kH;
                    float* gate_e = pf_moe_gate_ + static_cast<size_t>(start) * kExpertFfn;
                    float* up_e = pf_moe_up_ + static_cast<size_t>(start) * kExpertFfn;
                    if (offload_ && uint32_t(e) >= hot) {
                        const uint8_t* gp = offload_->host_expert_ptr(l, unsigned(e), 0u);
                        const uint8_t* up = offload_->host_expert_ptr(l, unsigned(e), 1u);
                        if (!gp || !up || !d_pf_stage_[0][0] || !d_pf_stage_[0][1]) {
                            throw std::runtime_error("Qwen4 FP32 prefill: missing staged cold gate/up expert");
                        }
                        hip_check(hipMemcpyAsync(d_pf_stage_[0][0], gp, offload_->plane_stride(l, 0u),
                                                 hipMemcpyHostToDevice, stream_.s), "pf fp32 cold gate H2D");
                        hip_check(hipMemcpyAsync(d_pf_stage_[0][1], up, offload_->plane_stride(l, 1u),
                                                 hipMemcpyHostToDevice, stream_.s), "pf fp32 cold up H2D");
                        auto sg = lw.ffn_gate_exps; sg.ptr = d_pf_stage_[0][0]; sg.experts = 1;
                        auto su = lw.ffn_up_exps;   su.ptr = d_pf_stage_[0][1]; su.experts = 1;
                        linear_prefill(sg, x_e, gate_e, cnt, 0);
                        linear_prefill(su, x_e, up_e, cnt, 0);
                    } else {
                        linear_prefill(lw.ffn_gate_exps, x_e, gate_e, cnt, e);
                        linear_prefill(lw.ffn_up_exps, x_e, up_e, cnt, e);
                    }
                }
                qwen4::shared_expert_swiglu(pf_moe_gate_, pf_moe_up_, pf_moe_gate_,
                                            total_assign, kExpertFfn, stream_.s);
                for (int32_t e : buckets.active_experts) {
                    const int start = buckets.expert_offsets[static_cast<size_t>(e)];
                    const int cnt = buckets.expert_offsets[static_cast<size_t>(e) + 1] - start;
                    const float* h_e = pf_moe_gate_ + static_cast<size_t>(start) * kExpertFfn;
                    float* down_e = pf_moe_x_or_down_ + static_cast<size_t>(start) * kH;
                    if (offload_ && uint32_t(e) >= hot) {
                        const uint8_t* dp = offload_->host_expert_ptr(l, unsigned(e), 2u);
                        if (!dp || !d_pf_stage_[0][2]) {
                            throw std::runtime_error("Qwen4 FP32 prefill: missing staged cold down expert");
                        }
                        hip_check(hipMemcpyAsync(d_pf_stage_[0][2], dp, offload_->plane_stride(l, 2u),
                                                 hipMemcpyHostToDevice, stream_.s), "pf fp32 cold down H2D");
                        auto sd = lw.ffn_down_exps; sd.ptr = d_pf_stage_[0][2]; sd.experts = 1;
                        linear_prefill(sd, h_e, down_e, cnt, 0);
                    } else {
                        linear_prefill(lw.ffn_down_exps, h_e, down_e, cnt, e);
                    }
                }
                qwen4::moe_gather_weighted_sum(pf_moe_x_or_down_, pf_slot_to_sorted_, pf_top_weights_,
                                               pf_block_out_, T, kExpertsUsed, kH, stream_.s);
            });
        }

        // 5. Shared expert + gated residual add into pf_block_out_
        if (pf_concurrent_shexp) {
            hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "pf shexp join wait");
            qwen4::shared_expert_gated_add(pf_block_out_, pf_shexp_down_out_, pf_shexp_gate_scalar_,
                                           pf_block_out_, T, kH, stream_.s);
        } else {
            timed_op(profile_.pf.shexp_us, [&]() {
                if (use_blas_f16) {
                    qwen4::shared_expert_gate_scalar(lw.ffn_gate_inp_shexp, pf_mixed_, pf_shexp_gate_scalar_,
                                                     T, kH, stream_.s);
                    quant_blas_->gemm_f16_in(lw.ffn_gate_shexp, pf_mixed_f16_, pf_shexp_gate_proj_, T, stream_.s);
                    quant_blas_->gemm_f16_in(lw.ffn_up_shexp, pf_mixed_f16_, pf_shexp_up_proj_, T, stream_.s);
                    qwen4::shared_expert_swiglu(pf_shexp_gate_proj_, pf_shexp_up_proj_, pf_shexp_hidden_,
                                                T, kSharedExpertFfn, stream_.s);
                    quant::convert_f32_to_f16_vec(pf_shexp_hidden_, pf_shexp_hidden_f16_,
                                                  T * static_cast<int>(kSharedExpertFfn), stream_.s);
                    quant_blas_->gemm_f16_in(lw.ffn_down_shexp, pf_shexp_hidden_f16_, pf_shexp_down_out_, T, stream_.s);
                    qwen4::shared_expert_gated_add(pf_block_out_, pf_shexp_down_out_, pf_shexp_gate_scalar_,
                                                   pf_block_out_, T, kH, stream_.s);
                } else if (T <= 4 && act_mode_ == quant::GemvActMode::f16_fdot2 && is_shexp_fused_supported(lw)) {
                    qwen4::shared_expert_decode_fused_f16(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, pf_mixed_, pf_mixed_f16_,
                        pf_block_out_, pf_shexp_gate_scalar_, d_shexp_hidden_f16_,
                        T, stream_.s, /*add_residual=*/true, use_mall_nt_);
                } else {
                    const auto shexp_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                        ? quant::GemvActMode::fp32_ref : act_mode_;
                    qwen4::shared_expert_gate_swiglu_add(lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                                                         lw.ffn_gate_inp_shexp, pf_mixed_, pf_block_out_,
                                                         prefill_shexp_scratch(), T, stream_.s,
                                                         quant_blas_.get(), shexp_mode);
                }
            });
        }

        // 6. FFN HC combine (fused with next layer's attention RMSNorm when no PLE intervenes)
        timed_op(profile_.pf.hc_us, [&]() {
            if (next_hc_norm_opt != nullptr) {
                if (use_hc_f16) {
                    qwen4::hc_combine_and_norm_f16_prefill(pf_res_hc_, pf_block_out_, pf_hc_inject_,
                                                           next_hc_norm_opt, pf_hc_xn_f16_,
                                                           T, kHcCount, kH, kRmsEpsF, stream_.s);
                } else {
                    qwen4::hc_combine_and_norm_q8_1(pf_res_hc_, pf_block_out_, pf_hc_inject_,
                                                    next_hc_norm_opt, hc_sc.xn, nullptr,
                                                    T, kHcCount, kH, kRmsEpsF, stream_.s);
                }
            } else {
                qwen4::hc_combine_inplace(pf_res_hc_, pf_block_out_, pf_hc_inject_, T, kHcCount, kH, stream_.s);
            }
        });
    }

    uint32_t run_prefill_impl(uint32_t session, std::span<const uint32_t> tokens,
                              std::span<float> raw_logits, const PrefillLogitSink* sink,
                              std::span<const ImageEmbeddingSpan> image_spans = {}) {
        require_healthy();
        struct PrefillExecutionGuard {
            bool& active;
            bool previous;
            explicit PrefillExecutionGuard(bool& flag) noexcept
                : active(flag), previous(std::exchange(flag, true)) {}
            ~PrefillExecutionGuard() { active = previous; }
        } prefill_guard(prefill_in_progress_);
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before prefill");
        if (!raw_logits.empty() && raw_logits.size() != kVocab) {
            throw std::invalid_argument("prefill raw_logits must match vocabulary size");
        }
        flush_dflash2_async();
        if (dflash2_ && session < pending_draft_.size()) pending_draft_[session].clear();
        const bool use_custom_rope = !image_spans.empty() || session_needs_custom_rope(session);
        const bool capture_for_draft = dflash2_ && !dflash2_native_only_[session] && !use_custom_rope;
        const size_t df_tail_start = capture_for_draft && tokens.size() > kDFlash2SlidingWindow
            ? tokens.size() - kDFlash2SlidingWindow : 0u;
        const uint32_t start = positions_[session];
        validate_request(options_.context - start, tokens, 0, kVocab);

        const std::pair<uint32_t, uint32_t> page_req{session, start + static_cast<uint32_t>(tokens.size())};
        const bool elastic_prefill = offload_ && offload_->elastic();
        if (elastic_prefill) (void)required_kv_pages(std::span(&page_req, 1));
        else ensure_kv_pages_batch(std::span(&page_req, 1));

        valid_logits_ = false;
        batch_rows_ = 0u;

        // Sequential prefill path (or single-token text-only prompt).
        if (options_.prefill_backend == PrefillBackend::sequential ||
            (tokens.size() == 1u && image_spans.empty())) {
            struct PrefillPhaseGuard {
                bool& flag;
                explicit PrefillPhaseGuard(bool& f) noexcept : flag(f) { flag = true; }
                ~PrefillPhaseGuard() { flag = false; }
            } pf_phase_guard(in_prefill_phase_);
            std::vector<float> host_row;
            if (sink) host_row.resize(kVocab);
            for (size_t i = 0; i < tokens.size(); ++i) {
                const bool is_last = (i + 1u == tokens.size());
                const bool need_logits = is_last || (sink != nullptr);
                const bool capture_df = capture_for_draft && i >= df_tail_start;
                auto run_one = [&](bool want_logits_step) {
                    if (capture_df) {
                        (void)run_verify_single_and_capture(session, tokens[i], /*want_sample=*/false, want_logits_step);
                    } else {
                        (void)run_decode_single(session, tokens[i], /*want_sample=*/false, want_logits_step);
                    }
                };
                if (!need_logits) {
                    run_one(false);
                } else if (sink != nullptr && !is_last) {
                    run_one(true);
                    hip_check(hipMemcpy(host_row.data(), d_logits_, size_t(kVocab) * sizeof(float),
                                        hipMemcpyDeviceToHost), "sink logits D2H");
                    (*sink)(host_row);
                } else {
                    run_one(true);
                    if (sink != nullptr) {
                        hip_check(hipMemcpy(host_row.data(), d_logits_, size_t(kVocab) * sizeof(float),
                                            hipMemcpyDeviceToHost), "sink last logits D2H");
                        (*sink)(host_row);
                    }
                    if (!raw_logits.empty()) {
                        hip_check(hipMemcpy(raw_logits.data(), d_logits_, raw_logits.size_bytes(),
                                            hipMemcpyDeviceToHost), "raw_logits D2H");
                    }
                    const bool any_pen = prepare_sampling_rows(std::span<const uint32_t>(&session, 1));
                    launch_sampling(1, any_pen, session_sampling_[session].is_greedy(),
                                    nullptr, positions_[session] - 1u);
                    h_next_[0] = -1;
                    hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "prefill seq next D2H");
                    hip_check(hipStreamSynchronize(stream_.s), "prefill seq sync");
                    const int32_t chosen = h_next_[0];
                    if (chosen < 0 || chosen >= int32_t(kVocab)) {
                        throw std::runtime_error("nonfinite Qwen4-35B prefill logits");
                    }
                    finish_prefill_expert_cache();
                    return static_cast<uint32_t>(chosen);
                }
            }
            throw std::logic_error("unreachable");
        }

        // Chunked prefill path (QuantBlas + QSA prefill + GDN prefill + Bucketed MoE).
        const qwen4::PleTokenHistory saved_hist = ple_hist_[session];
        const uint32_t saved_pos = positions_[session];
        const uint32_t saved_rope_pos = rope_pos_[session];
        const std::array<uint32_t, 3> saved_pool_pos0 = pending_pool_pos0_[session];
        const bool saved_df_native = dflash2_native_only_[session];
        if (use_custom_rope) {
            ensure_mm_rope_buffers();
        }
        uint32_t cur_rp = rope_pos_[session];
        std::array<uint32_t, 3> cur_pool_pos0 = pending_pool_pos0_[session];
        size_t span_idx = 0u;
        uint32_t active_span_base_rp = 0u;
        std::vector<int32_t> tok_i32_buf;
        std::vector<int32_t> row_ids_buf;
        std::vector<float> sink_row;
        if (sink) sink_row.resize(kVocab);

        if (profile_.op_profile_enabled) {
            profile_.pf.reset();
        }
        const auto pf_wall_t0 = std::chrono::steady_clock::now();

        PleDrainGuard ple_guard;
        try {
            size_t cursor = 0;
            size_t chunk_idx = 0;
            bool slot_ple_h2d_pending[2] = {false, false};
            bool slot_tok_h2d_pending[2] = {false, false};
            bool prev_ple_consumed_pending = false;
            while (cursor < tokens.size()) {
                const int T = static_cast<int>(std::min<size_t>(pf_cap_, tokens.size() - cursor));
                const uint32_t chunk_pos = start + static_cast<uint32_t>(cursor);
                const bool is_final_chunk = (cursor + static_cast<size_t>(T) == tokens.size());
                const int slot = static_cast<int>(chunk_idx & 1u);

                // 1. Copy chunk tokens (and optional 3D IMRoPE + pool_pos0 tables) to double-buffered
                //    staging and IMMEDIATELY enqueue Embed + Layer 0 so GPU starts while CPU fetches PLE!
                if (slot_tok_h2d_pending[slot]) {
                    hip_check(hipEventSynchronize(ev_pf_tok_h2d_[slot].e), "wait prev slot tok h2d");
                }
                std::memcpy(h_pf_tokens_[slot], tokens.data() + cursor, static_cast<size_t>(T) * sizeof(uint32_t));
                hip_check(hipMemcpyAsync(pf_tokens_, h_pf_tokens_[slot],
                                         static_cast<size_t>(T) * sizeof(uint32_t),
                                         hipMemcpyHostToDevice, stream_.s), "prefill tokens H2D");
                const uint32_t* chunk_pos_thw_opt = nullptr;
                const uint32_t* chunk_pool_pos_thw_opt = nullptr;
                if (use_custom_rope) {
                    auto& pos_thw = h_pf_pos_thw_[slot];
                    auto& pool_pos_thw = h_pf_pool_pos_thw_[slot];
                    pos_thw.resize(static_cast<size_t>(T) * 3u);
                    const uint32_t b_begin = chunk_pos >> 2u;
                    const uint32_t b_end = (chunk_pos + static_cast<uint32_t>(T)) >> 2u;
                    const uint32_t n_new = b_end - b_begin;
                    pool_pos_thw.clear();
                    pool_pos_thw.reserve(static_cast<size_t>(n_new) * 3u);
                    for (int t = 0; t < T; ++t) {
                        const size_t g = cursor + static_cast<size_t>(t);
                        const uint32_t kv_idx = chunk_pos + static_cast<uint32_t>(t);
                        while (span_idx < image_spans.size() &&
                               g >= size_t(image_spans[span_idx].token_offset) + size_t(image_spans[span_idx].token_count)) {
                            ++span_idx;
                        }
                        uint32_t pt = 0u, ph = 0u, pw = 0u;
                        if (span_idx < image_spans.size() && g >= size_t(image_spans[span_idx].token_offset)) {
                            const auto& sp = image_spans[span_idx];
                            const uint32_t rel = static_cast<uint32_t>(g - size_t(sp.token_offset));
                            if (rel == 0u) active_span_base_rp = cur_rp;
                            const uint32_t nx = sp.grid_w;
                            const uint32_t ny = sp.grid_h;
                            pt = active_span_base_rp;
                            ph = active_span_base_rp + (rel / nx);
                            pw = active_span_base_rp + (rel % nx);
                            if (rel + 1u == sp.token_count) {
                                cur_rp = active_span_base_rp + std::max(nx, ny);
                            }
                        } else {
                            pt = cur_rp;
                            ph = cur_rp;
                            pw = cur_rp;
                            cur_rp += 1u;
                        }
                        pos_thw[static_cast<size_t>(t) * 3u + 0u] = pt;
                        pos_thw[static_cast<size_t>(t) * 3u + 1u] = ph;
                        pos_thw[static_cast<size_t>(t) * 3u + 2u] = pw;
                        if ((kv_idx & 3u) == 0u) {
                            cur_pool_pos0 = {pt, ph, pw};
                        }
                        if ((kv_idx & 3u) == 3u) {
                            pool_pos_thw.push_back(cur_pool_pos0[0]);
                            pool_pos_thw.push_back(cur_pool_pos0[1]);
                            pool_pos_thw.push_back(cur_pool_pos0[2]);
                        }
                    }
                    hip_check(hipMemcpyAsync(d_pf_pos_thw_, pos_thw.data(),
                                             pos_thw.size() * sizeof(uint32_t),
                                             hipMemcpyHostToDevice, stream_.s), "prefill pos_thw H2D");
                    chunk_pos_thw_opt = d_pf_pos_thw_;
                    if (n_new > 0u) {
                        hip_check(hipMemcpyAsync(d_pf_pool_pos_thw_, pool_pos_thw.data(),
                                                 pool_pos_thw.size() * sizeof(uint32_t),
                                                 hipMemcpyHostToDevice, stream_.s), "prefill pool_pos_thw H2D");
                        chunk_pool_pos_thw_opt = d_pf_pool_pos_thw_;
                    }
                }
                hip_check(hipEventRecord(ev_pf_tok_h2d_[slot].e, stream_.s), "record pf tok h2d");
                slot_tok_h2d_pending[slot] = true;

                timed_op(profile_.pf.embed_us, [&]() {
                    quant::quant_embed_lookup(w_token_embd_, pf_tokens_, pf_embed_, T, 1.0f, stream_.s);
                    for (const auto& sp : image_spans) {
                        const size_t sp_begin = sp.token_offset;
                        const size_t sp_end = size_t(sp.token_offset) + size_t(sp.token_count);
                        const size_t ch_begin = cursor;
                        const size_t ch_end = cursor + static_cast<size_t>(T);
                        if (sp_end <= ch_begin || sp_begin >= ch_end) continue;
                        const size_t lo = std::max(ch_begin, sp_begin);
                        const size_t hi = std::min(ch_end, sp_end);
                        const size_t cnt = hi - lo;
                        const size_t dst_row = lo - ch_begin;
                        const size_t src_row = lo - sp_begin;
                        float* dst_ptr = pf_embed_ + dst_row * kH;
                        const size_t bytes = cnt * kH * sizeof(float);
                        if (sp.device_embeddings != nullptr) {
                            hip_check(hipMemcpyAsync(dst_ptr, sp.device_embeddings + src_row * kH, bytes,
                                                     hipMemcpyDeviceToDevice, stream_.s),
                                      "prefill mm embed D2D");
                        } else {
                            hip_check(hipMemcpyAsync(dst_ptr, sp.host_embeddings + src_row * kH, bytes,
                                                     hipMemcpyHostToDevice, stream_.s),
                                      "prefill mm embed H2D");
                        }
                    }
                    qwen4::hc_init_from_embed(pf_embed_, pf_res_hc_, T, kHcCount, kH, stream_.s);
                });
                run_prefill_layer(0u, session, chunk_pos, T, /*attn_norm_ready=*/false, /*next_hc_norm_opt=*/nullptr,
                                  -1, chunk_pos_thw_opt, chunk_pool_pos_thw_opt);

                // 2. While GPU executes Embed + Layer 0 (and any prior chunk's L1..39), compute PLE
                //    row IDs, run 8-thread NVMe pread + parallel scatter directly into h_pf_ple_emb_[slot],
                //    and enqueue async H2D on ple_h2d_stream_.
                const auto ple_h_t0 = profile_.op_profile_enabled
                    ? std::chrono::steady_clock::now()
                    : std::chrono::steady_clock::time_point{};
                tok_i32_buf.resize(static_cast<size_t>(T));
                for (int i = 0; i < T; ++i) {
                    tok_i32_buf[i] = static_cast<int32_t>(tokens[cursor + static_cast<size_t>(i)]);
                }
                record_recent_tokens(session, tokens.subspan(cursor, static_cast<size_t>(T)));
                row_ids_buf.resize(static_cast<size_t>(T) * kPleNumHeads);
                qwen4::compute_ple_row_ids(tok_i32_buf.data(), T, ple_hist_[session], ple_cfg_, row_ids_buf.data());
                const uint64_t ple_gen = start_ple_fetch_prefill(row_ids_buf.data(), T, slot, slot_ple_h2d_pending[slot]);
                if (ple_gen != 0) {
                    ple_guard.arm(ple_pool_.get(), ple_gen);
                }
                if (elastic_prefill) {
                    const std::pair<uint32_t,uint32_t> chunk_req{session, chunk_pos + uint32_t(T)};
                    ensure_kv_pages_batch(std::span(&chunk_req, 1));
                }
                finish_ple_fetch_and_h2d_prefill(ple_gen, T, slot, prev_ple_consumed_pending);
                ple_guard.disarm();
                slot_ple_h2d_pending[slot] = true;
                if (profile_.op_profile_enabled) {
                    const auto ple_h_t1 = std::chrono::steady_clock::now();
                    profile_.pf.ple_host_us += std::chrono::duration<double, std::micro>(ple_h_t1 - ple_h_t0).count();
                }
                hip_check(hipStreamWaitEvent(stream_.s, ev_pf_ple_h2d_done_[slot].e, 0), "prefill wait ple");

                // Layer 1 PLE + Layers 1..39
                timed_op(profile_.pf.ple_gpu_us, [&]() {
                    const auto& l1 = layers_[kPleLayer];
                    const bool ple_use_fp32_bf16 = use_ple_fp32_ &&
                        (l1.ple_key.dtype == quant::GgmlType::BF16 || l1.ple_value.dtype == quant::GgmlType::BF16);
                    if (T <= 4 && act_mode_ == quant::GemvActMode::f16_fdot2 && !ple_use_fp32_bf16 &&
                        is_dense_f16_supported_dtype(l1.ple_key.dtype) &&
                        is_dense_f16_supported_dtype(l1.ple_value.dtype)) {
                        const auto sc = prefill_ple_scratch();
                        quant::quant_f32_to_f16_vec(pf_ple_emb_, pf_mixed_f16_, T, int(kH), stream_.s);
                        quant::quant_gemv_decode_f16(l1.ple_key, pf_mixed_f16_, sc.key_proj, T, stream_.s, false, 0, false);
                        quant::quant_gemv_decode_f16(l1.ple_value, pf_mixed_f16_, sc.val_proj, T, stream_.s, false, 0, false);
                        qwen4::ple_gate_and_conv_norm(sc.key_proj, sc.val_proj, pf_res_hc_,
                                                      l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                                      sc.gated, sc.normed, T, kHcCount, kH, kRmsEpsF, stream_.s);
                        qwen4::ple_dilated_conv1d_silu_add(sc.normed, sc.gated, l1.ple_conv1d_f16,
                                                           session_ple_conv(session), pf_res_hc_,
                                                           T, kHcDim, stream_.s, /*write_back_state=*/true);
                    } else {
                        const auto ple_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                            ? quant::GemvActMode::q8_1_dp4a : act_mode_;
                        qwen4::ple_forward(pf_ple_emb_, l1.ple_key, l1.ple_value,
                                           l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                           l1.ple_conv1d_f16, session_ple_conv(session), pf_res_hc_,
                                           prefill_ple_scratch(), T, kHcCount, kH, kRmsEpsF,
                                           stream_.s, quant_blas_.get(), ple_mode);
                    }
                });
                hip_check(hipEventRecord(ev_ple_consumed_.e, stream_.s), "record ple_consumed");
                prev_ple_consumed_pending = true;
                const bool df_capture_chunk = capture_for_draft && cursor + static_cast<size_t>(T) > df_tail_start;
                const size_t df_cap_off = (df_capture_chunk && df_tail_start > cursor)
                    ? (df_tail_start - cursor)
                    : 0u;
                const int df_n_cap = df_capture_chunk ? (T - static_cast<int>(df_cap_off)) : 0;

                for (uint32_t l = 1u; l < kTrunkLayers; ++l) {
                    const bool attn_norm_ready = (l > 1u);
                    const float* next_norm = (l + 1u < kTrunkLayers) ? layers_[l + 1u].hc_attn_norm : nullptr;
                    run_prefill_layer(l, session, chunk_pos, T, attn_norm_ready, next_norm,
                                      df_capture_chunk ? static_cast<int>(df_cap_off) : -1,
                                      chunk_pos_thw_opt, chunk_pool_pos_thw_opt);
                }
                if (df_capture_chunk && df_n_cap > 0) {
                    dflash2_->inject_target_hidden(
                        static_cast<int>(session),
                        dv_pf_aux_,
                        df_n_cap,
                        static_cast<int>(chunk_pos + static_cast<uint32_t>(df_cap_off)),
                        stream_.s);
                }

                // Output HC + LM Head (unified single-row path guarantees prefill() == prefill_with_logits() bit-exactness)
                // In f16_fdot2 mode (P1b), run f16_fdot2 output_hc + lm_head while keeping prefill trunk tiled4 WMMA untouched.
                auto run_output_hc_and_lm_head_row = [&](const float* res_hc_row) {
                    const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
                    const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
                    if (use_f16) {
                        uint32_t* hc_bar = use_hc_1launch_ ? d_hc_grid_bar_ : nullptr;
                        qwen4::hc_combine_norm_mix_decode_f16(
                            const_cast<float*>(res_hc_row), nullptr, nullptr, nullptr,
                            w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                            d_mixed_, nullptr, decode_hc_scratch(), hc_bar, 1, kHcCount, kH, kHcLowRank,
                            kRmsEpsF, stream_.s, d_mixed_f16_, use_mall_nt_, d_hc_xn_f16_);
                        decode_lm_head(d_mixed_, nullptr, d_logits_, 1, d_mixed_f16_);
                    } else {
                        qwen4::hc_mix_forward(res_hc_row, w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                                              d_mixed_, nullptr, decode_hc_scratch(), 1, kHcCount, kH, kHcLowRank,
                                              kRmsEpsF, stream_.s, nullptr, act_mode_,
                                              use_q8 ? d_mixed_q8_ : nullptr);
                        decode_lm_head(d_mixed_, use_q8 ? d_mixed_q8_ : nullptr, d_logits_, 1);
                    }
                };
                if (sink != nullptr) {
                    for (int t = 0; t < T; ++t) {
                        timed_op(profile_.pf.lm_head_us, [&]() {
                            run_output_hc_and_lm_head_row(pf_res_hc_ + static_cast<size_t>(t) * kHcDim);
                        });
                        hip_check(hipMemcpyAsync(sink_row.data(), d_logits_, size_t(kVocab) * sizeof(float),
                                                 hipMemcpyDeviceToHost, stream_.s), "prefill sink D2H");
                        hip_check(hipStreamSynchronize(stream_.s), "prefill sink sync");
                        (*sink)(sink_row);
                    }
                } else if (is_final_chunk) {
                    // Only compute output_hc_mix + LM head for the final token row!
                    const float* last_res_hc = pf_res_hc_ + static_cast<size_t>(T - 1) * kHcDim;
                    timed_op(profile_.pf.lm_head_us, [&]() {
                        run_output_hc_and_lm_head_row(last_res_hc);
                    });
                }

                cursor += static_cast<size_t>(T);
                ++chunk_idx;
            }

            if (!raw_logits.empty()) {
                hip_check(hipMemcpyAsync(raw_logits.data(), d_logits_, raw_logits.size_bytes(),
                                         hipMemcpyDeviceToHost, stream_.s), "prefill raw_logits D2H");
            }

            const uint32_t new_pos = start + static_cast<uint32_t>(tokens.size());
            const bool greedy = session_sampling_[session].is_greedy();
            const auto& sopt = session_sampling_[session];
            const bool any_pen = (!greedy || sopt.has_penalties())
                                     ? prepare_sampling_rows(std::span<const uint32_t>(&session, 1))
                                     : false;
            launch_sampling(1, any_pen, greedy, nullptr, new_pos - 1u);
            h_next_[0] = -1;
            hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "prefill next D2H");
            hip_check(hipStreamSynchronize(stream_.s), "prefill final sync");

            if (profile_.op_profile_enabled) {
                const auto pf_wall_t1 = std::chrono::steady_clock::now();
                flush_op_timings();
                profile_.pf.wall_us = std::chrono::duration<double, std::micro>(pf_wall_t1 - pf_wall_t0).count();
                const auto& pf = profile_.pf;
                const double gpu_tracked = pf.hc_us + pf.gdn_lin_us + pf.gdn_rec_us +
                                           pf.qsa_lin_us + pf.qsa_attn_us + pf.router_bucket_us +
                                           pf.moe_prefill_us + pf.shexp_us + pf.ple_gpu_us +
                                           pf.embed_us + pf.lm_head_us;
                const double sync_host = std::max(0.0, pf.wall_us - gpu_tracked);
                const double tok_s = (pf.wall_us > 0.0) ? (static_cast<double>(tokens.size()) * 1e6 / pf.wall_us) : 0.0;
                const double gpu_tok_s = (gpu_tracked > 0.0) ? (static_cast<double>(tokens.size()) * 1e6 / gpu_tracked) : 0.0;
                std::fprintf(
                    stderr,
                    "[Qwen4-Prefill-Profile] P=%zu chunk=%u fast=%d gdn_fast=%d moe_f16=%d scatter=%d wall=%.2f ms (%.1f tok/s) gpu_sum=%.2f ms (%.1f tok/s)\n"
                    "  HC=%.2f  GDN_lin=%.2f  GDN_rec=%.2f  QSA_lin=%.2f  QSA_attn=%.2f  Router+Bkt=%.2f  MoE_pf=%.2f  SharedExp=%.2f  PLE=%.2f  Embed=%.2f  LMHead=%.2f  Sync/Host=%.2f ms (PLE_host=%.2f ms)\n",
                    tokens.size(), pf_cap_,
                    (quant_blas_ && quant_blas_->skip_lo()) ? 1 : 0,
                    gdn_fast_wmma_ ? 1 : 0,
                    use_moe_pf_f16_ ? 1 : 0,
                    moe_prefill_scatter_ ? 1 : 0,
                    pf.wall_us / 1000.0, tok_s, gpu_tracked / 1000.0, gpu_tok_s,
                    pf.hc_us / 1000.0, pf.gdn_lin_us / 1000.0, pf.gdn_rec_us / 1000.0,
                    pf.qsa_lin_us / 1000.0, pf.qsa_attn_us / 1000.0,
                    pf.router_bucket_us / 1000.0, pf.moe_prefill_us / 1000.0,
                    pf.shexp_us / 1000.0, pf.ple_gpu_us / 1000.0,
                    pf.embed_us / 1000.0, pf.lm_head_us / 1000.0,
                    sync_host / 1000.0, pf.ple_host_us / 1000.0);
            }

            const int32_t chosen = h_next_[0];
            if (chosen < 0 || chosen >= int32_t(kVocab)) {
                throw std::runtime_error("nonfinite Qwen4-35B prefill logits");
            }
            positions_[session] = new_pos;
            if (use_custom_rope) {
                rope_pos_[session] = cur_rp;
                pending_pool_pos0_[session] = cur_pool_pos0;
            } else {
                sync_1d_rope_to_position(session);
            }
            if (!image_spans.empty()) {
                dflash2_native_only_[session] = true;
            }
            valid_logits_ = true;
            batch_rows_ = 1u;
            finish_prefill_expert_cache();
            return static_cast<uint32_t>(chosen);
        } catch (...) {
            discard_op_timings();
            positions_[session] = saved_pos;
            rope_pos_[session] = saved_rope_pos;
            pending_pool_pos0_[session] = saved_pool_pos0;
            dflash2_native_only_[session] = saved_df_native;
            ple_hist_[session] = saved_hist;
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            throw;
        }
    }

    // ========================================================================
    // DFlash 2 Speculative Decode (Flexible-K & Multi-Batch B=1..4 Verify + Overlapped Commit)
    // ========================================================================

    struct PendingDFlash2Draft {
        bool valid = false;
        uint32_t anchor_token = 0;
        uint32_t pos0 = 0;
        int block_size = static_cast<int>(kDFlash2BlockSize);
        bool greedy = true;
        float temperature = 0.0f;
        void clear() noexcept { valid = false; }
    };

    struct PendingDFlash2BatchDraft {
        bool valid = false;
        int n_sessions = 0;
        int block_size = 0;
        int selector_nodes = 0;
        std::array<uint32_t, kMaxSessions> sess_ids{};
        std::array<uint32_t, kMaxSessions> anchor_tokens{};
        std::array<uint32_t, kMaxSessions> pos0{};
        std::array<bool, kMaxSessions> greedy{};
        std::array<float, kMaxSessions> temperature{};
        void clear() noexcept { valid = false; n_sessions = 0; selector_nodes = 0; block_size = 0; }
    };

    static constexpr bool is_moe_down_gather_dtype(quant::GgmlType t) noexcept {
        switch (t) {
            case quant::GgmlType::IQ3_XXS:
            case quant::GgmlType::IQ3_S:
            case quant::GgmlType::IQ4_XS:
            case quant::GgmlType::IQ4_NL:
            case quant::GgmlType::Q4_K:
            case quant::GgmlType::Q5_K:
            case quant::GgmlType::Q6_K:
            case quant::GgmlType::Q8_0:
                return true;
            default:
                return false;
        }
    }

    static int resolve_dflash2_k_mode() noexcept {
        // 0 = auto adaptive K (default; bandwidth-optimal per batch size S); positive value = fixed K in 2..8.
        if (const char* v = std::getenv("G4_DFLASH2_K"); v && *v) {
            if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return 0;
            const long parsed = std::strtol(v, nullptr, 10);
            if (parsed >= 2 && parsed <= static_cast<long>(kDFlash2BlockSize)) {
                return static_cast<int>(parsed);
            }
        }
        return 0; // auto adaptive K: B=1 in {4,6,8}, B=2 in {4,6}, B=4 in {3,4}
    }

    int choose_dflash2_block_size(uint32_t session, uint32_t max_allowed_k) const noexcept {
        const int cap = static_cast<int>(std::min<uint32_t>(max_allowed_k, kDFlash2BlockSize));
        if (cap < 2) return cap;
        if (dflash2_k_mode_ > 0) {
            return std::min(dflash2_k_mode_, cap);
        }
        // Thresholds are strictly below each smaller K so EMA can step up smoothly without hysteresis deadlock.
        const float ema = (session < dflash2_ema_accept_.size()) ? dflash2_ema_accept_[session] : 3.0f;
        int want = 8;
        if (ema < 2.55f)      want = 4;
        else if (ema < 3.65f) want = 6;
        return std::min(want, cap);
    }

    int choose_dflash2_batch_block_size(const uint32_t* sess_ids, int S, uint32_t max_allowed_k) const noexcept {
        const int cap = static_cast<int>(std::min<uint32_t>(max_allowed_k, kDFlash2BlockSize));
        if (cap < 2) return cap;
        if (dflash2_k_mode_ > 0) {
            return std::min(dflash2_k_mode_, cap);
        }
        float sum_ema = 0.0f;
        for (int s = 0; s < S; ++s) {
            const uint32_t sid = sess_ids[s];
            sum_ema += (sid < dflash2_ema_accept_.size()) ? dflash2_ema_accept_[sid] : 3.0f;
        }
        const float mean_ema = (S > 0) ? (sum_ema / static_cast<float>(S)) : 3.0f;
        int want = 4;
        if (S <= 2) {
            want = (mean_ema < 2.45f) ? 4 : 6;
        } else {
            want = (mean_ema < 2.05f) ? 3 : 4;
        }
        return std::min(want, cap);
    }

    void attach_dflash2_impl(const GgufReader& r) {
        const auto cfg = read_dflash2_verify_config(options_);
        const auto df_insp = inspect_dflash2(r);
        const DFlash2VerifyArenaLayout L = compute_dflash2_verify_arena_layout(options_, cfg, act_mode_);
        const uint64_t df_kv_bytes = times64(uint64_t(options_.sessions), df_insp.kv_bytes_per_session);
        const uint64_t max_draft_rows = std::min<uint64_t>(
            kDFlash2MaxBatchTokens, times64(uint64_t(options_.sessions), uint64_t(kDFlash2DraftTokens)));
        const uint64_t df_extra_logits = (max_draft_rows > uint64_t(kDFlash2DraftTokens))
            ? times64(times64(max_draft_rows, uint64_t(df_insp.vocab_size)), sizeof(float))
            : 0ull;
        const uint64_t df_blas_bytes = quant_blas_ ? 0ull : uint64_t(quant::QuantBlas::workspace_bytes);
        const uint64_t df_weight_bytes = std::max(df_insp.total_weight_bytes, df_insp.weight_arena_bytes);
        const uint64_t df_steady_scratch = plus64(
            plus64(plus64(df_kv_bytes, df_insp.scratch_bytes), plus64(df_extra_logits, df_blas_bytes)),
            L.total_bytes);
        const uint64_t df_peak_scratch = std::max(df_steady_scratch, df_insp.upload_repack_bytes);
        const uint64_t df_required = plus64(df_weight_bytes, df_peak_scratch);
        size_t free_bytes = 0, total_bytes = 0;
        hip_check(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo (dflash2)");
        uint64_t effective_avail = static_cast<uint64_t>(free_bytes);
        bool budget_limited = false;
        if (options_.vram_budget_bytes > 0ull) {
            // Enforce explicit vram_budget_bytes for both ctor-time and post-init attach_mtp().
            // On re-attachment, the new draft engine and verify arena are allocated before the
            // previous ones are released, so both live MTP footprints overlap at peak.
            const uint64_t live_mtp_bytes = dflash2_
                ? plus64(inspection_.mtp_weight_bytes, inspection_.mtp_scratch_bytes)
                : 0ull;
            const uint64_t committed_bytes = plus64(inspection_.total_bytes(), live_mtp_bytes);
            const uint64_t budget_rem = (options_.vram_budget_bytes > committed_bytes)
                ? (options_.vram_budget_bytes - committed_bytes) : 0ull;
            if (budget_rem < effective_avail) {
                effective_avail = budget_rem;
                budget_limited = true;
            }
        }
        if (df_required > effective_avail) {
            throw std::runtime_error(
                "insufficient device memory for DFlash 2 attachment (need " +
                std::to_string((df_required + (1ull << 20) - 1ull) >> 20) + " MiB, " +
                (budget_limited ? "budget_remaining " : "free ") +
                std::to_string(effective_avail >> 20) + " MiB, gpu_free " +
                std::to_string(static_cast<uint64_t>(free_bytes) >> 20) + " MiB" +
                (budget_limited
                    ? "; set dflash2_model_path at Model construction so auto-offload can reserve room"
                    : "") +
                ")");
        }
        DFlash2Options df_opts{};
        df_opts.max_sessions = static_cast<int>(options_.sessions);
        df_opts.shared_blas = quant_blas_.get();
        auto df = std::make_unique<DFlash2Engine>(r, df_opts);

        const bool need_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool need_q8 = !need_f16;
        DevBuffer arena(L.total_bytes);
        auto* base = static_cast<uint8_t*>(arena.p);
        auto ptr_at = [&](uint64_t o) -> void* { return base + o; };

        dv_max_sessions_      = L.max_sessions;
        dv_max_verify_tokens_ = L.max_verify_tokens;
        dv_max_draft_tokens_  = L.max_draft_tokens;
        dv_qsa_ws_bytes_      = L.qsa_ws_bytes;
        dv_sample_ws_bytes_   = L.sample_ws_bytes;
        dv_pf_aux_cap_        = L.pf_aux_cap;
        dv_tokens_            = static_cast<uint32_t*>(ptr_at(L.o_tokens));
        dv_pos0_              = static_cast<uint32_t*>(ptr_at(L.o_pos0));
        dv_sess_ids_          = static_cast<uint32_t*>(ptr_at(L.o_sess_ids));
        dv_n_accept_          = static_cast<int32_t*>(ptr_at(L.o_n_accept));
        dv_next_              = static_cast<int32_t*>(ptr_at(L.o_next));
        dv_draft_tokens_      = static_cast<int32_t*>(ptr_at(L.o_draft_tokens));
        dv_draft_probs_       = static_cast<float*>(ptr_at(L.o_draft_probs));
        dv_draft_lm_q8_       = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_draft_lm_q8)) : nullptr;
        dv_draft_lm_f16_      = need_f16 ? static_cast<__half*>(ptr_at(L.o_draft_lm_f16)) : nullptr;
        dv_draft_topk_ws_     = ptr_at(L.o_draft_topk_ws);
        dv_embed_             = static_cast<float*>(ptr_at(L.o_embed));
        dv_res_hc_            = static_cast<float*>(ptr_at(L.o_res_hc));
        dv_hc_xn_             = static_cast<float*>(ptr_at(L.o_hc_xn));
        dv_hc_xn_q8_          = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_hc_xn_q8)) : nullptr;
        dv_hc_xn_f16_         = need_f16 ? static_cast<__half*>(ptr_at(L.o_hc_xn_f16)) : nullptr;
        dv_hc_inv_rms_        = static_cast<float*>(ptr_at(L.o_hc_inv_rms));
        dv_hc_lo_inject_      = static_cast<float*>(ptr_at(L.o_hc_lo_inject));
        dv_hc_lo_silu_        = static_cast<float*>(ptr_at(L.o_hc_lo_silu));
        dv_hc_gate_           = static_cast<float*>(ptr_at(L.o_hc_gate));
        dv_hc_inject_         = static_cast<float*>(ptr_at(L.o_hc_inject));
        dv_hc_grid_bar_       = static_cast<uint32_t*>(ptr_at(L.o_hc_grid_bar));
        dv_mixed_             = static_cast<float*>(ptr_at(L.o_mixed));
        dv_mixed_q8_          = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_mixed_q8)) : nullptr;
        dv_mixed_f16_         = need_f16 ? static_cast<__half*>(ptr_at(L.o_mixed_f16)) : nullptr;
        dv_block_out_         = static_cast<float*>(ptr_at(L.o_block_out));
        dv_ple_emb_           = static_cast<float*>(ptr_at(L.o_ple_emb));
        dv_ple_key_           = static_cast<float*>(ptr_at(L.o_ple_key));
        dv_ple_val_           = static_cast<float*>(ptr_at(L.o_ple_val));
        dv_ple_gated_         = static_cast<float*>(ptr_at(L.o_ple_gated));
        dv_ple_normed_        = static_cast<float*>(ptr_at(L.o_ple_normed));
        dv_qkvz_              = static_cast<float*>(ptr_at(L.o_qkvz));
        dv_ba_                = static_cast<float*>(ptr_at(L.o_ba));
        dv_gdn_q_             = static_cast<float*>(ptr_at(L.o_gdn_q));
        dv_gdn_o_             = static_cast<float*>(ptr_at(L.o_gdn_o));
        dv_gdn_out_           = static_cast<float*>(ptr_at(L.o_gdn_out));
        dv_gdn_out_q8_        = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_gdn_out_q8)) : nullptr;
        dv_gdn_out_f16_       = need_f16 ? static_cast<__half*>(ptr_at(L.o_gdn_out_f16)) : nullptr;
        dv_gdn_stash_         = static_cast<float*>(ptr_at(L.o_gdn_stash));
        dv_qsa_k_             = static_cast<float*>(ptr_at(L.o_qsa_k));
        dv_qsa_v_             = static_cast<float*>(ptr_at(L.o_qsa_v));
        dv_qsa_q_             = static_cast<float*>(ptr_at(L.o_qsa_q));
        dv_qsa_gate_          = static_cast<float*>(ptr_at(L.o_qsa_gate));
        dv_qsa_idx_q_raw_     = static_cast<float*>(ptr_at(L.o_qsa_idx_q_raw));
        dv_qsa_idx_k_raw_     = static_cast<float*>(ptr_at(L.o_qsa_idx_k_raw));
        dv_qsa_idx_q_         = static_cast<float*>(ptr_at(L.o_qsa_idx_q));
        dv_qsa_attn_out_      = static_cast<float*>(ptr_at(L.o_qsa_attn_out));
        dv_attn_out_q8_       = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_attn_out_q8)) : nullptr;
        dv_attn_out_f16_      = need_f16 ? static_cast<__half*>(ptr_at(L.o_attn_out_f16)) : nullptr;
        dv_qsa_tail_prev_     = static_cast<float*>(ptr_at(L.o_qsa_tail_prev));
        dv_qsa_idx_k_verify_  = static_cast<float*>(ptr_at(L.o_qsa_idx_k_verify));
        dv_qsa_ws_            = ptr_at(L.o_qsa_ws);
        dv_router_logits_     = static_cast<float*>(ptr_at(L.o_router_logits));
        dv_router_done_cnt_   = static_cast<uint32_t*>(ptr_at(L.o_router_done_cnt));
        dv_rtr_shexp_bar_     = static_cast<uint32_t*>(ptr_at(L.o_rtr_shexp_bar));
        dv_top_ids_           = static_cast<int32_t*>(ptr_at(L.o_top_ids));
        dv_top_weights_       = static_cast<float*>(ptr_at(L.o_top_weights));
        dv_expert_offsets_    = static_cast<int32_t*>(ptr_at(L.o_expert_offsets));
        dv_sorted_tok_        = static_cast<int32_t*>(ptr_at(L.o_sorted_tok));
        dv_sorted_weights_    = static_cast<float*>(ptr_at(L.o_sorted_weights));
        dv_slot_to_sorted_    = static_cast<int32_t*>(ptr_at(L.o_slot_to_sorted));
        dv_active_experts_    = static_cast<int32_t*>(ptr_at(L.o_active_experts));
        dv_num_active_        = static_cast<int32_t*>(ptr_at(L.o_num_active));
        dv_moe_inter_f32_     = static_cast<float*>(ptr_at(L.o_moe_inter_f32));
        dv_moe_inter_q8_      = need_q8 ? static_cast<quant::BlockQ8_1*>(ptr_at(L.o_moe_inter_q8)) : nullptr;
        dv_moe_inter_f16_     = need_f16 ? static_cast<__half*>(ptr_at(L.o_moe_inter_f16)) : nullptr;
        dv_moe_down_out_      = static_cast<float*>(ptr_at(L.o_moe_down_out));
        dv_shexp_gate_scalar_ = static_cast<float*>(ptr_at(L.o_shexp_gate_scalar));
        dv_shexp_hidden_      = static_cast<float*>(ptr_at(L.o_shexp_hidden));
        dv_shexp_hidden_f16_  = need_f16 ? static_cast<__half*>(ptr_at(L.o_shexp_hidden_f16)) : nullptr;
        dv_shexp_down_out_    = static_cast<float*>(ptr_at(L.o_shexp_down_out));
        dv_aux_hidden_        = static_cast<float*>(ptr_at(L.o_aux_hidden));
        dv_aux_compact_       = static_cast<float*>(ptr_at(L.o_aux_compact));
        dv_logits_            = static_cast<float*>(ptr_at(L.o_logits));
        dv_sample_ws_         = ptr_at(L.o_sample_ws);
        dv_pf_aux_            = static_cast<float*>(ptr_at(L.o_pf_aux));

        const uint64_t S = L.max_sessions;
        const uint64_t V = L.max_verify_tokens;
        const uint64_t D = L.max_draft_tokens;
        constexpr uint64_t Ktop = kDFlash2SelectorTopK;
        uint64_t hoff = 0;
        auto halloc = [&](uint64_t n) -> uint64_t {
            const uint64_t cur = hoff;
            hoff = plus64(hoff, aligned256(n));
            return cur;
        };
        const uint64_t ho_tok    = halloc(V * sizeof(uint32_t));
        const uint64_t ho_pos0   = halloc(S * sizeof(uint32_t));
        const uint64_t ho_sids   = halloc(S * sizeof(uint32_t));
        const uint64_t ho_nacc   = halloc(S * sizeof(int32_t));
        const uint64_t ho_next   = halloc(V * sizeof(int32_t));
        const uint64_t ho_draft  = halloc(D * sizeof(int32_t));
        const uint64_t ho_cands  = halloc(D * Ktop * sizeof(int32_t));
        const uint64_t ho_probs  = halloc(D * Ktop * sizeof(float));
        const uint64_t ho_ple    = halloc(V * kH * sizeof(float));
        const uint64_t ho_proposals = cfg.uses_dynamic_selector() ? halloc(S * sizeof(DFlash2Proposal)) : 0;
        const uint64_t ho_accept_nodes = cfg.uses_dynamic_selector() ? halloc(S * kDFlash2BlockSize * sizeof(int32_t)) : 0;
        const uint64_t ho_tree_meta = cfg.tree ? halloc(sizeof(DFlash2VerifyTreeMetadata)) : 0;
        PinnedBuffer pinned(hoff);
        auto* hbase = static_cast<uint8_t*>(pinned.p);
        hv_tokens_       = reinterpret_cast<uint32_t*>(hbase + ho_tok);
        hv_pos0_         = reinterpret_cast<uint32_t*>(hbase + ho_pos0);
        hv_sess_ids_     = reinterpret_cast<uint32_t*>(hbase + ho_sids);
        hv_n_accept_     = reinterpret_cast<int32_t*>(hbase + ho_nacc);
        hv_next_         = reinterpret_cast<int32_t*>(hbase + ho_next);
        hv_draft_tokens_ = reinterpret_cast<int32_t*>(hbase + ho_draft);
        hv_cand_ids_     = reinterpret_cast<int32_t*>(hbase + ho_cands);
        hv_draft_probs_  = reinterpret_cast<float*>(hbase + ho_probs);
        hv_ple_emb_      = reinterpret_cast<float*>(hbase + ho_ple);

        if (cfg.uses_dynamic_selector()) {
            dv_proposals_ = static_cast<DFlash2Proposal*>(ptr_at(L.o_proposals));
            dv_accept_nodes_ = static_cast<int32_t*>(ptr_at(L.o_accept_nodes));
            hv_proposals_ = reinterpret_cast<DFlash2Proposal*>(hbase + ho_proposals);
            hv_accept_nodes_ = reinterpret_cast<int32_t*>(hbase + ho_accept_nodes);
        }
        if (cfg.tree) {
            dv_tree_meta_ = static_cast<DFlash2VerifyTreeMetadata*>(ptr_at(L.o_tree_meta));
            hv_tree_meta_ = reinterpret_cast<DFlash2VerifyTreeMetadata*>(hbase + ho_tree_meta);
            dv_tree_k_ = static_cast<uint8_t*>(ptr_at(L.o_tree_k));
            dv_tree_v_ = static_cast<uint8_t*>(ptr_at(L.o_tree_v));
            dv_tree_idx_k_ = static_cast<float*>(ptr_at(L.o_tree_idx_k));
            dv_tree_branch_ = static_cast<float*>(ptr_at(L.o_tree_branch));
            dv_tree_k_stride_ = L.tree_k_layer_bytes;
            dv_tree_v_stride_ = L.tree_v_layer_bytes;
            dv_tree_idx_k_stride_ = L.tree_idx_k_layer_bytes / sizeof(float);
        }

        if (!ev_commit_done_.e)      ev_commit_done_.create(hipEventDisableTiming);
        if (!ev_verify_done_.e)      ev_verify_done_.create(hipEventDisableTiming);
        if (!ev_draft_done_.e)       ev_draft_done_.create(hipEventDisableTiming);
        if (!ev_df_verify_start_.e)  ev_df_verify_start_.create(hipEventDefault);
        if (!ev_df_verify_end_.e)    ev_df_verify_end_.create(hipEventDefault);
        if (!ev_df_draft_start_.e)   ev_df_draft_start_.create(hipEventDefault);
        if (!ev_df_draft_end_.e)     ev_df_draft_end_.create(hipEventDefault);
        if (!ev_df_l0_done_.e)       ev_df_l0_done_.create(hipEventDefault);
        if (!ev_df_l1_start_.e)      ev_df_l1_start_.create(hipEventDefault);

        hip_check(hipMemsetAsync(dv_router_done_cnt_, 0, size_t(L.max_verify_tokens) * sizeof(uint32_t), stream_.s),
                  "zero dv_router_done_cnt");
        hip_check(hipMemsetAsync(dv_hc_grid_bar_, 0, 4u * sizeof(uint32_t), stream_.s), "zero dv_hc_grid_bar");
        hip_check(hipMemsetAsync(dv_rtr_shexp_bar_, 0, 4u * sizeof(uint32_t), stream_.s), "zero dv_rtr_shexp_bar");
        hip_check(hipStreamSynchronize(stream_.s), "dflash2 init sync");

        dflash2_verify_arena_ = std::move(arena);
        dflash2_pinned_ = std::move(pinned);
        dflash2_ = std::move(df);
        dflash2_verify_cfg_ = cfg;
        pending_draft_.assign(options_.sessions, PendingDFlash2Draft{});
        pending_batch_draft_.clear();
        dflash2_ema_accept_.assign(options_.sessions, 3.0f);
        dflash2_k_mode_ = resolve_dflash2_k_mode();
        dflash2_commit_pending_ = false;
        dflash2_draft_pending_ = false;
        dflash2_draft_ev_armed_ = false;
        dflash2_rounds_ = 0;
        dflash2_drafted_ = 0;
        dflash2_accepted_ = 0;
        dflash2_emitted_ = 0;
        dflash2_sum_verify_ms_ = 0.0;
        dflash2_sum_draft_ms_ = 0.0;
        dflash2_sum_round_ms_ = 0.0;
        dflash2_sum_ple_fetch_ms_ = 0.0;
        dflash2_sum_ple_stall_ms_ = 0.0;

        inspection_.mtp_weight_bytes = df_weight_bytes;
        inspection_.mtp_scratch_bytes = df_steady_scratch;
        invalidate_graphs();
    }

    void wait_for_dflash2_draft() {
        if (!dflash2_draft_pending_) return;
        hip_check(hipEventSynchronize(ev_draft_done_.e), "wait for dflash2 draft");
        if (dflash2_draft_ev_armed_ && dflash2_profile_enabled_) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, ev_df_draft_start_.e, ev_df_draft_end_.e) == hipSuccess) {
                dflash2_sum_draft_ms_ += static_cast<double>(ms);
            }
        }
        dflash2_draft_ev_armed_ = false;
        dflash2_draft_pending_ = false;
    }

    void flush_dflash2_async() {
        if (!dflash2_) return;
        pending_batch_draft_.clear();
        if (dflash2_commit_pending_) {
            hip_check(hipEventSynchronize(ev_commit_done_.e), "flush dflash2 commit");
            dflash2_commit_pending_ = false;
        }
        wait_for_dflash2_draft();
    }

    qwen4::HcMixScratch verify_hc_scratch() const noexcept {
        return qwen4::HcMixScratch{dv_hc_xn_, dv_hc_xn_q8_, dv_hc_lo_inject_, dv_hc_lo_silu_, dv_hc_gate_, dv_hc_xn_f16_};
    }

    qwen4::PleForwardScratch verify_ple_scratch() const noexcept {
        return qwen4::PleForwardScratch{dv_ple_key_, dv_ple_val_, dv_ple_gated_, dv_ple_normed_};
    }

    void decode_lm_head_verify(const float* x_f32, const quant::BlockQ8_1* x_q8, float* logits_out, int B,
                               const __half* x_f16 = nullptr) const {
        if (act_mode_ == quant::GemvActMode::f16_fdot2) {
            const __half* f16_ptr = x_f16;
            if (f16_ptr == nullptr) {
                quant::quant_f32_to_f16_vec(x_f32, dv_mixed_f16_, B, int(kH), stream_.s);
                f16_ptr = dv_mixed_f16_;
            }
            if (is_dense_f16_supported_dtype(w_output_.dtype)) {
                quant::quant_gemv_decode_f16(
                    w_output_, f16_ptr, logits_out, B, stream_.s, false, 0, false);
            } else {
                quant::quant_gemv_decode(
                    w_output_, x_f32, logits_out, B, stream_.s, false, quant::GemvActMode::fp32_ref);
            }
        } else if (w_output_is_soa_ && w_output_.dtype == quant::GgmlType::Q6_K) {
            const quant::BlockQ8_1* q8_ptr = x_q8;
            if (q8_ptr == nullptr) {
                quant::quant_q8_1_vec(x_f32, dv_mixed_q8_, B, int(kH), stream_.s);
                q8_ptr = dv_mixed_q8_;
            }
            quant::quant_gemv_decode_q6_K_soa_q8_1(
                w_output_, q8_ptr, logits_out, B, stream_.s, false, 0, false);
        } else {
            decode_linear_maybe_q8(w_output_, x_f32, x_q8, logits_out, B, false);
        }
        apply_output_lora(x_f32, logits_out, B, stream_.s);
    }

    uint64_t start_ple_fetch_verify(const int32_t* row_ids, int B, float* h_ple_out) {
        const size_t total = static_cast<size_t>(B) * kPleNumHeads;
        pf_ple_sorted_u64_.resize(total);
        for (size_t i = 0; i < total; ++i) {
            pf_ple_sorted_u64_[i] =
                (static_cast<uint64_t>(static_cast<uint32_t>(row_ids[i])) << 32u) |
                static_cast<uint64_t>(static_cast<uint32_t>(i));
        }
        std::sort(pf_ple_sorted_u64_.begin(), pf_ple_sorted_u64_.end());

        pf_ple_unique_ids_.clear();
        pf_ple_unique_group_off_.clear();
        for (size_t i = 0; i < total; ) {
            const int32_t rid = static_cast<int32_t>(pf_ple_sorted_u64_[i] >> 32u);
            pf_ple_unique_ids_.push_back(rid);
            pf_ple_unique_group_off_.push_back(static_cast<uint32_t>(i));
            while (i < total && static_cast<int32_t>(pf_ple_sorted_u64_[i] >> 32u) == rid) ++i;
        }
        pf_ple_unique_group_off_.push_back(static_cast<uint32_t>(total));

        const size_t U = pf_ple_unique_ids_.size();
        ple_miss_jobs_.clear();
        if (ple_cache_.enabled()) {
            uint8_t raw[qwen4::kPleMaxReadBytes];
            float tmp[qwen4::kPleHeadDim];
            for (size_t u = 0; u < U; ++u) {
                const int32_t rid = pf_ple_unique_ids_[u];
                if (ple_cache_.lookup(ple_cache_key(rid), raw)) {
                    qwen4::dequant_ple_row_f32(ple_dtype_, raw, rid, tmp);
                    const uint32_t begin = pf_ple_unique_group_off_[u];
                    const uint32_t end = pf_ple_unique_group_off_[u + 1u];
                    for (uint32_t idx = begin; idx < end; ++idx) {
                        const uint32_t flat_slot = static_cast<uint32_t>(pf_ple_sorted_u64_[idx] & 0xFFFFFFFFull);
                        std::memcpy(h_ple_out + static_cast<size_t>(flat_slot) * qwen4::kPleHeadDim,
                                    tmp, qwen4::kPleHeadDim * sizeof(float));
                    }
                } else {
                    ple_miss_jobs_.push_back(AsyncPlePool::MissJob{rid, static_cast<int32_t>(u)});
                }
            }
        } else {
            ple_miss_jobs_.reserve(U);
            for (size_t u = 0; u < U; ++u) {
                ple_miss_jobs_.push_back(AsyncPlePool::MissJob{pf_ple_unique_ids_[u], static_cast<int32_t>(u)});
            }
        }
        if (ple_miss_jobs_.empty()) return 0;
        ple_miss_raw_.resize(ple_miss_jobs_.size() * ple_read_bytes_);
        AsyncPlePool::JobDesc desc{};
        desc.jobs = ple_miss_jobs_.data();
        desc.n_jobs = ple_miss_jobs_.size();
        desc.raw_out = ple_miss_raw_.data();
        desc.scatter_sorted_u64 = pf_ple_sorted_u64_.data();
        desc.scatter_group_off = pf_ple_unique_group_off_.data();
        desc.scatter_f32_dst = h_ple_out;
        return ple_pool_->submit_async(desc);
    }

    void finish_ple_fetch_and_h2d_verify(uint64_t ple_gen, int B, const float* h_ple_out, float* d_ple_out) {
        if (ple_gen != 0) {
            ple_pool_->wait_done(ple_gen);
            if (ple_cache_.enabled() && !ple_miss_jobs_.empty()) {
                for (size_t i = 0; i < ple_miss_jobs_.size(); ++i) {
                    ple_cache_.insert(ple_cache_key(ple_miss_jobs_[i].row_id),
                                      ple_miss_raw_.data() + i * ple_read_bytes_);
                }
            }
        }
        hip_check(hipMemcpyAsync(d_ple_out, h_ple_out, size_t(B) * kH * sizeof(float),
                                 hipMemcpyHostToDevice, ple_h2d_stream_.s), "PLE verify H2D");
        hip_check(hipEventRecord(ev_ple_h2d_done_.e, ple_h2d_stream_.s), "record verify ple_h2d_done");
    }

    void emit_verify_qsa_tree(const LayerWeightsQwen4& lw, uint32_t fa, const uint32_t* sess_ids,
                              int S, int N, bool want_attn_q8, bool want_attn_f16) {
        auto* tree_k = dv_tree_k_ + fa * dv_tree_k_stride_;
        auto* tree_v = dv_tree_v_ + fa * dv_tree_v_stride_;
        auto* tree_idx_k = dv_tree_idx_k_ + fa * dv_tree_idx_k_stride_;
        qwen4::qsa_qkv_prep_verify_tree_device(
            dv_qkvz_, dv_qsa_k_, dv_qsa_v_, lw.attn_q_norm, lw.attn_k_norm,
            dv_qsa_q_, dv_qsa_gate_, tree_k, tree_v, kv_k_fmt_, kv_v_fmt_, options_.kv_transform,
            dv_qsa_idx_q_raw_, dv_qsa_idx_k_raw_, lw.indexer_q_norm,
            dv_qsa_idx_q_, tree_idx_k, dv_pos0_, dv_tree_meta_->depth, S, N, stream_.s);

        const int groups = paged_kv_ ? 1 : S;
        for (int group = 0; group < groups; ++group) {
            const uint32_t sid = paged_kv_ ? 0u : sess_ids[group];
            const size_t row = static_cast<size_t>(group * N);
            qwen4::qsa_verify_select_and_attn_tree_device(
                dv_qsa_q_ + row * (kQH * kHeadDim), dv_qsa_gate_ + row * (kQH * kHeadDim),
                dv_qsa_idx_q_ + row * (kIdxHeadCount * kIdxKeyDim),
                make_kv_view(sid, fa), make_idx_view(sid, fa), session_state_stride_ / sizeof(float),
                tree_k + row * kv_token_bytes(kv_k_fmt_, kKvH, kHeadDim),
                tree_v + row * kv_token_bytes(kv_v_fmt_, kKvH, kHeadDim),
                tree_idx_k + row * kIdxKeyDim, lw.indexer_k_norm, paged_kv_ ? dv_sess_ids_ : nullptr,
                dv_pos0_ + group, dv_tree_meta_->depth + row, dv_tree_meta_->ancestors + row,
                max_blocks_, paged_kv_ ? S : 1, N, dv_qsa_attn_out_ + row * (kQH * kHeadDim),
                dv_qsa_ws_, dv_qsa_ws_bytes_, stream_.s,
                want_attn_q8 ? dv_attn_out_q8_ + row * (kQH * kHeadDim / 32u) : nullptr,
                want_attn_f16 ? dv_attn_out_f16_ + row * (kQH * kHeadDim) : nullptr);
        }
    }

    FfnHandoff emit_verify_layer_batch(uint32_t l, const uint32_t* sess_ids, int S, int K,
                                       const FfnHandoff& prev, bool defer_ffn_combine, bool tree) {
        const auto& lw = layers_[l];
        const auto hc_sc = verify_hc_scratch();
        const int B = S * K;
        const bool dense_nt = use_mall_nt_ && (B <= 8 || dflash2_verify_cfg_.large_dense_nt);
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
        quant::BlockQ8_1* mixed_q8_opt = use_q8 ? dv_mixed_q8_ : nullptr;
        __half* mixed_f16_opt = use_f16 ? dv_mixed_f16_ : nullptr;
        uint32_t* hc_bar = use_hc_1launch_ ? dv_hc_grid_bar_ : nullptr;

        // 1. Attention HC (1-launch 64x512 super-fused for B in {1,2,4}; weight-shared fused for B in 5..32!)
        if (use_f16) {
            qwen4::hc_combine_norm_mix_decode_f16(
                dv_res_hc_,
                prev.combine_pending ? dv_block_out_ : nullptr,
                prev.combine_pending ? prev.bo2_opt : nullptr,
                prev.combine_pending ? dv_hc_inject_ : nullptr,
                lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                dv_mixed_, dv_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, dv_hc_xn_f16_);
        } else {
            qwen4::hc_combine_norm_mix_decode_q8_0(
                dv_res_hc_,
                prev.combine_pending ? dv_block_out_ : nullptr,
                prev.combine_pending ? prev.bo2_opt : nullptr,
                prev.combine_pending ? dv_hc_inject_ : nullptr,
                lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_up,
                dv_mixed_, dv_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
        }

        const int dflash2_slot = dflash2_attention_slot(l);
        if (dflash2_slot >= 0) {
            capture_dflash2_attention_input(dv_mixed_, dv_aux_hidden_, dflash2_slot, B);
        }

        // 2. Token mixer: read-only multi-session GDN (30L) or verify multi-session QSA (10L)
        if (!lw.is_full_attn) {
            const uint32_t ridx = recurrent_layer_index(l);
            const bool want_gdn_q8 = use_q8 && is_quantized_dtype(lw.ssm_out.dtype);
            const bool want_gdn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.ssm_out.dtype);
            if (is_gdn_pair_supported(lw.attn_qkv_gate, lw.ssm_beta_alpha)) {
                if (use_f16) {
                    quant::quant_gemv_decode_pair_f16(
                        lw.attn_qkv_gate, lw.ssm_beta_alpha, dv_mixed_f16_, dv_qkvz_, dv_ba_, B, stream_.s, false);
                } else {
                    quant::quant_gemv_decode_pair_q8_1(
                        lw.attn_qkv_gate, lw.ssm_beta_alpha, dv_mixed_q8_, dv_qkvz_, dv_ba_, B, stream_.s, false);
                }
            } else {
                decode_linear_maybe_q8(lw.attn_qkv_gate, dv_mixed_, mixed_q8_opt, dv_qkvz_, B, false, mixed_f16_opt);
                decode_linear_maybe_q8(lw.ssm_beta_alpha, dv_mixed_, mixed_q8_opt, dv_ba_, B,
                                       dense_nt && lw.ssm_beta_alpha.dtype == quant::GgmlType::Q8_0,
                                       mixed_f16_opt);
            }
            const size_t ssm_elem_bytes = use_gdn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
            const int stash_stride_toks = static_cast<int>(dv_max_verify_tokens_);
            const size_t stash_layer_floats = qwen4::gdn_verify_layer_stash_floats(stash_stride_toks);
            float* layer_stash = dv_gdn_stash_ + size_t(ridx) * stash_layer_floats;
            if (tree) {
                qwen4::gdn_verify_step_readonly_tree(
                    dv_qkvz_, dv_ba_, lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                    session_gdn_conv(0, ridx), session_state_stride_ / sizeof(float),
                    session_gdn_ssm(0, ridx), session_gdn_ssm_bf16(0, ridx),
                    session_state_stride_ / ssm_elem_bytes, dv_sess_ids_,
                    dv_tree_meta_->parent, dv_tree_meta_->save_slot, dv_tree_meta_->load_slot,
                    K, dv_tree_branch_, (K - 1) / 2, layer_stash, stash_stride_toks, dv_gdn_q_,
                    dv_gdn_o_, dv_gdn_out_, want_gdn_q8 ? dv_gdn_out_q8_ : nullptr, S, K, kRmsEpsF, stream_.s,
                    want_gdn_f16 ? dv_gdn_out_f16_ : nullptr);
            } else {
                qwen4::gdn_verify_step_readonly_batch_sessions(
                    dv_qkvz_, dv_ba_,
                    lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                    session_gdn_conv(0, ridx), session_state_stride_ / sizeof(float),
                    session_gdn_ssm(0, ridx), session_gdn_ssm_bf16(0, ridx),
                    session_state_stride_ / ssm_elem_bytes,
                    dv_sess_ids_,
                    layer_stash, stash_stride_toks,
                    dv_gdn_q_, dv_gdn_o_,
                    dv_gdn_out_, want_gdn_q8 ? dv_gdn_out_q8_ : nullptr,
                    S, K, kRmsEpsF, stream_.s,
                    want_gdn_f16 ? dv_gdn_out_f16_ : nullptr);
            }
            decode_linear_maybe_q8(lw.ssm_out, dv_gdn_out_,
                                   want_gdn_q8 ? dv_gdn_out_q8_ : nullptr, dv_block_out_, B,
                                   dense_nt && lw.ssm_out.dtype == quant::GgmlType::Q8_0,
                                   want_gdn_f16 ? dv_gdn_out_f16_ : nullptr);
        } else {
            const uint32_t fa = full_attn_layer_index(l);
            const bool want_attn_q8 = use_q8 && is_quantized_dtype(lw.attn_output.dtype);
            const bool want_attn_f16 = use_f16 && is_dense_f16_supported_dtype(lw.attn_output.dtype);
            const bool can_qsa_qkv = is_qsa_qkv_fused_supported(lw);
            const bool can_idx_bf16 =
                lw.indexer_q_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_k_proj.dtype == quant::GgmlType::BF16 &&
                lw.indexer_q_proj.cols == lw.indexer_k_proj.cols &&
                (lw.indexer_q_proj.cols % 8) == 0;
            const int qsa_fused_max_b = use_f16 ? 16 : 8;
            // For B<=16 (f16) or B<=8 (q8_1), fused QKV+Idx runs 1-launch weight-shared QKV+Idx;
            // for larger B (<=32), use weight-shared QKV + BF16 idx!
            if (B <= qsa_fused_max_b && can_qsa_qkv && can_idx_bf16 &&
                lw.attn_q.cols == lw.indexer_q_proj.cols && (lw.attn_q.cols % 32) == 0) {
                if (use_f16) {
                    qwen4::qsa_qkv_and_idx_decode_f16_bf16(
                        lw.attn_q, lw.attn_k, lw.attn_v,
                        lw.indexer_q_proj, lw.indexer_k_proj,
                        dv_mixed_, dv_mixed_f16_,
                        dv_qkvz_, dv_qsa_k_, dv_qsa_v_,
                        dv_qsa_idx_q_raw_, dv_qsa_idx_k_raw_, B, stream_.s);
                } else {
                    qwen4::qsa_qkv_and_idx_decode_q8_0_bf16(
                        lw.attn_q, lw.attn_k, lw.attn_v,
                        lw.indexer_q_proj, lw.indexer_k_proj,
                        dv_mixed_, dv_mixed_q8_,
                        dv_qkvz_, dv_qsa_k_, dv_qsa_v_,
                        dv_qsa_idx_q_raw_, dv_qsa_idx_k_raw_, B, stream_.s);
                }
            } else {
                if (can_qsa_qkv) {
                    if (use_f16) {
                        quant::quant_gemv_decode_q8_0_qkv_f16(
                            lw.attn_q, lw.attn_k, lw.attn_v, dv_mixed_f16_,
                            dv_qkvz_, dv_qsa_k_, dv_qsa_v_, B, stream_.s, dense_nt);
                    } else {
                        quant::quant_gemv_decode_q8_0_qkv(
                            lw.attn_q, lw.attn_k, lw.attn_v, dv_mixed_q8_,
                            dv_qkvz_, dv_qsa_k_, dv_qsa_v_, B, stream_.s, dense_nt);
                    }
                } else {
                    decode_linear_maybe_q8(lw.attn_q, dv_mixed_, mixed_q8_opt, dv_qkvz_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.attn_k, dv_mixed_, mixed_q8_opt, dv_qsa_k_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.attn_v, dv_mixed_, mixed_q8_opt, dv_qsa_v_, B, false, mixed_f16_opt);
                }
                if (use_f16 && can_idx_bf16) {
                    qwen4::qsa_idx_qk_proj_bf16_decode(
                        lw.indexer_q_proj, lw.indexer_k_proj, dv_mixed_,
                        dv_qsa_idx_q_raw_, dv_qsa_idx_k_raw_, B, stream_.s);
                } else {
                    decode_linear_maybe_q8(lw.indexer_q_proj, dv_mixed_, mixed_q8_opt, dv_qsa_idx_q_raw_, B, false, mixed_f16_opt);
                    decode_linear_maybe_q8(lw.indexer_k_proj, dv_mixed_, mixed_q8_opt, dv_qsa_idx_k_raw_, B, false, mixed_f16_opt);
                }
            }
            const bool use_qsa_batch_sess = paged_kv_ && !kv_transform_has_bms(options_.kv_transform);
            if (tree) {
                emit_verify_qsa_tree(lw, fa, sess_ids, S, K, want_attn_q8, want_attn_f16);
            } else if (use_qsa_batch_sess) {
                const auto kv_view = make_kv_view(0, fa);
                const auto idx_view = make_idx_view(0, fa);
                float* idx_k_stash = dv_qsa_idx_k_verify_ +
                    size_t(fa) * size_t(S) * size_t(K) * kIdxKeyDim;
                qwen4::qsa_qkv_prep_and_store_verify_device_batch_sessions(
                    dv_qkvz_, dv_qsa_k_, dv_qsa_v_, lw.attn_q_norm, lw.attn_k_norm,
                    dv_qsa_q_, dv_qsa_gate_, kv_view,
                    dv_qsa_idx_q_raw_, dv_qsa_idx_k_raw_, lw.indexer_q_norm, lw.indexer_k_norm,
                    dv_qsa_idx_q_, idx_view, session_state_stride_ / sizeof(float),
                    idx_k_stash, dv_sess_ids_, dv_pos0_, S, K, stream_.s);
                qwen4::qsa_verify_select_and_attn_device_batch_sessions(
                    dv_qsa_q_, dv_qsa_gate_, dv_qsa_idx_q_, kv_view, idx_view,
                    dv_sess_ids_, dv_pos0_, max_blocks_, S, K, dv_qsa_attn_out_,
                    dv_qsa_ws_, dv_qsa_ws_bytes_, stream_.s,
                    want_attn_q8 ? dv_attn_out_q8_ : nullptr,
                    want_attn_f16 ? dv_attn_out_f16_ : nullptr);
            } else {
                for (int s = 0; s < S; ++s) {
                    const uint32_t sid = sess_ids[s];
                    const size_t tok_off = static_cast<size_t>(s) * static_cast<size_t>(K);
                    const auto kv_view = make_kv_view(sid, fa);
                    const auto idx_view = make_idx_view(sid, fa);
                    float* idx_k_stash = dv_qsa_idx_k_verify_ +
                        (size_t(s) * kFullAttnLayers + fa) * kDFlash2BlockSize * kIdxKeyDim;
                    quant::BlockQ8_1* s_attn_q8 = want_attn_q8
                        ? (dv_attn_out_q8_ + tok_off * (4096u / 32u))
                        : nullptr;
                    __half* s_attn_f16 = want_attn_f16
                        ? (dv_attn_out_f16_ + tok_off * 4096u)
                        : nullptr;
                    qwen4::qsa_qkv_prep_and_store_verify_device(
                        dv_qkvz_ + tok_off * 8192u,
                        dv_qsa_k_ + tok_off * 512u,
                        dv_qsa_v_ + tok_off * 512u,
                        lw.attn_q_norm, lw.attn_k_norm,
                        dv_qsa_q_, dv_qsa_gate_, kv_view,
                        dv_qsa_idx_q_raw_ + tok_off * 512u,
                        dv_qsa_idx_k_raw_ + tok_off * 128u,
                        lw.indexer_q_norm, lw.indexer_k_norm,
                        dv_qsa_idx_q_, idx_view, idx_k_stash, dv_pos0_ + s, K, stream_.s);
                    qwen4::qsa_verify_select_and_attn_device(
                        dv_qsa_q_, dv_qsa_gate_, dv_qsa_idx_q_, kv_view, idx_view,
                        dv_pos0_ + s, max_blocks_, K, dv_qsa_attn_out_ + tok_off * 4096u,
                        dv_qsa_ws_, dv_qsa_ws_bytes_, stream_.s, s_attn_q8, s_attn_f16);
                }
            }
            decode_linear_maybe_q8(lw.attn_output, dv_qsa_attn_out_,
                                   want_attn_q8 ? dv_attn_out_q8_ : nullptr, dv_block_out_, B,
                                   dense_nt && lw.attn_output.dtype == quant::GgmlType::Q8_0,
                                   want_attn_f16 ? dv_attn_out_f16_ : nullptr);
        }

        // 3. FFN HC combine + norm + mix (1-launch 64x512 for B in {1,2,4}; weight-shared fused for B<=32!)
        if (use_f16) {
            qwen4::hc_combine_norm_mix_decode_f16(
                dv_res_hc_, dv_block_out_, nullptr, dv_hc_inject_,
                lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                dv_mixed_, dv_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, mixed_f16_opt, use_mall_nt_, dv_hc_xn_f16_);
        } else {
            qwen4::hc_combine_norm_mix_decode_q8_0(
                dv_res_hc_, dv_block_out_, nullptr, dv_hc_inject_,
                lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                dv_mixed_, dv_hc_inject_, hc_sc, hc_bar, B, kHcCount, kH, kHcLowRank,
                kRmsEpsF, stream_.s, nullptr, act_mode_, mixed_q8_opt, use_mall_nt_);
        }

        // 4-6. 1-launch Super-Fused Router+SharedExp for B in {1,2,4}, OR Concurrent SharedExp (aux_stream_)
        //      || Router + GPU-Bucketed MoE (stream_) across all B<=32 in 1 launch (zero chunking)!
        const bool can_shexp_fused = is_shexp_fused_supported(lw);
        const bool can_rtr_f32 =
            lw.ffn_gate_inp.dtype == quant::GgmlType::F32 &&
            lw.ffn_gate_inp.rows == int(kExperts) &&
            lw.ffn_gate_inp.cols == int(kH);
        const bool fused_rtr_shexp =
            use_fused_rtr_shexp_ && can_shexp_fused && can_rtr_f32 && (B == 1 || B == 2 || B == 4);
        const bool concurrent_shexp = (!fused_rtr_shexp && use_concurrent_ && can_shexp_fused);
        const float* ffn_bo2_opt = nullptr;

        if (fused_rtr_shexp) {
            if (use_f16) {
                qwen4::moe_router_and_shexp_decode_f16(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_f16_,
                    dv_router_logits_, dv_top_ids_, dv_top_weights_,
                    dv_shexp_gate_scalar_, dv_shexp_hidden_f16_, dv_shexp_down_out_,
                    dv_rtr_shexp_bar_, dv_router_done_cnt_, stream_.s, use_mall_nt_, B);
            } else {
                qwen4::moe_router_and_shexp_decode_q8_0(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr),
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_q8_,
                    dv_router_logits_, dv_top_ids_, dv_top_weights_,
                    dv_shexp_gate_scalar_, dv_shexp_hidden_, dv_shexp_down_out_,
                    dv_rtr_shexp_bar_, dv_router_done_cnt_, stream_.s, use_mall_nt_, B);
            }
            ffn_bo2_opt = dv_shexp_down_out_;
        } else {
            if (concurrent_shexp) {
                hip_check(hipEventRecord(ev_fork_.e, stream_.s), "verify ffn fork");
                hip_check(hipStreamWaitEvent(aux_stream_.s, ev_fork_.e, 0), "verify ffn aux wait");
                if (use_f16) {
                    qwen4::shared_expert_decode_fused_f16(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_f16_,
                        dv_shexp_down_out_, dv_shexp_gate_scalar_, dv_shexp_hidden_f16_,
                        B, aux_stream_.s, /*add_residual=*/false, dense_nt);
                } else {
                    qwen4::shared_expert_decode_fused_q8_0(
                        lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                        lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_q8_,
                        dv_shexp_down_out_, dv_shexp_gate_scalar_, dv_shexp_hidden_,
                        B, aux_stream_.s, /*add_residual=*/false, dense_nt);
                }
                hip_check(hipEventRecord(ev_join_.e, aux_stream_.s), "verify ffn join rec");
                ffn_bo2_opt = dv_shexp_down_out_;
            }
            if (can_rtr_f32) {
                qwen4::moe_router_f32_fused_decode(
                    static_cast<const float*>(lw.ffn_gate_inp.ptr), dv_mixed_,
                    dv_top_ids_, dv_top_weights_, dv_router_logits_,
                    B, kExperts, kH, kExpertsUsed, stream_.s, dv_router_done_cnt_, dense_nt);
            } else {
                const auto rtr_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_gemv_decode(lw.ffn_gate_inp, dv_mixed_, dv_router_logits_, B, stream_.s, false, rtr_mode);
                qwen4::moe_router_softmax_topk(dv_router_logits_, dv_top_ids_, dv_top_weights_, B, kExperts, kExpertsUsed, stream_.s);
            }
        }

        // GPU-bucketed unique-expert MoE (reads each active expert ONCE across all B = S*K tokens!).
        // When Elastic VMM / static offload has cold experts on this layer, reuse the chunked CPU+GPU
        // offload MoE path (+0 B extra VRAM). When all 256 experts are GPU-resident on this layer
        // (including after full reclaim with retained non-identity permutation), remap dv_top_ids_
        // in-place on GPU so the fast GPU-bucketed verify path and HIP Graph capture remain active.
        const bool gate_up_nt = moe_use_nt(lw.ffn_gate_exps.dtype, B);
        const bool down_nt = moe_use_nt(lw.ffn_down_exps.dtype, B);
        if (offload_ && offload_->hot_count(l) < kExperts) {
            const int max_chunk = std::min<int>(
                qwen4::CpuExpertBatch::max_batch, std::max<int>(1, int(options_.sessions)));
            for (int t0 = 0; t0 < B; t0 += max_chunk) {
                const int chunk = std::min<int>(max_chunk, B - t0);
                run_cpu_gpu_experts_on(
                    l, lw, chunk,
                    dv_mixed_ + size_t(t0) * kH,
                    mixed_q8_opt ? (mixed_q8_opt + size_t(t0) * (kH / 32u)) : nullptr,
                    dv_top_ids_ + size_t(t0) * kExpertsUsed,
                    dv_top_weights_ + size_t(t0) * kExpertsUsed,
                    d_moe_hidden_,
                    dv_block_out_ + size_t(t0) * kH,
                    moe_down_prequant_,
                    mixed_f16_opt ? (mixed_f16_opt + size_t(t0) * kH) : nullptr,
                    /*is_prefill=*/true);
            }
        } else {
            if (offload_ && offload_->layer_permuted(l)) {
                qwen4::moe_offload_remap_and_count(
                    dv_top_ids_, d_perm_ + size_t(l) * kExperts, nullptr,
                    nullptr, dv_top_ids_,
                    B * int(kExpertsUsed), int(kExperts), stream_.s);
            }
            if (use_f16) {
            const bool can_gate_up_f16 = lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                quant::is_moe_f16_supported_dtype(lw.ffn_gate_exps.dtype);
            const bool can_down_f16 = quant::is_moe_f16_supported_dtype(lw.ffn_down_exps.dtype);
            // Bit-exact (0.0e+00) with B=1 quant_moe_gate_up_silu_f16 + quant_moe_down_weighted_sum_f16!
            if (moe_gpu_bucket_ && can_gate_up_f16 && can_down_f16 && B >= 2) {
                const int total_assign = B * static_cast<int>(kExpertsUsed);
                const int max_active = std::min<int>(total_assign, static_cast<int>(kExperts));
                qwen4::moe_build_buckets_gpu(
                    dv_top_ids_, dv_top_weights_, dv_expert_offsets_, dv_sorted_tok_,
                    nullptr, dv_slot_to_sorted_,
                    B, kExperts, kExpertsUsed, stream_.s,
                    dv_active_experts_, dv_num_active_);
                quant::quant_moe_verify_gate_up_silu_f16(
                    lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_f16_,
                    dv_expert_offsets_, dv_sorted_tok_,
                    dv_active_experts_, dv_num_active_,
                    nullptr, max_active, stream_.s,
                    dv_moe_inter_f16_, gate_up_nt);
                quant::quant_moe_verify_down_f16(
                    lw.ffn_down_exps, dv_moe_inter_f16_, dv_expert_offsets_,
                    dv_active_experts_, dv_num_active_,
                    dv_moe_down_out_, max_active, stream_.s, down_nt);
                qwen4::moe_gather_weighted_sum(
                    dv_moe_down_out_, dv_slot_to_sorted_, dv_top_weights_,
                    dv_block_out_, B, kExpertsUsed, kH, stream_.s);
            } else if (can_gate_up_f16 && can_down_f16) {
                quant::quant_moe_gate_up_silu_f16(
                    lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_f16_, dv_top_ids_,
                    nullptr, B, kExpertsUsed, stream_.s, dv_moe_inter_f16_, gate_up_nt);
                quant::quant_moe_down_weighted_sum_f16(
                    lw.ffn_down_exps, dv_moe_inter_f16_, dv_top_ids_, dv_top_weights_,
                    dv_block_out_, B, kExpertsUsed, stream_.s, false, down_nt);
            } else {
                quant::quant_moe_gate_up_silu(
                    lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_, dv_top_ids_,
                    dv_moe_down_out_, B, kExpertsUsed, stream_.s, quant::GemvActMode::fp32_ref);
                quant::quant_moe_down_weighted_sum(
                    lw.ffn_down_exps, dv_moe_down_out_, dv_top_ids_, dv_top_weights_,
                    dv_block_out_, B, kExpertsUsed, stream_.s, false, quant::GemvActMode::fp32_ref, down_nt);
            }
        } else {
            const bool can_bucket_q8 = use_q8 &&
                lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype &&
                is_quantized_dtype(lw.ffn_gate_exps.dtype) &&
                is_quantized_dtype(lw.ffn_down_exps.dtype);
            if (moe_gpu_bucket_ && can_bucket_q8 && B >= 2) {
                const int total_assign = B * static_cast<int>(kExpertsUsed);
                const int max_active = std::min<int>(total_assign, static_cast<int>(kExperts));
                if (use_moe_down_gather_ && is_moe_down_gather_dtype(lw.ffn_down_exps.dtype)) {
                    qwen4::moe_build_buckets_gpu(
                        dv_top_ids_, dv_top_weights_, dv_expert_offsets_, dv_sorted_tok_,
                        dv_sorted_weights_, nullptr,
                        B, kExperts, kExpertsUsed, stream_.s,
                        dv_active_experts_, dv_num_active_,
                        dv_block_out_, B * static_cast<int>(kH));
                    quant::quant_moe_verify_gate_up_silu(
                        lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_q8_,
                        dv_expert_offsets_, dv_sorted_tok_,
                        dv_active_experts_, dv_num_active_,
                        dv_moe_inter_f32_, max_active, stream_.s);
                    quant::quant_moe_verify_down_gather_f32(
                        lw.ffn_down_exps, dv_moe_inter_f32_, dv_expert_offsets_,
                        dv_sorted_tok_, dv_sorted_weights_,
                        dv_active_experts_, dv_num_active_,
                        dv_block_out_, B, max_active, /*zero_out=*/false, stream_.s);
                } else {
                    qwen4::moe_build_buckets_gpu(
                        dv_top_ids_, dv_top_weights_, dv_expert_offsets_, dv_sorted_tok_,
                        nullptr, dv_slot_to_sorted_,
                        B, kExperts, kExpertsUsed, stream_.s,
                        dv_active_experts_, dv_num_active_);
                    quant::quant_moe_verify_gate_up_silu(
                        lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_q8_,
                        dv_expert_offsets_, dv_sorted_tok_,
                        dv_active_experts_, dv_num_active_,
                        dv_moe_inter_f32_, max_active, stream_.s);
                    quant::quant_moe_verify_down_f32(
                        lw.ffn_down_exps, dv_moe_inter_f32_, dv_expert_offsets_,
                        dv_active_experts_, dv_num_active_,
                        dv_moe_down_out_, max_active, stream_.s);
                    qwen4::moe_gather_weighted_sum(
                        dv_moe_down_out_, dv_slot_to_sorted_, dv_top_weights_,
                        dv_block_out_, B, kExpertsUsed, kH, stream_.s);
                }
            } else {
                if (use_q8 && lw.ffn_gate_exps.dtype == lw.ffn_up_exps.dtype && is_quantized_dtype(lw.ffn_gate_exps.dtype)) {
                    quant::quant_moe_gate_up_silu_q8_1_nt(
                        lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_q8_, dv_top_ids_,
                        dv_moe_down_out_, B, kExpertsUsed, gate_up_nt, stream_.s);
                } else {
                    quant::quant_moe_gate_up_silu(
                        lw.ffn_gate_exps, lw.ffn_up_exps, dv_mixed_, dv_top_ids_,
                        dv_moe_down_out_, B, kExpertsUsed, stream_.s, act_mode_);
                }
                quant::quant_moe_down_weighted_sum(
                    lw.ffn_down_exps, dv_moe_down_out_, dv_top_ids_, dv_top_weights_,
                    dv_block_out_, B, kExpertsUsed, stream_.s, false, act_mode_, down_nt);
            }
            }
        }

        if (fused_rtr_shexp) {
            // SharedExp already computed into dv_shexp_down_out_!
        } else if (concurrent_shexp) {
            hip_check(hipStreamWaitEvent(stream_.s, ev_join_.e, 0), "verify ffn join wait");
        } else if (can_shexp_fused) {
            if (use_f16) {
                qwen4::shared_expert_decode_fused_f16(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_f16_,
                    dv_block_out_, dv_shexp_gate_scalar_, dv_shexp_hidden_f16_,
                    B, stream_.s, /*add_residual=*/true, dense_nt);
            } else {
                qwen4::shared_expert_decode_fused_q8_0(
                    lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                    lw.ffn_gate_inp_shexp, dv_mixed_, dv_mixed_q8_,
                    dv_block_out_, dv_shexp_gate_scalar_, dv_shexp_hidden_,
                    B, stream_.s, /*add_residual=*/true, dense_nt);
            }
        } else {
            qwen4::SharedExpertScratch ssc{};
            ssc.gate_scalar = dv_shexp_gate_scalar_;
            ssc.hidden = dv_shexp_hidden_;
            ssc.gate_proj = dv_moe_down_out_;
            ssc.up_proj = dv_moe_down_out_ + size_t(B) * kSharedExpertFfn;
            ssc.down_out = dv_shexp_down_out_;
            const auto shexp_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
            qwen4::shared_expert_gate_swiglu_add(
                lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                lw.ffn_gate_inp_shexp, dv_mixed_, dv_block_out_,
                ssc, B, stream_.s, nullptr, shexp_mode);
        }

        if (!defer_ffn_combine) {
            qwen4::hc_combine_inplace(dv_res_hc_, dv_block_out_, dv_hc_inject_,
                                      B, kHcCount, kH, stream_.s, ffn_bo2_opt);
            return FfnHandoff{};
        }
        return FfnHandoff{/*combine_pending=*/true, ffn_bo2_opt, nullptr};
    }

    void emit_verify_batch_part_a(const uint32_t* sess_ids, int S, int K, bool tree = false) {
        const int V = S * K;
        const bool use_qsa_batch_sess = paged_kv_ && !kv_transform_has_bms(options_.kv_transform);
        if (!tree) {
            if (use_qsa_batch_sess) {
                qwen4::qsa_snapshot_tails_all_layers_batch_sessions(
                    session_qsa_tail(0, 0),
                    qsa_tail_layer_bytes_ / sizeof(float),
                    session_state_stride_ / sizeof(float),
                    dv_sess_ids_,
                    dv_qsa_tail_prev_,
                    static_cast<int>(kFullAttnLayers),
                    S, stream_.s);
            } else {
                for (int s = 0; s < S; ++s) {
                    qwen4::qsa_snapshot_tails_all_layers(
                        session_qsa_tail(sess_ids[s], 0), qsa_tail_layer_bytes_ / sizeof(float),
                        dv_qsa_tail_prev_ + size_t(s) * kFullAttnLayers * 3u * 128u,
                        static_cast<int>(kFullAttnLayers), stream_.s);
                }
            }
        }
        quant::quant_embed_lookup(w_token_embd_, dv_tokens_, dv_embed_, V, 1.0f, stream_.s);
        qwen4::hc_init_from_embed(dv_embed_, dv_res_hc_, V, kHcCount, kH, stream_.s);
        // Layer 0 FFN combine MUST complete before Layer 1 PLE runs on dv_res_hc_.
        (void)emit_verify_layer_batch(0u, sess_ids, S, K, FfnHandoff{}, /*defer_ffn_combine=*/false, tree);
    }

    void emit_verify_batch_part_b(const uint32_t* sess_ids, int S, int K,
                                  bool want_logits, bool want_argmax, bool tree = false) {
        const int V = S * K;
        const bool use_f16 = (act_mode_ == quant::GemvActMode::f16_fdot2);
        const auto& l1 = layers_[kPleLayer];
        const auto ple_sc = verify_ple_scratch();
        const bool ple_use_fp32_bf16 = use_ple_fp32_ &&
            (l1.ple_key.dtype == quant::GgmlType::BF16 || l1.ple_value.dtype == quant::GgmlType::BF16);
        if (use_f16 && !ple_use_fp32_bf16 &&
            is_dense_f16_supported_dtype(l1.ple_key.dtype) && is_dense_f16_supported_dtype(l1.ple_value.dtype)) {
            quant::quant_f32_to_f16_vec(dv_ple_emb_, dv_mixed_f16_, V, int(kH), stream_.s);
            quant::quant_gemv_decode_f16(l1.ple_key, dv_mixed_f16_, ple_sc.key_proj, V, stream_.s, false, 0, false);
            quant::quant_gemv_decode_f16(l1.ple_value, dv_mixed_f16_, ple_sc.val_proj, V, stream_.s, false, 0, false);
        } else if (act_mode_ == quant::GemvActMode::q8_1_dp4a &&
                   is_quantized_dtype(l1.ple_key.dtype) && is_quantized_dtype(l1.ple_value.dtype)) {
            quant::quant_q8_1_vec(dv_ple_emb_, dv_mixed_q8_, V, int(kH), stream_.s);
            quant::quant_gemv_decode_q8_1(l1.ple_key, dv_mixed_q8_, ple_sc.key_proj, V, stream_.s, false, 0, false);
            quant::quant_gemv_decode_q8_1(l1.ple_value, dv_mixed_q8_, ple_sc.val_proj, V, stream_.s, false, 0, false);
        } else {
            const auto safe_mode = use_f16 ? quant::GemvActMode::fp32_ref : act_mode_;
            quant::quant_gemv_decode(l1.ple_key, dv_ple_emb_, ple_sc.key_proj, V, stream_.s, false, safe_mode);
            quant::quant_gemv_decode(l1.ple_value, dv_ple_emb_, ple_sc.val_proj, V, stream_.s, false, safe_mode);
        }
        qwen4::ple_gate_and_conv_norm(ple_sc.key_proj, ple_sc.val_proj, dv_res_hc_,
                                      l1.ple_norm_key, l1.ple_norm_query, l1.ple_norm_conv,
                                      ple_sc.gated, ple_sc.normed, V, kHcCount, kH, kRmsEpsF, stream_.s);
        if (tree) {
            qwen4::ple_dilated_conv1d_silu_add_verify_tree(
                ple_sc.normed, ple_sc.gated, l1.ple_conv1d_f16,
                session_ple_conv(0), session_state_stride_ / sizeof(float),
                dv_sess_ids_, dv_tree_meta_->parent, K, dv_res_hc_, S, K, kHcDim, stream_.s);
        } else {
            qwen4::ple_dilated_conv1d_silu_add_verify_batch_sessions(
                ple_sc.normed, ple_sc.gated, l1.ple_conv1d_f16,
                session_ple_conv(0), session_state_stride_ / sizeof(float),
                dv_sess_ids_, dv_res_hc_, S, K, kHcDim, stream_.s);
        }

        FfnHandoff handoff{};
        for (uint32_t l = 1u; l < kTrunkLayers; ++l) {
            const uint32_t next_l = l + 1u;
            const bool defer_combine = (next_l < kTrunkLayers) ? true : want_logits;
            handoff = emit_verify_layer_batch(l, sess_ids, S, K, handoff, defer_combine, tree);
        }
        if (want_logits) {
            const bool use_q8 = (act_mode_ == quant::GemvActMode::q8_1_dp4a);
            uint32_t* hc_bar = use_hc_1launch_ ? dv_hc_grid_bar_ : nullptr;
            if (use_f16) {
                qwen4::hc_combine_norm_mix_decode_f16(
                    dv_res_hc_,
                    handoff.combine_pending ? dv_block_out_ : nullptr,
                    handoff.combine_pending ? handoff.bo2_opt : nullptr,
                    handoff.combine_pending ? dv_hc_inject_ : nullptr,
                    w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                    dv_mixed_, nullptr, verify_hc_scratch(), hc_bar, V, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, dv_mixed_f16_, use_mall_nt_, dv_hc_xn_f16_);
            } else {
                qwen4::hc_combine_norm_mix_decode_q8_0(
                    dv_res_hc_,
                    handoff.combine_pending ? dv_block_out_ : nullptr,
                    handoff.combine_pending ? handoff.bo2_opt : nullptr,
                    handoff.combine_pending ? dv_hc_inject_ : nullptr,
                    w_output_hc_norm_, w_output_hc_down_, w_output_hc_up_,
                    dv_mixed_, nullptr, verify_hc_scratch(), hc_bar, V, kHcCount, kH, kHcLowRank,
                    kRmsEpsF, stream_.s, nullptr, act_mode_, use_q8 ? dv_mixed_q8_ : nullptr, use_mall_nt_);
            }
            if (want_argmax && is_lm_head_fused_argmax_supported() && V >= 1 && V <= 32 &&
                dv_sample_ws_bytes_ >= static_cast<size_t>(V) * 192u * (sizeof(float) + sizeof(int32_t))) {
                decode_lm_head_argmax(dv_mixed_, dv_mixed_q8_, dv_next_, dv_sample_ws_, V,
                                      use_f16 ? dv_mixed_f16_ : nullptr);
            } else {
                decode_lm_head_verify(dv_mixed_, use_q8 ? dv_mixed_q8_ : nullptr, dv_logits_, V,
                                      use_f16 ? dv_mixed_f16_ : nullptr);
                if (want_argmax) {
                    gpu::argmax_batch_fast_checked(dv_logits_, static_cast<int>(kVocab), dv_next_, V,
                                                   dv_sample_ws_, dv_sample_ws_bytes_, nullptr, 0.0f, stream_.s);
                }
            }
        }
    }

    uint64_t make_verify_graph_key(const uint32_t* sess_ids, int S, int K,
                                   bool want_logits = false, bool want_argmax = false,
                                   bool tree = false) const noexcept {
        const uint64_t packed = tree && paged_kv_ ? static_cast<uint64_t>(S) : pack_batch_sessions_key(sess_ids, S);
        return (packed << 9u) | (tree ? 256u : 0u) |
               (static_cast<uint64_t>(K & 0x3F) << 2u) |
               (want_logits ? 2u : 0u) |
               (want_argmax ? 1u : 0u);
    }

    void launch_or_capture_verify_batch_a(const uint32_t* sess_ids, int S, int K, bool tree = false) {
        // Part A executes only layer 0; permuted all-hot layers remap dv_top_ids_ on GPU inside the graph.
        const bool offload_eager = offload_ && offload_->cold_count(0u) > 0u;
        if (!use_graph_ || K < 2 || offload_eager) {
            emit_verify_batch_part_a(sess_ids, S, K, tree);
            return;
        }
        const uint64_t key = make_verify_graph_key(sess_ids, S, K, false, false, tree);
        auto& g = verify_graph_a_[key];
        if (!g.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture verify A");
            emit_verify_batch_part_a(sess_ids, S, K, tree);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture verify A");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate verify graph A");
            g.exec = exec;
        }
        hip_check(hipGraphLaunch(g.exec, stream_.s), "launch verify graph A");
    }

    void launch_or_capture_verify_batch_b(const uint32_t* sess_ids, int S, int K,
                                          bool want_logits, bool want_argmax, bool tree = false) {
        // Part B executes layers 1..kTrunkLayers-1; once all cold experts are reclaimed (even if
        // non-identity permutations remain), per-layer GPU remap allows HIP Graph capture again.
        const bool offload_eager = offload_ && (offload_->cold_experts() > offload_->cold_count(0u));
        if (!use_graph_ || K < 2 || offload_eager) {
            emit_verify_batch_part_b(sess_ids, S, K, want_logits, want_argmax, tree);
            return;
        }
        const uint64_t key = make_verify_graph_key(sess_ids, S, K, want_logits, want_argmax, tree);
        auto& g = verify_graph_b_[key];
        if (!g.exec) {
            hipGraph_t raw = nullptr;
            hip_check(hipStreamBeginCapture(stream_.s, hipStreamCaptureModeThreadLocal), "begin capture verify B");
            emit_verify_batch_part_b(sess_ids, S, K, want_logits, want_argmax, tree);
            hip_check(hipStreamEndCapture(stream_.s, &raw), "end capture verify B");
            hipGraphExec_t exec = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
            (void)hipGraphDestroy(raw);
            hip_check(inst_err, "instantiate verify graph B");
            g.exec = exec;
        }
        hip_check(hipGraphLaunch(g.exec, stream_.s), "launch verify graph B");
    }

    void emit_deferred_tree_commit_on_aux(const uint32_t* sess_ids, int S, int N) {
        const size_t gdn_elem_bytes = use_gdn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
        const size_t gdn_stride_bytes = gdn_s_layer_bytes_ + gdn_conv_layer_bytes_;
        const int stash_stride = static_cast<int>(dv_max_verify_tokens_);
        qwen4::gdn_commit_all_layers_device_tree(
            session_gdn_ssm(0, 0), session_gdn_ssm_bf16(0, 0),
            gdn_stride_bytes / gdn_elem_bytes, session_state_stride_ / gdn_elem_bytes,
            session_gdn_conv(0, 0), gdn_stride_bytes / sizeof(float), session_state_stride_ / sizeof(float),
            dv_sess_ids_, dv_gdn_stash_, qwen4::gdn_verify_layer_stash_floats(stash_stride), stash_stride,
            dv_accept_nodes_, kDFlash2BlockSize, dv_n_accept_, kRecurrentLayers, S, N, aux_stream_.s);
        qwen4::ple_conv_state_commit_device_tree(
            dv_ple_normed_, session_ple_conv(0), session_state_stride_ / sizeof(float),
            dv_sess_ids_, dv_accept_nodes_, kDFlash2BlockSize, dv_n_accept_, S, N, kHcDim, aux_stream_.s);

        const int groups = paged_kv_ ? 1 : S;
        for (int group = 0; group < groups; ++group) {
            const uint32_t sid = paged_kv_ ? 0u : sess_ids[group];
            qwen4::QsaTreeCommitLayers table{};
            for (uint32_t fa = 0; fa < kFullAttnLayers; ++fa) {
                table.cache_k[fa] = make_kv_view(sid, fa).cache_k;
                table.cache_v[fa] = make_kv_view(sid, fa).cache_v;
                table.k_pooled[fa] = make_idx_view(sid, fa).k_pooled;
                table.idx_k_norm_w[fa] = layers_[(fa + 1u) * kFullAttnInterval - 1u].indexer_k_norm;
            }
            const size_t row = static_cast<size_t>(group * N);
            qwen4::qsa_commit_all_layers_device_tree(
                table, kv_k_fmt_, kv_v_fmt_, paged_kv_ ? d_page_table_ : nullptr, page_table_stride_,
                session_qsa_tail(sid, 0), qsa_tail_layer_bytes_ / sizeof(float),
                session_state_stride_ / sizeof(float),
                dv_tree_k_ + row * kv_token_bytes(kv_k_fmt_, kKvH, kHeadDim), dv_tree_k_stride_,
                dv_tree_v_ + row * kv_token_bytes(kv_v_fmt_, kKvH, kHeadDim), dv_tree_v_stride_,
                dv_tree_idx_k_ + row * kIdxKeyDim, dv_tree_idx_k_stride_,
                paged_kv_ ? dv_sess_ids_ : nullptr, dv_pos0_ + group,
                dv_accept_nodes_ + group * kDFlash2BlockSize, kDFlash2BlockSize,
                dv_n_accept_ + group, kFullAttnLayers, paged_kv_ ? S : 1, N, aux_stream_.s);
        }
    }

    void emit_deferred_commit_batch_on_aux(const uint32_t* sess_ids, int S, int K, bool tree) {
        if (tree) {
            emit_deferred_tree_commit_on_aux(sess_ids, S, K);
            return;
        }
        const size_t gdn_elem_bytes = use_gdn_state_bf16_ ? sizeof(uint16_t) : sizeof(float);
        const size_t gdn_stride_bytes = gdn_s_layer_bytes_ + gdn_conv_layer_bytes_;
        const int stash_stride_toks = static_cast<int>(dv_max_verify_tokens_);
        const size_t stash_layer_floats = qwen4::gdn_verify_layer_stash_floats(stash_stride_toks);
        qwen4::gdn_commit_all_layers_device_batch_sessions(
            session_gdn_ssm(0, 0),
            session_gdn_ssm_bf16(0, 0),
            gdn_stride_bytes / gdn_elem_bytes,
            session_state_stride_ / gdn_elem_bytes,
            session_gdn_conv(0, 0),
            gdn_stride_bytes / sizeof(float),
            session_state_stride_ / sizeof(float),
            dv_sess_ids_,
            dv_gdn_stash_,
            stash_layer_floats,
            stash_stride_toks,
            dv_n_accept_,
            static_cast<int>(kRecurrentLayers),
            S, K, aux_stream_.s);
        qwen4::ple_conv_state_commit_device_batch_sessions(
            dv_ple_normed_,
            session_ple_conv(0),
            session_state_stride_ / sizeof(float),
            dv_sess_ids_,
            dv_n_accept_,
            S, K, static_cast<int>(kHcDim), aux_stream_.s);
        const bool use_qsa_batch_sess = paged_kv_ && !kv_transform_has_bms(options_.kv_transform);
        if (use_qsa_batch_sess) {
            qwen4::qsa_rollback_tails_all_layers_device_batch_sessions(
                session_qsa_tail(0, 0),
                qsa_tail_layer_bytes_ / sizeof(float),
                session_state_stride_ / sizeof(float),
                dv_qsa_tail_prev_,
                dv_qsa_idx_k_verify_,
                dv_sess_ids_,
                dv_pos0_,
                dv_n_accept_,
                static_cast<int>(kFullAttnLayers),
                S, K, aux_stream_.s);
        } else {
            for (int s = 0; s < S; ++s) {
                const uint32_t sid = sess_ids[s];
                qwen4::qsa_rollback_tails_all_layers_device(
                    session_qsa_tail(sid, 0),
                    qsa_tail_layer_bytes_ / sizeof(float),
                    dv_qsa_tail_prev_ + size_t(s) * kFullAttnLayers * 3u * 128u,
                    dv_qsa_idx_k_verify_ + size_t(s) * kFullAttnLayers * kDFlash2BlockSize * kIdxKeyDim,
                    dv_pos0_ + s,
                    dv_n_accept_ + s,
                    static_cast<int>(kFullAttnLayers),
                    static_cast<int>(kDFlash2BlockSize),
                    aux_stream_.s);
            }
        }
    }

    void launch_deferred_commit_batch_async(const uint32_t* sess_ids, int S, int K, const int32_t* n_accept_arr, bool tree = false) {
        hip_check(hipStreamWaitEvent(aux_stream_.s, ev_verify_done_.e, 0), "commit wait verify");
        // Enhanced rounds publish both counts and path nodes before ev_verify_done_.
        if (n_accept_arr) {
            for (int s = 0; s < S; ++s) hv_n_accept_[s] = n_accept_arr[s];
            hip_check(hipMemcpyAsync(dv_n_accept_, hv_n_accept_, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, aux_stream_.s), "commit n_accept H2D");
        }
        if (use_graph_ && K >= 2) {
            const uint64_t key = make_verify_graph_key(sess_ids, S, K, false, false, tree);
            auto& g = commit_graph_[key];
            if (!g.exec) {
                hipGraph_t raw = nullptr;
                hip_check(hipStreamBeginCapture(aux_stream_.s, hipStreamCaptureModeThreadLocal), "begin capture commit");
                emit_deferred_commit_batch_on_aux(sess_ids, S, K, tree);
                hip_check(hipStreamEndCapture(aux_stream_.s, &raw), "end capture commit");
                hipGraphExec_t exec = nullptr;
                const hipError_t inst_err = hipGraphInstantiate(&exec, raw, nullptr, nullptr, 0);
                (void)hipGraphDestroy(raw);
                hip_check(inst_err, "instantiate commit graph");
                g.exec = exec;
            }
            hip_check(hipGraphLaunch(g.exec, aux_stream_.s), "launch commit graph");
        } else {
            emit_deferred_commit_batch_on_aux(sess_ids, S, K, tree);
        }
        hip_check(hipEventRecord(ev_commit_done_.e, aux_stream_.s), "record commit_done");
        dflash2_commit_pending_ = true;
    }

    void emit_verify_part_a(uint32_t session, int B) {
        emit_verify_batch_part_a(&session, 1, B);
    }

    void emit_verify_part_b(uint32_t session, int B, bool want_logits, bool want_argmax) {
        emit_verify_batch_part_b(&session, 1, B, want_logits, want_argmax);
    }

    void launch_or_capture_verify_a(uint32_t session, int B) {
        launch_or_capture_verify_batch_a(&session, 1, B);
    }

    void launch_or_capture_verify_b(uint32_t session, int B, bool want_logits, bool want_argmax) {
        launch_or_capture_verify_batch_b(&session, 1, B, want_logits, want_argmax);
    }

    void launch_deferred_commit_async(uint32_t session, int verify_B, int n_accept) {
        const int32_t na = static_cast<int32_t>(n_accept);
        launch_deferred_commit_batch_async(&session, 1, verify_B, &na);
    }

    DFlash2LmHeadFn make_dflash2_lm_head_fn() {
        return [this](const float* d_hidden, int n_rows, float* d_logits_out, hipStream_t s) {
            if (act_mode_ == quant::GemvActMode::f16_fdot2 && is_dense_f16_supported_dtype(w_output_.dtype)) {
                quant::quant_f32_to_f16_vec(d_hidden, dv_draft_lm_f16_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_f16(w_output_, dv_draft_lm_f16_, d_logits_out, n_rows, s, false, 0, false);
            } else if (w_output_is_soa_ && w_output_.dtype == quant::GgmlType::Q6_K) {
                quant::quant_q8_1_vec(d_hidden, dv_draft_lm_q8_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_q6_K_soa_q8_1(
                    w_output_, dv_draft_lm_q8_, d_logits_out, n_rows, s, false, 0, false);
            } else if (act_mode_ == quant::GemvActMode::q8_1_dp4a && is_quantized_dtype(w_output_.dtype)) {
                quant::quant_q8_1_vec(d_hidden, dv_draft_lm_q8_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_q8_1(w_output_, dv_draft_lm_q8_, d_logits_out, n_rows, s, false, 0, false);
            } else {
                const auto safe_mode = (act_mode_ == quant::GemvActMode::f16_fdot2)
                    ? quant::GemvActMode::fp32_ref : act_mode_;
                quant::quant_gemv_decode(w_output_, d_hidden, d_logits_out, n_rows, s, false, safe_mode);
            }
            apply_output_lora(d_hidden, d_logits_out, n_rows, s);
        };
    }

    DFlash2LmHeadTopKFn make_dflash2_lm_head_topk_fn() {
        const float lscale = static_cast<float>(dflash2_->inspection().logit_scale);
        return [this, lscale](const float* d_hidden, int n_rows, int32_t* d_cand_ids, float* d_unary_vals, hipStream_t s) {
            const auto lora = project_output_lora(d_hidden, n_rows, s);
            if (act_mode_ == quant::GemvActMode::f16_fdot2) {
                quant::quant_f32_to_f16_vec(d_hidden, dv_draft_lm_f16_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_lm_head_f16_topk16(
                    w_output_, dv_draft_lm_f16_, d_cand_ids, d_unary_vals,
                    dv_draft_topk_ws_, n_rows, lscale, s, use_mall_nt_, lora.lora_b ? &lora : nullptr);
            } else {
                quant::quant_q8_1_vec(d_hidden, dv_draft_lm_q8_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_lm_head_q8_1_topk16(
                    w_output_, dv_draft_lm_q8_, d_cand_ids, d_unary_vals,
                    dv_draft_topk_ws_, n_rows, lscale, s, use_mall_nt_, lora.lora_b ? &lora : nullptr);
            }
        };
    }

    DFlash2LmHeadTopKQ8Fn make_dflash2_lm_head_topk_q8_fn() {
        const float lscale = static_cast<float>(dflash2_->inspection().logit_scale);
        return [this, lscale](const float* d_hidden_f32, const quant::BlockQ8_1* d_hidden_q8, int n_rows, int32_t* d_cand_ids, float* d_unary_vals, hipStream_t s) {
            const auto lora = project_output_lora(d_hidden_f32, n_rows, s);
            if (act_mode_ == quant::GemvActMode::f16_fdot2) {
                quant::quant_f32_to_f16_vec(d_hidden_f32, dv_draft_lm_f16_, n_rows, static_cast<int>(kH), s);
                quant::quant_gemv_decode_lm_head_f16_topk16(
                    w_output_, dv_draft_lm_f16_, d_cand_ids, d_unary_vals,
                    dv_draft_topk_ws_, n_rows, lscale, s, use_mall_nt_, lora.lora_b ? &lora : nullptr);
            } else {
                quant::quant_gemv_decode_lm_head_q8_1_topk16(
                    w_output_, d_hidden_q8, d_cand_ids, d_unary_vals,
                    dv_draft_topk_ws_, n_rows, lscale, s, use_mall_nt_, lora.lora_b ? &lora : nullptr);
            }
        };
    }

    uint32_t run_verify_single_and_capture(uint32_t session, uint32_t token,
                                           bool want_sample, bool want_logits) {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before decode");
        if (token >= kVocab) throw std::invalid_argument("token ID outside vocabulary");
        const uint32_t pos0 = positions_[session];
        if (pos0 >= options_.context) throw std::invalid_argument("session exceeded configured context");

        flush_dflash2_async();
        pending_draft_[session].clear();
        const std::pair<uint32_t, uint32_t> page_req{session, pos0 + 1u};
        ensure_kv_pages_batch(std::span(&page_req, 1));

        const qwen4::PleTokenHistory saved_hist = ple_hist_[session];
        qwen4::PleTokenHistory tmp_hist = saved_hist;
        int32_t row_ids[kPleNumHeads]{};
        const int32_t tok_i32 = static_cast<int32_t>(token);
        qwen4::compute_ple_row_ids(&tok_i32, 1, tmp_hist, ple_cfg_, row_ids);

        valid_logits_ = false;
        batch_rows_ = 0u;
        PleDrainGuard ple_guard;
        try {
            const uint64_t ple_gen = start_ple_fetch_verify(row_ids, 1, hv_ple_emb_);
            if (ple_gen != 0) ple_guard.arm(ple_pool_.get(), ple_gen);

            hv_tokens_[0] = token;
            hv_pos0_[0] = pos0;
            hv_sess_ids_[0] = session;
            hip_check(hipMemcpyAsync(dv_tokens_, hv_tokens_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "df single tok H2D");
            hip_check(hipMemcpyAsync(dv_pos0_, hv_pos0_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "df single pos H2D");
            hip_check(hipMemcpyAsync(dv_sess_ids_, hv_sess_ids_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "df single sid H2D");

            emit_verify_part_a(session, 1);
            finish_ple_fetch_and_h2d_verify(ple_gen, 1, hv_ple_emb_, dv_ple_emb_);
            ple_guard.disarm();
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "df single wait ple");

            emit_verify_part_b(session, 1, want_logits, /*want_argmax=*/false);
            if (want_logits) {
                hip_check(hipMemcpyAsync(d_logits_, dv_logits_, size_t(kVocab) * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream_.s), "df single logits copy");
                hip_check(hipMemcpyAsync(d_mixed_, dv_mixed_, size_t(kH) * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream_.s), "df single hidden copy");
            }
            hip_check(hipEventRecord(ev_verify_done_.e, stream_.s), "df single verify done");

            // Commit 1 step on aux_stream_ and inject 1 token into DFlash 2 KV ring on stream_.
            launch_deferred_commit_async(session, 1, 1);
            dflash2_->inject_target_hidden(static_cast<int>(session), dv_aux_hidden_, 1, static_cast<int>(pos0), stream_.s);

            uint32_t chosen_u32 = 0u;
            record_recent_token(session, token);
            if (want_logits && want_sample) {
                const bool greedy = session_sampling_[session].is_greedy();
                const auto& sopt = session_sampling_[session];
                const bool any_pen = (!greedy || sopt.has_penalties())
                    ? prepare_sampling_rows(std::span<const uint32_t>(&session, 1))
                    : false;
                launch_sampling(1, any_pen, greedy, nullptr, pos0);
                h_next_[0] = -1;
                hip_check(hipMemcpyAsync(h_next_, d_next_, sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "df single next D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "df single sync");
            flush_dflash2_async();

            if (want_logits && want_sample) {
                const int32_t chosen = h_next_[0];
                if (chosen < 0 || chosen >= int32_t(kVocab)) {
                    throw std::runtime_error("nonfinite Qwen4-35B single verify logits");
                }
                chosen_u32 = static_cast<uint32_t>(chosen);
            }

            ple_hist_[session] = tmp_hist;
            positions_[session] = pos0 + 1u;
            sync_1d_rope_to_position(session);
            if (want_logits) {
                valid_logits_ = true;
                batch_rows_ = 1u;
            }
            return chosen_u32;
        } catch (...) {
            ple_hist_[session] = saved_hist;
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            throw;
        }
    }

    struct DFlash2SelectorRound {
        int block_size;
        int max_nodes;
    };

    DFlash2SelectorRound plan_dflash2_selector_round(const uint32_t* sess_ids, int S,
                                                     uint32_t ctx, uint32_t max_output) const noexcept {
        const uint32_t cap = std::min(ctx, max_output);
        if (dflash2_verify_cfg_.tree) {
            const int nodes = static_cast<int>(std::min(ctx, static_cast<uint32_t>(dflash2_verify_cfg_.node_budget(S))));
            const int block_size = dflash2_verify_cfg_.tree_block_size > 0
                ? dflash2_verify_cfg_.tree_block_size : std::min<int>(kDFlash2BlockSize, nodes);
            return {static_cast<int>(std::min(cap, static_cast<uint32_t>(block_size))), nodes};
        }
        const int K = S == 1 ? choose_dflash2_block_size(sess_ids[0], cap)
                             : choose_dflash2_batch_block_size(sess_ids, S, cap);
        return {K, K};
    }

    void launch_dflash2_selector_round(const std::array<DFlash2BatchSessionInput, kMaxSessions>& inputs,
                                       int S, DFlash2SelectorRound shape) {
        const DFlash2SelectorOutput selection{
            dv_proposals_, shape.max_nodes, dflash2_verify_cfg_.p_min, dflash2_verify_cfg_.tree};
        if (is_lm_head_fused_topk_supported()) {
            dflash2_->draft_block_batch(inputs.data(), S, shape.block_size, w_token_embd_,
                                        make_dflash2_lm_head_topk_q8_fn(), nullptr, nullptr, stream_.s, selection);
        } else {
            dflash2_->draft_block_batch(inputs.data(), S, shape.block_size, w_token_embd_,
                                        make_dflash2_lm_head_fn(), nullptr, nullptr, stream_.s, selection);
        }
        hip_check(hipMemcpyAsync(hv_proposals_, dv_proposals_, size_t(S) * sizeof(DFlash2Proposal),
                                 hipMemcpyDeviceToHost, stream_.s), "DFlash2 proposals D2H");
    }

    // Shared by single-session burst and generate_batch after greedy/session validation.
    std::vector<std::vector<uint32_t>> run_dflash2_selector_burst(
        std::span<const DecodeInput> inputs, std::span<const uint32_t> max_rem) {
        const int S = static_cast<int>(inputs.size());
        const bool tree = dflash2_verify_cfg_.tree;
        const auto round_start = dflash2_profile_enabled_
            ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        std::array<uint32_t, kMaxSessions> sess_ids{};
        std::array<DFlash2BatchSessionInput, kMaxSessions> draft_inputs{};
        uint32_t min_ctx = options_.context;
        uint32_t max_output = 0;
        for (int s = 0; s < S; ++s) {
            const uint32_t sid = inputs[s].session;
            const uint32_t pos = positions_[sid];
            sess_ids[s] = sid;
            draft_inputs[s] = DFlash2BatchSessionInput{static_cast<int>(sid),
                static_cast<int>(inputs[s].token), static_cast<int>(pos), true, 0.0f, 0};
            min_ctx = std::min(min_ctx, options_.context - pos);
            max_output = std::max(max_output, max_rem[s]);
            pending_draft_[sid].clear();
        }
        const auto shape = plan_dflash2_selector_round(sess_ids.data(), S, min_ctx, max_output);

        auto& pending = pending_batch_draft_;
        bool hit = pending.valid && pending.n_sessions == S &&
                   pending.block_size == shape.block_size && pending.selector_nodes == shape.max_nodes;
        for (int s = 0; hit && s < S; ++s) {
            hit = pending.sess_ids[s] == sess_ids[s] && pending.anchor_tokens[s] == inputs[s].token &&
                  pending.pos0[s] == positions_[sess_ids[s]];
        }
        pending.clear();

        PleDrainGuard ple_guard;
        try {
            if (hit) {
                wait_for_dflash2_draft();
            } else {
                flush_dflash2_async();
                if (shape.block_size >= 2) {
                    if (dflash2_profile_enabled_) {
                        hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "start selector draft");
                    }
                    launch_dflash2_selector_round(draft_inputs, S, shape);
                    if (dflash2_profile_enabled_) {
                        hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "end selector draft");
                        dflash2_draft_ev_armed_ = true;
                    }
                    hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "record selector draft");
                    dflash2_draft_pending_ = true;
                    wait_for_dflash2_draft();
                } else {
                    for (int s = 0; s < S; ++s) {
                        auto& proposal = hv_proposals_[s];
                        proposal = {};
                        proposal.count = 1;
                        proposal.token[0] = inputs[s].token;
                        proposal.parent[0] = -1;
                        proposal.ancestors[0] = 1;
                        proposal.save_slot[0] = proposal.load_slot[0] = -1;
                        proposal.probability[0] = 1.0f;
                    }
                }
            }

            int N = 1;
            for (int s = 0; s < S; ++s) {
                const int count = hv_proposals_[s].count;
                if (count < 1 || count > shape.max_nodes) {
                    throw std::runtime_error("DFlash2 selector returned an invalid node count");
                }
                N = std::max(N, count);
            }
            const int V = S * N;
            std::array<std::pair<uint32_t, uint32_t>, kMaxSessions> pages{};
            std::array<int32_t, kDFlash2MaxBatchTokens * kPleNumHeads> row_ids{};
            if (tree) *hv_tree_meta_ = {};
            for (int s = 0; s < S; ++s) {
                const uint32_t sid = sess_ids[s];
                auto& proposal = hv_proposals_[s];
                dflash2_pad_proposal(proposal, N);
                hv_pos0_[s] = positions_[sid];
                hv_sess_ids_[s] = sid;

                std::array<int32_t, kDFlash2TreeMaxNodes> toks{};
                for (int i = 0; i < N; ++i) {
                    const int row = s * N + i;
                    hv_tokens_[row] = proposal.token[i];
                    toks[i] = static_cast<int32_t>(proposal.token[i]);
                    if (tree) {
                        hv_tree_meta_->parent[row] = proposal.parent[i];
                        hv_tree_meta_->depth[row] = proposal.depth[i];
                        hv_tree_meta_->ancestors[row] = proposal.ancestors[i];
                        hv_tree_meta_->save_slot[row] = proposal.save_slot[i];
                        hv_tree_meta_->load_slot[row] = proposal.load_slot[i];
                    }
                }
                auto* row_out = row_ids.data() + size_t(s * N) * kPleNumHeads;
                if (tree) {
                    qwen4::compute_ple_row_ids_tree(toks.data(), proposal.parent, N, ple_hist_[sid], ple_cfg_, row_out);
                } else {
                    auto hist = ple_hist_[sid];
                    qwen4::compute_ple_row_ids(toks.data(), N, hist, ple_cfg_, row_out);
                    pages[s] = {sid, hv_pos0_[s] + static_cast<uint32_t>(N)};
                }
            }
            if (!tree) ensure_kv_pages_batch(std::span(pages.data(), S));

            valid_logits_ = false;
            batch_rows_ = 0;
            std::chrono::steady_clock::time_point ple_start{};
            uint64_t ple_gen = 0;
            const auto start_ple = [&] {
                if (dflash2_profile_enabled_) ple_start = std::chrono::steady_clock::now();
                ple_gen = start_ple_fetch_verify(row_ids.data(), V, hv_ple_emb_);
                if (ple_gen) ple_guard.arm(ple_pool_.get(), ple_gen);
            };
            if (!dflash2_verify_cfg_.overlap_ple_lookup) start_ple();
            if (dflash2_commit_pending_) {
                hip_check(hipStreamWaitEvent(stream_.s, ev_commit_done_.e, 0), "selector verify wait for commit");
            }
            hip_check(hipMemcpyAsync(dv_tokens_, hv_tokens_, size_t(V) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "selector tokens H2D");
            hip_check(hipMemcpyAsync(dv_pos0_, hv_pos0_, size_t(S) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "selector positions H2D");
            hip_check(hipMemcpyAsync(dv_sess_ids_, hv_sess_ids_, size_t(S) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "selector session IDs H2D");
            if (tree) {
                hip_check(hipMemcpyAsync(dv_tree_meta_, hv_tree_meta_, sizeof(*dv_tree_meta_),
                                         hipMemcpyHostToDevice, stream_.s), "selector tree metadata H2D");
            }

            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_start_.e, stream_.s), "selector verify start");
            }
            launch_or_capture_verify_batch_a(sess_ids.data(), S, N, tree);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_l0_done_.e, stream_.s), "selector L0 done");
            }
            // Layer 0 only needs the token and position metadata.
            if (dflash2_verify_cfg_.overlap_ple_lookup) start_ple();
            finish_ple_fetch_and_h2d_verify(ple_gen, V, hv_ple_emb_, dv_ple_emb_);
            ple_guard.disarm();
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "selector verify wait for PLE");
            if (dflash2_profile_enabled_) {
                dflash2_sum_ple_fetch_ms_ += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ple_start).count();
                hip_check(hipEventRecord(ev_df_l1_start_.e, stream_.s), "selector L1 start");
            }
            launch_or_capture_verify_batch_b(sess_ids.data(), S, N, true, true, tree);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_end_.e, stream_.s), "selector verify end");
            }
            hip_check(hipMemcpyAsync(hv_next_, dv_next_, size_t(V) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "selector argmax D2H");
            hip_check(hipStreamSynchronize(stream_.s), "selector verify sync");
            dflash2_commit_pending_ = false;
            if (dflash2_profile_enabled_) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev_df_verify_start_.e, ev_df_verify_end_.e) == hipSuccess) {
                    dflash2_sum_verify_ms_ += ms;
                }
                if (hipEventElapsedTime(&ms, ev_df_l0_done_.e, ev_df_l1_start_.e) == hipSuccess) {
                    dflash2_sum_ple_stall_ms_ += ms;
                }
            }

            std::vector<std::vector<uint32_t>> emitted(static_cast<size_t>(S));
            std::array<DFlash2BatchInjectInput, kMaxSessions> inject_inputs{};
            std::array<DFlash2AcceptedPath, kMaxSessions> paths{};
            int committed = 0;
            for (int s = 0; s < S; ++s) {
                const uint32_t sid = sess_ids[s];
                auto& path = paths[s];
                path = dflash2_accept_greedy(hv_proposals_[s], hv_next_ + s * N,
                    std::min(max_rem[s], options_.context - hv_pos0_[s]), stop_ids_);
                emitted[s].assign(path.emitted, path.emitted + path.count);
                hv_n_accept_[s] = path.count;
                std::copy_n(path.node, kDFlash2BlockSize, hv_accept_nodes_ + s * kDFlash2BlockSize);
                inject_inputs[s] = {static_cast<int>(sid), static_cast<int>(hv_pos0_[s]), path.count};
                pages[s] = {sid, hv_pos0_[s] + static_cast<uint32_t>(path.count)};
                committed += path.count;
            }

            // Read-only tree verify only needs the committed prefix. Reserve the
            // destination pages once the winning path length is known.
            if (tree) ensure_kv_pages_batch(std::span(pages.data(), S));
            else {
                for (int s = 0; s < S; ++s) release_trailing_kv_pages(sess_ids[s], pages[s].second);
            }
            hip_check(hipMemcpyAsync(dv_n_accept_, hv_n_accept_, size_t(S) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_.s), "selector commit counts H2D");
            hip_check(hipMemcpyAsync(dv_accept_nodes_, hv_accept_nodes_, size_t(S) * kDFlash2BlockSize * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_.s), "selector accepted nodes H2D");
            hip_check(hipEventRecord(ev_verify_done_.e, stream_.s), "selector commit metadata ready");
            launch_deferred_commit_batch_async(sess_ids.data(), S, N, nullptr, tree);

            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "selector inject start");
            }
            dflash2_ops::gather_accepted_aux(dv_aux_hidden_, dv_aux_compact_, dv_accept_nodes_,
                                            dv_n_accept_, S, N, stream_.s);
            dflash2_->inject_target_hidden_batch(inject_inputs.data(), S, dv_aux_compact_, committed, stream_.s);

            uint32_t next_ctx = options_.context;
            uint32_t next_max_output = 0;
            bool continue_all = true;
            for (int s = 0; s < S; ++s) {
                const uint32_t sid = sess_ids[s];
                const auto& path = paths[s];
                auto& hist = ple_hist_[sid];
                for (int i = 0; i < path.count; ++i) {
                    const uint32_t tok = hv_proposals_[s].token[path.node[i]];
                    hist.prev2 = hist.prev1;
                    hist.prev1 = static_cast<int32_t>(tok);
                    record_recent_token(sid, tok);
                }
                const uint32_t pos = pages[s].second;
                const uint32_t left = max_rem[s] - static_cast<uint32_t>(path.count);
                const uint32_t anchor = emitted[s].back();
                positions_[sid] = pos;
                sync_1d_rope_to_position(sid);
                dflash2_ema_accept_[sid] = 0.7f * dflash2_ema_accept_[sid] + 0.3f * static_cast<float>(path.count);
                dflash2_accepted_ += static_cast<uint32_t>(path.count - 1);
                dflash2_drafted_ += static_cast<uint32_t>(hv_proposals_[s].count - 1);
                continue_all = continue_all && left > 0 && !is_stop(anchor);
                next_ctx = std::min(next_ctx, options_.context - pos);
                next_max_output = std::max(next_max_output, left);
                draft_inputs[s].anchor_token_id = static_cast<int>(anchor);
                draft_inputs[s].pos_start = static_cast<int>(pos);
            }
            ++dflash2_rounds_;
            dflash2_emitted_ += static_cast<uint32_t>(committed);

            const auto next = plan_dflash2_selector_round(sess_ids.data(), S, next_ctx, next_max_output);
            if (continue_all && next.block_size >= 2) {
                launch_dflash2_selector_round(draft_inputs, S, next);
                for (int s = 0; s < S; ++s) {
                    pending.sess_ids[s] = sess_ids[s];
                    pending.anchor_tokens[s] = static_cast<uint32_t>(draft_inputs[s].anchor_token_id);
                    pending.pos0[s] = static_cast<uint32_t>(draft_inputs[s].pos_start);
                }
                pending.valid = true;
                pending.n_sessions = S;
                pending.block_size = next.block_size;
                pending.selector_nodes = next.max_nodes;
            }
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "selector inject/draft end");
                dflash2_draft_ev_armed_ = true;
            }
            hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "selector inject/draft done");
            dflash2_draft_pending_ = true;
            if (dflash2_profile_enabled_) {
                dflash2_sum_round_ms_ += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - round_start).count();
            }
            return emitted;
        } catch (...) {
            pending.clear();
            for (int s = 0; s < S; ++s) failed_sessions_[sess_ids[s]] = true;
            dflash2_commit_pending_ = dflash2_draft_pending_ = dflash2_draft_ev_armed_ = false;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            throw;
        }
    }

    std::vector<uint32_t> run_dflash2_step_burst(uint32_t session, uint32_t token,
                                                uint32_t max_remaining, bool force_ema = false) {
        if (session >= options_.sessions) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before decode");
        if (token >= kVocab) throw std::invalid_argument("token ID outside vocabulary");
        const uint32_t pos0 = positions_[session];
        if (pos0 >= options_.context) throw std::invalid_argument("session exceeded configured context");

        const uint32_t ctx_rem = options_.context - pos0;
        if (max_remaining == 1u || ctx_rem < 2u) {
            return {run_verify_single_and_capture(session, token, /*want_sample=*/true, /*want_logits=*/true)};
        }

        const auto round_t0 = dflash2_profile_enabled_
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        const SamplingOptions& sopt = session_sampling_[session];
        const bool want_greedy = sopt.is_greedy();
        const float want_temp = want_greedy ? 0.0f : sopt.temperature;
        const bool fast_greedy = want_greedy && !sopt.has_penalties();
        if (fast_greedy && !force_ema && dflash2_verify_cfg_.uses_dynamic_selector()) {
            const DecodeInput input{session, token};
            auto emitted = run_dflash2_selector_burst(std::span(&input, 1), std::span(&max_remaining, 1));
            return std::move(emitted.front());
        }
        int verify_B = choose_dflash2_block_size(session, ctx_rem);

        // 1. Obtain (verify_B - 1) draft tokens (HIT overlapped pre-draft from previous round, or run draft now).
        auto& pend = pending_draft_[session];
        const bool draft_hit = pend.valid &&
            pend.anchor_token == token &&
            pend.pos0 == pos0 &&
            pend.block_size >= 2 &&
            static_cast<uint32_t>(pend.block_size) <= ctx_rem &&
            pend.greedy == want_greedy &&
            (want_greedy || pend.temperature == want_temp);
        if (draft_hit) {
            verify_B = pend.block_size;
        }
        pend.clear();
        pending_batch_draft_.clear();
        const uint32_t k_drafted = static_cast<uint32_t>(verify_B - 1);

        auto launch_single_draft = [&](uint32_t anchor_tok, uint32_t p_start, int blk_k, uint64_t seed_val) {
            if (blk_k == static_cast<int>(kDFlash2BlockSize)) {
                if (is_lm_head_fused_topk_supported()) {
                    dflash2_->draft_block(
                        static_cast<int>(session),
                        static_cast<int>(anchor_tok),
                        static_cast<int>(p_start),
                        w_token_embd_,
                        make_dflash2_lm_head_topk_q8_fn(),
                        dv_draft_tokens_,
                        want_greedy ? nullptr : dv_draft_probs_,
                        want_greedy,
                        want_temp,
                        seed_val,
                        stream_.s);
                } else {
                    dflash2_->draft_block(
                        static_cast<int>(session),
                        static_cast<int>(anchor_tok),
                        static_cast<int>(p_start),
                        w_token_embd_,
                        make_dflash2_lm_head_fn(),
                        dv_draft_tokens_,
                        want_greedy ? nullptr : dv_draft_probs_,
                        want_greedy,
                        want_temp,
                        seed_val,
                        stream_.s);
                }
            } else {
                DFlash2BatchSessionInput bin{};
                bin.session = static_cast<int>(session);
                bin.anchor_token_id = static_cast<int>(anchor_tok);
                bin.pos_start = static_cast<int>(p_start);
                bin.greedy = want_greedy;
                bin.temperature = want_temp;
                bin.rng_seed = seed_val;
                if (is_lm_head_fused_topk_supported()) {
                    dflash2_->draft_block_batch(
                        &bin, 1, blk_k, w_token_embd_, make_dflash2_lm_head_topk_q8_fn(),
                        dv_draft_tokens_, want_greedy ? nullptr : dv_draft_probs_, stream_.s);
                } else {
                    dflash2_->draft_block_batch(
                        &bin, 1, blk_k, w_token_embd_, make_dflash2_lm_head_fn(),
                        dv_draft_tokens_, want_greedy ? nullptr : dv_draft_probs_, stream_.s);
                }
            }
        };

        if (draft_hit) {
            if (dflash2_draft_pending_) {
                hip_check(hipEventSynchronize(ev_draft_done_.e), "sync pre-draft");
                if (dflash2_draft_ev_armed_ && dflash2_profile_enabled_) {
                    float ms = 0.0f;
                    if (hipEventElapsedTime(&ms, ev_df_draft_start_.e, ev_df_draft_end_.e) == hipSuccess) {
                        dflash2_sum_draft_ms_ += static_cast<double>(ms);
                    }
                    dflash2_draft_ev_armed_ = false;
                }
                dflash2_draft_pending_ = false;
            }
        } else {
            flush_dflash2_async();
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "df draft start");
            }
            const uint64_t draft_seed = sopt.seed ^ (uint64_t(pos0) * 0x9e3779b97f4a7c15ull);
            launch_single_draft(token, pos0, verify_B, draft_seed);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df draft end");
            }
            hip_check(hipMemcpyAsync(hv_draft_tokens_, dv_draft_tokens_,
                                     k_drafted * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "draft tokens D2H");
            if (!want_greedy) {
                hip_check(hipMemcpyAsync(hv_cand_ids_, dflash2_->last_cand_ids_device(),
                                         k_drafted * kDFlash2SelectorTopK * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "draft cands D2H");
                hip_check(hipMemcpyAsync(hv_draft_probs_, dv_draft_probs_,
                                         k_drafted * kDFlash2SelectorTopK * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_.s), "draft probs D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "cold draft sync");
            if (dflash2_profile_enabled_) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev_df_draft_start_.e, ev_df_draft_end_.e) == hipSuccess) {
                    dflash2_sum_draft_ms_ += static_cast<double>(ms);
                }
            }
        }

        // Snapshot drafted tokens & distributions onto host stack before launching next overlapped draft.
        std::array<uint32_t, kDFlash2BlockSize> verify_tokens{};
        verify_tokens[0] = token;
        for (uint32_t i = 0; i < k_drafted; ++i) {
            const int32_t dt = hv_draft_tokens_[i];
            verify_tokens[i + 1u] = (dt >= 0 && static_cast<uint32_t>(dt) < kVocab)
                ? static_cast<uint32_t>(dt)
                : 0u;
        }
        std::array<int32_t, kDFlash2DraftTokens * kDFlash2SelectorTopK> local_cands{};
        std::array<float, kDFlash2DraftTokens * kDFlash2SelectorTopK> local_probs{};
        if (!want_greedy) {
            std::memcpy(local_cands.data(), hv_cand_ids_, local_cands.size() * sizeof(int32_t));
            std::memcpy(local_probs.data(), hv_draft_probs_, local_probs.size() * sizeof(float));
        }

        // 2. Ensure KV pages for [pos0 .. pos0 + verify_B - 1] and kick off parallel B=8 PLE fetch.
        const std::pair<uint32_t, uint32_t> page_req{session, pos0 + static_cast<uint32_t>(verify_B)};
        ensure_kv_pages_batch(std::span(&page_req, 1));

        const qwen4::PleTokenHistory saved_hist = ple_hist_[session];
        qwen4::PleTokenHistory tmp_hist = saved_hist;
        std::array<int32_t, kDFlash2BlockSize> tok_i32{};
        for (int b = 0; b < verify_B; ++b) tok_i32[b] = static_cast<int32_t>(verify_tokens[b]);
        std::array<int32_t, kDFlash2BlockSize * kPleNumHeads> row_ids{};
        qwen4::compute_ple_row_ids(tok_i32.data(), verify_B, tmp_hist, ple_cfg_, row_ids.data());

        valid_logits_ = false;
        batch_rows_ = 0u;
        PleDrainGuard ple_guard;
        try {
            const auto ple_t0 = dflash2_profile_enabled_
                ? std::chrono::steady_clock::now()
                : std::chrono::steady_clock::time_point{};
            const uint64_t ple_gen = start_ple_fetch_verify(row_ids.data(), verify_B, hv_ple_emb_);
            if (ple_gen != 0) ple_guard.arm(ple_pool_.get(), ple_gen);

            // GPU-side join with previous round's aux_stream_ commit (0 host stall!).
            if (dflash2_commit_pending_) {
                hip_check(hipStreamWaitEvent(stream_.s, ev_commit_done_.e, 0), "verify wait prev commit");
            }

            for (int b = 0; b < verify_B; ++b) hv_tokens_[b] = verify_tokens[b];
            hv_pos0_[0] = pos0;
            hv_sess_ids_[0] = session;
            hip_check(hipMemcpyAsync(dv_tokens_, hv_tokens_, size_t(verify_B) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "verify tokens H2D");
            hip_check(hipMemcpyAsync(dv_pos0_, hv_pos0_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "verify pos0 H2D");
            hip_check(hipMemcpyAsync(dv_sess_ids_, hv_sess_ids_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "verify sid H2D");

            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_start_.e, stream_.s), "df verify start");
            }
            launch_or_capture_verify_a(session, verify_B);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_l0_done_.e, stream_.s), "df l0 done");
            }

            finish_ple_fetch_and_h2d_verify(ple_gen, verify_B, hv_ple_emb_, dv_ple_emb_);
            if (dflash2_profile_enabled_) {
                const auto ple_t1 = std::chrono::steady_clock::now();
                dflash2_sum_ple_fetch_ms_ += std::chrono::duration<double, std::milli>(ple_t1 - ple_t0).count();
            }
            ple_guard.disarm();
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "verify wait ple h2d");
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_l1_start_.e, stream_.s), "df l1 start");
            }

            launch_or_capture_verify_b(session, verify_B, /*want_logits=*/true, /*want_argmax=*/fast_greedy);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_end_.e, stream_.s), "df verify end");
            }
            hip_check(hipEventRecord(ev_verify_done_.e, stream_.s), "record verify_done");

            if (fast_greedy) {
                for (int b = 0; b < verify_B; ++b) hv_next_[b] = -1;
                hip_check(hipMemcpyAsync(hv_next_, dv_next_, size_t(verify_B) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "verify argmax D2H");
            } else {
                if (!hv_verify_logits_buf_.p) {
                    hv_verify_logits_buf_ = PinnedBuffer(uint64_t(kDFlash2BlockSize) * kVocab * sizeof(float));
                }
                hip_check(hipMemcpyAsync(hv_verify_logits_buf_.p, dv_logits_,
                                         size_t(verify_B) * kVocab * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_.s), "verify logits D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "verify sync");
            // Since stream_ waited on ev_commit_done_ before verify ran, any previous commit is now complete.
            dflash2_commit_pending_ = false;

            if (dflash2_profile_enabled_) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev_df_verify_start_.e, ev_df_verify_end_.e) == hipSuccess) {
                    dflash2_sum_verify_ms_ += static_cast<double>(ms);
                }
                float stall_ms = 0.0f;
                if (hipEventElapsedTime(&stall_ms, ev_df_l0_done_.e, ev_df_l1_start_.e) == hipSuccess) {
                    dflash2_sum_ple_stall_ms_ += static_cast<double>(stall_ms);
                }
            }

            // 3. Acceptance decision (100% lossless greedy or exact rejection sampling).
            std::vector<uint32_t> emitted;
            uint32_t accepted_drafts = 0;
            bool stopped_eos = false;

            if (fast_greedy) {
                emitted.reserve(std::min<uint32_t>(static_cast<uint32_t>(verify_B), max_remaining));
                for (int b = 0; b < verify_B; ++b) {
                    if (hv_next_[b] < 0 || hv_next_[b] >= static_cast<int32_t>(kVocab)) {
                        throw std::runtime_error("nonfinite Qwen4-35B DFlash 2 verify logits");
                    }
                }
                const uint32_t check_n = std::min<uint32_t>(k_drafted, max_remaining - 1u);
                bool all_matched = true;
                for (uint32_t i = 0; i < check_n; ++i) {
                    const uint32_t t_i = static_cast<uint32_t>(hv_next_[i]);
                    emitted.push_back(t_i);
                    if (is_stop(t_i)) {
                        stopped_eos = true;
                        all_matched = false;
                        break;
                    }
                    if (t_i == verify_tokens[i + 1u]) {
                        ++accepted_drafts;
                    } else {
                        all_matched = false;
                        break;
                    }
                }
                if (all_matched && emitted.size() < max_remaining && check_n < static_cast<uint32_t>(verify_B)) {
                    const uint32_t bonus = static_cast<uint32_t>(hv_next_[check_n]);
                    emitted.push_back(bonus);
                    if (is_stop(bonus)) stopped_eos = true;
                }
            } else {
                const auto cpu_res = dflash2_verify_logits_cpu(
                    static_cast<const float*>(hv_verify_logits_buf_.p),
                    static_cast<uint32_t>(verify_B),
                    verify_tokens.data(),
                    k_drafted,
                    max_remaining,
                    local_cands.data(),
                    local_probs.data(),
                    sopt,
                    recent_tokens_[session],
                    [this](uint32_t tok) { return is_stop(tok); },
                    pos0);
                emitted = std::move(cpu_res.emitted);
                accepted_drafts = cpu_res.accepted_drafts;
                stopped_eos = cpu_res.stopped_eos;
            }

            const uint32_t n_accept = static_cast<uint32_t>(emitted.size());
            const uint32_t new_pos = pos0 + n_accept;

            // 4. Advance host PLE history, recent_tokens, position, and trim any excess paged KV.
            qwen4::PleTokenHistory next_hist = saved_hist;
            for (uint32_t i = 0; i < n_accept; ++i) {
                next_hist.prev2 = next_hist.prev1;
                next_hist.prev1 = static_cast<int32_t>(verify_tokens[i]);
                record_recent_token(session, verify_tokens[i]);
            }
            ple_hist_[session] = next_hist;
            positions_[session] = new_pos;
            sync_1d_rope_to_position(session);
            release_trailing_kv_pages(session, new_pos);

            dflash2_rounds_ += 1u;
            dflash2_drafted_ += std::min<uint32_t>(k_drafted, max_remaining - 1u);
            dflash2_accepted_ += accepted_drafts;
            dflash2_emitted_ += n_accept;
            if (session < dflash2_ema_accept_.size()) {
                dflash2_ema_accept_[session] = 0.7f * dflash2_ema_accept_[session] + 0.3f * static_cast<float>(n_accept);
            }

            // 5. OVERLAPPED Deferred Commit (aux_stream_) || DFlash 2 Inject + Pre-Draft (stream_)!
            launch_deferred_commit_async(session, verify_B, static_cast<int>(n_accept));

            const uint32_t next_ctx_rem = (new_pos < options_.context) ? (options_.context - new_pos) : 0u;
            const int next_K = choose_dflash2_block_size(session, next_ctx_rem);
            const bool do_predraft = !stopped_eos &&
                (n_accept < max_remaining) &&
                (next_K >= 2) &&
                (new_pos + static_cast<uint32_t>(next_K) <= options_.context);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "df next draft start");
            }
            dflash2_->inject_target_hidden(
                static_cast<int>(session), dv_aux_hidden_,
                static_cast<int>(n_accept), static_cast<int>(pos0), stream_.s);
            if (do_predraft) {
                const uint32_t next_anchor = emitted.back();
                const uint64_t next_seed = sopt.seed ^ (uint64_t(new_pos) * 0x9e3779b97f4a7c15ull);
                const uint32_t next_drafted = static_cast<uint32_t>(next_K - 1);
                launch_single_draft(next_anchor, new_pos, next_K, next_seed);
                if (dflash2_profile_enabled_) {
                    hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df next draft end");
                    dflash2_draft_ev_armed_ = true;
                }
                hip_check(hipMemcpyAsync(hv_draft_tokens_, dv_draft_tokens_,
                                         next_drafted * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "predraft tokens D2H");
                if (!want_greedy) {
                    hip_check(hipMemcpyAsync(hv_cand_ids_, dflash2_->last_cand_ids_device(),
                                             next_drafted * kDFlash2SelectorTopK * sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "predraft cands D2H");
                    hip_check(hipMemcpyAsync(hv_draft_probs_, dv_draft_probs_,
                                             next_drafted * kDFlash2SelectorTopK * sizeof(float),
                                             hipMemcpyDeviceToHost, stream_.s), "predraft probs D2H");
                }
                hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "record predraft done");
                dflash2_draft_pending_ = true;
                pend.valid = true;
                pend.anchor_token = next_anchor;
                pend.pos0 = new_pos;
                pend.block_size = next_K;
                pend.greedy = want_greedy;
                pend.temperature = want_temp;
            } else {
                if (dflash2_profile_enabled_) {
                    hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df inject end");
                    dflash2_draft_ev_armed_ = true;
                }
                hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "record inject done");
                dflash2_draft_pending_ = true;
            }

            if (dflash2_profile_enabled_) {
                const auto round_t1 = std::chrono::steady_clock::now();
                dflash2_sum_round_ms_ += std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
            }
            return emitted;
        } catch (...) {
            ple_hist_[session] = saved_hist;
            failed_sessions_[session] = true;
            dflash2_commit_pending_ = false;
            dflash2_draft_pending_ = false;
            dflash2_draft_ev_armed_ = false;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            throw;
        }
    }

    // Multi-Batch DFlash 2 (B=2..4): 1 batched 5-layer draft pass + 1 weight-shared S*K target verify pass
    // + independent per-session lossless acceptance, rollback, deferred commit & overlapped pre-draft!
    std::vector<std::vector<uint32_t>> run_dflash2_batch_burst(
        const std::vector<DecodeInput>& inputs,
        const std::vector<uint32_t>& max_rem,
        bool force_ema = false) {
        const int S = static_cast<int>(inputs.size());
        if (S < 2 || S > static_cast<int>(dv_max_sessions_)) {
            throw std::invalid_argument("run_dflash2_batch_burst: invalid session count");
        }
        std::array<uint32_t, kMaxSessions> sess_ids{};
        std::array<uint32_t, kMaxSessions> pos0_s{};
        uint32_t min_ctx_rem = std::numeric_limits<uint32_t>::max();
        bool all_fast_greedy = true;
        bool any_non_greedy = false;
        for (int s = 0; s < S; ++s) {
            const uint32_t sid = inputs[s].session;
            if (sid >= options_.sessions) throw std::out_of_range("session ID");
            if (failed_sessions_[sid]) throw std::logic_error("reset failed session before decode");
            if (inputs[s].token >= kVocab) throw std::invalid_argument("token ID outside vocabulary");
            const uint32_t p0 = positions_[sid];
            if (p0 >= options_.context) throw std::invalid_argument("session exceeded configured context");
            sess_ids[s] = sid;
            pos0_s[s] = p0;
            min_ctx_rem = std::min(min_ctx_rem, options_.context - p0);
            const auto& sopt = session_sampling_[sid];
            if (!sopt.is_greedy()) {
                all_fast_greedy = false;
                any_non_greedy = true;
            } else if (sopt.has_penalties()) {
                all_fast_greedy = false;
            }
        }
        if (all_fast_greedy && !force_ema && dflash2_verify_cfg_.uses_dynamic_selector()) {
            return run_dflash2_selector_burst(inputs, max_rem);
        }
        if (min_ctx_rem < 2u) {
            // Final single-token context boundary fallback
            const auto single = step_batch_impl(inputs, /*want_logits=*/false);
            std::vector<std::vector<uint32_t>> out(static_cast<size_t>(S));
            for (int s = 0; s < S; ++s) out[s].push_back(single[s]);
            return out;
        }

        const auto round_t0 = dflash2_profile_enabled_
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};

        int K = choose_dflash2_batch_block_size(sess_ids.data(), S, min_ctx_rem);

        // 1. Check overlapped batch pre-draft cache; if miss, launch batched S*K draft pass now.
        bool draft_hit = pending_batch_draft_.valid && pending_batch_draft_.selector_nodes == 0 &&
            pending_batch_draft_.n_sessions == S &&
            pending_batch_draft_.block_size >= 2 &&
            static_cast<uint32_t>(pending_batch_draft_.block_size) <= min_ctx_rem;
        if (draft_hit) {
            for (int s = 0; s < S; ++s) {
                const auto& sopt = session_sampling_[sess_ids[s]];
                const bool g = sopt.is_greedy();
                const float temp = g ? 0.0f : sopt.temperature;
                if (pending_batch_draft_.sess_ids[s] != sess_ids[s] ||
                    pending_batch_draft_.anchor_tokens[s] != inputs[s].token ||
                    pending_batch_draft_.pos0[s] != pos0_s[s] ||
                    pending_batch_draft_.greedy[s] != g ||
                    (!g && pending_batch_draft_.temperature[s] != temp)) {
                    draft_hit = false;
                    break;
                }
            }
        }
        if (draft_hit) {
            K = pending_batch_draft_.block_size;
        }
        pending_batch_draft_.clear();
        for (int s = 0; s < S; ++s) pending_draft_[sess_ids[s]].clear();

        const int n_draft = K - 1;
        const int total_draft = S * n_draft;
        const int V = S * K;

        auto launch_batch_draft = [&](const std::array<DFlash2BatchSessionInput, kMaxSessions>& bin,
                                      int ns, int blk_k, bool need_probs) {
            if (is_lm_head_fused_topk_supported()) {
                dflash2_->draft_block_batch(
                    bin.data(), ns, blk_k, w_token_embd_, make_dflash2_lm_head_topk_q8_fn(),
                    dv_draft_tokens_, need_probs ? dv_draft_probs_ : nullptr, stream_.s);
            } else {
                dflash2_->draft_block_batch(
                    bin.data(), ns, blk_k, w_token_embd_, make_dflash2_lm_head_fn(),
                    dv_draft_tokens_, need_probs ? dv_draft_probs_ : nullptr, stream_.s);
            }
        };

        if (draft_hit) {
            if (dflash2_draft_pending_) {
                hip_check(hipEventSynchronize(ev_draft_done_.e), "sync batch pre-draft");
                if (dflash2_draft_ev_armed_ && dflash2_profile_enabled_) {
                    float ms = 0.0f;
                    if (hipEventElapsedTime(&ms, ev_df_draft_start_.e, ev_df_draft_end_.e) == hipSuccess) {
                        dflash2_sum_draft_ms_ += static_cast<double>(ms);
                    }
                    dflash2_draft_ev_armed_ = false;
                }
                dflash2_draft_pending_ = false;
            }
        } else {
            flush_dflash2_async();
            std::array<DFlash2BatchSessionInput, kMaxSessions> bin{};
            for (int s = 0; s < S; ++s) {
                const auto& sopt = session_sampling_[sess_ids[s]];
                const bool g = sopt.is_greedy();
                bin[s].session = static_cast<int>(sess_ids[s]);
                bin[s].anchor_token_id = static_cast<int>(inputs[s].token);
                bin[s].pos_start = static_cast<int>(pos0_s[s]);
                bin[s].greedy = g;
                bin[s].temperature = g ? 0.0f : sopt.temperature;
                bin[s].rng_seed = sopt.seed ^ (uint64_t(pos0_s[s]) * 0x9e3779b97f4a7c15ull);
            }
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "df batch draft start");
            }
            launch_batch_draft(bin, S, K, any_non_greedy);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df batch draft end");
            }
            hip_check(hipMemcpyAsync(hv_draft_tokens_, dv_draft_tokens_,
                                     size_t(total_draft) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_.s), "batch draft tokens D2H");
            if (any_non_greedy) {
                hip_check(hipMemcpyAsync(hv_cand_ids_, dflash2_->last_cand_ids_device(),
                                         size_t(total_draft) * kDFlash2SelectorTopK * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "batch draft cands D2H");
                hip_check(hipMemcpyAsync(hv_draft_probs_, dv_draft_probs_,
                                         size_t(total_draft) * kDFlash2SelectorTopK * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_.s), "batch draft probs D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "cold batch draft sync");
            if (dflash2_profile_enabled_) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev_df_draft_start_.e, ev_df_draft_end_.e) == hipSuccess) {
                    dflash2_sum_draft_ms_ += static_cast<double>(ms);
                }
            }
        }

        // Snapshot all S * K candidate tokens & distributions onto host stack before next overlapped draft.
        std::array<uint32_t, kDFlash2MaxBatchTokens> verify_tokens{};
        for (int s = 0; s < S; ++s) {
            verify_tokens[s * K + 0] = inputs[s].token;
            for (int d = 0; d < n_draft; ++d) {
                const int32_t dt = hv_draft_tokens_[s * n_draft + d];
                verify_tokens[s * K + 1 + d] = (dt >= 0 && static_cast<uint32_t>(dt) < kVocab)
                    ? static_cast<uint32_t>(dt)
                    : 0u;
            }
        }
        std::vector<int32_t> local_cands;
        std::vector<float> local_probs;
        if (any_non_greedy) {
            local_cands.assign(hv_cand_ids_, hv_cand_ids_ + size_t(total_draft) * kDFlash2SelectorTopK);
            local_probs.assign(hv_draft_probs_, hv_draft_probs_ + size_t(total_draft) * kDFlash2SelectorTopK);
        }

        // 2. Ensure KV pages for all S sessions & kick off deduplicated 16-thread async PLE fetch across all V = S*K tokens.
        std::vector<std::pair<uint32_t, uint32_t>> page_reqs;
        page_reqs.reserve(static_cast<size_t>(S));
        std::array<qwen4::PleTokenHistory, kMaxSessions> saved_hist{};
        std::array<int32_t, kDFlash2MaxBatchTokens * kPleNumHeads> row_ids{};
        for (int s = 0; s < S; ++s) {
            const uint32_t sid = sess_ids[s];
            page_reqs.emplace_back(sid, pos0_s[s] + static_cast<uint32_t>(K));
            saved_hist[s] = ple_hist_[sid];
            qwen4::PleTokenHistory tmp_hist = saved_hist[s];
            std::array<int32_t, kDFlash2BlockSize> tok_i32{};
            for (int t = 0; t < K; ++t) tok_i32[t] = static_cast<int32_t>(verify_tokens[s * K + t]);
            qwen4::compute_ple_row_ids(tok_i32.data(), K, tmp_hist, ple_cfg_,
                                       row_ids.data() + size_t(s * K) * kPleNumHeads);
        }
        ensure_kv_pages_batch(page_reqs);

        valid_logits_ = false;
        batch_rows_ = 0u;
        PleDrainGuard ple_guard;
        try {
            const auto ple_t0 = dflash2_profile_enabled_
                ? std::chrono::steady_clock::now()
                : std::chrono::steady_clock::time_point{};
            const uint64_t ple_gen = start_ple_fetch_verify(row_ids.data(), V, hv_ple_emb_);
            if (ple_gen != 0) ple_guard.arm(ple_pool_.get(), ple_gen);

            if (dflash2_commit_pending_) {
                hip_check(hipStreamWaitEvent(stream_.s, ev_commit_done_.e, 0), "batch verify wait prev commit");
            }

            for (int i = 0; i < V; ++i) hv_tokens_[i] = verify_tokens[i];
            for (int s = 0; s < S; ++s) {
                hv_pos0_[s] = pos0_s[s];
                hv_sess_ids_[s] = sess_ids[s];
            }
            hip_check(hipMemcpyAsync(dv_tokens_, hv_tokens_, size_t(V) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch verify tokens H2D");
            hip_check(hipMemcpyAsync(dv_pos0_, hv_pos0_, size_t(S) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch verify pos0 H2D");
            hip_check(hipMemcpyAsync(dv_sess_ids_, hv_sess_ids_, size_t(S) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_.s), "batch verify sids H2D");

            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_start_.e, stream_.s), "df batch verify start");
            }
            launch_or_capture_verify_batch_a(sess_ids.data(), S, K);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_l0_done_.e, stream_.s), "df batch l0 done");
            }

            finish_ple_fetch_and_h2d_verify(ple_gen, V, hv_ple_emb_, dv_ple_emb_);
            if (dflash2_profile_enabled_) {
                const auto ple_t1 = std::chrono::steady_clock::now();
                dflash2_sum_ple_fetch_ms_ += std::chrono::duration<double, std::milli>(ple_t1 - ple_t0).count();
            }
            ple_guard.disarm();
            hip_check(hipStreamWaitEvent(stream_.s, ev_ple_h2d_done_.e, 0), "batch verify wait ple h2d");
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_l1_start_.e, stream_.s), "df batch l1 start");
            }

            launch_or_capture_verify_batch_b(sess_ids.data(), S, K, /*want_logits=*/true, /*want_argmax=*/all_fast_greedy);
            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_verify_end_.e, stream_.s), "df batch verify end");
            }
            hip_check(hipEventRecord(ev_verify_done_.e, stream_.s), "record batch verify_done");

            if (all_fast_greedy) {
                for (int i = 0; i < V; ++i) hv_next_[i] = -1;
                hip_check(hipMemcpyAsync(hv_next_, dv_next_, size_t(V) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "batch verify argmax D2H");
            } else {
                const uint64_t need_bytes = uint64_t(dv_max_verify_tokens_) * kVocab * sizeof(float);
                if (!hv_verify_logits_buf_.p || hv_verify_logits_buf_.bytes < need_bytes) {
                    hv_verify_logits_buf_ = PinnedBuffer(need_bytes);
                }
                hip_check(hipMemcpyAsync(hv_verify_logits_buf_.p, dv_logits_,
                                         size_t(V) * kVocab * sizeof(float),
                                         hipMemcpyDeviceToHost, stream_.s), "batch verify logits D2H");
            }
            hip_check(hipStreamSynchronize(stream_.s), "batch verify sync");
            dflash2_commit_pending_ = false;

            if (dflash2_profile_enabled_) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, ev_df_verify_start_.e, ev_df_verify_end_.e) == hipSuccess) {
                    dflash2_sum_verify_ms_ += static_cast<double>(ms);
                }
                float stall_ms = 0.0f;
                if (hipEventElapsedTime(&stall_ms, ev_df_l0_done_.e, ev_df_l1_start_.e) == hipSuccess) {
                    dflash2_sum_ple_stall_ms_ += static_cast<double>(stall_ms);
                }
            }

            // 3. Independent per-session lossless acceptance (100% parity with B=1 non-drafter!).
            std::vector<std::vector<uint32_t>> emitted_all(static_cast<size_t>(S));
            std::array<int32_t, kMaxSessions> n_accept_arr{};
            std::array<uint32_t, kMaxSessions> new_pos_arr{};
            std::array<bool, kMaxSessions> stopped_arr{};
            uint64_t round_drafted = 0;
            uint64_t round_accepted = 0;
            uint64_t round_emitted = 0;
            bool all_continue = true;
            uint32_t next_min_ctx_rem = std::numeric_limits<uint32_t>::max();

            for (int s = 0; s < S; ++s) {
                const uint32_t sid = sess_ids[s];
                const uint32_t mrem = max_rem[s];
                const uint32_t k_dr = static_cast<uint32_t>(n_draft);
                auto& emitted = emitted_all[s];
                uint32_t accepted_drafts = 0;
                bool stopped_eos = false;

                if (all_fast_greedy) {
                    emitted.reserve(std::min<uint32_t>(static_cast<uint32_t>(K), mrem));
                    const int32_t* s_next = hv_next_ + s * K;
                    for (int t = 0; t < K; ++t) {
                        if (s_next[t] < 0 || s_next[t] >= static_cast<int32_t>(kVocab)) {
                            throw std::runtime_error("nonfinite Qwen4-35B batch DFlash 2 verify logits");
                        }
                    }
                    const uint32_t check_n = std::min<uint32_t>(k_dr, (mrem > 0u) ? (mrem - 1u) : 0u);
                    bool all_matched = true;
                    for (uint32_t i = 0; i < check_n; ++i) {
                        const uint32_t t_i = static_cast<uint32_t>(s_next[i]);
                        emitted.push_back(t_i);
                        if (is_stop(t_i)) {
                            stopped_eos = true;
                            all_matched = false;
                            break;
                        }
                        if (t_i == verify_tokens[s * K + i + 1u]) {
                            ++accepted_drafts;
                        } else {
                            all_matched = false;
                            break;
                        }
                    }
                    if (all_matched && emitted.size() < mrem && check_n < static_cast<uint32_t>(K)) {
                        const uint32_t bonus = static_cast<uint32_t>(s_next[check_n]);
                        emitted.push_back(bonus);
                        if (is_stop(bonus)) stopped_eos = true;
                    }
                } else {
                    const float* s_logits = static_cast<const float*>(hv_verify_logits_buf_.p) + size_t(s * K) * kVocab;
                    const int32_t* s_cands = any_non_greedy
                        ? (local_cands.data() + size_t(s * n_draft) * kDFlash2SelectorTopK)
                        : nullptr;
                    const float* s_probs = any_non_greedy
                        ? (local_probs.data() + size_t(s * n_draft) * kDFlash2SelectorTopK)
                        : nullptr;
                    const auto cpu_res = dflash2_verify_logits_cpu(
                        s_logits,
                        static_cast<uint32_t>(K),
                        verify_tokens.data() + s * K,
                        k_dr,
                        mrem,
                        s_cands,
                        s_probs,
                        session_sampling_[sid],
                        recent_tokens_[sid],
                        [this](uint32_t tok) { return is_stop(tok); },
                        pos0_s[s]);
                    emitted = std::move(cpu_res.emitted);
                    accepted_drafts = cpu_res.accepted_drafts;
                    stopped_eos = cpu_res.stopped_eos;
                }

                const uint32_t na = static_cast<uint32_t>(emitted.size());
                const uint32_t new_pos = pos0_s[s] + na;
                n_accept_arr[s] = static_cast<int32_t>(na);
                new_pos_arr[s] = new_pos;
                stopped_arr[s] = stopped_eos;

                qwen4::PleTokenHistory next_hist = saved_hist[s];
                for (uint32_t i = 0; i < na; ++i) {
                    next_hist.prev2 = next_hist.prev1;
                    next_hist.prev1 = static_cast<int32_t>(verify_tokens[s * K + i]);
                    record_recent_token(sid, verify_tokens[s * K + i]);
                }
                ple_hist_[sid] = next_hist;
                positions_[sid] = new_pos;
                sync_1d_rope_to_position(sid);
                release_trailing_kv_pages(sid, new_pos);

                round_drafted += std::min<uint32_t>(k_dr, (mrem > 0u) ? (mrem - 1u) : 0u);
                round_accepted += accepted_drafts;
                round_emitted += na;
                if (sid < dflash2_ema_accept_.size()) {
                    dflash2_ema_accept_[sid] = 0.7f * dflash2_ema_accept_[sid] + 0.3f * static_cast<float>(na);
                }
                if (stopped_eos || na >= mrem || new_pos >= options_.context) {
                    all_continue = false;
                } else {
                    next_min_ctx_rem = std::min(next_min_ctx_rem, options_.context - new_pos);
                }
            }

            dflash2_rounds_ += 1u;
            dflash2_drafted_ += round_drafted;
            dflash2_accepted_ += round_accepted;
            dflash2_emitted_ += round_emitted;

            // 4. OVERLAPPED Deferred Commit (aux_stream_) || Compacted Batch Inject + Batch Pre-Draft (stream_)!
            launch_deferred_commit_batch_async(sess_ids.data(), S, K, n_accept_arr.data());

            if (dflash2_profile_enabled_) {
                hip_check(hipEventRecord(ev_df_draft_start_.e, stream_.s), "df next batch draft start");
            }
            // Compact accepted target hidden slices into contiguous [sum(n_accept), 10240] and inject in 1 batched pass.
            std::array<DFlash2BatchInjectInput, kMaxSessions> inj_in{};
            int total_inj = 0;
            for (int s = 0; s < S; ++s) {
                const int na = n_accept_arr[s];
                inj_in[s].session = static_cast<int>(sess_ids[s]);
                inj_in[s].pos_start = static_cast<int>(pos0_s[s]);
                inj_in[s].n_tokens = na;
                if (na > 0) {
                    hip_check(hipMemcpyAsync(
                        dv_aux_compact_ + size_t(total_inj) * kDFlash2AuxInputDim,
                        dv_aux_hidden_ + size_t(s * K) * kDFlash2AuxInputDim,
                        size_t(na) * kDFlash2AuxInputDim * sizeof(float),
                        hipMemcpyDeviceToDevice, stream_.s), "compact batch aux hidden");
                    total_inj += na;
                }
            }
            if (total_inj > 0) {
                dflash2_->inject_target_hidden_batch(inj_in.data(), S, dv_aux_compact_, total_inj, stream_.s);
            }

            const int next_K = all_continue
                ? choose_dflash2_batch_block_size(sess_ids.data(), S, next_min_ctx_rem)
                : 0;
            if (all_continue && next_K >= 2) {
                std::array<DFlash2BatchSessionInput, kMaxSessions> bin{};
                for (int s = 0; s < S; ++s) {
                    const uint32_t sid = sess_ids[s];
                    const auto& sopt = session_sampling_[sid];
                    const bool g = sopt.is_greedy();
                    const uint32_t next_anchor = emitted_all[s].back();
                    bin[s].session = static_cast<int>(sid);
                    bin[s].anchor_token_id = static_cast<int>(next_anchor);
                    bin[s].pos_start = static_cast<int>(new_pos_arr[s]);
                    bin[s].greedy = g;
                    bin[s].temperature = g ? 0.0f : sopt.temperature;
                    bin[s].rng_seed = sopt.seed ^ (uint64_t(new_pos_arr[s]) * 0x9e3779b97f4a7c15ull);
                    pending_batch_draft_.sess_ids[s] = sid;
                    pending_batch_draft_.anchor_tokens[s] = next_anchor;
                    pending_batch_draft_.pos0[s] = new_pos_arr[s];
                    pending_batch_draft_.greedy[s] = g;
                    pending_batch_draft_.temperature[s] = g ? 0.0f : sopt.temperature;
                }
                const int next_total_draft = S * (next_K - 1);
                launch_batch_draft(bin, S, next_K, any_non_greedy);
                if (dflash2_profile_enabled_) {
                    hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df next batch draft end");
                    dflash2_draft_ev_armed_ = true;
                }
                hip_check(hipMemcpyAsync(hv_draft_tokens_, dv_draft_tokens_,
                                         size_t(next_total_draft) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream_.s), "batch predraft tokens D2H");
                if (any_non_greedy) {
                    hip_check(hipMemcpyAsync(hv_cand_ids_, dflash2_->last_cand_ids_device(),
                                             size_t(next_total_draft) * kDFlash2SelectorTopK * sizeof(int32_t),
                                             hipMemcpyDeviceToHost, stream_.s), "batch predraft cands D2H");
                    hip_check(hipMemcpyAsync(hv_draft_probs_, dv_draft_probs_,
                                             size_t(next_total_draft) * kDFlash2SelectorTopK * sizeof(float),
                                             hipMemcpyDeviceToHost, stream_.s), "batch predraft probs D2H");
                }
                hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "record batch predraft done");
                dflash2_draft_pending_ = true;
                pending_batch_draft_.valid = true;
                pending_batch_draft_.n_sessions = S;
                pending_batch_draft_.block_size = next_K;
            } else {
                if (dflash2_profile_enabled_) {
                    hip_check(hipEventRecord(ev_df_draft_end_.e, stream_.s), "df batch inject end");
                    dflash2_draft_ev_armed_ = true;
                }
                hip_check(hipEventRecord(ev_draft_done_.e, stream_.s), "record batch inject done");
                dflash2_draft_pending_ = true;
            }

            if (dflash2_profile_enabled_) {
                const auto round_t1 = std::chrono::steady_clock::now();
                dflash2_sum_round_ms_ += std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
            }
            return emitted_all;
        } catch (...) {
            for (int s = 0; s < S; ++s) {
                ple_hist_[sess_ids[s]] = saved_hist[s];
                failed_sessions_[sess_ids[s]] = true;
            }
            dflash2_commit_pending_ = false;
            dflash2_draft_pending_ = false;
            dflash2_draft_ev_armed_ = false;
            (void)hipStreamSynchronize(stream_.s);
            (void)hipStreamSynchronize(aux_stream_.s);
            throw;
        }
    }

    void dump_dflash2_profile_if_requested() const {
        if (!dflash2_profile_enabled_ || dflash2_rounds_ == 0u) return;
        const double r = static_cast<double>(dflash2_rounds_);
        const double tau = static_cast<double>(dflash2_emitted_) / r;
        const double acc = (dflash2_drafted_ > 0u)
            ? (100.0 * static_cast<double>(dflash2_accepted_) / static_cast<double>(dflash2_drafted_))
            : 0.0;
        const double t_ver = dflash2_sum_verify_ms_ / r;
        const double t_drf = dflash2_sum_draft_ms_ / r;
        const double t_rnd = dflash2_sum_round_ms_ / r;
        const double t_ple_f = dflash2_sum_ple_fetch_ms_ / r;
        const double t_ple_s = dflash2_sum_ple_stall_ms_ / r;
        const double tps = (t_rnd > 0.0) ? (tau * 1000.0 / t_rnd) : 0.0;
        std::fprintf(
            stderr,
            "[Qwen4-DFlash2-Profile] rounds=%llu emitted=%llu tau=%.3f accept=%.1f%% "
            "T_verify=%.3f ms T_draft=%.3f ms PLE_fetch=%.3f ms PLE_stall=%.3f ms "
            "T_round=%.3f ms => %.1f tok/s\n",
            static_cast<unsigned long long>(dflash2_rounds_),
            static_cast<unsigned long long>(dflash2_emitted_),
            tau, acc, t_ver, t_drf, t_ple_f, t_ple_s, t_rnd, tps);
    }

    // ========================================================================
    // Profile JSON / Summary Export
    // ========================================================================

    void dump_profile_if_requested() const {
        if (!profile_.op_profile_enabled && !profile_.summary_enabled && profile_.json_path.empty()) return;
        const double n = profile_.decode_steps ? static_cast<double>(profile_.decode_steps) : 1.0;
        const double hc = profile_.sum_hc_us / n;
        const double gdn_lin = profile_.sum_gdn_lin_us / n;
        const double gdn_rec = profile_.sum_gdn_rec_us / n;
        const double gdn = gdn_lin + gdn_rec;
        const double qsa_lin = profile_.sum_qsa_lin_us / n;
        const double qsa_attn = profile_.sum_qsa_attn_us / n;
        const double qsa = qsa_lin + qsa_attn;
        const double router = profile_.sum_router_us / n;
        const double moe = profile_.sum_moe_us / n;
        const double shexp = profile_.sum_shexp_us / n;
        const double lm = profile_.sum_lm_head_us / n;
        const double ple_gpu = profile_.sum_ple_gpu_us / n;
        const double embed = profile_.sum_embed_us / n;
        const double sample = profile_.sum_sample_us / n;
        const double step_gpu = profile_.sum_step_gpu_us / n;
        const double step_wall = profile_.sum_step_wall_us / n;
        const double tracked = hc + gdn + qsa + router + moe + shexp + lm + ple_gpu + embed + sample;
        const double overhead = profile_.op_profile_enabled ? std::max(0.0, step_wall - tracked)
                                                            : std::max(0.0, step_wall - step_gpu);

        const double stall_p50 = Qwen4ProfileStats::percentile(profile_.ple_stall_wait_us, 0.50);
        const double stall_p99 = Qwen4ProfileStats::percentile(profile_.ple_stall_wait_us, 0.99);
        const double stall_mean = Qwen4ProfileStats::mean_of(profile_.ple_stall_wait_us);
        const double fetch_p50 = Qwen4ProfileStats::percentile(profile_.ple_host_fetch_us, 0.50);
        const double fetch_p99 = Qwen4ProfileStats::percentile(profile_.ple_host_fetch_us, 0.99);

        if (profile_.summary_enabled) {
            std::fprintf(stderr,
                         "[Qwen4-Profile] steps=%llu graph=%d unified=%d act=%s moe_preq=%d qsa_fused=%d out_soa=%d mall_nt=%d iq3s_nt=%d hc_epi=%d gdn_bf16=%d ple_cache_mib=%llu (hits=%llu misses=%llu) staged_ple_graph_steps=%llu\n"
                         "  step_gpu=%.1f us  step_wall=%.1f us  PLE_stall_p50=%.2f us p99=%.2f us  PLE_fetch_p50=%.2f us p99=%.2f us\n",
                         static_cast<unsigned long long>(profile_.decode_steps),
                         use_graph_ ? 1 : 0,
                         (h_ple_mailbox_ != nullptr && eager_decode_layer_mask() == 0u) ? 1 : 0,
                         act_mode_name_qwen4(act_mode_),
                         moe_down_prequant_ ? 1 : 0,
                         use_qsa_fused_ ? 1 : 0,
                         w_output_is_soa_ ? 1 : 0,
                         use_mall_nt_ ? 1 : 0,
                         use_moe_iq3s_nt_ ? 1 : 0,
                         use_hc_epilogue_ ? 1 : 0,
                         use_gdn_state_bf16_ ? 1 : 0,
                         static_cast<unsigned long long>(options_.ple_cache_mib),
                         static_cast<unsigned long long>(ple_cache_.hits()),
                         static_cast<unsigned long long>(ple_cache_.misses()),
                         static_cast<unsigned long long>(profile_.staged_ple_graph_steps),
                         step_gpu, step_wall, stall_p50, stall_p99, fetch_p50, fetch_p99);
            if (profile_.op_profile_enabled) {
                std::fprintf(stderr,
                             "  HC=%.1f  GDN=%.1f (lin=%.1f rec=%.1f)  QSA=%.1f (lin=%.1f attn=%.1f)  Router=%.1f  MoE=%.1f  SharedExp=%.1f  LMHead=%.1f  PLE_GPU=%.1f  Embed=%.1f  Sample=%.1f  Sum=%.1f  Overhead=%.1f us\n",
                             hc, gdn, gdn_lin, gdn_rec, qsa, qsa_lin, qsa_attn,
                             router, moe, shexp, lm, ple_gpu, embed, sample, tracked, overhead);
            }
        }

        if (!profile_.json_path.empty()) {
            std::ofstream out(profile_.json_path);
            if (out) {
                out << "{\n"
                    << "  \"decode_steps\": " << profile_.decode_steps << ",\n"
                    << "  \"graph\": " << (use_graph_ ? "true" : "false") << ",\n"
                    << "  \"staged_ple_graph_steps\": " << profile_.staged_ple_graph_steps << ",\n"
                    << "  \"op_profile\": " << (profile_.op_profile_enabled ? "true" : "false") << ",\n"
                    << "  \"act_mode\": \"" << act_mode_name_qwen4(act_mode_) << "\",\n"
                    << "  \"ple_cache_mib\": " << options_.ple_cache_mib << ",\n"
                    << "  \"ple_cache_hits\": " << ple_cache_.hits() << ",\n"
                    << "  \"ple_cache_misses\": " << ple_cache_.misses() << ",\n"
                    << "  \"step_gpu_us\": " << step_gpu << ",\n"
                    << "  \"step_wall_us\": " << step_wall << ",\n"
                    << "  \"ple_stall_wait_p50_us\": " << stall_p50 << ",\n"
                    << "  \"ple_stall_wait_p99_us\": " << stall_p99 << ",\n"
                    << "  \"ple_stall_wait_mean_us\": " << stall_mean << ",\n"
                    << "  \"ple_host_fetch_p50_us\": " << fetch_p50 << ",\n"
                    << "  \"ple_host_fetch_p99_us\": " << fetch_p99 << ",\n"
                    << "  \"ops_us\": {\n"
                    << "    \"HC\": " << hc << ",\n"
                    << "    \"GDN\": " << gdn << ",\n"
                    << "    \"GDN_lin\": " << gdn_lin << ",\n"
                    << "    \"GDN_rec\": " << gdn_rec << ",\n"
                    << "    \"QSA_Attn\": " << qsa << ",\n"
                    << "    \"QSA_lin\": " << qsa_lin << ",\n"
                    << "    \"QSA_kernel\": " << qsa_attn << ",\n"
                    << "    \"Router\": " << router << ",\n"
                    << "    \"MoE\": " << moe << ",\n"
                    << "    \"SharedExp\": " << shexp << ",\n"
                    << "    \"LM_Head\": " << lm << ",\n"
                    << "    \"PLE_GPU\": " << ple_gpu << ",\n"
                    << "    \"Embed\": " << embed << ",\n"
                    << "    \"Sample\": " << sample << ",\n"
                    << "    \"Overhead\": " << overhead << "\n"
                    << "  }\n"
                    << "}\n";
            }
        }
    }

    // ========================================================================
    // Member State
    // ========================================================================

    ModelOptions options_{};
    ModelInspection inspection_{};
    std::unique_ptr<qwen4::ExpertOffload> offload_;
    qwen4::VisionExpertLender vision_lender_{};
    uint64_t vision_borrow_target_bytes_ = 0;
    bool vision_lender_want_vmm_planes_ = false;
    uint32_t used_page_end_ = 0;
    std::unique_ptr<CpuMoePool> expert_cpu_;
    std::unique_ptr<qwen4::CpuExpertBatch> cpu_batch_;
    HipStreamGuard dma_stream_;
    HipEventGuard ev_cpu_input_;
    HipEventGuard ev_pf_off_ready_;
    std::array<HipEventGuard, 2> ev_dma_ready_{};
    std::array<HipEventGuard, 2> ev_dma_done_{};
    std::array<bool, 2> pf_dma_buf_used_{};
    DevBuffer offload_meta_arena_;
    int32_t* d_perm_ = nullptr;
    uint32_t* d_expert_hits_ = nullptr;
    uint32_t* d_hot_count_ = nullptr;
    uint32_t* d_has_cold_ = nullptr;
    int32_t* d_perm_ids_ = nullptr;
    uint32_t* d_step_seq_ = nullptr;
    uint32_t* d_timeout_flag_ = nullptr;
    float* d_cold_outputs_ = nullptr;
    PinnedBuffer offload_ctrl_pinned_;
    uint32_t* h_offload_timeout_ = nullptr;
    int32_t* h_pf_cold_offsets_ = nullptr;
    DevBuffer route_counter_arena_;
    uint32_t* d_decode_hits_banks_ = nullptr;
    uint32_t* d_prefill_hits_banks_ = nullptr;
    qwen4::RouteCounterCtrl* d_decode_route_ctrl_ = nullptr;
    qwen4::RouteCounterCtrl* d_prefill_route_ctrl_ = nullptr;
    PinnedBuffer route_ctrl_pinned_;
    uint32_t* h_decode_hits_snap_ = nullptr;
    uint32_t* h_prefill_hits_snap_ = nullptr;
    qwen4::RouteCounterCtrl* h_decode_route_ctrl_ = nullptr;
    qwen4::RouteCounterCtrl* h_prefill_route_ctrl_ = nullptr;
    int32_t* h_online_perm_row_ = nullptr;
    HipEventGuard ev_decode_compute_done_;
    HipEventGuard ev_decode_hits_snap_;
    bool decode_hits_snap_recorded_ = false;
    uint32_t decode_active_bank_ = 0u;
    uint32_t decode_snap_step_accum_ = 0u;
    uint64_t offload_graph_cold_mask_ = 0u;
    uint64_t offload_graph_perm_mask_ = 0u;
    bool prefill_in_progress_ = false;
    bool in_prefill_phase_ = false;
    std::atomic<uint64_t> mb_cpu_assign_{0u};
    std::atomic<uint64_t> mb_tok_layers_with_cpu_{0u};
    uint64_t eager_step_cpu_assign_ = 0u;
    uint64_t eager_step_tl_cpu_ = 0u;
    uint64_t eager_step_counted_routes_ = 0u;
    DevBuffer pf_stage_arena_;
    std::array<std::array<uint8_t*, 3>, 2> d_pf_stage_{};
    qwen4::Qwen4OffloadMailboxLayer* h_offload_mailbox_ = nullptr;
    qwen4::Qwen4OffloadMailboxLayer* d_offload_mailbox_ = nullptr;
    bool offload_mailbox_enabled_ = false;
    bool has_mixed_moe_gate_up_ = false;
    std::atomic<bool> mb_stop_{false};
    std::atomic<bool> mb_active_{false};
    std::atomic<bool> mb_busy_{false};
    std::atomic<uint32_t> mb_sleeping_{0u};
    std::mutex mb_mu_;
    std::condition_variable mb_cv_;
    std::thread mb_thread_;
    std::array<float, 4 * kH> mb_in_f32_{};
    std::array<float, 4 * kExpertsUsed * kH> mb_out_f32_{};
    std::atomic<uint64_t> cpu_expert_calls_{0u};
    quant::GemvActMode act_mode_ = quant::GemvActMode::f16_fdot2;
    bool use_graph_ = true;
    bool use_unified_graph_ = true;
    bool use_concurrent_ = true;
    bool use_qsa_concurrent_ = false;
    bool use_qsa_fused_ = true;
    bool use_hc_1launch_ = true;
    bool use_fused_rtr_shexp_ = true;
    bool moe_down_prequant_ = false;
    bool moe_prefill_scatter_ = true;
    bool moe_gpu_bucket_ = true;
    bool use_batch_moe_bucket_ = false;
    bool use_batch_moe_bucket_f16_ = true;
    bool use_moe_down_gather_ = false;
    bool gdn_fast_wmma_ = true;
    bool use_moe_pf_f16_ = true;
    bool use_hc_f16_ = true;
    bool use_hc_gate_f16_ = true;
    bool use_blas_f16_in_ = true;
    bool use_router_fp32_ = true;
    bool use_pf_concurrent_shexp_ = true;
    bool use_output_soa_ = true;
    bool use_dense_soa_ = true;
    bool use_mall_nt_ = true;
    bool use_moe_b1_nt_ = true;
    bool use_moe_iq3s_nt_ = true;
    bool use_ple_fp32_ = true;
    bool use_mailbox_overlap_ = true;
    bool online_promo_enabled_ = false;
    uint32_t decode_snap_steps_ = 16u;
    uint32_t allres_sample_mask_ = 7u;
    uint32_t prefill_warm_cap_ = 8u;
    bool use_hc_epilogue_ = false;
    bool use_gdn_state_bf16_ = false;
    bool w_output_is_soa_ = false;
    double wall_clock_khz_ = 100000.0;
    uint32_t ple_step_seq_ = 0u;
    std::atomic<bool> healthy_{false};

    HipStreamGuard stream_;
    HipStreamGuard aux_stream_;
    HipStreamGuard ple_h2d_stream_;
    HipEventGuard ev_fork_;
    HipEventGuard ev_join_;
    HipEventGuard ev_l0_done_;
    HipEventGuard ev_ple_h2d_done_;
    HipEventGuard ev_staged_ple_fork_;
    std::array<HipEventGuard, 2> ev_pf_ple_h2d_done_{};
    std::array<HipEventGuard, 2> ev_pf_tok_h2d_{};
    HipEventGuard ev_ple_consumed_;
    HipEventGuard ev_l1_start_;
    HipEventGuard ev_step_start_;
    HipEventGuard ev_step_end_;
    struct PendingOpTiming {
        double* bucket_us = nullptr;
        hipEvent_t ev_a = nullptr;
        hipEvent_t ev_b = nullptr;
    };
    std::vector<HipEventGuard> op_ev_pool_;
    size_t op_ev_used_ = 0u;
    std::vector<PendingOpTiming> pending_op_timings_;

    // Weights
    DevBuffer weight_arena_;
    quant::TensorRef w_token_embd_{};
    const float* w_output_hc_norm_ = nullptr;
    quant::TensorRef w_output_hc_down_{};
    quant::TensorRef w_output_hc_up_{};
    quant::TensorRef w_output_{};
    LoraDevicePair output_lora_;
    DevBuffer output_lora_z_;
    std::array<LayerWeightsQwen4, kTrunkLayers> layers_{};

    // PLE Host Streaming & Optional Bounded Cache
    qwen4::PleHashConfig ple_cfg_{};
    quant::GgmlType ple_dtype_ = quant::GgmlType::IQ4_NL;
    size_t ple_read_bytes_ = qwen4::kPleRowBytesIq4Nl;
    int ple_blk_elems_ = 32;
    BoundedPleRowCache ple_cache_;
    std::unique_ptr<AsyncPlePool> ple_pool_;
    std::vector<AsyncPlePool::MissJob> ple_miss_jobs_;
    std::vector<uint8_t> ple_miss_raw_;
    std::vector<uint64_t> pf_ple_sorted_u64_;
    std::vector<int32_t> pf_ple_unique_ids_;
    std::vector<uint32_t> pf_ple_unique_group_off_;
    std::chrono::steady_clock::time_point ple_fetch_t0_{};

    // Per-session recurrent GDN + PLE + QSA tail state
    DevBuffer state_arena_;
    uint64_t gdn_s_layer_bytes_ = 0;
    uint64_t gdn_conv_layer_bytes_ = 0;
    uint64_t ple_conv_state_bytes_ = 0;
    uint64_t qsa_tail_layer_bytes_ = 0;
    uint64_t session_state_stride_ = 0;

    // Full-attention KV + Compact QSA Indexer cache
    DevBuffer kv_arena_;
    DevBuffer bms_stage_arena_;
    KvFormat kv_k_fmt_ = KvFormat::f16;
    KvFormat kv_v_fmt_ = KvFormat::f16;
    bool paged_kv_ = false;
    uint32_t max_blocks_ = 0;
    uint32_t total_kv_pages_ = 0;
    uint32_t page_table_stride_ = 0;
    int32_t* d_page_table_ = nullptr;
    std::vector<int32_t> h_page_table_;
    std::vector<int32_t> free_kv_pages_;
    std::vector<std::vector<int32_t>> session_pages_;
    std::array<void*, kFullAttnLayers> paged_k_layers_{};
    std::array<void*, kFullAttnLayers> paged_v_layers_{};
    std::array<uint16_t*, kFullAttnLayers> paged_idx_layers_{};
    std::array<uint16_t*, kFullAttnLayers> paged_bms_mu_k_{};
    std::array<uint16_t*, kFullAttnLayers> paged_bms_mu_v_{};
    std::array<uint8_t*, kFullAttnLayers> paged_bms_sealed_{};
    std::array<std::array<void*, kFullAttnLayers>, kMaxSessions> linear_k_layers_{};
    std::array<std::array<void*, kFullAttnLayers>, kMaxSessions> linear_v_layers_{};
    std::array<std::array<uint16_t*, kFullAttnLayers>, kMaxSessions> linear_idx_layers_{};
    std::array<std::array<uint16_t*, kFullAttnLayers>, kMaxSessions> linear_bms_mu_k_{};
    std::array<std::array<uint16_t*, kFullAttnLayers>, kMaxSessions> linear_bms_mu_v_{};
    std::array<std::array<uint8_t*, kFullAttnLayers>, kMaxSessions> linear_bms_sealed_{};
    uint64_t bms_sealed_layer_bytes_ = 0;

    // Decode workspace
    DevBuffer decode_arena_;
    PinnedBuffer decode_pinned_;
    int qsa_decode_splits_ = 16;
    size_t qsa_decode_ws_bytes_ = 0;
    size_t qsa_batch_decode_ws_bytes_ = 0;
    size_t sample_ws_bytes_ = 0;
    uint32_t* d_tokens_ = nullptr;
    uint32_t* d_positions_ = nullptr;
    uint32_t* d_sess_ids_ = nullptr;
    int32_t* d_next_ = nullptr;
    int32_t* d_zero_ids_ = nullptr;
    float* d_embed_ = nullptr;
    float* d_res_hc_ = nullptr;
    float* d_hc_xn_ = nullptr;
    quant::BlockQ8_1* d_hc_xn_q8_ = nullptr;
    __half* d_hc_xn_f16_ = nullptr;
    float* d_hc_inv_rms_ = nullptr;
    float* d_hc_lo_inject_ = nullptr;
    float* d_hc_lo_silu_ = nullptr;
    float* d_hc_gate_ = nullptr;
    float* d_hc_inject_ = nullptr;
    uint32_t* d_hc_grid_bar_ = nullptr;
    float* d_hc_rms_sq_ = nullptr;
    int8_t* d_hc_yq8_qs_ = nullptr;
    float* d_hc_yq8_d_ = nullptr;
    __half* d_hc_yf16_ = nullptr;
    float* d_mixed_ = nullptr;
    quant::BlockQ8_1* d_mixed_q8_ = nullptr;
    __half* d_mixed_f16_ = nullptr;
    float* d_block_out_ = nullptr;
    float* d_ple_emb_ = nullptr;
    float* d_ple_key_ = nullptr;
    float* d_ple_val_ = nullptr;
    float* d_ple_gated_ = nullptr;
    float* d_ple_normed_ = nullptr;
    float* d_qkvz_ = nullptr;
    float* d_ba_ = nullptr;
    float* d_gdn_q_ = nullptr;
    float* d_gdn_k_ = nullptr;
    float* d_gdn_v_ = nullptr;
    float* d_gdn_beta_ = nullptr;
    float* d_gdn_gate_ = nullptr;
    float* d_gdn_o_ = nullptr;
    float* d_gdn_out_ = nullptr;
    float* d_gdn_head_sq_ = nullptr;
    uint32_t* d_gdn_head_done_ = nullptr;
    uint32_t* d_gdn_qk_done_ = nullptr;
    quant::BlockQ8_1* d_gdn_out_q8_ = nullptr;
    __half* d_gdn_out_f16_ = nullptr;
    float* d_qsa_k_ = nullptr;
    float* d_qsa_v_ = nullptr;
    float* d_qsa_q_ = nullptr;
    float* d_qsa_gate_ = nullptr;
    float* d_qsa_idx_q_raw_ = nullptr;
    float* d_qsa_idx_k_raw_ = nullptr;
    float* d_qsa_idx_q_ = nullptr;
    float* d_qsa_attn_out_ = nullptr;
    quant::BlockQ8_1* d_attn_out_q8_ = nullptr;
    __half* d_attn_out_f16_ = nullptr;
    void* d_qsa_ws_ = nullptr;
    void* d_qsa_batch_ws_ = nullptr;
    float* d_router_logits_ = nullptr;
    uint32_t* d_router_done_cnt_ = nullptr;
    uint32_t* d_rtr_shexp_bar_ = nullptr;
    int32_t* d_top_ids_ = nullptr;
    float* d_top_weights_ = nullptr;
    int32_t* d_expert_offsets_ = nullptr;
    int32_t* d_sorted_tok_ = nullptr;
    float* d_sorted_weights_ = nullptr;
    int32_t* d_slot_to_sorted_ = nullptr;
    int32_t* d_active_experts_ = nullptr;
    int32_t* d_num_active_ = nullptr;
    float* d_moe_hidden_ = nullptr;
    quant::BlockQ8_1* d_moe_hidden_q8_ = nullptr;
    __half* d_moe_hidden_f16_ = nullptr;
    float* d_moe_down_out_ = nullptr;
    float* d_shexp_gate_scalar_ = nullptr;
    float* d_shexp_hidden_ = nullptr;
    __half* d_shexp_hidden_f16_ = nullptr;
    float* d_shexp_gate_proj_ = nullptr;
    float* d_shexp_up_proj_ = nullptr;
    float* d_shexp_down_out_ = nullptr;
    float* d_logits_ = nullptr;
    void* d_sample_ws_ = nullptr;
    gpu::SampleConfig* d_sample_cfgs_ = nullptr;
    uint32_t* d_pen_ids_ = nullptr;
    uint32_t* d_pen_counts_ = nullptr;
    uint32_t* d_pen_lens_ = nullptr;
    float* d_rep_pen_ = nullptr;
    float* d_pres_pen_ = nullptr;
    float* d_freq_pen_ = nullptr;

    uint32_t* h_tokens_ = nullptr;
    uint32_t* h_positions_ = nullptr;
    uint32_t* h_sess_ids_ = nullptr;
    int32_t* h_next_ = nullptr;
    float* h_ple_emb_ = nullptr;
    CoherentMappedBuffer ple_mailbox_buf_;
    qwen4::PleCoherentMailbox* h_ple_mailbox_ = nullptr;
    qwen4::PleCoherentMailbox* d_ple_mailbox_ = nullptr;
    std::array<float, kH> h_ple_f32_staging_{};

    // Prefill workspace
    uint32_t pf_cap_ = 0;
    std::unique_ptr<quant::QuantBlas> quant_blas_;
    DevBuffer prefill_arena_;
    PinnedBuffer prefill_pinned_;
    size_t pf_qsa_ws_bytes_ = 0;
    uint32_t* pf_tokens_ = nullptr;
    float* pf_embed_ = nullptr;
    float* pf_res_hc_ = nullptr;
    float* pf_hc_xn_ = nullptr;
    __half* pf_hc_xn_f16_ = nullptr;
    float* pf_hc_lo_inject_ = nullptr;
    float* pf_hc_lo_silu_ = nullptr;
    __half* pf_hc_lo_f16_ = nullptr;
    float* pf_hc_gate_ = nullptr;
    __half* pf_hc_gate_f16_ = nullptr;
    float* pf_hc_inject_ = nullptr;
    float* pf_mixed_ = nullptr;
    __half* pf_mixed_f16_ = nullptr;
    quant::BlockQ8_1* pf_mixed_q8_ = nullptr;
    float* pf_block_out_ = nullptr;
    float* pf_ple_emb_ = nullptr;
    float* pf_qkvz_ = nullptr;
    float* pf_ba_ = nullptr;
    float* pf_gdn_q_ = nullptr;
    float* pf_gdn_k_ = nullptr;
    float* pf_gdn_v_ = nullptr;
    float* pf_gdn_beta_ = nullptr;
    float* pf_gdn_gate_ = nullptr;
    float* pf_gdn_o_ = nullptr;
    float* pf_gdn_out_ = nullptr;
    __half* pf_gdn_out_f16_ = nullptr;
    float* pf_router_logits_ = nullptr;
    int32_t* pf_top_ids_ = nullptr;
    float* pf_top_weights_ = nullptr;
    int32_t* pf_expert_offsets_ = nullptr;
    int32_t* pf_sorted_tok_ = nullptr;
    float* pf_sorted_weights_ = nullptr;
    int32_t* pf_slot_to_sorted_ = nullptr;
    quant::BlockQ8_1* pf_moe_inter_q8_ = nullptr;
    __half* pf_moe_inter_f16_ = nullptr;
    float* pf_moe_inter_scales_ = nullptr;
    float* pf_moe_x_or_down_ = nullptr;
    float* pf_moe_gate_ = nullptr;
    float* pf_moe_up_ = nullptr;
    float* pf_shexp_gate_scalar_ = nullptr;
    float* pf_shexp_hidden_ = nullptr;
    __half* pf_shexp_hidden_f16_ = nullptr;
    float* pf_shexp_gate_proj_ = nullptr;
    float* pf_shexp_up_proj_ = nullptr;
    float* pf_shexp_down_out_ = nullptr;
    void* pf_qsa_ws_ = nullptr;
    std::array<uint32_t*, 2> h_pf_tokens_{};
    std::array<float*, 2> h_pf_ple_emb_{};
    int32_t* h_pf_top_ids_ = nullptr;
    float* h_pf_top_weights_ = nullptr;

    // Captured B=1 & B=2..4 HIP Graphs (Unified single-stage OR Part A + Part B; 2 slots/session for offload_path bit)
    std::array<HipGraphExecGuard, kMaxSessions * 2u> graph_a_{};
    std::unordered_map<uint32_t, DecodePartBGraph> graph_b_{};
    std::unordered_map<uint32_t, HipGraphExecGuard> graph_unified_{};
    std::unordered_map<uint32_t, HipGraphExecGuard> batch_graph_a_{};
    std::unordered_map<uint64_t, DecodePartBGraph> batch_graph_b_{};

    // Opt-in DFlash 2 Speculative Engine & Verify / Overlapped Commit State (null / 0 B when OFF)
    std::unique_ptr<DFlash2Engine> dflash2_;
    DevBuffer dflash2_verify_arena_;
    PinnedBuffer dflash2_pinned_;
    PinnedBuffer hv_verify_logits_buf_;
    HipEventGuard ev_commit_done_;
    HipEventGuard ev_verify_done_;
    HipEventGuard ev_draft_done_;
    HipEventGuard ev_df_verify_start_;
    HipEventGuard ev_df_verify_end_;
    HipEventGuard ev_df_draft_start_;
    HipEventGuard ev_df_draft_end_;
    HipEventGuard ev_df_l0_done_;
    HipEventGuard ev_df_l1_start_;
    std::unordered_map<uint64_t, HipGraphExecGuard> verify_graph_a_{};
    std::unordered_map<uint64_t, HipGraphExecGuard> verify_graph_b_{};
    std::unordered_map<uint64_t, HipGraphExecGuard> commit_graph_{};
    std::vector<PendingDFlash2Draft> pending_draft_;
    PendingDFlash2BatchDraft pending_batch_draft_{};
    std::vector<float> dflash2_ema_accept_;
    int dflash2_k_mode_ = static_cast<int>(kDFlash2BlockSize);
    DFlash2VerifyConfig dflash2_verify_cfg_{};
    std::array<bool, kMaxSessions> dflash2_native_only_{};
    DFlash2Proposal* dv_proposals_ = nullptr;
    DFlash2Proposal* hv_proposals_ = nullptr;
    int32_t* dv_accept_nodes_ = nullptr;
    int32_t* hv_accept_nodes_ = nullptr;
    DFlash2VerifyTreeMetadata* dv_tree_meta_ = nullptr;
    DFlash2VerifyTreeMetadata* hv_tree_meta_ = nullptr;
    uint8_t* dv_tree_k_ = nullptr;
    uint8_t* dv_tree_v_ = nullptr;
    float* dv_tree_idx_k_ = nullptr;
    float* dv_tree_branch_ = nullptr;
    size_t dv_tree_k_stride_ = 0;
    size_t dv_tree_v_stride_ = 0;
    size_t dv_tree_idx_k_stride_ = 0;
    uint32_t dv_max_sessions_ = 1;
    uint32_t dv_max_verify_tokens_ = kDFlash2BlockSize;
    uint32_t dv_max_draft_tokens_ = kDFlash2DraftTokens;
    bool dflash2_commit_pending_ = false;
    bool dflash2_draft_pending_ = false;
    bool dflash2_draft_ev_armed_ = false;
    bool dflash2_profile_enabled_ = false;
    size_t dv_qsa_ws_bytes_ = 0;
    size_t dv_sample_ws_bytes_ = 0;
    uint32_t dv_pf_aux_cap_ = 0;
    uint32_t* dv_tokens_ = nullptr;
    uint32_t* dv_pos0_ = nullptr;
    uint32_t* dv_sess_ids_ = nullptr;
    int32_t* dv_n_accept_ = nullptr;
    int32_t* dv_next_ = nullptr;
    int32_t* dv_draft_tokens_ = nullptr;
    float* dv_draft_probs_ = nullptr;
    quant::BlockQ8_1* dv_draft_lm_q8_ = nullptr;
    __half* dv_draft_lm_f16_ = nullptr;
    void* dv_draft_topk_ws_ = nullptr;
    float* dv_embed_ = nullptr;
    float* dv_res_hc_ = nullptr;
    float* dv_hc_xn_ = nullptr;
    quant::BlockQ8_1* dv_hc_xn_q8_ = nullptr;
    __half* dv_hc_xn_f16_ = nullptr;
    float* dv_hc_inv_rms_ = nullptr;
    float* dv_hc_lo_inject_ = nullptr;
    float* dv_hc_lo_silu_ = nullptr;
    float* dv_hc_gate_ = nullptr;
    float* dv_hc_inject_ = nullptr;
    uint32_t* dv_hc_grid_bar_ = nullptr;
    float* dv_mixed_ = nullptr;
    quant::BlockQ8_1* dv_mixed_q8_ = nullptr;
    __half* dv_mixed_f16_ = nullptr;
    float* dv_block_out_ = nullptr;
    float* dv_ple_emb_ = nullptr;
    float* dv_ple_key_ = nullptr;
    float* dv_ple_val_ = nullptr;
    float* dv_ple_gated_ = nullptr;
    float* dv_ple_normed_ = nullptr;
    float* dv_qkvz_ = nullptr;
    float* dv_ba_ = nullptr;
    float* dv_gdn_q_ = nullptr;
    float* dv_gdn_o_ = nullptr;
    float* dv_gdn_out_ = nullptr;
    quant::BlockQ8_1* dv_gdn_out_q8_ = nullptr;
    __half* dv_gdn_out_f16_ = nullptr;
    float* dv_gdn_stash_ = nullptr;
    float* dv_qsa_k_ = nullptr;
    float* dv_qsa_v_ = nullptr;
    float* dv_qsa_q_ = nullptr;
    float* dv_qsa_gate_ = nullptr;
    float* dv_qsa_idx_q_raw_ = nullptr;
    float* dv_qsa_idx_k_raw_ = nullptr;
    float* dv_qsa_idx_q_ = nullptr;
    float* dv_qsa_attn_out_ = nullptr;
    quant::BlockQ8_1* dv_attn_out_q8_ = nullptr;
    __half* dv_attn_out_f16_ = nullptr;
    float* dv_qsa_tail_prev_ = nullptr;
    float* dv_qsa_idx_k_verify_ = nullptr;
    void* dv_qsa_ws_ = nullptr;
    float* dv_router_logits_ = nullptr;
    uint32_t* dv_router_done_cnt_ = nullptr;
    uint32_t* dv_rtr_shexp_bar_ = nullptr;
    int32_t* dv_top_ids_ = nullptr;
    float* dv_top_weights_ = nullptr;
    int32_t* dv_expert_offsets_ = nullptr;
    int32_t* dv_sorted_tok_ = nullptr;
    float* dv_sorted_weights_ = nullptr;
    int32_t* dv_slot_to_sorted_ = nullptr;
    int32_t* dv_active_experts_ = nullptr;
    int32_t* dv_num_active_ = nullptr;
    float* dv_moe_inter_f32_ = nullptr;
    quant::BlockQ8_1* dv_moe_inter_q8_ = nullptr;
    __half* dv_moe_inter_f16_ = nullptr;
    float* dv_moe_down_out_ = nullptr;
    float* dv_shexp_gate_scalar_ = nullptr;
    float* dv_shexp_hidden_ = nullptr;
    __half* dv_shexp_hidden_f16_ = nullptr;
    float* dv_shexp_down_out_ = nullptr;
    float* dv_aux_hidden_ = nullptr;
    float* dv_aux_compact_ = nullptr;
    float* dv_logits_ = nullptr;
    void* dv_sample_ws_ = nullptr;
    float* dv_pf_aux_ = nullptr;
    uint32_t* hv_tokens_ = nullptr;
    uint32_t* hv_pos0_ = nullptr;
    uint32_t* hv_sess_ids_ = nullptr;
    int32_t* hv_n_accept_ = nullptr;
    int32_t* hv_next_ = nullptr;
    int32_t* hv_draft_tokens_ = nullptr;
    int32_t* hv_cand_ids_ = nullptr;
    float* hv_draft_probs_ = nullptr;
    float* hv_ple_emb_ = nullptr;
    uint64_t dflash2_rounds_ = 0;
    uint64_t dflash2_drafted_ = 0;
    uint64_t dflash2_accepted_ = 0;
    uint64_t dflash2_emitted_ = 0;
    double dflash2_sum_verify_ms_ = 0.0;
    double dflash2_sum_draft_ms_ = 0.0;
    double dflash2_sum_round_ms_ = 0.0;
    double dflash2_sum_ple_fetch_ms_ = 0.0;
    double dflash2_sum_ple_stall_ms_ = 0.0;

    // Session state
    std::vector<uint32_t> positions_;
    std::vector<uint32_t> rope_pos_;
    std::vector<std::array<uint32_t, 3>> pending_pool_pos0_;
    DevBuffer mm_rope_arena_;
    uint32_t* d_pf_pos_thw_ = nullptr;
    uint32_t* d_pf_pool_pos_thw_ = nullptr;
    uint32_t* d_dec_rope_pos_ = nullptr;
    uint32_t* d_dec_pool_pos0_thw_ = nullptr;
    std::array<std::vector<uint32_t>, 2> h_pf_pos_thw_{};
    std::array<std::vector<uint32_t>, 2> h_pf_pool_pos_thw_{};
    std::array<uint32_t, kMaxSessions> h_dec_rope_pos_{};
    std::array<uint32_t, kMaxSessions * 3u> h_dec_pool_pos0_thw_{};
    std::vector<bool> failed_sessions_;
    std::vector<SamplingOptions> session_sampling_;
    std::vector<std::vector<uint32_t>> recent_tokens_;
    std::vector<qwen4::PleTokenHistory> ple_hist_;
    std::vector<uint32_t> stop_ids_;
    bool valid_logits_ = false;
    uint32_t batch_rows_ = 0u;

    // Telemetry & Profiling
    Qwen4ProfileStats profile_{};
};

} // namespace

ModelInspection inspect_qwen4_35b(const GgufReader& r, const ModelOptions& o) {
    if (!o.context || o.context > kMaxContext || !o.sessions || o.sessions > kMaxSessions) {
        throw std::invalid_argument("context must be 1..1048576 and sessions 1..4");
    }
    if (o.vision_max_tokens > 4096u) {
        throw std::invalid_argument("vision_max_tokens exceeds Qwen4-35B-A3B maximum (4096)");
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
        o.prefill_chunk > ((o.prefill_backend == PrefillBackend::wmma || o.prefill_backend == PrefillBackend::rocblas) ? 2048u : 128u)) {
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
        ? times64(kFullAttnLayers, qwen4::qsa_bms_stage_bytes()) : 0ull;
    const uint64_t session_state_total = times64(o.sessions, plus64(
        recurrent_and_ple_state_bytes_per_session(resolve_gdn_state_bf16_qwen4()), bms_stage_per_session));
    if (o.effective_paged_kv()) {
        const uint64_t pages = paged_kv_pages_for_options_qwen4(o);
        if (pages > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("Qwen4-35B global KV page count overflow");
        }
        out.global_kv_pages = static_cast<uint32_t>(pages);
        const uint64_t k_layer_bytes = aligned256(times64(pages, qwen4::qsa_kv_page_bytes(kv_k_fmt)));
        const uint64_t v_layer_bytes = aligned256(times64(pages, qwen4::qsa_kv_page_bytes(kv_v_fmt)));
        const uint64_t idx_layer_bytes = aligned256(times64(pages, qwen4::qsa_idx_pooled_page_bytes()));
        const uint64_t bms_mu_bytes = has_bms
            ? aligned256(qwen4::kv_bms_page_meta_mu_bytes(static_cast<uint32_t>(pages)))
            : 0ull;
        const uint64_t bms_seal_bytes = has_bms
            ? aligned256(qwen4::kv_bms_page_meta_sealed_bytes(static_cast<uint32_t>(pages)))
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
            ? aligned256(qwen4::kv_bms_page_meta_mu_bytes(ctx_pages))
            : 0ull;
        const uint64_t bms_seal_bytes = has_bms
            ? aligned256(qwen4::kv_bms_page_meta_sealed_bytes(ctx_pages))
            : 0ull;
        const uint64_t per_layer = plus64(
            plus64(plus64(g_k_layer, g_v_layer), idx_pool_layer),
            plus64(times64(2u, bms_mu_bytes), bms_seal_bytes));
        const uint64_t per_sess_global = times64(uint64_t(kFullAttnLayers), per_layer);
        out.kv_bytes = plus64(session_state_total, times64(uint64_t(o.sessions), per_sess_global));
    }

    const auto act_mode = resolve_act_mode_qwen4();
    const DecodeArenaLayout dec_layout = compute_decode_arena_layout(o, act_mode);
    const PrefillArenaLayout pf_layout = compute_prefill_arena_layout(o);
    out.workspace_bytes = dec_layout.total_bytes;
    if (o.prefill_backend != PrefillBackend::sequential) {
        out.workspace_bytes = plus64(out.workspace_bytes, pf_layout.total_bytes);
        out.workspace_bytes = plus64(out.workspace_bytes, quant::QuantBlas::workspace_bytes);
    }
    if (!o.dflash2_model_path.empty()) {
        const auto df_insp = inspect_dflash2(o.dflash2_model_path);
        const auto df_arena = compute_dflash2_verify_arena_layout(o, read_dflash2_verify_config(o), act_mode);
        const uint64_t df_kv_bytes = times64(uint64_t(o.sessions), df_insp.kv_bytes_per_session);
        const uint64_t max_draft_rows = std::min<uint64_t>(
            kDFlash2MaxBatchTokens, times64(uint64_t(o.sessions), uint64_t(kDFlash2DraftTokens)));
        const uint64_t df_extra_logits = (max_draft_rows > uint64_t(kDFlash2DraftTokens))
            ? times64(times64(max_draft_rows, uint64_t(df_insp.vocab_size)), sizeof(float))
            : 0ull;
        const uint64_t df_blas_bytes = (o.prefill_backend == PrefillBackend::sequential)
            ? uint64_t(quant::QuantBlas::workspace_bytes)
            : 0ull;
        const uint64_t df_weight_bytes = std::max(df_insp.total_weight_bytes, df_insp.weight_arena_bytes);
        const uint64_t df_steady_scratch = plus64(
            plus64(plus64(df_kv_bytes, df_insp.scratch_bytes), plus64(df_extra_logits, df_blas_bytes)),
            df_arena.total_bytes);
        out.mtp_weight_bytes = df_weight_bytes;
        out.mtp_scratch_bytes = std::max(df_steady_scratch, df_insp.upload_repack_bytes);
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

uint32_t recommend_paged_kv_pool_tokens_qwen4(const GgufReader& r,
                                              const ModelOptions& o,
                                              uint64_t available_bytes) {
    const uint64_t S = uint64_t(o.sessions);
    const uint64_t max_tokens = times64(S, uint64_t(o.context));
    const uint64_t max_pages = times64(S, uint64_t(kv_pages_for_tokens(o.context)));

    ModelOptions probe = o;
    probe.paged_kv = true;
    // A resident-experts-only estimate would cap the pool before elastic eviction can start.
    if (o.auto_offload && !o.offload_experts_per_layer && o.elastic_offload && env_flag_qwen4("G4_ELASTIC_OFFLOAD", true))
        probe.offload_experts_per_layer = kExperts;
    probe.kv_pool_tokens = 1u; // Guaranteed global_kv_pages == 1
    const auto base = inspect_qwen4_35b(r, probe);
    const uint64_t per_page_bytes = full_attn_and_indexer_bytes_per_page(probe);
    uint64_t offload_overhead = 0;
    if (probe.offload_experts_per_layer > 0u) {
        offload_overhead = plus64(offload_overhead, qwen4::ExpertOffload::offload_meta_device_bytes());
        if (probe.prefill_backend != PrefillBackend::sequential) {
            qwen4::ExpertOffload::Strides strides{};
            for (const auto& t : r.tensors()) {
                uint32_t layer = 0;
                std::string_view tail;
                if (parse_block_tensor(t.name, layer, tail) && layer < kTrunkLayers && is_routed_expert_tail(tail)) {
                    const unsigned p = (tail == "ffn_gate_exps.weight") ? 0u : (tail == "ffn_up_exps.weight" ? 1u : 2u);
                    strides[layer][p] = t.byte_size / kExperts;
                }
            }
            offload_overhead = plus64(offload_overhead, qwen4::ExpertOffload::prefill_dma_staging_bytes(strides, 1u));
        }
    }
    const uint64_t fixed_bytes = plus64(
        plus64(base.total_bytes() - per_page_bytes, offload_overhead),
        plus64(base.mtp_weight_bytes, base.mtp_scratch_bytes));
    if (available_bytes <= fixed_bytes || available_bytes - fixed_bytes < per_page_bytes) {
        throw std::runtime_error("insufficient device memory for even 1 paged Qwen4-35B full-attention KV page");
    }
    const uint64_t fit_pages = std::min(max_pages, (available_bytes - fixed_bytes) / per_page_bytes);
    if (fit_pages >= max_pages) {
        return static_cast<uint32_t>(max_tokens);
    }
    if (fit_pages >= S) {
        const uint64_t base_pages = fit_pages - (S - 1u);
        const uint64_t fit_tokens = std::min(max_tokens, times64(base_pages, uint64_t(kKvPageTokens)));
        return static_cast<uint32_t>(fit_tokens);
    }
    // Very tight VRAM (< S pages total): 1..S-1 tokens reserves exact fit_pages pages.
    return static_cast<uint32_t>(std::min(max_tokens, fit_pages));
}

std::unique_ptr<IModelEngine> make_qwen4_35b_engine(const GgufReader& r, ModelOptions o) {
    return std::make_unique<Qwen4_35B_Engine>(r, std::move(o));
}

} // namespace g4
