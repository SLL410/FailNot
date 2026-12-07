// DFlash 2 Draft Model GGUF inspection, dual-dtype (BF16 + Q8_0) GPU weight loader,
// per-session 2048-token circular sliding-window KV ring, and forward orchestration.
//
// Reference provenance:
//   vendor/llama.cpp commit 054a1babf3f57074b0f63f415fc34bdf13435a64 (MIT License):
//     src/models/dflash.cpp, src/models/dflash2.cpp, common/speculative.cpp.

#include "g4/models/qwen4_dflash2.hpp"
#include "g4/quant/dequant_fp16.hpp"
#include "g4/quant/gemv_decode.hpp"
#include "g4/quant/quant_blas.hpp"
#include "g4/quant/soa_repack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace g4 {
namespace {

constexpr int kInjectChunkTokens = 256;
constexpr uint64_t kUploadStagingBytes = 32ull << 20;

inline void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("DFlash2 HIP ") + ctx + ": " + hipGetErrorString(e));
    }
}

inline uint64_t align256(uint64_t n) noexcept {
    return (n + 255ull) & ~255ull;
}

struct DFlash2ScratchLayout {
    uint64_t o_tokens = 0;
    uint64_t o_h0 = 0;
    uint64_t o_h1 = 0;
    uint64_t o_norm = 0;
    uint64_t o_conv_in = 0;
    uint64_t o_dyn = 0;
    uint64_t o_q_blk = 0;
    uint64_t o_k_blk = 0;
    uint64_t o_v_blk = 0;
    uint64_t o_attn_out = 0;
    uint64_t o_wo_out = 0;
    uint64_t o_ffn_inter = 0;
    uint64_t o_compact_f32 = 0;
    uint64_t o_x_q8 = 0;
    uint64_t o_ffn_q8 = 0;
    uint64_t o_compact_q8 = 0;
    uint64_t o_attn_split_m = 0;
    uint64_t o_attn_split_l = 0;
    uint64_t o_attn_split_o = 0;
    uint64_t o_draft_params = 0;
    uint64_t o_inj_params = 0;
    uint64_t o_bdraft_params = 0;
    uint64_t o_binj_params = 0;
    uint64_t o_sel_gate = 0;
    uint64_t o_cand_ids = 0;
    uint64_t o_unary = 0;
    uint64_t o_tk_vals = 0;
    uint64_t o_tk_ids = 0;
    uint64_t o_logits = 0;
    uint64_t o_inj_c = 0;
    uint64_t o_inj_k = 0;
    uint64_t o_inj_v = 0;
    uint64_t total_bytes = 0;
};

DFlash2ScratchLayout compute_dflash2_scratch_layout() noexcept {
    DFlash2ScratchLayout s{};
    uint64_t off = 0;
    auto reserve = [&](size_t bytes) -> uint64_t {
        const uint64_t cur = off;
        off += align256(bytes);
        return cur;
    };

    constexpr size_t kMaxB = kDFlash2MaxBatchTokens; // 32
    s.o_tokens        = reserve(kMaxB * sizeof(uint32_t));
    s.o_h0            = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_h1            = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_norm          = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_conv_in       = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_dyn           = reserve(kMaxB * kDFlash2ConvProjDim * sizeof(float));
    s.o_q_blk         = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_k_blk         = reserve(kMaxB * kDFlash2KvHeads * kDFlash2HeadDim * sizeof(float));
    s.o_v_blk         = reserve(kMaxB * kDFlash2KvHeads * kDFlash2HeadDim * sizeof(float));
    s.o_attn_out      = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_wo_out        = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_ffn_inter     = reserve(kMaxB * kDFlash2Ffn * sizeof(float));
    s.o_compact_f32   = reserve(kMaxB * kDFlash2Hidden * sizeof(float));
    s.o_x_q8          = reserve(kMaxB * (kDFlash2AuxInputDim / 32u) * sizeof(quant::BlockQ8_1));
    s.o_ffn_q8        = reserve(kMaxB * (kDFlash2Ffn / 32u) * sizeof(quant::BlockQ8_1));
    s.o_compact_q8    = reserve(kMaxB * (kDFlash2Hidden / 32u) * sizeof(quant::BlockQ8_1));
    const size_t attn_split_cnt = kMaxB * kDFlash2QueryHeads * dflash2_ops::kDFlash2AttnSplits;
    s.o_attn_split_m  = reserve(attn_split_cnt * sizeof(float));
    s.o_attn_split_l  = reserve(attn_split_cnt * sizeof(float));
    s.o_attn_split_o  = reserve(attn_split_cnt * kDFlash2HeadDim * sizeof(float));
    s.o_draft_params  = reserve(sizeof(dflash2_ops::DFlash2DraftDeviceParams));
    s.o_inj_params    = reserve(sizeof(dflash2_ops::DFlash2InjectDeviceParams));
    s.o_bdraft_params = reserve(sizeof(dflash2_ops::DFlash2BatchDraftDeviceParams));
    s.o_binj_params   = reserve(sizeof(dflash2_ops::DFlash2BatchInjectDeviceParams));
    s.o_sel_gate      = reserve(kMaxB * kDFlash2SelectorRank * sizeof(float));
    s.o_cand_ids      = reserve(kMaxB * kDFlash2SelectorTopK * sizeof(int32_t));
    s.o_unary         = reserve(kMaxB * kDFlash2SelectorTopK * sizeof(float));
    s.o_tk_vals       = reserve(kMaxB * dflash2_ops::kTopK16Stage1Chunks * 16u * sizeof(float));
    s.o_tk_ids        = reserve(kMaxB * dflash2_ops::kTopK16Stage1Chunks * 16u * sizeof(int32_t));
    s.o_logits        = reserve(kDFlash2DraftTokens * kDFlash2VocabSize * sizeof(float));
    s.o_inj_c         = reserve(static_cast<size_t>(kInjectChunkTokens) * kDFlash2Hidden * sizeof(float));
    s.o_inj_k         = reserve(static_cast<size_t>(kInjectChunkTokens) * kDFlash2KvHeads * kDFlash2HeadDim * sizeof(float));
    s.o_inj_v         = reserve(static_cast<size_t>(kInjectChunkTokens) * kDFlash2KvHeads * kDFlash2HeadDim * sizeof(float));
    s.total_bytes     = off;
    return s;
}



std::optional<bool> get_bool_meta(const GgufReader& r, std::string_view key) {
    const auto& meta = r.metadata();
    const auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    if (it->second.type != MetadataType::boolean) {
        throw std::runtime_error("DFlash2 metadata key '" + std::string(key) + "' is not boolean");
    }
    return std::get<bool>(std::get<MetadataScalar>(it->second.value));
}

uint64_t scalar_to_u64(const MetadataScalar& sc, std::string_view key) {
    return std::visit([&](auto&& v) -> uint64_t {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, uint16_t> ||
                      std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>) {
            return static_cast<uint64_t>(v);
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
                             std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>) {
            if (v < 0) {
                throw std::runtime_error("DFlash2 metadata key '" + std::string(key) +
                                         "' contains negative integer");
            }
            return static_cast<uint64_t>(v);
        } else {
            throw std::runtime_error("DFlash2 metadata key '" + std::string(key) +
                                     "' array element is not an integer");
        }
    }, sc);
}

std::optional<std::vector<uint32_t>> get_u32_array_meta(const GgufReader& r, std::string_view key) {
    const auto& meta = r.metadata();
    const auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    if (it->second.type != MetadataType::array) {
        throw std::runtime_error("DFlash2 metadata key '" + std::string(key) + "' is not an array");
    }
    const auto& arr = std::get<MetadataArray>(it->second.value);
    std::vector<uint32_t> out;
    out.reserve(arr.values.size());
    for (const auto& elem : arr.values) {
        const uint64_t u = scalar_to_u64(elem, key);
        if (u > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("DFlash2 metadata key '" + std::string(key) + "' u32 overflow");
        }
        out.push_back(static_cast<uint32_t>(u));
    }
    return out;
}

std::optional<std::vector<bool>> get_bool_array_meta(const GgufReader& r, std::string_view key) {
    const auto& meta = r.metadata();
    const auto it = meta.find(key);
    if (it == meta.end()) return std::nullopt;
    if (it->second.type != MetadataType::array) {
        throw std::runtime_error("DFlash2 metadata key '" + std::string(key) + "' is not an array");
    }
    const auto& arr = std::get<MetadataArray>(it->second.value);
    if (arr.element_type != MetadataType::boolean) {
        throw std::runtime_error("DFlash2 metadata key '" + std::string(key) + "' is not a bool array");
    }
    std::vector<bool> out;
    out.reserve(arr.values.size());
    for (const auto& elem : arr.values) {
        out.push_back(std::get<bool>(elem));
    }
    return out;
}

uint64_t require_uint_eq(const GgufReader& r, std::string_view key, uint64_t expected) {
    const auto v = r.get_uint(key);
    if (!v.has_value() || *v != expected) {
        throw std::runtime_error("DFlash2 metadata mismatch for '" + std::string(key) +
                                 "': expected " + std::to_string(expected) +
                                 ", got " + (v.has_value() ? std::to_string(*v) : std::string("<missing>")));
    }
    return *v;
}

double require_float_near(const GgufReader& r, std::string_view key, double expected, double rel_tol) {
    const auto v = r.get_float(key);
    if (!v.has_value()) {
        throw std::runtime_error("DFlash2 metadata missing '" + std::string(key) + "'");
    }
    const double diff = std::abs(*v - expected);
    const double scale = std::max(1.0, std::abs(expected));
    if (diff > rel_tol * scale && diff > rel_tol * std::abs(expected)) {
        throw std::runtime_error("DFlash2 metadata mismatch for '" + std::string(key) + "'");
    }
    return *v;
}

const TensorInfo& require_tensor(const GgufReader& r,
                                 const std::string& name,
                                 std::initializer_list<uint64_t> expected_dims,
                                 bool require_f32) {
    const TensorInfo* ti = r.find_tensor(name);
    if (!ti) {
        throw std::runtime_error("DFlash2 missing required tensor: " + name);
    }
    if (ti->dimensions.size() != expected_dims.size()) {
        throw std::runtime_error("DFlash2 tensor rank mismatch for " + name);
    }
    size_t idx = 0;
    for (uint64_t d : expected_dims) {
        if (ti->dimensions[idx] != d) {
            throw std::runtime_error("DFlash2 tensor shape mismatch for " + name +
                                     " at dim " + std::to_string(idx) +
                                     ": expected " + std::to_string(d) +
                                     ", got " + std::to_string(ti->dimensions[idx]));
        }
        ++idx;
    }
    const quant::GgmlType dt = quant::ggml_type_from_u32(ti->dtype);
    if (require_f32) {
        if (dt != quant::GgmlType::F32) {
            throw std::runtime_error("DFlash2 tensor " + name + " must be F32, got " +
                                     quant::ggml_type_name(dt));
        }
    } else {
        if (dt != quant::GgmlType::BF16 && dt != quant::GgmlType::Q8_0 && dt != quant::GgmlType::Q6_K) {
            throw std::runtime_error("DFlash2 2D tensor " + name +
                                     " must be BF16, Q8_0 or Q6_K, got " + quant::ggml_type_name(dt));
        }
    }
    return *ti;
}

inline bool dflash2_needs_q8_1(quant::GgmlType dt) noexcept {
    return dt == quant::GgmlType::Q8_0 || dt == quant::GgmlType::Q6_K;
}

struct WeightMat {
    quant::TensorRef ref{};
    bool is_row_local_soa = false;
};

struct LayerWeights {
    const float* attn_norm = nullptr;
    const float* attn_conv_base = nullptr;
    WeightMat attn_conv_proj{};
    WeightMat attn_q{};
    WeightMat attn_k{};
    WeightMat attn_v{};
    WeightMat attn_output{};
    const float* attn_q_norm = nullptr;
    const float* attn_k_norm = nullptr;

    const float* ffn_norm = nullptr;
    const float* ffn_conv_base = nullptr;
    WeightMat ffn_conv_proj{};
    WeightMat ffn_gate{};
    WeightMat ffn_up{};
    WeightMat ffn_down{};
};

struct SessionRingState {
    int pos_end = 0;     // Next expected logical position (exclusive end of valid context)
    int valid_count = 0; // Number of valid contiguous tokens ending at pos_end (<= 2048)
};

} // namespace

// ============================================================================
// Host-Only Inspection & Detection
// ============================================================================

bool is_dflash2_model(const GgufReader& r) {
    return r.get_string("general.architecture") == "dflash" &&
           r.find_tensor("selector_hidden.weight") != nullptr;
}

DFlash2Inspection inspect_dflash2(const GgufReader& r) {
    if (!is_dflash2_model(r)) {
        throw std::runtime_error("GGUF is not a DFlash 2 model (requires general.architecture='dflash' and selector_hidden.weight)");
    }

    DFlash2Inspection info{};
    info.kv_count = static_cast<uint32_t>(r.metadata().size());
    info.tensor_count = static_cast<uint32_t>(r.tensors().size());

    info.block_count = static_cast<uint32_t>(require_uint_eq(r, "dflash.block_count", kDFlash2Layers));
    const auto ctx_opt = r.get_uint("dflash.context_length");
    if (!ctx_opt.has_value() || *ctx_opt < kDFlash2SlidingWindow) {
        throw std::runtime_error("DFlash2 metadata invalid or missing dflash.context_length");
    }
    info.context_length = *ctx_opt;
    info.embedding_length = static_cast<uint32_t>(require_uint_eq(r, "dflash.embedding_length", kDFlash2Hidden));
    info.feed_forward_length = static_cast<uint32_t>(require_uint_eq(r, "dflash.feed_forward_length", kDFlash2Ffn));
    info.head_count = static_cast<uint32_t>(require_uint_eq(r, "dflash.attention.head_count", kDFlash2QueryHeads));
    info.head_count_kv = static_cast<uint32_t>(require_uint_eq(r, "dflash.attention.head_count_kv", kDFlash2KvHeads));
    info.key_length = static_cast<uint32_t>(require_uint_eq(r, "dflash.attention.key_length", kDFlash2HeadDim));
    info.value_length = static_cast<uint32_t>(require_uint_eq(r, "dflash.attention.value_length", kDFlash2HeadDim));
    info.rope_dimension_count = static_cast<uint32_t>(require_uint_eq(r, "dflash.rope.dimension_count", kDFlash2RopeDim));
    info.rope_freq_base = require_float_near(r, "dflash.rope.freq_base", kDFlash2RopeFreqBase, 1e-5);
    info.rms_eps = require_float_near(r, "dflash.attention.layer_norm_rms_epsilon", 1e-6, 1e-4);

    info.block_size = static_cast<uint32_t>(require_uint_eq(r, "dflash.block_size", kDFlash2BlockSize));
    info.conv_kernel_size = static_cast<uint32_t>(require_uint_eq(r, "dflash.conv_kernel_size", kDFlash2ConvKernelSize));
    info.conv_group_size = static_cast<uint32_t>(require_uint_eq(r, "dflash.conv_group_size", kDFlash2ConvGroupSize));
    info.selector_rank = static_cast<uint32_t>(require_uint_eq(r, "dflash.selector_rank", kDFlash2SelectorRank));
    info.selector_top_k = static_cast<uint32_t>(require_uint_eq(r, "dflash.selector_top_k", kDFlash2SelectorTopK));
    info.logit_scale = r.get_float("dflash.logit_scale").value_or(1.0);
    if (std::abs(info.logit_scale - 1.0) > 1e-5) {
        throw std::runtime_error("DFlash2 unexpected dflash.logit_scale != 1.0");
    }

    info.sliding_window = static_cast<uint32_t>(require_uint_eq(r, "dflash.attention.sliding_window", kDFlash2SlidingWindow));
    const auto causal_opt = get_bool_meta(r, "dflash.attention.causal");
    if (!causal_opt.has_value() || !*causal_opt) {
        throw std::runtime_error("DFlash2 requires dflash.attention.causal == true");
    }
    info.causal = *causal_opt;

    info.mask_token_id = static_cast<uint32_t>(require_uint_eq(r, "tokenizer.ggml.mask_token_id", kDFlash2MaskTokenId));

    const auto tl_opt = get_u32_array_meta(r, "dflash.target_layers");
    if (!tl_opt.has_value() || tl_opt->size() != kDFlash2Layers) {
        throw std::runtime_error("DFlash2 missing or invalid dflash.target_layers");
    }
    for (size_t i = 0; i < kDFlash2Layers; ++i) {
        if ((*tl_opt)[i] != kDFlash2TargetLayers[i]) {
            throw std::runtime_error("DFlash2 dflash.target_layers mismatch (expected [20,24,28,32,36])");
        }
    }
    info.target_layers = *tl_opt;

    const auto swa_pat = get_bool_array_meta(r, "dflash.attention.sliding_window_pattern");
    if (!swa_pat.has_value() || swa_pat->size() != kDFlash2Layers) {
        throw std::runtime_error("DFlash2 missing or invalid dflash.attention.sliding_window_pattern");
    }
    for (bool b : *swa_pat) {
        if (!b) {
            throw std::runtime_error("DFlash2 expected all-true dflash.attention.sliding_window_pattern");
        }
    }
    info.sliding_window_pattern = *swa_pat;

    if (const auto rope_sec = get_u32_array_meta(r, "dflash.rope.dimension_sections"); rope_sec.has_value()) {
        if (rope_sec->size() != 4 || (*rope_sec)[0] != 64u ||
            (*rope_sec)[1] != 0u || (*rope_sec)[2] != 0u || (*rope_sec)[3] != 0u) {
            throw std::runtime_error("DFlash2 unexpected dflash.rope.dimension_sections (expected [64,0,0,0])");
        }
        for (size_t i = 0; i < 4; ++i) info.rope_dimension_sections[i] = (*rope_sec)[i];
    }

    // Validate all 81 tensors and sum exact byte size.
    if (r.tensors().size() != kDFlash2ExpectedTensors) {
        throw std::runtime_error("DFlash2 expected exactly 81 tensors, got " +
                                 std::to_string(r.tensors().size()));
    }

    uint64_t total_bytes = 0;
    uint64_t weight_arena_bytes = 0;
    uint64_t max_repack_bytes = 0;
    auto check_t = [&](const std::string& name, std::initializer_list<uint64_t> dims, bool f32,
                       bool allow_soa = false) -> const TensorInfo& {
        const auto& ti = require_tensor(r, name, dims, f32);
        total_bytes += ti.byte_size;
        weight_arena_bytes += align256(ti.byte_size);
        if (!f32 && allow_soa) {
            const quant::GgmlType dt = quant::ggml_type_from_u32(ti.dtype);
            const int cols = static_cast<int>(ti.dimensions[0]);
            if (dt == quant::GgmlType::Q8_0 && quant::soa_q8_0_is_row_local(cols)) {
                max_repack_bytes = std::max<uint64_t>(max_repack_bytes, ti.byte_size);
            }
        }
        return ti;
    };

    const auto& fc_t = check_t("fc.weight", {kDFlash2AuxInputDim, kDFlash2Hidden}, false, false);
    info.primary_weight_dtype = quant::ggml_type_from_u32(fc_t.dtype);
    check_t("enc.output_norm.weight", {kDFlash2Hidden}, true);
    check_t("output_norm.weight", {kDFlash2Hidden}, true);
    check_t("selector_hidden.weight", {kDFlash2Hidden, kDFlash2SelectorRank}, false, true);
    const auto& pred_t = check_t("selector_predecessor.weight", {kDFlash2SelectorRank, kDFlash2VocabSize}, false, false);
    check_t("selector_successor.weight", {kDFlash2SelectorRank, kDFlash2VocabSize}, false, false);
    info.vocab_size = static_cast<uint32_t>(pred_t.dimensions[1]);

    for (uint32_t il = 0; il < kDFlash2Layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        check_t(p + "attn_norm.weight", {kDFlash2Hidden}, true);
        check_t(p + "attn_conv_base", {kDFlash2Hidden, kDFlash2ConvKernelSize, 2}, true);
        check_t(p + "attn_conv_proj.weight", {kDFlash2Hidden, kDFlash2ConvProjDim}, false, true);
        check_t(p + "attn_q.weight", {kDFlash2Hidden, kDFlash2QueryHeads * kDFlash2HeadDim}, false, true);
        check_t(p + "attn_k.weight", {kDFlash2Hidden, kDFlash2KvHeads * kDFlash2HeadDim}, false, false);
        check_t(p + "attn_v.weight", {kDFlash2Hidden, kDFlash2KvHeads * kDFlash2HeadDim}, false, false);
        check_t(p + "attn_output.weight", {kDFlash2QueryHeads * kDFlash2HeadDim, kDFlash2Hidden}, false, true);
        check_t(p + "attn_q_norm.weight", {kDFlash2HeadDim}, true);
        check_t(p + "attn_k_norm.weight", {kDFlash2HeadDim}, true);

        check_t(p + "ffn_norm.weight", {kDFlash2Hidden}, true);
        check_t(p + "ffn_conv_base", {kDFlash2Hidden, kDFlash2ConvKernelSize, 2}, true);
        check_t(p + "ffn_conv_proj.weight", {kDFlash2Hidden, kDFlash2ConvProjDim}, false, true);
        check_t(p + "ffn_gate.weight", {kDFlash2Hidden, kDFlash2Ffn}, false, true);
        check_t(p + "ffn_up.weight", {kDFlash2Hidden, kDFlash2Ffn}, false, true);
        check_t(p + "ffn_down.weight", {kDFlash2Ffn, kDFlash2Hidden}, false, true);
    }

    info.total_weight_bytes = total_bytes;
    info.weight_arena_bytes = weight_arena_bytes;
    info.kv_bytes_per_session =
        uint64_t(kDFlash2Layers) * 2ull * uint64_t(kDFlash2SlidingWindow) *
        uint64_t(kDFlash2KvHeads) * uint64_t(kDFlash2HeadDim) * sizeof(uint16_t);
    info.scratch_bytes = compute_dflash2_scratch_layout().total_bytes;
    info.upload_repack_bytes = max_repack_bytes;
    return info;
}

DFlash2Inspection inspect_dflash2(const std::string& path) {
    GgufReader r(path);
    return inspect_dflash2(r);
}

// ============================================================================
// DFlash2Engine::Impl
// ============================================================================

void dflash2_pad_proposal(DFlash2Proposal& proposal, int verify_nodes) {
    if (proposal.count < 1 || proposal.count > verify_nodes || verify_nodes > kDFlash2TreeMaxNodes) {
        throw std::logic_error("invalid DFlash2 proposal padding");
    }
    for (int i = proposal.count; i < verify_nodes; ++i) {
        proposal.token[i] = proposal.token[0];
        proposal.parent[i] = i - 1;
        proposal.depth[i] = proposal.depth[i - 1] + 1;
        proposal.ancestors[i] = proposal.ancestors[i - 1] | (1u << i);
        proposal.save_slot[i] = proposal.load_slot[i] = -1;
        proposal.probability[i] = 0.0f;
    }
}

DFlash2AcceptedPath dflash2_accept_greedy(const DFlash2Proposal& proposal,
                                        const int32_t* target_argmax, uint32_t output_limit,
                                        const std::vector<uint32_t>& stop_ids) {
    DFlash2AcceptedPath path{};
    if (proposal.count < 1 || proposal.count > kDFlash2TreeMaxNodes) {
        throw std::logic_error("invalid DFlash2 proposal size");
    }
    int cur = 0;
    const uint32_t limit = std::min(output_limit, kDFlash2BlockSize);
    while (static_cast<uint32_t>(path.count) < limit) {
        const int32_t predicted = target_argmax[cur];
        if (predicted < 0 || predicted >= static_cast<int32_t>(kDFlash2VocabSize)) {
            throw std::runtime_error("nonfinite Qwen4-35B DFlash2 verify logits");
        }
        const uint32_t token = static_cast<uint32_t>(predicted);
        path.node[path.count] = cur;
        path.emitted[path.count++] = token;
        if (std::find(stop_ids.begin(), stop_ids.end(), token) != stop_ids.end()) break;
        int child = cur + 1;
        while (child < proposal.count &&
               (proposal.parent[child] != cur || proposal.token[child] != token)) {
            ++child;
        }
        if (child == proposal.count) break;
        cur = child;
    }
    return path;
}

struct DFlash2Engine::Impl {
    DFlash2Inspection info{};
    int max_sessions = 1;
    quant::QuantBlas* shared_blas = nullptr;
    std::unique_ptr<quant::QuantBlas> owned_blas;

    // Device arenas
    uint8_t* d_weight_arena = nullptr;
    __half*  d_kv_arena = nullptr;
    uint8_t* d_scratch_arena = nullptr;
    float*   d_logits_extra = nullptr;
    int      logits_extra_rows = 0;

    // Resident weights
    WeightMat fc{};
    const float* enc_output_norm = nullptr;
    const float* output_norm = nullptr;
    WeightMat selector_hidden{};
    WeightMat selector_predecessor{};
    WeightMat selector_successor{};
    std::array<LayerWeights, kDFlash2Layers> layers{};

    // Per-session ring state
    std::vector<SessionRingState> sessions;
    size_t kv_layer_half_elems = 0; // 2 * 2048 * 128 = 524,288 halves (1 MiB) per K or V

    // Scratch pointers (carved from d_scratch_arena; sized for kDFlash2MaxBatchTokens = 32)
    uint32_t* d_tokens = nullptr;
    float* d_h0 = nullptr;              // [32, 2048]
    float* d_h1 = nullptr;              // [32, 2048] (also holds final post-output_norm hidden)
    float* d_norm = nullptr;            // [32, 2048]
    float* d_conv_in = nullptr;         // [32, 2048]
    float* d_dyn = nullptr;             // [32, 512]
    float* d_q_blk = nullptr;           // [32, 2048]
    float* d_k_blk = nullptr;           // [32, 256]
    float* d_v_blk = nullptr;           // [32, 256]
    float* d_attn_out = nullptr;        // [32, 2048]
    float* d_wo_out = nullptr;          // [32, 2048]
    float* d_ffn_inter = nullptr;       // [32, 6144]
    float* d_compact_f32 = nullptr;     // [32, 2048] (non-anchor rows compacted across sessions)
    quant::BlockQ8_1* d_x_q8 = nullptr;       // [32, 10240 / 32]
    quant::BlockQ8_1* d_ffn_q8 = nullptr;     // [32, 6144 / 32]
    quant::BlockQ8_1* d_compact_q8 = nullptr; // [32, 2048 / 32]
    float* d_attn_split_m = nullptr;          // [32 * 16 * kDFlash2AttnSplits]
    float* d_attn_split_l = nullptr;          // [32 * 16 * kDFlash2AttnSplits]
    float* d_attn_split_o = nullptr;          // [32 * 16 * kDFlash2AttnSplits * 128]
    dflash2_ops::DFlash2DraftDeviceParams*       d_draft_params = nullptr;
    dflash2_ops::DFlash2InjectDeviceParams*      d_inject_params = nullptr;
    dflash2_ops::DFlash2BatchDraftDeviceParams*  d_batch_draft_params = nullptr;
    dflash2_ops::DFlash2BatchInjectDeviceParams* d_batch_inject_params = nullptr;
    dflash2_ops::DFlash2DraftDeviceParams*       h_draft_params_ring = nullptr;       // 8 pinned slots
    dflash2_ops::DFlash2InjectDeviceParams*      h_inject_params_ring = nullptr;      // 8 pinned slots
    dflash2_ops::DFlash2BatchDraftDeviceParams*  h_batch_draft_params_ring = nullptr; // 8 pinned slots
    dflash2_ops::DFlash2BatchInjectDeviceParams* h_batch_inject_params_ring = nullptr;// 8 pinned slots
    uint32_t draft_param_slot = 0;
    uint32_t inject_param_slot = 0;
    uint32_t batch_draft_param_slot = 0;
    uint32_t batch_inject_param_slot = 0;
    bool use_draft_graph = true;

    struct DraftGraphEntry {
        hipGraphExec_t exec = nullptr;
        int session = -1;
        int cb_kind = 0; // 1 = TopKQ8, 2 = TopK
        const void* tok_embd_ptr = nullptr;
        const int* out_tok_ptr = nullptr;
        const float* out_prob_ptr = nullptr;
    };
    struct InjectGraphEntry {
        hipGraphExec_t exec = nullptr;
        int session = -1;
        int n_tokens = 0;
        const float* aux_ptr = nullptr;
    };
    struct BatchDraftGraphEntry {
        hipGraphExec_t exec = nullptr;
        int n_sessions = 0;
        int block_size = 0;
        int cb_kind = 0; // 1 = TopKQ8, 3 = LmHeadFn
        const void* tok_embd_ptr = nullptr;
        const int* out_tok_ptr = nullptr;
        const float* out_prob_ptr = nullptr;
        DFlash2SelectorOutput selection{};
    };
    struct BatchInjectGraphEntry {
        hipGraphExec_t exec = nullptr;
        int total_tokens = 0;
        const float* aux_ptr = nullptr;
    };
    std::vector<DraftGraphEntry> draft_graphs;
    std::vector<InjectGraphEntry> inject_graphs;
    std::vector<BatchDraftGraphEntry> batch_draft_graphs;
    std::vector<BatchInjectGraphEntry> batch_inject_graphs;

    float* d_sel_gate = nullptr;   // [32, 256]
    int32_t* d_cand_ids = nullptr; // [32, 16]
    float* d_unary_vals = nullptr; // [32, 16]
    float* d_topk_vals = nullptr;  // [32, 128 * 16]
    int32_t* d_topk_ids = nullptr; // [32, 128 * 16]
    float* d_logits = nullptr;     // [7, 248320]
    float* d_inject_c = nullptr;   // [256, 2048]
    float* d_inject_k = nullptr;   // [256, 256]
    float* d_inject_v = nullptr;   // [256, 256]

    explicit Impl(const GgufReader& r, const DFlash2Options& opts) {
        if (opts.max_sessions < 1 || opts.max_sessions > static_cast<int>(kDFlash2MaxSessions)) {
            throw std::invalid_argument("DFlash2Engine: max_sessions must be in 1..4");
        }
        info = inspect_dflash2(r);
        max_sessions = opts.max_sessions;
        shared_blas = opts.shared_blas;
        sessions.assign(static_cast<size_t>(max_sessions), SessionRingState{});
        kv_layer_half_elems = static_cast<size_t>(kDFlash2KvHeads) * kDFlash2SlidingWindow * kDFlash2HeadDim;
        if (const char* ev = std::getenv("G4_DFLASH2_DRAFT_GRAPH")) {
            use_draft_graph = (std::strcmp(ev, "0") != 0);
        }

        try {
            upload_weights(r);
            allocate_kv_and_scratch();
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_draft_params_ring),
                                    8u * sizeof(dflash2_ops::DFlash2DraftDeviceParams),
                                    hipHostMallocDefault), "hipHostMalloc(draft_params)");
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_inject_params_ring),
                                    8u * sizeof(dflash2_ops::DFlash2InjectDeviceParams),
                                    hipHostMallocDefault), "hipHostMalloc(inject_params)");
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_batch_draft_params_ring),
                                    8u * sizeof(dflash2_ops::DFlash2BatchDraftDeviceParams),
                                    hipHostMallocDefault), "hipHostMalloc(batch_draft_params)");
            hip_check(hipHostMalloc(reinterpret_cast<void**>(&h_batch_inject_params_ring),
                                    8u * sizeof(dflash2_ops::DFlash2BatchInjectDeviceParams),
                                    hipHostMallocDefault), "hipHostMalloc(batch_inject_params)");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() noexcept {
        release();
    }

    void destroy_graphs() noexcept {
        for (auto& g : draft_graphs) {
            if (g.exec) { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        }
        draft_graphs.clear();
        for (auto& g : inject_graphs) {
            if (g.exec) { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        }
        inject_graphs.clear();
        for (auto& g : batch_draft_graphs) {
            if (g.exec) { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        }
        batch_draft_graphs.clear();
        for (auto& g : batch_inject_graphs) {
            if (g.exec) { (void)hipGraphExecDestroy(g.exec); g.exec = nullptr; }
        }
        batch_inject_graphs.clear();
    }

    void release() noexcept {
        destroy_graphs();
        owned_blas.reset();
        if (h_draft_params_ring)        { (void)hipHostFree(h_draft_params_ring);        h_draft_params_ring = nullptr; }
        if (h_inject_params_ring)       { (void)hipHostFree(h_inject_params_ring);       h_inject_params_ring = nullptr; }
        if (h_batch_draft_params_ring)  { (void)hipHostFree(h_batch_draft_params_ring);  h_batch_draft_params_ring = nullptr; }
        if (h_batch_inject_params_ring) { (void)hipHostFree(h_batch_inject_params_ring); h_batch_inject_params_ring = nullptr; }
        if (d_logits_extra)             { (void)hipFree(d_logits_extra);                 d_logits_extra = nullptr; logits_extra_rows = 0; }
        if (d_scratch_arena)            { (void)hipFree(d_scratch_arena);                d_scratch_arena = nullptr; }
        if (d_kv_arena)                 { (void)hipFree(d_kv_arena);                     d_kv_arena = nullptr; }
        if (d_weight_arena)             { (void)hipFree(d_weight_arena);                 d_weight_arena = nullptr; }
    }

    float* ensure_logits_buf(int n_rows) {
        if (n_rows <= static_cast<int>(kDFlash2DraftTokens)) return d_logits;
        if (n_rows > logits_extra_rows) {
            if (d_logits_extra) { (void)hipFree(d_logits_extra); d_logits_extra = nullptr; logits_extra_rows = 0; }
            const size_t bytes = static_cast<size_t>(n_rows) * info.vocab_size * sizeof(float);
            hip_check(hipMalloc(&d_logits_extra, bytes), "hipMalloc(d_logits_extra)");
            logits_extra_rows = n_rows;
        }
        return d_logits_extra;
    }

    size_t sess_kv_stride_halves() const noexcept {
        return static_cast<size_t>(kDFlash2Layers) * 2u * kv_layer_half_elems;
    }

    __half* k_ring_ptr(int session, int layer) noexcept {
        const size_t sess_stride = static_cast<size_t>(kDFlash2Layers) * 2u * kv_layer_half_elems;
        return d_kv_arena + static_cast<size_t>(session) * sess_stride +
               (static_cast<size_t>(layer) * 2u + 0u) * kv_layer_half_elems;
    }

    __half* v_ring_ptr(int session, int layer) noexcept {
        const size_t sess_stride = static_cast<size_t>(kDFlash2Layers) * 2u * kv_layer_half_elems;
        return d_kv_arena + static_cast<size_t>(session) * sess_stride +
               (static_cast<size_t>(layer) * 2u + 1u) * kv_layer_half_elems;
    }

    quant::QuantBlas* ensure_blas() {
        if (shared_blas) return shared_blas;
        if (!owned_blas) {
            owned_blas = std::make_unique<quant::QuantBlas>();
        }
        return owned_blas.get();
    }

    void upload_weights(const GgufReader& r) {
        struct PlanEntry {
            const TensorInfo* ti = nullptr;
            uint64_t arena_off = 0;
            bool repack_q8_soa = false;
            WeightMat* dst_mat = nullptr;
            const float** dst_f32 = nullptr;
        };

        std::vector<PlanEntry> plan;
        plan.reserve(kDFlash2ExpectedTensors);
        uint64_t total_arena = 0;
        uint64_t max_repack_bytes = 0;

        auto schedule_mat = [&](const std::string& name, WeightMat& dst, bool allow_soa) {
            const TensorInfo* ti = r.find_tensor(name);
            if (!ti) throw std::runtime_error("DFlash2 upload missing tensor: " + name);
            const quant::GgmlType dt = quant::ggml_type_from_u32(ti->dtype);
            const int cols = static_cast<int>(ti->dimensions[0]);
            const bool do_soa = allow_soa && (dt == quant::GgmlType::Q8_0) && quant::soa_q8_0_is_row_local(cols);
            if (do_soa) {
                max_repack_bytes = std::max<uint64_t>(max_repack_bytes, ti->byte_size);
            }
            plan.push_back(PlanEntry{ti, total_arena, do_soa, &dst, nullptr});
            total_arena += align256(ti->byte_size);
        };

        auto schedule_f32 = [&](const std::string& name, const float*& dst) {
            const TensorInfo* ti = r.find_tensor(name);
            if (!ti) throw std::runtime_error("DFlash2 upload missing tensor: " + name);
            plan.push_back(PlanEntry{ti, total_arena, false, nullptr, &dst});
            total_arena += align256(ti->byte_size);
        };

        // Keep fc, attn_k, attn_v, selector_predecessor, selector_successor packed (QuantBlas/walk compatible).
        // Repack draft-only Q8_0 matrices into 16B-aligned Row-Local SoA (0 B extra VRAM).
        schedule_mat("fc.weight", fc, false);
        schedule_f32("enc.output_norm.weight", enc_output_norm);
        schedule_f32("output_norm.weight", output_norm);
        schedule_mat("selector_hidden.weight", selector_hidden, true);
        schedule_mat("selector_predecessor.weight", selector_predecessor, false);
        schedule_mat("selector_successor.weight", selector_successor, false);

        for (uint32_t il = 0; il < kDFlash2Layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& lw = layers[il];
            schedule_f32(p + "attn_norm.weight", lw.attn_norm);
            schedule_f32(p + "attn_conv_base", lw.attn_conv_base);
            schedule_mat(p + "attn_conv_proj.weight", lw.attn_conv_proj, true);
            schedule_mat(p + "attn_q.weight", lw.attn_q, true);
            schedule_mat(p + "attn_k.weight", lw.attn_k, false);
            schedule_mat(p + "attn_v.weight", lw.attn_v, false);
            schedule_mat(p + "attn_output.weight", lw.attn_output, true);
            schedule_f32(p + "attn_q_norm.weight", lw.attn_q_norm);
            schedule_f32(p + "attn_k_norm.weight", lw.attn_k_norm);

            schedule_f32(p + "ffn_norm.weight", lw.ffn_norm);
            schedule_f32(p + "ffn_conv_base", lw.ffn_conv_base);
            schedule_mat(p + "ffn_conv_proj.weight", lw.ffn_conv_proj, true);
            schedule_mat(p + "ffn_gate.weight", lw.ffn_gate, true);
            schedule_mat(p + "ffn_up.weight", lw.ffn_up, true);
            schedule_mat(p + "ffn_down.weight", lw.ffn_down, true);
        }

        hip_check(hipMalloc(&d_weight_arena, total_arena), "hipMalloc(weights)");

        void* d_repack_tmp = nullptr;
        if (max_repack_bytes > 0) {
            hip_check(hipMalloc(&d_repack_tmp, max_repack_bytes), "hipMalloc(repack_tmp)");
        }

        std::vector<uint8_t> staging(std::min<uint64_t>(kUploadStagingBytes, total_arena));
        try {
            for (const auto& entry : plan) {
                const TensorInfo& ti = *entry.ti;
                uint8_t* dst_dev = d_weight_arena + entry.arena_off;
                uint8_t* upload_dev = entry.repack_q8_soa ? static_cast<uint8_t*>(d_repack_tmp) : dst_dev;

                uint64_t off = 0;
                while (off < ti.byte_size) {
                    const size_t chunk = static_cast<size_t>(
                        std::min<uint64_t>(staging.size(), ti.byte_size - off));
                    r.read_tensor_at(ti, off, staging.data(), chunk);
                    hip_check(hipMemcpy(upload_dev + off, staging.data(), chunk, hipMemcpyHostToDevice),
                              "hipMemcpy(weight)");
                    off += chunk;
                }
                r.drop_tensor_cache(ti);

                if (entry.dst_f32) {
                    *entry.dst_f32 = reinterpret_cast<const float*>(dst_dev);
                } else if (entry.dst_mat) {
                    quant::TensorRef ref{};
                    ref.ptr = dst_dev;
                    ref.dtype = quant::ggml_type_from_u32(ti.dtype);
                    ref.cols = static_cast<int>(ti.dimensions[0]);
                    ref.rows = static_cast<int>(ti.dimensions[1]);
                    ref.experts = 1;

                    if (entry.repack_q8_soa) {
                        quant::TensorRef src_ref = ref;
                        src_ref.ptr = d_repack_tmp;
                        quant::repack_q8_0_to_soa(src_ref, dst_dev, nullptr);
                        hip_check(hipDeviceSynchronize(), "sync(repack_q8_0_to_soa)");
                        entry.dst_mat->is_row_local_soa = true;
                    } else {
                        entry.dst_mat->is_row_local_soa = false;
                    }
                    entry.dst_mat->ref = ref;
                }
            }
        } catch (...) {
            if (d_repack_tmp) (void)hipFree(d_repack_tmp);
            throw;
        }
        if (d_repack_tmp) {
            (void)hipFree(d_repack_tmp);
        }
    }

    void allocate_kv_and_scratch() {
        const size_t total_kv_bytes = static_cast<size_t>(max_sessions) * info.kv_bytes_per_session;
        hip_check(hipMalloc(&d_kv_arena, total_kv_bytes), "hipMalloc(kv_ring)");
        hip_check(hipMemset(d_kv_arena, 0, total_kv_bytes), "hipMemset(kv_ring)");
        hip_check(hipStreamSynchronize(nullptr), "hipStreamSynchronize(kv_ring)");

        const DFlash2ScratchLayout s = compute_dflash2_scratch_layout();
        hip_check(hipMalloc(&d_scratch_arena, s.total_bytes), "hipMalloc(scratch)");

        auto ptr_at = [&](uint64_t byte_off) -> void* { return d_scratch_arena + byte_off; };
        d_tokens              = static_cast<uint32_t*>(ptr_at(s.o_tokens));
        d_h0                  = static_cast<float*>(ptr_at(s.o_h0));
        d_h1                  = static_cast<float*>(ptr_at(s.o_h1));
        d_norm                = static_cast<float*>(ptr_at(s.o_norm));
        d_conv_in             = static_cast<float*>(ptr_at(s.o_conv_in));
        d_dyn                 = static_cast<float*>(ptr_at(s.o_dyn));
        d_q_blk               = static_cast<float*>(ptr_at(s.o_q_blk));
        d_k_blk               = static_cast<float*>(ptr_at(s.o_k_blk));
        d_v_blk               = static_cast<float*>(ptr_at(s.o_v_blk));
        d_attn_out            = static_cast<float*>(ptr_at(s.o_attn_out));
        d_wo_out              = static_cast<float*>(ptr_at(s.o_wo_out));
        d_ffn_inter           = static_cast<float*>(ptr_at(s.o_ffn_inter));
        d_compact_f32         = static_cast<float*>(ptr_at(s.o_compact_f32));
        d_x_q8                = static_cast<quant::BlockQ8_1*>(ptr_at(s.o_x_q8));
        d_ffn_q8              = static_cast<quant::BlockQ8_1*>(ptr_at(s.o_ffn_q8));
        d_compact_q8          = static_cast<quant::BlockQ8_1*>(ptr_at(s.o_compact_q8));
        d_attn_split_m        = static_cast<float*>(ptr_at(s.o_attn_split_m));
        d_attn_split_l        = static_cast<float*>(ptr_at(s.o_attn_split_l));
        d_attn_split_o        = static_cast<float*>(ptr_at(s.o_attn_split_o));
        d_draft_params        = static_cast<dflash2_ops::DFlash2DraftDeviceParams*>(ptr_at(s.o_draft_params));
        d_inject_params       = static_cast<dflash2_ops::DFlash2InjectDeviceParams*>(ptr_at(s.o_inj_params));
        d_batch_draft_params  = static_cast<dflash2_ops::DFlash2BatchDraftDeviceParams*>(ptr_at(s.o_bdraft_params));
        d_batch_inject_params = static_cast<dflash2_ops::DFlash2BatchInjectDeviceParams*>(ptr_at(s.o_binj_params));
        d_sel_gate            = static_cast<float*>(ptr_at(s.o_sel_gate));
        d_cand_ids            = static_cast<int32_t*>(ptr_at(s.o_cand_ids));
        d_unary_vals          = static_cast<float*>(ptr_at(s.o_unary));
        d_topk_vals           = static_cast<float*>(ptr_at(s.o_tk_vals));
        d_topk_ids            = static_cast<int32_t*>(ptr_at(s.o_tk_ids));
        d_logits              = static_cast<float*>(ptr_at(s.o_logits));
        d_inject_c            = static_cast<float*>(ptr_at(s.o_inj_c));
        d_inject_k            = static_cast<float*>(ptr_at(s.o_inj_k));
        d_inject_v            = static_cast<float*>(ptr_at(s.o_inj_v));
    }

    void check_session(int session) const {
        if (session < 0 || session >= max_sessions) {
            throw std::out_of_range("DFlash2Engine: session index out of range");
        }
    }

    void run_backbone(int session,
                      int anchor_token_id,
                      int pos_start,
                      const quant::TensorRef& target_tok_embd,
                      hipStream_t stream,
                      const dflash2_ops::DFlash2DraftDeviceParams* d_params_opt = nullptr) {
        check_session(session);
        if (d_params_opt == nullptr) {
            if (pos_start < 0) {
                throw std::invalid_argument("DFlash2Engine::draft_block: pos_start must be >= 0");
            }
            if (anchor_token_id < 0 || anchor_token_id >= static_cast<int>(info.vocab_size)) {
                throw std::invalid_argument("DFlash2Engine::draft_block: anchor_token_id out of range");
            }
        }
        quant::validate_tensor_ref(target_tok_embd, "DFlash2Engine::draft_block(target_tok_embd)");
        if (target_tok_embd.cols != static_cast<int>(kDFlash2Hidden)) {
            throw std::invalid_argument("DFlash2Engine::draft_block: target_tok_embd cols must be 2048");
        }

        const auto& st = sessions[static_cast<size_t>(session)];
        int ctx_pos_begin = pos_start;
        if (st.valid_count > 0) {
            ctx_pos_begin = std::max(0, st.pos_end - st.valid_count);
        }

        constexpr int B = static_cast<int>(kDFlash2BlockSize);
        constexpr int H = static_cast<int>(kDFlash2Hidden);
        constexpr int QH = static_cast<int>(kDFlash2QueryHeads);
        constexpr int KVH = static_cast<int>(kDFlash2KvHeads);
        constexpr int D = static_cast<int>(kDFlash2HeadDim);
        constexpr int W = static_cast<int>(kDFlash2SlidingWindow);
        constexpr int G = static_cast<int>(kDFlash2ConvGroupSize);
        const float eps = static_cast<float>(info.rms_eps);

        // 1. Embed [anchor_token_id, mask_token_id x 7] + initial Layer-0 attn RMSNorm
        dflash2_ops::fill_block_tokens(d_tokens,
                                       static_cast<uint32_t>(anchor_token_id),
                                       info.mask_token_id, B, stream, d_params_opt);
        quant::quant_embed_lookup(target_tok_embd, d_tokens, d_h0, B, 1.0f, stream);

        const bool acp0_q8 = dflash2_needs_q8_1(layers[0].attn_conv_proj.ref.dtype);
        dflash2_ops::rmsnorm(d_h0, layers[0].attn_norm, d_norm, acp0_q8 ? d_x_q8 : nullptr,
                             B, H, eps, stream);

        // 2. 5 DFlash 2 decoder layers (side=1 conv + residual + next RMSNorm fused across all 10 sub-blocks!)
        float* cur = d_h0;
        float* alt = d_h1;
        for (int il = 0; il < static_cast<int>(kDFlash2Layers); ++il) {
            const auto& lw = layers[static_cast<size_t>(il)];

            // --- Attention sub-block ---
            dflash2_ops::gemv_b8(lw.attn_conv_proj.ref, lw.attn_conv_proj.is_row_local_soa,
                                 d_norm, d_x_q8, d_dyn, B, stream);

            const bool qkv_q8 = dflash2_needs_q8_1(lw.attn_q.ref.dtype) ||
                                dflash2_needs_q8_1(lw.attn_k.ref.dtype) ||
                                dflash2_needs_q8_1(lw.attn_v.ref.dtype);
            dflash2_ops::conv_2tap(d_norm, d_dyn, lw.attn_conv_base, d_conv_in,
                                   nullptr, qkv_q8 ? d_x_q8 : nullptr, B, H, G, 0, stream, 0);

            dflash2_ops::gemv_qkv_b8(lw.attn_q.ref, lw.attn_q.is_row_local_soa,
                                     lw.attn_k.ref, lw.attn_v.ref,
                                     d_conv_in, d_x_q8, d_q_blk, d_k_blk, d_v_blk, B, stream);

            dflash2_ops::qk_norm_rope(d_q_blk, d_k_blk, lw.attn_q_norm, lw.attn_k_norm,
                                      B, pos_start, QH, KVH, D, eps, info.rope_freq_base, stream, d_params_opt);

            const bool wo_q8 = dflash2_needs_q8_1(lw.attn_output.ref.dtype);
            dflash2_ops::causal_swa_attn_split_gqa8(
                d_q_blk, d_k_blk, d_v_blk,
                k_ring_ptr(session, il), v_ring_ptr(session, il),
                d_attn_split_m, d_attn_split_l, d_attn_split_o,
                wo_q8 ? nullptr : d_attn_out,
                wo_q8 ? d_x_q8 : nullptr,
                B, pos_start, ctx_pos_begin,
                QH, KVH, D, W, stream, d_params_opt);

            dflash2_ops::gemv_b8(lw.attn_output.ref, lw.attn_output.is_row_local_soa,
                                 d_attn_out, d_x_q8, d_wo_out, B, stream);

            // Fused side=1 conv + residual (alt = cur + y) + FFN RMSNorm -> d_norm (+ d_x_q8)
            const bool fcp_q8 = dflash2_needs_q8_1(lw.ffn_conv_proj.ref.dtype);
            dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.attn_conv_base, cur, lw.ffn_norm,
                                               alt, d_norm, fcp_q8 ? d_x_q8 : nullptr,
                                               nullptr, nullptr, B, 0, H, G, 1, eps, stream);

            // --- FFN sub-block ---
            dflash2_ops::gemv_b8(lw.ffn_conv_proj.ref, lw.ffn_conv_proj.is_row_local_soa,
                                 d_norm, d_x_q8, d_dyn, B, stream);

            const bool gu_q8 = dflash2_needs_q8_1(lw.ffn_gate.ref.dtype);
            dflash2_ops::conv_2tap(d_norm, d_dyn, lw.ffn_conv_base, d_conv_in,
                                   nullptr, gu_q8 ? d_x_q8 : nullptr, B, H, G, 0, stream, 0);

            const bool down_q8 = dflash2_needs_q8_1(lw.ffn_down.ref.dtype);
            const bool emit_ffn_q8 = (lw.ffn_gate.ref.dtype == quant::GgmlType::Q8_0) &&
                                     (lw.ffn_up.ref.dtype == quant::GgmlType::Q8_0) &&
                                     down_q8 && ((kDFlash2Ffn % 32u) == 0u);
            dflash2_ops::gemv_ffn_gate_up_silu_b8(lw.ffn_gate.ref, lw.ffn_up.ref,
                                                  lw.ffn_gate.is_row_local_soa,
                                                  d_conv_in, d_x_q8,
                                                  emit_ffn_q8 ? nullptr : d_ffn_inter, B, stream,
                                                  emit_ffn_q8 ? d_ffn_q8 : nullptr);
            if (down_q8 && !emit_ffn_q8) {
                quant::quant_q8_1_vec(d_ffn_inter, d_ffn_q8, B, static_cast<int>(kDFlash2Ffn), stream);
            }
            dflash2_ops::gemv_b8(lw.ffn_down.ref, lw.ffn_down.is_row_local_soa,
                                 d_ffn_inter, d_ffn_q8, d_wo_out, B, stream);

            if (il + 1 < static_cast<int>(kDFlash2Layers)) {
                const bool next_acp_q8 = dflash2_needs_q8_1(
                    layers[static_cast<size_t>(il + 1)].attn_conv_proj.ref.dtype);
                dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.ffn_conv_base, alt,
                                                   layers[static_cast<size_t>(il + 1)].attn_norm,
                                                   cur, d_norm, next_acp_q8 ? d_x_q8 : nullptr,
                                                   nullptr, nullptr, B, 0, H, G, 1, eps, stream);
            } else {
                // Final layer: fuse side=1 conv + residual + output_norm -> d_h1 [8, 2048] + d_x_q8 [8, 64]
                dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.ffn_conv_base, alt,
                                                   output_norm, cur, d_h1, d_x_q8,
                                                   nullptr, nullptr, B, 0, H, G, 1, eps, stream);
            }
        }
    }

    void run_backbone_batch(int n_sessions,
                            int block_size,
                            const quant::TensorRef& target_tok_embd,
                            const dflash2_ops::DFlash2BatchDraftDeviceParams* d_bparams,
                            hipStream_t stream) {
        quant::validate_tensor_ref(target_tok_embd, "DFlash2Engine::draft_block_batch(target_tok_embd)");
        if (target_tok_embd.cols != static_cast<int>(kDFlash2Hidden)) {
            throw std::invalid_argument("DFlash2Engine::draft_block_batch: target_tok_embd cols must be 2048");
        }

        const int total_tokens = n_sessions * block_size;
        constexpr int H = static_cast<int>(kDFlash2Hidden);
        constexpr int QH = static_cast<int>(kDFlash2QueryHeads);
        constexpr int KVH = static_cast<int>(kDFlash2KvHeads);
        constexpr int D = static_cast<int>(kDFlash2HeadDim);
        constexpr int W = static_cast<int>(kDFlash2SlidingWindow);
        constexpr int G = static_cast<int>(kDFlash2ConvGroupSize);
        const float eps = static_cast<float>(info.rms_eps);
        const size_t sess_stride = sess_kv_stride_halves();

        dflash2_ops::fill_block_tokens_batch(d_tokens, info.mask_token_id,
                                             n_sessions, block_size, d_bparams, stream);
        quant::quant_embed_lookup(target_tok_embd, d_tokens, d_h0, total_tokens, 1.0f, stream);

        const bool acp0_q8 = dflash2_needs_q8_1(layers[0].attn_conv_proj.ref.dtype);
        dflash2_ops::rmsnorm(d_h0, layers[0].attn_norm, d_norm, acp0_q8 ? d_x_q8 : nullptr,
                             total_tokens, H, eps, stream);

        float* cur = d_h0;
        float* alt = d_h1;
        for (int il = 0; il < static_cast<int>(kDFlash2Layers); ++il) {
            const auto& lw = layers[static_cast<size_t>(il)];
            const size_t layer_k_off = (static_cast<size_t>(il) * 2u + 0u) * kv_layer_half_elems;
            const size_t layer_v_off = (static_cast<size_t>(il) * 2u + 1u) * kv_layer_half_elems;

            // --- Attention sub-block ---
            dflash2_ops::gemv_b8(lw.attn_conv_proj.ref, lw.attn_conv_proj.is_row_local_soa,
                                 d_norm, d_x_q8, d_dyn, total_tokens, stream);

            const bool qkv_q8 = dflash2_needs_q8_1(lw.attn_q.ref.dtype) ||
                                dflash2_needs_q8_1(lw.attn_k.ref.dtype) ||
                                dflash2_needs_q8_1(lw.attn_v.ref.dtype);
            dflash2_ops::conv_2tap(d_norm, d_dyn, lw.attn_conv_base, d_conv_in,
                                   nullptr, qkv_q8 ? d_x_q8 : nullptr,
                                   total_tokens, H, G, 0, stream, block_size);

            dflash2_ops::gemv_qkv_b8(lw.attn_q.ref, lw.attn_q.is_row_local_soa,
                                     lw.attn_k.ref, lw.attn_v.ref,
                                     d_conv_in, d_x_q8, d_q_blk, d_k_blk, d_v_blk, total_tokens, stream);

            dflash2_ops::qk_norm_rope_batch(d_q_blk, d_k_blk, lw.attn_q_norm, lw.attn_k_norm,
                                            n_sessions, block_size, QH, KVH, D,
                                            eps, info.rope_freq_base, d_bparams, stream);

            const bool wo_q8 = dflash2_needs_q8_1(lw.attn_output.ref.dtype);
            dflash2_ops::causal_swa_attn_split_gqa8_batch(
                d_q_blk, d_k_blk, d_v_blk,
                d_kv_arena, sess_stride, layer_k_off, layer_v_off,
                d_attn_split_m, d_attn_split_l, d_attn_split_o,
                wo_q8 ? nullptr : d_attn_out,
                wo_q8 ? d_x_q8 : nullptr,
                n_sessions, block_size, QH, KVH, D, W, d_bparams, stream);

            dflash2_ops::gemv_b8(lw.attn_output.ref, lw.attn_output.is_row_local_soa,
                                 d_attn_out, d_x_q8, d_wo_out, total_tokens, stream);

            const bool fcp_q8 = dflash2_needs_q8_1(lw.ffn_conv_proj.ref.dtype);
            dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.attn_conv_base, cur, lw.ffn_norm,
                                               alt, d_norm, fcp_q8 ? d_x_q8 : nullptr,
                                               nullptr, nullptr, total_tokens, block_size,
                                               H, G, 1, eps, stream);

            // --- FFN sub-block ---
            dflash2_ops::gemv_b8(lw.ffn_conv_proj.ref, lw.ffn_conv_proj.is_row_local_soa,
                                 d_norm, d_x_q8, d_dyn, total_tokens, stream);

            const bool gu_q8 = dflash2_needs_q8_1(lw.ffn_gate.ref.dtype);
            dflash2_ops::conv_2tap(d_norm, d_dyn, lw.ffn_conv_base, d_conv_in,
                                   nullptr, gu_q8 ? d_x_q8 : nullptr,
                                   total_tokens, H, G, 0, stream, block_size);

            const bool down_q8 = dflash2_needs_q8_1(lw.ffn_down.ref.dtype);
            const bool emit_ffn_q8 = (lw.ffn_gate.ref.dtype == quant::GgmlType::Q8_0) &&
                                     (lw.ffn_up.ref.dtype == quant::GgmlType::Q8_0) &&
                                     down_q8 && ((kDFlash2Ffn % 32u) == 0u);
            dflash2_ops::gemv_ffn_gate_up_silu_b8(lw.ffn_gate.ref, lw.ffn_up.ref,
                                                  lw.ffn_gate.is_row_local_soa,
                                                  d_conv_in, d_x_q8,
                                                  emit_ffn_q8 ? nullptr : d_ffn_inter, total_tokens, stream,
                                                  emit_ffn_q8 ? d_ffn_q8 : nullptr);
            if (down_q8 && !emit_ffn_q8) {
                quant::quant_q8_1_vec(d_ffn_inter, d_ffn_q8, total_tokens,
                                      static_cast<int>(kDFlash2Ffn), stream);
            }
            dflash2_ops::gemv_b8(lw.ffn_down.ref, lw.ffn_down.is_row_local_soa,
                                 d_ffn_inter, d_ffn_q8, d_wo_out, total_tokens, stream);

            if (il + 1 < static_cast<int>(kDFlash2Layers)) {
                const bool next_acp_q8 = dflash2_needs_q8_1(
                    layers[static_cast<size_t>(il + 1)].attn_conv_proj.ref.dtype);
                dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.ffn_conv_base, alt,
                                                   layers[static_cast<size_t>(il + 1)].attn_norm,
                                                   cur, d_norm, next_acp_q8 ? d_x_q8 : nullptr,
                                                   nullptr, nullptr, total_tokens, block_size,
                                                   H, G, 1, eps, stream);
            } else {
                // Final layer: fuse side=1 conv + residual + output_norm + non-anchor compaction!
                dflash2_ops::conv_2tap_res_rmsnorm(d_wo_out, d_dyn, lw.ffn_conv_base, alt,
                                                   output_norm, nullptr, d_h1, nullptr,
                                                   d_compact_f32, d_compact_q8,
                                                   total_tokens, block_size, H, G, 1, eps, stream);
            }
        }
    }

    void run_selector(int anchor_token_id,
                      int* d_draft_tokens_out,
                      float* d_draft_probs_opt,
                      bool greedy,
                      float temperature,
                      uint64_t rng_seed,
                      hipStream_t stream,
                      const dflash2_ops::DFlash2DraftDeviceParams* d_params_opt = nullptr) {
        constexpr int kDraft = static_cast<int>(kDFlash2DraftTokens);
        constexpr int H = static_cast<int>(kDFlash2Hidden);
        const float* h_sel = d_h1 + H; // Positions t = 1..7
        const quant::BlockQ8_1* h_sel_q8 = d_x_q8 + (H / 32); // Already quantized by output_norm!

        dflash2_ops::gemv_b8(selector_hidden.ref, selector_hidden.is_row_local_soa,
                             h_sel, h_sel_q8, d_sel_gate, kDraft, stream);

        dflash2_ops::selector_walk(anchor_token_id,
                                   d_cand_ids,
                                   d_unary_vals,
                                   d_sel_gate,
                                   selector_predecessor.ref,
                                   selector_successor.ref,
                                   d_draft_tokens_out,
                                   d_draft_probs_opt,
                                   kDraft,
                                   static_cast<int>(info.selector_top_k),
                                   static_cast<int>(info.selector_rank),
                                   greedy,
                                   temperature,
                                   rng_seed,
                                   stream,
                                   d_params_opt);
    }

    void run_selector_batch(int n_sessions,
                            int block_size,
                            int* d_draft_tokens_out,
                            float* d_draft_probs_opt,
                            const dflash2_ops::DFlash2BatchDraftDeviceParams* d_bparams,
                            hipStream_t stream, DFlash2SelectorOutput selection) {
        const int n_draft = block_size - 1;
        const int total_draft = n_sessions * n_draft;

        dflash2_ops::gemv_b8(selector_hidden.ref, selector_hidden.is_row_local_soa,
                             d_compact_f32, d_compact_q8, d_sel_gate, total_draft, stream);

        if (selection.proposals) {
            dflash2_ops::selector_tree(d_cand_ids, d_unary_vals, d_sel_gate, selector_predecessor.ref,
                                      selector_successor.ref, n_sessions, n_draft, d_bparams, selection, stream);
            return;
        }

        dflash2_ops::selector_walk_batch(d_cand_ids,
                                         d_unary_vals,
                                         d_sel_gate,
                                         selector_predecessor.ref,
                                         selector_successor.ref,
                                         d_draft_tokens_out,
                                         d_draft_probs_opt,
                                         n_sessions,
                                         n_draft,
                                         static_cast<int>(info.selector_top_k),
                                         static_cast<int>(info.selector_rank),
                                         d_bparams,
                                         stream);
    }
};

// ============================================================================
// DFlash2Engine Public Methods
// ============================================================================

DFlash2Engine::DFlash2Engine(const GgufReader& r, const DFlash2Options& opts)
    : impl_(std::make_unique<Impl>(r, opts)) {}

DFlash2Engine::DFlash2Engine(const std::string& path, const DFlash2Options& opts) {
    GgufReader r(path);
    impl_ = std::make_unique<Impl>(r, opts);
}

DFlash2Engine::~DFlash2Engine() noexcept = default;
DFlash2Engine::DFlash2Engine(DFlash2Engine&&) noexcept = default;
DFlash2Engine& DFlash2Engine::operator=(DFlash2Engine&&) noexcept = default;

const DFlash2Inspection& DFlash2Engine::inspection() const noexcept {
    return impl_->info;
}

int DFlash2Engine::max_sessions() const noexcept {
    return impl_->max_sessions;
}

int DFlash2Engine::session_ring_pos_end(int session) const {
    impl_->check_session(session);
    return impl_->sessions[static_cast<size_t>(session)].pos_end;
}

int DFlash2Engine::session_ring_valid_count(int session) const {
    impl_->check_session(session);
    return impl_->sessions[static_cast<size_t>(session)].valid_count;
}

void DFlash2Engine::reset_session(int session) {
    impl_->check_session(session);
    impl_->sessions[static_cast<size_t>(session)] = SessionRingState{};
}

void DFlash2Engine::inject_target_hidden(int session,
                                         const float* d_aux_hidden,
                                         int n_tokens,
                                         int pos_start,
                                         hipStream_t stream) {
    impl_->check_session(session);
    if (!d_aux_hidden) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden: null d_aux_hidden");
    }
    if (n_tokens <= 0 || n_tokens > static_cast<int>(kDFlash2SlidingWindow)) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden: n_tokens must be in 1..2048");
    }
    if (pos_start < 0) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden: pos_start must be >= 0");
    }

    const float eps = static_cast<float>(impl_->info.rms_eps);
    const double rope_base = impl_->info.rope_freq_base;

    if (n_tokens <= static_cast<int>(kDFlash2MaxBatchTokens)) {
        // Low-latency decode/verify path (n_tokens <= 32): single-weight-read GEMVs + HIP Graph capture.
        auto emit_inject = [&](const dflash2_ops::DFlash2InjectDeviceParams* dev_p) {
            if (dflash2_needs_q8_1(impl_->fc.ref.dtype)) {
                quant::quant_q8_1_vec(d_aux_hidden, impl_->d_x_q8, n_tokens,
                                      static_cast<int>(kDFlash2AuxInputDim), stream);
            }
            dflash2_ops::gemv_b8(impl_->fc.ref, false, d_aux_hidden, impl_->d_x_q8,
                                 impl_->d_inject_c, n_tokens, stream);

            bool any_kv_q8 = false;
            for (const auto& lw : impl_->layers) {
                if (dflash2_needs_q8_1(lw.attn_k.ref.dtype) ||
                    dflash2_needs_q8_1(lw.attn_v.ref.dtype)) {
                    any_kv_q8 = true;
                    break;
                }
            }
            dflash2_ops::rmsnorm(impl_->d_inject_c, impl_->enc_output_norm, impl_->d_inject_c,
                                 any_kv_q8 ? impl_->d_x_q8 : nullptr,
                                 n_tokens, static_cast<int>(kDFlash2Hidden), eps, stream);

            for (int il = 0; il < static_cast<int>(kDFlash2Layers); ++il) {
                const auto& lw = impl_->layers[static_cast<size_t>(il)];
                dflash2_ops::gemv_kv_b8(lw.attn_k.ref, lw.attn_v.ref,
                                        impl_->d_inject_c, impl_->d_x_q8,
                                        impl_->d_inject_k, impl_->d_inject_v, n_tokens, stream);
                dflash2_ops::kv_inject_ring(impl_->d_inject_k, impl_->d_inject_v,
                                            lw.attn_k_norm,
                                            impl_->k_ring_ptr(session, il),
                                            impl_->v_ring_ptr(session, il),
                                            n_tokens, pos_start,
                                            static_cast<int>(kDFlash2KvHeads),
                                            static_cast<int>(kDFlash2HeadDim),
                                            static_cast<int>(kDFlash2SlidingWindow),
                                            eps, rope_base, stream, dev_p);
            }
        };

        if (impl_->use_draft_graph && stream != nullptr) {
            auto& slot = impl_->h_inject_params_ring[impl_->inject_param_slot++ & 7u];
            slot.pos_start = pos_start;
            slot._pad = 0;
            hip_check(hipMemcpyAsync(impl_->d_inject_params, &slot, sizeof(slot),
                                     hipMemcpyHostToDevice, stream), "inject params H2D");
            hipGraphExec_t found = nullptr;
            for (const auto& g : impl_->inject_graphs) {
                if (g.session == session && g.n_tokens == n_tokens && g.aux_ptr == d_aux_hidden) {
                    found = g.exec;
                    break;
                }
            }
            if (!found) {
                hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "inject graph begin");
                hipGraph_t graph = nullptr;
                try {
                    emit_inject(impl_->d_inject_params);
                } catch (...) {
                    (void)hipStreamEndCapture(stream, &graph);
                    if (graph) (void)hipGraphDestroy(graph);
                    throw;
                }
                hip_check(hipStreamEndCapture(stream, &graph), "inject graph end");
                hipGraphExec_t exec = nullptr;
                hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inject graph inst");
                (void)hipGraphDestroy(graph);
                impl_->inject_graphs.push_back({exec, session, n_tokens, d_aux_hidden});
                found = exec;
            }
            hip_check(hipGraphLaunch(found, stream), "inject graph launch");
        } else {
            emit_inject(nullptr);
        }
    } else {
        // Chunked prefill tail path (8 < n_tokens <= 2048) via QuantBlas.
        quant::QuantBlas* blas = impl_->ensure_blas();
        for (int off = 0; off < n_tokens; off += kInjectChunkTokens) {
            const int chunk = std::min(kInjectChunkTokens, n_tokens - off);
            const float* src = d_aux_hidden + static_cast<size_t>(off) * kDFlash2AuxInputDim;

            blas->enqueue(impl_->fc.ref, src, impl_->d_inject_c, chunk, stream);
            dflash2_ops::rmsnorm(impl_->d_inject_c, impl_->enc_output_norm, impl_->d_inject_c,
                                 nullptr, chunk, static_cast<int>(kDFlash2Hidden), eps, stream);

            for (int il = 0; il < static_cast<int>(kDFlash2Layers); ++il) {
                const auto& lw = impl_->layers[static_cast<size_t>(il)];
                blas->enqueue(lw.attn_k.ref, impl_->d_inject_c, impl_->d_inject_k, chunk, stream);
                blas->enqueue(lw.attn_v.ref, impl_->d_inject_c, impl_->d_inject_v, chunk, stream);
                dflash2_ops::kv_inject_ring(impl_->d_inject_k, impl_->d_inject_v,
                                            lw.attn_k_norm,
                                            impl_->k_ring_ptr(session, il),
                                            impl_->v_ring_ptr(session, il),
                                            chunk, pos_start + off,
                                            static_cast<int>(kDFlash2KvHeads),
                                            static_cast<int>(kDFlash2HeadDim),
                                            static_cast<int>(kDFlash2SlidingWindow),
                                            eps, rope_base, stream);
            }
        }
    }

    // Update circular ring tracking
    auto& st = impl_->sessions[static_cast<size_t>(session)];
    if (st.valid_count > 0 && pos_start == st.pos_end) {
        st.valid_count = std::min(static_cast<int>(kDFlash2SlidingWindow), st.valid_count + n_tokens);
        st.pos_end = pos_start + n_tokens;
    } else {
        st.valid_count = std::min(static_cast<int>(kDFlash2SlidingWindow), n_tokens);
        st.pos_end = pos_start + n_tokens;
    }
}

void DFlash2Engine::draft_block(int session,
                                int anchor_token_id,
                                int pos_start,
                                const quant::TensorRef& target_tok_embd,
                                const quant::TensorRef& target_lm_head_soa,
                                const uint32_t* target_lm_head_soa_ptr_opt,
                                int* d_draft_tokens_out,
                                float* d_draft_probs_opt,
                                bool greedy,
                                float temperature,
                                uint64_t rng_seed,
                                hipStream_t stream) {
    if (!d_draft_tokens_out) {
        throw std::invalid_argument("DFlash2Engine::draft_block: null d_draft_tokens_out");
    }
    quant::validate_tensor_ref(target_lm_head_soa, "DFlash2Engine::draft_block(target_lm_head)");
    if (target_lm_head_soa.cols != static_cast<int>(kDFlash2Hidden) ||
        target_lm_head_soa.rows != static_cast<int>(impl_->info.vocab_size)) {
        throw std::invalid_argument("DFlash2Engine::draft_block: target_lm_head shape mismatch");
    }

    impl_->run_backbone(session, anchor_token_id, pos_start, target_tok_embd, stream);

    constexpr int kDraft = static_cast<int>(kDFlash2DraftTokens);
    constexpr int H = static_cast<int>(kDFlash2Hidden);
    const float* h_sel = impl_->d_h1 + H; // positions t = 1..7
    const quant::BlockQ8_1* h_sel_q8 = impl_->d_x_q8 + (H / 32);

    if (target_lm_head_soa_ptr_opt != nullptr &&
        target_lm_head_soa.dtype == quant::GgmlType::Q6_K) {
        quant::TensorRef soa_ref = target_lm_head_soa;
        soa_ref.ptr = target_lm_head_soa_ptr_opt;
        quant::quant_gemv_decode_q6_K_soa_q8_1(soa_ref, h_sel_q8, impl_->d_logits,
                                               kDraft, stream, false, 0, false);
    } else if (target_lm_head_soa_ptr_opt != nullptr &&
               target_lm_head_soa.dtype == quant::GgmlType::Q8_0) {
        quant::TensorRef soa_ref = target_lm_head_soa;
        soa_ref.ptr = target_lm_head_soa_ptr_opt;
        dflash2_ops::gemv_b8(soa_ref, quant::soa_q8_0_is_row_local(H),
                             nullptr, h_sel_q8, impl_->d_logits, kDraft, stream);
    } else if (target_lm_head_soa.dtype == quant::GgmlType::Q8_0) {
        dflash2_ops::gemv_b8(target_lm_head_soa, false, nullptr, h_sel_q8,
                             impl_->d_logits, kDraft, stream);
    } else if (target_lm_head_soa.dtype == quant::GgmlType::BF16) {
        dflash2_ops::gemv_b8(target_lm_head_soa, false, h_sel, nullptr,
                             impl_->d_logits, kDraft, stream);
    } else {
        quant::quant_gemv_decode(target_lm_head_soa, h_sel, impl_->d_logits, kDraft, stream);
    }

    dflash2_ops::topk16(impl_->d_logits, kDraft, static_cast<int>(impl_->info.vocab_size),
                        static_cast<float>(impl_->info.logit_scale),
                        impl_->d_topk_vals, impl_->d_topk_ids,
                        impl_->d_cand_ids, impl_->d_unary_vals, stream);

    impl_->run_selector(anchor_token_id, d_draft_tokens_out, d_draft_probs_opt,
                        greedy, temperature, rng_seed, stream);
}

void DFlash2Engine::draft_block(int session,
                                int anchor_token_id,
                                int pos_start,
                                const quant::TensorRef& target_tok_embd,
                                const DFlash2LmHeadFn& lm_head_fn,
                                int* d_draft_tokens_out,
                                float* d_draft_probs_opt,
                                bool greedy,
                                float temperature,
                                uint64_t rng_seed,
                                hipStream_t stream) {
    if (!d_draft_tokens_out || !lm_head_fn) {
        throw std::invalid_argument("DFlash2Engine::draft_block: null output or lm_head_fn");
    }

    impl_->run_backbone(session, anchor_token_id, pos_start, target_tok_embd, stream);

    constexpr int kDraft = static_cast<int>(kDFlash2DraftTokens);
    constexpr int H = static_cast<int>(kDFlash2Hidden);
    lm_head_fn(impl_->d_h1 + H, kDraft, impl_->d_logits, stream);

    dflash2_ops::topk16(impl_->d_logits, kDraft, static_cast<int>(impl_->info.vocab_size),
                        static_cast<float>(impl_->info.logit_scale),
                        impl_->d_topk_vals, impl_->d_topk_ids,
                        impl_->d_cand_ids, impl_->d_unary_vals, stream);

    impl_->run_selector(anchor_token_id, d_draft_tokens_out, d_draft_probs_opt,
                        greedy, temperature, rng_seed, stream);
}

void DFlash2Engine::draft_block(int session,
                                int anchor_token_id,
                                int pos_start,
                                const quant::TensorRef& target_tok_embd,
                                const DFlash2LmHeadTopKFn& lm_head_topk_fn,
                                int* d_draft_tokens_out,
                                float* d_draft_probs_opt,
                                bool greedy,
                                float temperature,
                                uint64_t rng_seed,
                                hipStream_t stream) {
    if (!d_draft_tokens_out || !lm_head_topk_fn) {
        throw std::invalid_argument("DFlash2Engine::draft_block: null output or lm_head_topk_fn");
    }

    impl_->run_backbone(session, anchor_token_id, pos_start, target_tok_embd, stream);

    constexpr int kDraft = static_cast<int>(kDFlash2DraftTokens);
    constexpr int H = static_cast<int>(kDFlash2Hidden);
    lm_head_topk_fn(impl_->d_h1 + H, kDraft, impl_->d_cand_ids, impl_->d_unary_vals, stream);

    impl_->run_selector(anchor_token_id, d_draft_tokens_out, d_draft_probs_opt,
                        greedy, temperature, rng_seed, stream);
}

void DFlash2Engine::draft_block(int session,
                                int anchor_token_id,
                                int pos_start,
                                const quant::TensorRef& target_tok_embd,
                                const DFlash2LmHeadTopKQ8Fn& lm_head_topk_q8_fn,
                                int* d_draft_tokens_out,
                                float* d_draft_probs_opt,
                                bool greedy,
                                float temperature,
                                uint64_t rng_seed,
                                hipStream_t stream) {
    if (!d_draft_tokens_out || !lm_head_topk_q8_fn) {
        throw std::invalid_argument("DFlash2Engine::draft_block: null output or lm_head_topk_q8_fn");
    }
    impl_->check_session(session);
    if (pos_start < 0) {
        throw std::invalid_argument("DFlash2Engine::draft_block: pos_start must be >= 0");
    }
    if (anchor_token_id < 0 || anchor_token_id >= static_cast<int>(impl_->info.vocab_size)) {
        throw std::invalid_argument("DFlash2Engine::draft_block: anchor_token_id out of range");
    }

    constexpr int kDraft = static_cast<int>(kDFlash2DraftTokens);
    constexpr int H = static_cast<int>(kDFlash2Hidden);
    const quant::BlockQ8_1* h_sel_q8 = impl_->d_x_q8 + (H / 32);

    auto emit_draft = [&](const dflash2_ops::DFlash2DraftDeviceParams* dev_p) {
        impl_->run_backbone(session, anchor_token_id, pos_start, target_tok_embd, stream, dev_p);
        lm_head_topk_q8_fn(impl_->d_h1 + H, h_sel_q8, kDraft, impl_->d_cand_ids, impl_->d_unary_vals, stream);
        impl_->run_selector(anchor_token_id, d_draft_tokens_out, d_draft_probs_opt,
                            greedy, temperature, rng_seed, stream, dev_p);
    };

    if (impl_->use_draft_graph && stream != nullptr) {
        const auto& st = impl_->sessions[static_cast<size_t>(session)];
        const int ctx_pos_begin = (st.valid_count > 0)
            ? std::max(0, st.pos_end - st.valid_count)
            : pos_start;
        auto& slot = impl_->h_draft_params_ring[impl_->draft_param_slot++ & 7u];
        slot.anchor_token_id = anchor_token_id;
        slot.pos_start       = pos_start;
        slot.ctx_pos_begin   = ctx_pos_begin;
        slot.greedy          = greedy ? 1 : 0;
        slot.temperature     = temperature;
        slot._pad            = 0;
        slot.rng_seed        = rng_seed;
        hip_check(hipMemcpyAsync(impl_->d_draft_params, &slot, sizeof(slot),
                                 hipMemcpyHostToDevice, stream), "draft params H2D");

        hipGraphExec_t found = nullptr;
        for (const auto& g : impl_->draft_graphs) {
            if (g.session == session && g.cb_kind == 1 &&
                g.tok_embd_ptr == target_tok_embd.ptr &&
                g.out_tok_ptr == d_draft_tokens_out &&
                g.out_prob_ptr == d_draft_probs_opt) {
                found = g.exec;
                break;
            }
        }
        if (!found) {
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "draft graph begin");
            hipGraph_t graph = nullptr;
            try {
                emit_draft(impl_->d_draft_params);
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            hip_check(hipStreamEndCapture(stream, &graph), "draft graph end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "draft graph inst");
            (void)hipGraphDestroy(graph);
            impl_->draft_graphs.push_back({exec, session, 1, target_tok_embd.ptr,
                                           d_draft_tokens_out, d_draft_probs_opt});
            found = exec;
        }
        hip_check(hipGraphLaunch(found, stream), "draft graph launch");
    } else {
        emit_draft(nullptr);
    }
}

void DFlash2Engine::inject_target_hidden_batch(const DFlash2BatchInjectInput* inputs,
                                               int n_sessions,
                                               const float* d_aux_hidden,
                                               int total_tokens,
                                               hipStream_t stream) {
    if (!inputs || !d_aux_hidden) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: null pointer");
    }
    if (n_sessions < 1 || n_sessions > static_cast<int>(kDFlash2MaxSessions)) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: n_sessions must be in 1..4");
    }
    if (total_tokens < 1 || total_tokens > static_cast<int>(kDFlash2MaxBatchTokens)) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: total_tokens must be in 1..32");
    }

    auto& slot = impl_->h_batch_inject_params_ring[impl_->batch_inject_param_slot++ & 7u];
    int cursor = 0;
    for (int s = 0; s < n_sessions; ++s) {
        const auto& in = inputs[s];
        impl_->check_session(in.session);
        if (in.n_tokens < 0 || in.pos_start < 0) {
            throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: negative n_tokens or pos_start");
        }
        for (int j = 0; j < in.n_tokens; ++j) {
            if (cursor >= total_tokens) {
                throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: sum(n_tokens) > total_tokens");
            }
            slot.tok[cursor].session_id = in.session;
            slot.tok[cursor].pos = in.pos_start + j;
            ++cursor;
        }
    }
    if (cursor != total_tokens) {
        throw std::invalid_argument("DFlash2Engine::inject_target_hidden_batch: sum(n_tokens) != total_tokens");
    }

    hip_check(hipMemcpyAsync(impl_->d_batch_inject_params, &slot, sizeof(slot),
                             hipMemcpyHostToDevice, stream), "batch inject params H2D");

    const float eps = static_cast<float>(impl_->info.rms_eps);
    const double rope_base = impl_->info.rope_freq_base;
    const size_t sess_stride = impl_->sess_kv_stride_halves();

    auto emit_batch_inject = [&]() {
        if (dflash2_needs_q8_1(impl_->fc.ref.dtype)) {
            quant::quant_q8_1_vec(d_aux_hidden, impl_->d_x_q8, total_tokens,
                                  static_cast<int>(kDFlash2AuxInputDim), stream);
        }
        dflash2_ops::gemv_b8(impl_->fc.ref, false, d_aux_hidden, impl_->d_x_q8,
                             impl_->d_inject_c, total_tokens, stream);

        bool any_kv_q8 = false;
        for (const auto& lw : impl_->layers) {
            if (dflash2_needs_q8_1(lw.attn_k.ref.dtype) ||
                dflash2_needs_q8_1(lw.attn_v.ref.dtype)) {
                any_kv_q8 = true;
                break;
            }
        }
        dflash2_ops::rmsnorm(impl_->d_inject_c, impl_->enc_output_norm, impl_->d_inject_c,
                             any_kv_q8 ? impl_->d_x_q8 : nullptr,
                             total_tokens, static_cast<int>(kDFlash2Hidden), eps, stream);

        for (int il = 0; il < static_cast<int>(kDFlash2Layers); ++il) {
            const auto& lw = impl_->layers[static_cast<size_t>(il)];
            const size_t layer_k_off = (static_cast<size_t>(il) * 2u + 0u) * impl_->kv_layer_half_elems;
            const size_t layer_v_off = (static_cast<size_t>(il) * 2u + 1u) * impl_->kv_layer_half_elems;
            dflash2_ops::gemv_kv_b8(lw.attn_k.ref, lw.attn_v.ref,
                                    impl_->d_inject_c, impl_->d_x_q8,
                                    impl_->d_inject_k, impl_->d_inject_v, total_tokens, stream);
            dflash2_ops::kv_inject_ring_batch(impl_->d_inject_k, impl_->d_inject_v,
                                              lw.attn_k_norm,
                                              impl_->d_kv_arena, sess_stride, layer_k_off, layer_v_off,
                                              total_tokens,
                                              static_cast<int>(kDFlash2KvHeads),
                                              static_cast<int>(kDFlash2HeadDim),
                                              static_cast<int>(kDFlash2SlidingWindow),
                                              eps, rope_base, impl_->d_batch_inject_params, stream);
        }
    };

    if (impl_->use_draft_graph && stream != nullptr) {
        hipGraphExec_t found = nullptr;
        for (const auto& g : impl_->batch_inject_graphs) {
            if (g.total_tokens == total_tokens && g.aux_ptr == d_aux_hidden) {
                found = g.exec;
                break;
            }
        }
        if (!found) {
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "batch inject graph begin");
            hipGraph_t graph = nullptr;
            try {
                emit_batch_inject();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            hip_check(hipStreamEndCapture(stream, &graph), "batch inject graph end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "batch inject graph inst");
            (void)hipGraphDestroy(graph);
            impl_->batch_inject_graphs.push_back({exec, total_tokens, d_aux_hidden});
            found = exec;
        }
        hip_check(hipGraphLaunch(found, stream), "batch inject graph launch");
    } else {
        emit_batch_inject();
    }

    for (int s = 0; s < n_sessions; ++s) {
        const auto& in = inputs[s];
        if (in.n_tokens <= 0) continue;
        auto& st = impl_->sessions[static_cast<size_t>(in.session)];
        if (st.valid_count > 0 && in.pos_start == st.pos_end) {
            st.valid_count = std::min(static_cast<int>(kDFlash2SlidingWindow), st.valid_count + in.n_tokens);
            st.pos_end = in.pos_start + in.n_tokens;
        } else {
            st.valid_count = std::min(static_cast<int>(kDFlash2SlidingWindow), in.n_tokens);
            st.pos_end = in.pos_start + in.n_tokens;
        }
    }
}

void DFlash2Engine::draft_block_batch(const DFlash2BatchSessionInput* inputs,
                                      int n_sessions,
                                      int block_size,
                                      const quant::TensorRef& target_tok_embd,
                                      const DFlash2LmHeadTopKQ8Fn& lm_head_topk_q8_fn,
                                      int* d_draft_tokens_out,
                                      float* d_draft_probs_opt,
                                      hipStream_t stream,
                                      DFlash2SelectorOutput selection) {
    if (!inputs || (!d_draft_tokens_out && !selection.proposals) || !lm_head_topk_q8_fn) {
        throw std::invalid_argument("DFlash2Engine::draft_block_batch: null pointer or callback");
    }
    if (n_sessions < 1 || n_sessions > static_cast<int>(kDFlash2MaxSessions) ||
        block_size < 2 || block_size > static_cast<int>(kDFlash2MaxBlockSize) ||
        n_sessions * block_size > static_cast<int>(kDFlash2MaxBatchTokens) ||
        (selection.proposals && block_size > static_cast<int>(kDFlash2BlockSize))) {
        throw std::invalid_argument("DFlash2Engine::draft_block_batch: invalid n_sessions/block_size");
    }

    auto& slot = impl_->h_batch_draft_params_ring[impl_->batch_draft_param_slot++ & 7u];
    for (int s = 0; s < n_sessions; ++s) {
        const auto& in = inputs[s];
        impl_->check_session(in.session);
        if (in.pos_start < 0 || in.anchor_token_id < 0 ||
            in.anchor_token_id >= static_cast<int>(impl_->info.vocab_size) ||
            (selection.proposals && !in.greedy)) {
            throw std::invalid_argument("DFlash2Engine::draft_block_batch: invalid session position, anchor, or sampling for selector");
        }
        const auto& st = impl_->sessions[static_cast<size_t>(in.session)];
        const int ctx_pos_begin = (st.valid_count > 0)
            ? std::max(0, st.pos_end - st.valid_count)
            : in.pos_start;
        slot.sess[s].session_id      = in.session;
        slot.sess[s].anchor_token_id = in.anchor_token_id;
        slot.sess[s].pos_start       = in.pos_start;
        slot.sess[s].ctx_pos_begin   = ctx_pos_begin;
        slot.sess[s].greedy          = in.greedy ? 1 : 0;
        slot.sess[s].temperature     = in.temperature;
        slot.sess[s].rng_seed        = in.rng_seed;
    }
    hip_check(hipMemcpyAsync(impl_->d_batch_draft_params, &slot, sizeof(slot),
                             hipMemcpyHostToDevice, stream), "batch draft params H2D");

    const int total_draft = n_sessions * (block_size - 1);
    auto emit_batch_draft = [&]() {
        impl_->run_backbone_batch(n_sessions, block_size, target_tok_embd,
                                  impl_->d_batch_draft_params, stream);
        lm_head_topk_q8_fn(impl_->d_compact_f32, impl_->d_compact_q8, total_draft,
                           impl_->d_cand_ids, impl_->d_unary_vals, stream);
        impl_->run_selector_batch(n_sessions, block_size, d_draft_tokens_out,
                                  d_draft_probs_opt, impl_->d_batch_draft_params, stream, selection);
    };

    if (impl_->use_draft_graph && stream != nullptr) {
        hipGraphExec_t found = nullptr;
        for (const auto& g : impl_->batch_draft_graphs) {
            if (g.n_sessions == n_sessions && g.block_size == block_size && g.cb_kind == 1 &&
                g.tok_embd_ptr == target_tok_embd.ptr &&
                g.out_tok_ptr == d_draft_tokens_out &&
                g.out_prob_ptr == d_draft_probs_opt && g.selection == selection) {
                found = g.exec;
                break;
            }
        }
        if (!found) {
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "batch draft graph begin");
            hipGraph_t graph = nullptr;
            try {
                emit_batch_draft();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            hip_check(hipStreamEndCapture(stream, &graph), "batch draft graph end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "batch draft graph inst");
            (void)hipGraphDestroy(graph);
            impl_->batch_draft_graphs.push_back({exec, n_sessions, block_size, 1,
                                                 target_tok_embd.ptr, d_draft_tokens_out, d_draft_probs_opt, selection});
            found = exec;
        }
        hip_check(hipGraphLaunch(found, stream), "batch draft graph launch");
    } else {
        emit_batch_draft();
    }
}

void DFlash2Engine::draft_block_batch(const DFlash2BatchSessionInput* inputs,
                                      int n_sessions,
                                      int block_size,
                                      const quant::TensorRef& target_tok_embd,
                                      const DFlash2LmHeadFn& lm_head_fn,
                                      int* d_draft_tokens_out,
                                      float* d_draft_probs_opt,
                                      hipStream_t stream,
                                      DFlash2SelectorOutput selection) {
    if (!inputs || (!d_draft_tokens_out && !selection.proposals) || !lm_head_fn) {
        throw std::invalid_argument("DFlash2Engine::draft_block_batch: null pointer or callback");
    }
    if (n_sessions < 1 || n_sessions > static_cast<int>(kDFlash2MaxSessions) ||
        block_size < 2 || block_size > static_cast<int>(kDFlash2MaxBlockSize) ||
        n_sessions * block_size > static_cast<int>(kDFlash2MaxBatchTokens) ||
        (selection.proposals && block_size > static_cast<int>(kDFlash2BlockSize))) {
        throw std::invalid_argument("DFlash2Engine::draft_block_batch: invalid n_sessions/block_size");
    }

    auto& slot = impl_->h_batch_draft_params_ring[impl_->batch_draft_param_slot++ & 7u];
    for (int s = 0; s < n_sessions; ++s) {
        const auto& in = inputs[s];
        impl_->check_session(in.session);
        if (in.pos_start < 0 || in.anchor_token_id < 0 ||
            in.anchor_token_id >= static_cast<int>(impl_->info.vocab_size) ||
            (selection.proposals && !in.greedy)) {
            throw std::invalid_argument("DFlash2Engine::draft_block_batch: invalid session position, anchor, or sampling for selector");
        }
        const auto& st = impl_->sessions[static_cast<size_t>(in.session)];
        const int ctx_pos_begin = (st.valid_count > 0)
            ? std::max(0, st.pos_end - st.valid_count)
            : in.pos_start;
        slot.sess[s].session_id      = in.session;
        slot.sess[s].anchor_token_id = in.anchor_token_id;
        slot.sess[s].pos_start       = in.pos_start;
        slot.sess[s].ctx_pos_begin   = ctx_pos_begin;
        slot.sess[s].greedy          = in.greedy ? 1 : 0;
        slot.sess[s].temperature     = in.temperature;
        slot.sess[s].rng_seed        = in.rng_seed;
    }
    hip_check(hipMemcpyAsync(impl_->d_batch_draft_params, &slot, sizeof(slot),
                             hipMemcpyHostToDevice, stream), "batch draft params H2D");

    const int total_draft = n_sessions * (block_size - 1);
    float* logits_buf = impl_->ensure_logits_buf(total_draft);

    auto emit_batch_draft = [&]() {
        impl_->run_backbone_batch(n_sessions, block_size, target_tok_embd,
                                  impl_->d_batch_draft_params, stream);
        lm_head_fn(impl_->d_compact_f32, total_draft, logits_buf, stream);
        dflash2_ops::topk16(logits_buf, total_draft, static_cast<int>(impl_->info.vocab_size),
                            static_cast<float>(impl_->info.logit_scale),
                            impl_->d_topk_vals, impl_->d_topk_ids,
                            impl_->d_cand_ids, impl_->d_unary_vals, stream);
        impl_->run_selector_batch(n_sessions, block_size, d_draft_tokens_out,
                                  d_draft_probs_opt, impl_->d_batch_draft_params, stream, selection);
    };

    if (impl_->use_draft_graph && stream != nullptr) {
        hipGraphExec_t found = nullptr;
        for (const auto& g : impl_->batch_draft_graphs) {
            if (g.n_sessions == n_sessions && g.block_size == block_size && g.cb_kind == 3 &&
                g.tok_embd_ptr == target_tok_embd.ptr &&
                g.out_tok_ptr == d_draft_tokens_out &&
                g.out_prob_ptr == d_draft_probs_opt && g.selection == selection) {
                found = g.exec;
                break;
            }
        }
        if (!found) {
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "batch draft graph3 begin");
            hipGraph_t graph = nullptr;
            try {
                emit_batch_draft();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            hip_check(hipStreamEndCapture(stream, &graph), "batch draft graph3 end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "batch draft graph3 inst");
            (void)hipGraphDestroy(graph);
            impl_->batch_draft_graphs.push_back({exec, n_sessions, block_size, 3,
                                                 target_tok_embd.ptr, d_draft_tokens_out, d_draft_probs_opt, selection});
            found = exec;
        }
        hip_check(hipGraphLaunch(found, stream), "batch draft graph3 launch");
    } else {
        emit_batch_draft();
    }
}

const int32_t* DFlash2Engine::last_cand_ids_device() const noexcept {
    return impl_->d_cand_ids;
}

const float* DFlash2Engine::last_hidden_device() const noexcept {
    return impl_->d_h1;
}

} // namespace g4
