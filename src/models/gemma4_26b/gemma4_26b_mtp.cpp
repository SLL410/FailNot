#include "g4/models/gemma4_26b_mtp.hpp"
#include "g4/models/gemma4_26b_verify_attn.hpp"
#include "g4/models/gemma4_26b_verify_linear.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g4 {
namespace {

constexpr uint32_t kGgmlTypeF32 = 0;
constexpr uint32_t kGgmlTypeQ4_0 = 2;
constexpr uint32_t kMaxPenaltyTokens = 512;
constexpr size_t kRecentHistoryCap = 2048;
constexpr size_t kDeviceAlign = 256;
constexpr size_t kPinnedUploadStagingBytes = 16ull << 20; // 16 MiB temporary DMA staging slab
constexpr int kMtpLocalAttnMaxSplits = 12;                // 12 * 8 KVH = 96 CTAs on RX 7900 XTX
constexpr int kMtpGlobalAttnMaxSplits = 48;               // 48 * 2 KVH = 96 CTAs on RX 7900 XTX
constexpr int kMtp26B_TreeMaxBatch = 2;                   // Depth-parallel tree drafting batch bound

inline size_t align_up(size_t n, size_t a = kDeviceAlign) noexcept {
    return (n + a - 1) & ~(a - 1);
}

inline void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

struct DeviceSlab {
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceSlab() = default;
    explicit DeviceSlab(size_t n) : bytes(n) {
        if (n > 0) {
            hip_check(hipMalloc(&ptr, n), "hipMalloc(mtp26b)");
        }
    }
    ~DeviceSlab() {
        if (ptr) {
            (void)hipFree(ptr);
        }
    }
    DeviceSlab(const DeviceSlab&) = delete;
    DeviceSlab& operator=(const DeviceSlab&) = delete;
    DeviceSlab(DeviceSlab&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceSlab& operator=(DeviceSlab&& o) noexcept {
        if (this != &o) {
            if (ptr) (void)hipFree(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
};

struct PinnedSlab {
    void* ptr = nullptr;
    size_t bytes = 0;

    PinnedSlab() = default;
    explicit PinnedSlab(size_t n) : bytes(n) {
        if (n > 0) {
            hip_check(hipHostMalloc(&ptr, n), "hipHostMalloc(mtp26b)");
        }
    }
    ~PinnedSlab() {
        if (ptr) {
            (void)hipHostFree(ptr);
        }
    }
    PinnedSlab(const PinnedSlab&) = delete;
    PinnedSlab& operator=(const PinnedSlab&) = delete;
    PinnedSlab(PinnedSlab&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    PinnedSlab& operator=(PinnedSlab&& o) noexcept {
        if (this != &o) {
            if (ptr) (void)hipHostFree(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
};

struct ExpectedTensor {
    std::string name;
    uint32_t dtype;
    std::vector<uint64_t> dims;
};

std::vector<ExpectedTensor> expected_mtp_tensors_26b() {
    std::vector<ExpectedTensor> out;
    out.reserve(49);
    out.push_back({"token_embd.weight", kGgmlTypeQ4_0, {kMtp26B_Hidden, kMtp26B_Vocab}});
    out.push_back({"output_norm.weight", kGgmlTypeF32, {kMtp26B_Hidden}});
    out.push_back({"rope_freqs.weight", kGgmlTypeF32, {kMtp26B_GlobalHeadDim / 2}});
    out.push_back({"nextn.pre_projection.weight", kGgmlTypeQ4_0, {kMtp26B_PreProjIn, kMtp26B_Hidden}});
    out.push_back({"nextn.post_projection.weight", kGgmlTypeQ4_0, {kMtp26B_Hidden, kMtp26B_BackboneHidden}});
    for (uint32_t il = 0; il < kMtp26B_Layers; ++il) {
        const bool full = (il == kMtp26B_Layers - 1);
        const uint64_t head_dim = full ? kMtp26B_GlobalHeadDim : kMtp26B_LocalHeadDim;
        const uint64_t q_dim = uint64_t(kMtp26B_QueryHeads) * head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        out.push_back({p + "attn_norm.weight", kGgmlTypeF32, {kMtp26B_Hidden}});
        out.push_back({p + "attn_q.weight", kGgmlTypeQ4_0, {kMtp26B_Hidden, q_dim}});
        out.push_back({p + "attn_q_norm.weight", kGgmlTypeF32, {head_dim}});
        out.push_back({p + "attn_output.weight", kGgmlTypeQ4_0, {q_dim, kMtp26B_Hidden}});
        out.push_back({p + "post_attention_norm.weight", kGgmlTypeF32, {kMtp26B_Hidden}});
        out.push_back({p + "ffn_norm.weight", kGgmlTypeF32, {kMtp26B_Hidden}});
        out.push_back({p + "ffn_gate.weight", kGgmlTypeQ4_0, {kMtp26B_Hidden, kMtp26B_Ffn}});
        out.push_back({p + "ffn_up.weight", kGgmlTypeQ4_0, {kMtp26B_Hidden, kMtp26B_Ffn}});
        out.push_back({p + "ffn_down.weight", kGgmlTypeQ4_0, {kMtp26B_Ffn, kMtp26B_Hidden}});
        out.push_back({p + "post_ffw_norm.weight", kGgmlTypeF32, {kMtp26B_Hidden}});
        out.push_back({p + "layer_output_scale.weight", kGgmlTypeF32, {1}});
    }
    return out;
}

uint64_t extract_uint_scalar(const MetadataScalar& s, std::string_view key) {
    uint64_t val = 0;
    bool ok = false;
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, uint16_t> ||
                          std::is_same_v<T, uint32_t> || std::is_same_v<T, uint64_t>) {
                val = static_cast<uint64_t>(v);
                ok = true;
            } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
                                 std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>) {
                if (v >= 0) {
                    val = static_cast<uint64_t>(v);
                    ok = true;
                }
            }
        },
        s);
    if (!ok) {
        throw std::invalid_argument("26B MTP GGUF array element is not a non-negative integer for key: " +
                                    std::string(key));
    }
    return val;
}

bool extract_bool_scalar(const MetadataScalar& s, std::string_view key) {
    if (const auto* b = std::get_if<bool>(&s)) {
        return *b;
    }
    throw std::invalid_argument("26B MTP GGUF array element is not a boolean for key: " + std::string(key));
}

void require_uint_key(const GgufReader& r, std::string_view key, uint64_t expected) {
    const auto v = r.get_uint(key);
    if (!v || *v != expected) {
        std::string msg = "26B MTP GGUF key mismatch for " + std::string(key) +
                          " (expected " + std::to_string(expected);
        if (v) {
            msg += ", got " + std::to_string(*v);
        } else {
            msg += ", key missing";
        }
        msg += ")";
        throw std::invalid_argument(msg);
    }
}

void require_float_key(const GgufReader& r, std::string_view key, double expected, double tol) {
    const auto v = r.get_float(key);
    if (!v || !std::isfinite(*v) || std::abs(*v - expected) > tol) {
        throw std::invalid_argument("26B MTP GGUF float key mismatch for " + std::string(key));
    }
}

inline bool better_cand(float va, uint32_t ida, float vb, uint32_t idb) noexcept {
    return (va > vb) || (va == vb && ida < idb);
}

inline float apply_softcap(float v, float cap) noexcept {
    return (cap > 0.0f) ? (cap * std::tanh(v / cap)) : v;
}

struct TopEntry {
    float value;
    uint32_t id;
};

// Min-heap comparator keeping the WORST of the top-k entries at the heap root.
struct WorseEntryFirst {
    bool operator()(const TopEntry& a, const TopEntry& b) const noexcept {
        return better_cand(a.value, a.id, b.value, b.id);
    }
};

inline float safe_raw_lower_bound(float cap_val, float softcap) noexcept {
    if (softcap <= 0.0f) {
        return cap_val;
    }
    if (cap_val > softcap) {
        return std::numeric_limits<float>::infinity();
    }
    if (cap_val >= softcap * (1.0f - 1e-4f)) {
        return softcap * 4.0f;
    }
    if (cap_val <= -softcap * (1.0f - 1e-4f)) {
        return -std::numeric_limits<float>::infinity();
    }
    const double ratio = std::clamp(double(cap_val) / double(softcap), -0.9999999, 0.9999999);
    const double inv = double(softcap) * std::atanh(ratio);
    return static_cast<float>(inv - 1e-2);
}

void validate_mtp_options_26b(const MtpOptions& opts) {
    if (opts.draft_tokens == 0 || opts.draft_tokens > kMtp26B_MaxDraftK) {
        throw std::invalid_argument("MtpOptions::draft_tokens must be in 1..7 for Gemma 4 26B-A4B");
    }
    if (!std::isfinite(opts.min_prob) || opts.min_prob < 0.0f || opts.min_prob > 1.0f) {
        throw std::invalid_argument("MtpOptions::min_prob must be finite in [0, 1]");
    }
}

void validate_sampling_options_26b(const SamplingOptions& s) {
    if (!std::isfinite(s.repeat_penalty) || s.repeat_penalty <= 0.0f) {
        throw std::invalid_argument("repeat_penalty must be finite and > 0");
    }
    if (!std::isfinite(s.presence_penalty) || s.presence_penalty < -2.0f || s.presence_penalty > 2.0f) {
        throw std::invalid_argument("presence_penalty must be in [-2, 2]");
    }
    if (!std::isfinite(s.frequency_penalty) || s.frequency_penalty < -2.0f || s.frequency_penalty > 2.0f) {
        throw std::invalid_argument("frequency_penalty must be in [-2, 2]");
    }
    if (!s.is_greedy()) {
        if (!std::isfinite(s.temperature) || s.temperature <= 0.0f) {
            throw std::invalid_argument("temperature must be finite and > 0");
        }
        if (s.top_k < 1) {
            throw std::invalid_argument("top_k must be >= 1");
        }
        if (!std::isfinite(s.top_p) || s.top_p <= 0.0f || s.top_p > 1.0f) {
            throw std::invalid_argument("top_p must be finite in (0, 1]");
        }
        if (!std::isfinite(s.min_p) || s.min_p < 0.0f || s.min_p > 1.0f) {
            throw std::invalid_argument("min_p must be finite in [0, 1]");
        }
    }
}

} // namespace

// ============================================================================
// GGUF Detection & 49-Tensor Validation
// ============================================================================

bool is_gemma4_26b_mtp(const GgufReader& r) {
    if (r.get_string("general.architecture") != "gemma4-assistant") return false;
    const auto blocks = r.get_uint("gemma4-assistant.block_count");
    const auto h_mtp = r.get_uint("gemma4-assistant.embedding_length");
    const auto h_out = r.get_uint("gemma4-assistant.embedding_length_out");
    return blocks && *blocks == kMtp26B_Layers &&
           h_mtp && *h_mtp == kMtp26B_Hidden &&
           h_out && *h_out == kMtp26B_BackboneHidden;
}

namespace {
struct Mtp26BScratchLayout {
    size_t attn_ws_bytes = 0;
    size_t argmax_ws_bytes = 0;
    size_t o_tok = 0, o_pos0 = 0, o_h0 = 0, o_h1 = 0, o_xh = 0, o_cur = 0;
    size_t o_norm = 0, o_res = 0, o_ffn_in = 0, o_q = 0, o_att_out = 0, o_att_proj = 0;
    size_t o_ffn_act = 0, o_ffn_raw = 0, o_logits = 0, o_argmax_id = 0, o_argmax_val = 0;
    size_t o_argmax_prob = 0, o_draft_chain = 0, o_top2_out = 0, o_spine_state = 0;
    size_t o_attn_ws = 0, o_argmax_ws = 0;
    size_t total_bytes = 0;
};

Mtp26BScratchLayout compute_mtp_26b_scratch_layout() {
    Mtp26BScratchLayout s{};
    gpu::m26b::Attn26BParams local_p{};
    local_p.batch = kMtp26B_TreeMaxBatch;
    local_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
    local_p.kv_heads = static_cast<int>(kMtp26B_LocalKvHeads);
    local_p.head_dim = static_cast<int>(kMtp26B_LocalHeadDim);
    local_p.window = kMtp26B_Window;
    local_p.ring = true;
    local_p.exclusive_kv_end = true;
    local_p.splits = kMtpLocalAttnMaxSplits;

    gpu::m26b::Attn26BParams global_b1{};
    global_b1.batch = 1;
    global_b1.query_heads = static_cast<int>(kMtp26B_QueryHeads);
    global_b1.kv_heads = static_cast<int>(kMtp26B_GlobalKvHeads);
    global_b1.head_dim = static_cast<int>(kMtp26B_GlobalHeadDim);
    global_b1.window = 0;
    global_b1.ring = false;
    global_b1.exclusive_kv_end = true;
    global_b1.splits = kMtpGlobalAttnMaxSplits;

    gpu::m26b::Attn26BParams global_b2 = global_b1;
    global_b2.batch = kMtp26B_TreeMaxBatch;
    global_b2.splits = kMtpGlobalAttnMaxSplits;

    s.attn_ws_bytes = std::max({
        gpu::m26b::verify_attn_26b_ws_bytes(local_p),
        gpu::m26b::verify_attn_26b_ws_bytes(global_b1),
        gpu::m26b::verify_attn_26b_ws_bytes(global_b2),
    });
    s.argmax_ws_bytes = std::max(
        gpu::m26b::q4_verify_lm_head_ws_bytes_26b(static_cast<int>(kMtp26B_Vocab), 1),
        gpu::m26b::q4_lm_head_top2_batch_ws_bytes_26b(static_cast<int>(kMtp26B_Vocab), kMtp26B_TreeMaxBatch));

    size_t total = 0;
    auto reserve = [&](size_t bytes) -> size_t {
        const size_t o = total;
        total += align_up(bytes);
        return o;
    };

    s.o_tok = reserve(size_t(kMtp26B_TreeMaxBatch) * sizeof(uint32_t));
    s.o_pos0 = reserve(size_t(kMtp26B_TreeMaxBatch) * sizeof(uint32_t));
    s.o_h0 = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_BackboneHidden * sizeof(float));
    s.o_h1 = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_BackboneHidden * sizeof(float));
    s.o_xh = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_PreProjIn * sizeof(float));
    s.o_cur = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_norm = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_res = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_ffn_in = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_q = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_QueryHeads * kMtp26B_GlobalHeadDim * sizeof(float));
    s.o_att_out = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_QueryHeads * kMtp26B_GlobalHeadDim * sizeof(float));
    s.o_att_proj = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_ffn_act = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Ffn * sizeof(float));
    s.o_ffn_raw = reserve(size_t(kMtp26B_TreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
    s.o_logits = reserve(size_t(kMtp26B_Vocab) * sizeof(float));
    s.o_argmax_id = reserve(sizeof(int32_t));
    s.o_argmax_val = reserve(sizeof(float));
    s.o_argmax_prob = reserve(sizeof(float));
    s.o_draft_chain = reserve(kMtp26B_MaxVerifyBatch * sizeof(int32_t));
    s.o_top2_out = reserve(size_t(kMtp26B_TreeMaxBatch) * sizeof(gpu::m26b::Top2Prob26B));
    s.o_spine_state = reserve(sizeof(gpu::m26b::SpineTree8State26B));
    s.o_attn_ws = reserve(s.attn_ws_bytes);
    s.o_argmax_ws = reserve(s.argmax_ws_bytes);
    s.total_bytes = total;
    return s;
}
} // namespace

MtpInspection26B inspect_gemma4_26b_mtp(const GgufReader& r) {
    const auto arch = r.get_string("general.architecture");
    if (!arch || *arch != "gemma4-assistant") {
        throw std::invalid_argument("26B MTP GGUF general.architecture must be \"gemma4-assistant\"");
    }

    // Explicit backbone hidden dim check first so 31B MTP (5376) produces an unmistakable message.
    const auto h_out = r.get_uint("gemma4-assistant.embedding_length_out");
    if (!h_out || *h_out != kMtp26B_BackboneHidden) {
        std::string msg = "26B MTP GGUF embedding_length_out mismatch: expected 2816 for Gemma 4 26B-A4B";
        if (h_out) {
            msg += ", got " + std::to_string(*h_out);
            if (*h_out == 5376u) {
                msg += " (this checkpoint targets Gemma 4 31B Dense, not 26B-A4B)";
            }
        } else {
            msg += " (key missing)";
        }
        throw std::invalid_argument(msg);
    }

    require_uint_key(r, "gemma4-assistant.block_count", kMtp26B_Layers);
    if (const auto nextn = r.get_uint("gemma4-assistant.nextn_predict_layers")) {
        if (*nextn != kMtp26B_Layers) {
            throw std::invalid_argument("26B MTP GGUF nextn_predict_layers must be 4");
        }
    }
    require_uint_key(r, "gemma4-assistant.embedding_length", kMtp26B_Hidden);
    require_uint_key(r, "gemma4-assistant.feed_forward_length", kMtp26B_Ffn);
    require_uint_key(r, "gemma4-assistant.attention.head_count", kMtp26B_QueryHeads);
    require_uint_key(r, "gemma4-assistant.attention.sliding_window", kMtp26B_Window);
    if (const auto shared = r.get_uint("gemma4-assistant.attention.shared_kv_layers")) {
        if (*shared != kMtp26B_Layers) {
            throw std::invalid_argument("26B MTP GGUF shared_kv_layers must be 4");
        }
    }
    require_uint_key(r, "gemma4-assistant.attention.key_length", kMtp26B_GlobalHeadDim);
    require_uint_key(r, "gemma4-assistant.attention.value_length", kMtp26B_GlobalHeadDim);
    require_uint_key(r, "gemma4-assistant.attention.key_length_swa", kMtp26B_LocalHeadDim);
    require_uint_key(r, "gemma4-assistant.attention.value_length_swa", kMtp26B_LocalHeadDim);
    if (const auto rdim = r.get_uint("gemma4-assistant.rope.dimension_count")) {
        if (*rdim != kMtp26B_GlobalHeadDim) {
            throw std::invalid_argument("26B MTP GGUF rope.dimension_count must be 512");
        }
    }
    if (const auto rdim_swa = r.get_uint("gemma4-assistant.rope.dimension_count_swa")) {
        if (*rdim_swa != kMtp26B_LocalHeadDim) {
            throw std::invalid_argument("26B MTP GGUF rope.dimension_count_swa must be 256");
        }
    }
    require_float_key(r, "gemma4-assistant.rope.freq_base", 1000000.0, 1.0);
    require_float_key(r, "gemma4-assistant.rope.freq_base_swa", 10000.0, 1e-2);
    require_float_key(r, "gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6, 1e-9);

    if (const auto cap = r.get_float("gemma4-assistant.final_logit_softcapping")) {
        if (*cap != 0.0) {
            throw std::invalid_argument("Gemma 4 26B-A4B MTP must not have final_logit_softcapping");
        }
    }

    // Validate head_count_kv == [8, 8, 8, 2] and sliding_window_pattern == [true, true, true, false].
    const auto& meta = r.metadata();
    {
        const auto it = meta.find("gemma4-assistant.attention.head_count_kv");
        if (it == meta.end()) {
            throw std::invalid_argument("26B MTP GGUF missing gemma4-assistant.attention.head_count_kv");
        }
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr || arr->values.size() != kMtp26B_Layers) {
            throw std::invalid_argument("26B MTP GGUF head_count_kv must be a 4-element array");
        }
        const std::array<uint64_t, 4> expected_kvh{
            kMtp26B_LocalKvHeads, kMtp26B_LocalKvHeads, kMtp26B_LocalKvHeads, kMtp26B_GlobalKvHeads};
        for (size_t i = 0; i < kMtp26B_Layers; ++i) {
            if (extract_uint_scalar(arr->values[i], "head_count_kv") != expected_kvh[i]) {
                throw std::invalid_argument("26B MTP GGUF head_count_kv mismatch at layer " + std::to_string(i));
            }
        }
    }
    {
        const auto it = meta.find("gemma4-assistant.attention.sliding_window_pattern");
        if (it == meta.end()) {
            throw std::invalid_argument("26B MTP GGUF missing gemma4-assistant.attention.sliding_window_pattern");
        }
        const auto* arr = std::get_if<MetadataArray>(&it->second.value);
        if (!arr || arr->values.size() != kMtp26B_Layers) {
            throw std::invalid_argument("26B MTP GGUF sliding_window_pattern must be a 4-element array");
        }
        const std::array<bool, 4> expected_swa{true, true, true, false};
        for (size_t i = 0; i < kMtp26B_Layers; ++i) {
            if (extract_bool_scalar(arr->values[i], "sliding_window_pattern") != expected_swa[i]) {
                throw std::invalid_argument("26B MTP GGUF sliding_window_pattern mismatch at layer " +
                                            std::to_string(i));
            }
        }
    }

    // Reject unsupported masked embedding compression tensors.
    if (r.find_tensor("masked_embedding.centroids.weight") ||
        r.find_tensor("masked_embedding.token_ordering")) {
        throw std::invalid_argument("26B MTP GGUF masked_embedding tensors are not supported");
    }

    const auto expected = expected_mtp_tensors_26b();
    if (r.tensors().size() != expected.size()) {
        throw std::invalid_argument("26B MTP GGUF tensor count mismatch: expected " +
                                    std::to_string(expected.size()) + ", got " +
                                    std::to_string(r.tensors().size()));
    }

    uint64_t total_weight_bytes = 0;
    uint64_t total_aligned_bytes = 0;
    for (const auto& exp : expected) {
        const TensorInfo* info = r.find_tensor(exp.name);
        if (!info) {
            throw std::invalid_argument("26B MTP GGUF missing required tensor: " + exp.name);
        }
        if (info->dtype != exp.dtype) {
            throw std::invalid_argument("26B MTP GGUF dtype mismatch for tensor: " + exp.name);
        }
        if (info->dimensions != exp.dims) {
            throw std::invalid_argument("26B MTP GGUF shape mismatch for tensor: " + exp.name);
        }
        const auto data = r.tensor_data(exp.name);
        if (data.size() != info->byte_size) {
            throw std::runtime_error("26B MTP GGUF byte size mismatch for tensor: " + exp.name);
        }
        if (exp.dtype == kGgmlTypeF32) {
            const bool require_positive = (exp.name == "rope_freqs.weight");
            const size_t n = data.size() / sizeof(float);
            for (size_t i = 0; i < n; ++i) {
                float v = 0.0f;
                std::memcpy(&v, data.data() + i * sizeof(float), sizeof(float));
                if (!std::isfinite(v) || (require_positive && !(v > 0.0f))) {
                    throw std::runtime_error("26B MTP GGUF invalid F32 tensor value in: " + exp.name);
                }
            }
        }
        total_weight_bytes += info->byte_size;
        total_aligned_bytes += align_up(info->byte_size);
    }

    MtpInspection26B insp{};
    insp.block_count = kMtp26B_Layers;
    insp.hidden_dim = kMtp26B_Hidden;
    insp.backbone_hidden_dim = kMtp26B_BackboneHidden;
    insp.ffn_dim = kMtp26B_Ffn;
    insp.query_heads = kMtp26B_QueryHeads;
    insp.vocab_size = kMtp26B_Vocab;
    insp.tensor_count = static_cast<uint32_t>(expected.size());
    insp.weight_bytes = total_weight_bytes;
    insp.weight_arena_bytes = total_aligned_bytes;
    insp.scratch_bytes = compute_mtp_26b_scratch_layout().total_bytes;
    insp.kv_bytes = 0;
    return insp;
}

// ============================================================================
// Pure Lossless Speculative Sampling & Verification Primitives
// ============================================================================

float SparseDist26B::prob(uint32_t token_id) const noexcept {
    for (uint32_t i = 0; i < count; ++i) {
        if (entries[i].id == token_id) {
            return entries[i].prob;
        }
    }
    return 0.0f;
}

float mtp_next_uniform_26b(uint64_t& rng_state) noexcept {
    rng_state += 0x9e3779b97f4a7c15ull;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

DraftGreedyPick26B mtp_pick_draft_greedy_26b(std::span<const float> raw_logits,
                                             bool compute_max_prob) {
    if (raw_logits.empty()) {
        throw std::invalid_argument("empty logits span");
    }
    const size_t vocab = raw_logits.size();
    float best_v = -std::numeric_limits<float>::infinity();
    uint32_t best_id = 0;
    bool have_any = false;
    for (size_t i = 0; i < vocab; ++i) {
        const float v = raw_logits[i];
        if (!std::isfinite(v)) {
            throw std::runtime_error("nonfinite MTP draft logits");
        }
        if (!have_any || better_cand(v, static_cast<uint32_t>(i), best_v, best_id)) {
            best_v = v;
            best_id = static_cast<uint32_t>(i);
            have_any = true;
        }
    }
    DraftGreedyPick26B out{best_id, 1.0f};
    if (compute_max_prob) {
        const float thresh = best_v - 18.0f;
        double sum_exp = 0.0;
        for (size_t i = 0; i < vocab; ++i) {
            const float v = raw_logits[i];
            if (v > thresh) {
                sum_exp += std::exp(double(v) - double(best_v));
            }
        }
        out.max_prob = (sum_exp > 0.0 && std::isfinite(sum_exp))
                           ? static_cast<float>(1.0 / sum_exp)
                           : 0.0f;
    }
    return out;
}

SparseDist26B mtp_build_distribution_26b(std::span<const float> raw_logits,
                                         const SamplingOptions& sampling,
                                         std::span<const uint32_t> recent_tokens,
                                         float softcap) {
    validate_sampling_options_26b(sampling);
    if (raw_logits.empty()) {
        throw std::invalid_argument("empty logits span");
    }
    const size_t vocab = raw_logits.size();
    const bool greedy = sampling.is_greedy();
    const uint32_t k_limit = greedy ? 1u : static_cast<uint32_t>(std::min(std::max(sampling.top_k, 1), 128));

    const bool has_pen = sampling.has_penalties() && !recent_tokens.empty();
    std::unordered_map<uint32_t, uint32_t> pen_counts;
    if (has_pen) {
        const size_t win = (sampling.repeat_last_n > 0)
                               ? std::min<size_t>(recent_tokens.size(), sampling.repeat_last_n)
                               : recent_tokens.size();
        const size_t start = recent_tokens.size() - win;
        pen_counts.reserve(std::min<size_t>(win, kMaxPenaltyTokens));
        for (size_t idx = recent_tokens.size(); idx > start; --idx) {
            const uint32_t tid = recent_tokens[idx - 1];
            if (tid >= vocab) continue;
            auto it = pen_counts.find(tid);
            if (it != pen_counts.end()) {
                ++it->second;
            } else if (pen_counts.size() < kMaxPenaltyTokens) {
                pen_counts.emplace(tid, 1u);
            }
        }
    }

    std::array<TopEntry, SparseDist26B::kMaxEntries> heap{};
    uint32_t heap_sz = 0;
    WorseEntryFirst cmp{};

    auto push_cand = [&](float val, uint32_t id) {
        if (heap_sz < k_limit) {
            heap[heap_sz++] = TopEntry{val, id};
            std::push_heap(heap.begin(), heap.begin() + heap_sz, cmp);
        } else if (better_cand(val, id, heap[0].value, heap[0].id)) {
            std::pop_heap(heap.begin(), heap.begin() + heap_sz, cmp);
            heap[heap_sz - 1] = TopEntry{val, id};
            std::push_heap(heap.begin(), heap.begin() + heap_sz, cmp);
        }
    };

    float raw_cutoff = -std::numeric_limits<float>::infinity();
    const bool have_pen_entries = !pen_counts.empty();

    if (have_pen_entries) {
        const float rp = sampling.repeat_penalty;
        const float pp = sampling.presence_penalty;
        const float fp = sampling.frequency_penalty;
        for (const auto& [tid, cnt] : pen_counts) {
            const float raw = raw_logits[tid];
            if (!std::isfinite(raw)) {
                throw std::runtime_error("nonfinite target logits");
            }
            float v = apply_softcap(raw, softcap);
            if (rp != 1.0f && rp > 0.0f) {
                v = (v > 0.0f) ? (v / rp) : (v * rp);
            }
            v -= pp + fp * static_cast<float>(cnt);
            push_cand(v, tid);
        }
        if (heap_sz == k_limit) {
            raw_cutoff = safe_raw_lower_bound(heap[0].value, softcap);
        }
    }

    for (size_t i = 0; i < vocab; ++i) {
        const float raw = raw_logits[i];
        if (!std::isfinite(raw)) {
            throw std::runtime_error("nonfinite target logits");
        }
        if (heap_sz == k_limit && raw < raw_cutoff) {
            continue;
        }
        const uint32_t id = static_cast<uint32_t>(i);
        if (have_pen_entries && pen_counts.find(id) != pen_counts.end()) {
            continue;
        }
        const float v = apply_softcap(raw, softcap);
        if (heap_sz < k_limit || better_cand(v, id, heap[0].value, heap[0].id)) {
            push_cand(v, id);
            if (heap_sz == k_limit) {
                raw_cutoff = safe_raw_lower_bound(heap[0].value, softcap);
            }
        }
    }

    if (heap_sz == 0) {
        throw std::runtime_error("no valid candidates in logits");
    }

    std::sort(heap.begin(), heap.begin() + heap_sz,
              [](const TopEntry& a, const TopEntry& b) {
                  return better_cand(a.value, a.id, b.value, b.id);
              });

    SparseDist26B dist{};
    if (greedy || heap_sz == 1) {
        dist.count = 1;
        dist.max_prob = 1.0f;
        dist.entries[0] = {heap[0].id, 1.0f};
        return dist;
    }

    const float max_v = heap[0].value;
    const float inv_t = 1.0f / sampling.temperature;
    std::array<float, SparseDist26B::kMaxEntries> weights{};
    uint32_t m = 0;
    float sum_w = 0.0f;
    for (uint32_t k = 0; k < heap_sz; ++k) {
        const float wk = std::exp((heap[k].value - max_v) * inv_t);
        if (k > 0 && sampling.min_p > 0.0f && wk < sampling.min_p) {
            break;
        }
        weights[m++] = wk;
        sum_w += wk;
    }
    if (m <= 1 || !(sum_w > 0.0f) || !std::isfinite(sum_w)) {
        dist.count = 1;
        dist.max_prob = 1.0f;
        dist.entries[0] = {heap[0].id, 1.0f};
        return dist;
    }

    uint32_t m_p = m;
    float sum_p = sum_w;
    if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
        float keep_sum = 0.0f;
        m_p = 0;
        for (uint32_t k = 0; k < m; ++k) {
            keep_sum += weights[k];
            const float cum = keep_sum / sum_w;
            m_p = k + 1;
            if (cum >= sampling.top_p) {
                break;
            }
        }
        sum_p = keep_sum;
    }

    const float inv_sum_p = 1.0f / sum_p;
    dist.count = m_p;
    for (uint32_t k = 0; k < m_p; ++k) {
        dist.entries[k] = {heap[k].id, weights[k] * inv_sum_p};
    }
    dist.max_prob = dist.entries[0].prob;
    return dist;
}

uint32_t mtp_sample_sparse_26b(const SparseDist26B& dist, float u) noexcept {
    if (dist.count == 0) return 0;
    if (dist.count == 1) return dist.entries[0].id;
    double cdf = 0.0;
    for (uint32_t k = 0; k < dist.count; ++k) {
        cdf += static_cast<double>(dist.entries[k].prob);
        if (static_cast<double>(u) < cdf) {
            return dist.entries[k].id;
        }
    }
    return dist.entries[dist.count - 1].id;
}

uint32_t mtp_sample_residual_26b(const SparseDist26B& target_p,
                                 const SparseDist26B& draft_q,
                                 float u) noexcept {
    if (target_p.count == 0) return 0;
    std::array<double, SparseDist26B::kMaxEntries> res{};
    double sum_res = 0.0;
    for (uint32_t k = 0; k < target_p.count; ++k) {
        const double p_val = static_cast<double>(target_p.entries[k].prob);
        const double q_val = static_cast<double>(draft_q.prob(target_p.entries[k].id));
        const double r = std::max(0.0, p_val - q_val);
        res[k] = r;
        sum_res += r;
    }
    if (!(sum_res > 0.0) || !std::isfinite(sum_res)) {
        return mtp_sample_sparse_26b(target_p, u);
    }
    const double target_mass = static_cast<double>(u) * sum_res;
    double acc = 0.0;
    uint32_t last_nonzero = 0;
    for (uint32_t k = 0; k < target_p.count; ++k) {
        if (res[k] > 0.0) {
            last_nonzero = k;
            acc += res[k];
            if (target_mass < acc) {
                return target_p.entries[k].id;
            }
        }
    }
    return target_p.entries[last_nonzero].id;
}

VerifyDecision26B mtp_verify_logits_cpu_26b(std::span<const float> target_raw_logits,
                                            uint32_t vocab,
                                            std::span<const uint32_t> verify_tokens,
                                            std::span<const SparseDist26B> draft_dists,
                                            const SamplingOptions& sampling,
                                            std::span<const uint32_t> initial_recent_tokens,
                                            const std::function<bool(uint32_t)>& is_stop,
                                            uint64_t& rng_state,
                                            float target_softcap) {
    validate_sampling_options_26b(sampling);
    if (vocab == 0 || verify_tokens.empty()) {
        throw std::invalid_argument("invalid vocab or empty verify_tokens");
    }
    const size_t batch = verify_tokens.size();
    const size_t k_draft = batch - 1;
    if (target_raw_logits.size() != batch * size_t(vocab)) {
        throw std::invalid_argument("target_raw_logits size does not match batch * vocab");
    }
    const bool greedy = sampling.is_greedy();
    if (!greedy && draft_dists.size() != k_draft) {
        throw std::invalid_argument("stochastic verification requires draft_dists.size() == K");
    }

    std::vector<uint32_t> recent;
    if (sampling.has_penalties()) {
        const size_t keep = std::min(initial_recent_tokens.size(), kRecentHistoryCap);
        recent.reserve(keep + batch);
        recent.insert(recent.end(),
                      initial_recent_tokens.end() - static_cast<std::ptrdiff_t>(keep),
                      initial_recent_tokens.end());
    }

    auto advance_recent = [&](uint32_t consumed_tok) {
        if (!sampling.has_penalties()) return;
        recent.push_back(consumed_tok);
        if (recent.size() > kRecentHistoryCap) {
            recent.erase(recent.begin(),
                         recent.begin() + static_cast<std::ptrdiff_t>(recent.size() - kRecentHistoryCap));
        }
    };

    VerifyDecision26B decision{};
    decision.emitted.reserve(batch);

    for (size_t i = 0; i < k_draft; ++i) {
        advance_recent(verify_tokens[i]);
        const auto row_logits = target_raw_logits.subspan(i * size_t(vocab), vocab);
        const uint32_t d_i = verify_tokens[i + 1];

        if (greedy) {
            const SparseDist26B p_i = mtp_build_distribution_26b(row_logits, sampling, recent, target_softcap);
            const uint32_t t_i = p_i.entries[0].id;
            if (t_i == d_i) {
                decision.emitted.push_back(d_i);
                decision.accepted_drafts = static_cast<uint32_t>(i + 1);
                if (is_stop && is_stop(d_i)) {
                    decision.h_row_index = static_cast<uint32_t>(i);
                    decision.stopped_eos = true;
                    return decision;
                }
            } else {
                decision.emitted.push_back(t_i);
                decision.h_row_index = static_cast<uint32_t>(i);
                decision.stopped_eos = (is_stop && is_stop(t_i));
                return decision;
            }
        } else {
            const SparseDist26B p_i = mtp_build_distribution_26b(row_logits, sampling, recent, target_softcap);
            const float p_d = p_i.prob(d_i);
            const float q_d = draft_dists[i].prob(d_i);
            const float u_accept = mtp_next_uniform_26b(rng_state);
            const bool accepted =
                (q_d > 0.0f) && (static_cast<double>(u_accept) * static_cast<double>(q_d) <=
                                 static_cast<double>(p_d));
            if (accepted) {
                decision.emitted.push_back(d_i);
                decision.accepted_drafts = static_cast<uint32_t>(i + 1);
                if (is_stop && is_stop(d_i)) {
                    decision.h_row_index = static_cast<uint32_t>(i);
                    decision.stopped_eos = true;
                    return decision;
                }
            } else {
                const float u_res = mtp_next_uniform_26b(rng_state);
                const uint32_t t_i = mtp_sample_residual_26b(p_i, draft_dists[i], u_res);
                decision.emitted.push_back(t_i);
                decision.h_row_index = static_cast<uint32_t>(i);
                decision.stopped_eos = (is_stop && is_stop(t_i));
                return decision;
            }
        }
    }

    // All K drafted tokens accepted (or K == 0): emit bonus token from row k_draft.
    advance_recent(verify_tokens[k_draft]);
    const auto bonus_logits = target_raw_logits.subspan(k_draft * size_t(vocab), vocab);
    const SparseDist26B p_bonus = mtp_build_distribution_26b(bonus_logits, sampling, recent, target_softcap);
    const uint32_t t_bonus = greedy
                                 ? p_bonus.entries[0].id
                                 : mtp_sample_sparse_26b(p_bonus, mtp_next_uniform_26b(rng_state));
    decision.emitted.push_back(t_bonus);
    decision.h_row_index = static_cast<uint32_t>(k_draft);
    decision.stopped_eos = (is_stop && is_stop(t_bonus));
    return decision;
}

TreeVerifyDecision26B mtp_verify_tree_greedy_cpu_26b(std::span<const float> target_raw_logits,
                                                     uint32_t vocab,
                                                     std::span<const uint32_t> tree_tokens,
                                                     std::span<const int32_t> tree_parent,
                                                     const SamplingOptions& sampling,
                                                     std::span<const uint32_t> initial_recent_tokens,
                                                     const std::function<bool(uint32_t)>& is_stop,
                                                     uint32_t max_remaining,
                                                     float target_softcap) {
    validate_sampling_options_26b(sampling);
    if (!sampling.is_greedy()) {
        throw std::invalid_argument("mtp_verify_tree_greedy_cpu_26b requires greedy sampling");
    }
    if (vocab == 0 || tree_tokens.empty() || tree_tokens.size() != tree_parent.size() ||
        tree_tokens.size() > Gemma4_26B_MtpHost::kMaxVerifyBatch || max_remaining == 0) {
        throw std::invalid_argument("invalid tree verify arguments");
    }
    if (tree_parent[0] != -1) {
        throw std::invalid_argument("tree root parent must be -1");
    }
    const size_t n_nodes = tree_tokens.size();
    for (size_t i = 1; i < n_nodes; ++i) {
        if (tree_parent[i] < 0 || size_t(tree_parent[i]) >= i) {
            throw std::invalid_argument("tree_parent must be in topological order [0 .. i-1]");
        }
    }
    if (target_raw_logits.size() != n_nodes * size_t(vocab)) {
        throw std::invalid_argument("target_raw_logits size does not match tree_tokens.size() * vocab");
    }

    std::vector<uint32_t> recent;
    if (sampling.has_penalties()) {
        const size_t keep = std::min(initial_recent_tokens.size(), kRecentHistoryCap);
        recent.reserve(keep + n_nodes);
        recent.insert(recent.end(),
                      initial_recent_tokens.end() - static_cast<std::ptrdiff_t>(keep),
                      initial_recent_tokens.end());
    }
    auto advance_recent = [&](uint32_t tok) {
        if (!sampling.has_penalties()) return;
        recent.push_back(tok);
        if (recent.size() > kRecentHistoryCap) {
            recent.erase(recent.begin(),
                         recent.begin() + static_cast<std::ptrdiff_t>(recent.size() - kRecentHistoryCap));
        }
    };

    TreeVerifyDecision26B out{};
    out.emitted.reserve(n_nodes);
    out.accepted_nodes.reserve(n_nodes);
    out.committed_tokens.reserve(n_nodes);

    uint32_t cur = 0;
    out.accepted_nodes.push_back(0u);
    out.committed_tokens.push_back(tree_tokens[0]);
    advance_recent(tree_tokens[0]);

    while (true) {
        const auto row_logits = target_raw_logits.subspan(size_t(cur) * size_t(vocab), vocab);
        const SparseDist26B p_cur = mtp_build_distribution_26b(row_logits, sampling, recent, target_softcap);
        const uint32_t t = p_cur.entries[0].id;

        int32_t matched_child = -1;
        for (size_t c = size_t(cur) + 1; c < n_nodes; ++c) {
            if (tree_parent[c] == static_cast<int32_t>(cur) && tree_tokens[c] == t) {
                matched_child = static_cast<int32_t>(c);
                break;
            }
        }
        if (matched_child >= 0) {
            out.emitted.push_back(t);
            ++out.accepted_drafts;
            if ((is_stop && is_stop(t)) || out.emitted.size() >= max_remaining) {
                out.h_row_index = cur;
                out.stopped_eos = (is_stop && is_stop(t));
                break;
            }
            cur = static_cast<uint32_t>(matched_child);
            out.accepted_nodes.push_back(cur);
            out.committed_tokens.push_back(tree_tokens[cur]);
            advance_recent(tree_tokens[cur]);
        } else {
            out.emitted.push_back(t);
            out.h_row_index = cur;
            out.stopped_eos = (is_stop && is_stop(t));
            break;
        }
    }
    return out;
}

// ============================================================================
// MtpAssistant26B Implementation
// ============================================================================

struct MtpAssistant26B::Impl {
    struct BlockWeights {
        const float* attn_norm = nullptr;
        const void* attn_q = nullptr;
        const float* attn_q_norm = nullptr;
        const void* attn_output = nullptr;
        const float* post_attention_norm = nullptr;
        const float* ffn_norm = nullptr;
        const void* ffn_gate = nullptr;
        const void* ffn_up = nullptr;
        const void* ffn_down = nullptr;
        const float* post_ffw_norm = nullptr;
        const float* layer_output_scale = nullptr;
    };

    struct GraphKey {
        hipStream_t stream = nullptr;
        const void* target_embd = nullptr;
        const void* l28_k = nullptr;
        const void* l28_v = nullptr;
        KvFormat l28_k_fmt = KvFormat::f16;
        KvFormat l28_v_fmt = KvFormat::f16;
        uint32_t l28_cap = 0;
        uint32_t l28_win = 0;
        bool l28_ring = true;
        uint32_t l28_session = 0;
        double l28_rope_base = 10000.0;

        const void* l29_k = nullptr;
        const void* l29_v = nullptr;
        KvFormat l29_k_fmt = KvFormat::f16;
        KvFormat l29_v_fmt = KvFormat::f16;
        uint32_t l29_cap = 0;
        bool l29_ring = false;
        bool l29_paged = false;
        const int32_t* l29_page_table = nullptr;
        uint32_t l29_page_table_stride = 0;
        uint32_t l29_session = 0;
        double l29_rope_base = 1000000.0;
        uint32_t session = 0;

        bool operator==(const GraphKey&) const = default;
    };

    static constexpr int kTreeMaxBatch = 2;

    struct SplitGraphSlots {
        std::array<hipGraphExec_t, 2> exec_b1_nologit{nullptr, nullptr};
        std::array<hipGraphExec_t, 2> exec_b1_prob{nullptr, nullptr};
        std::array<hipGraphExec_t, 2> exec_b1_logit{nullptr, nullptr};
        std::array<hipGraphExec_t, kMtp26B_MaxDraftK> exec_chain{};
        std::array<hipGraphExec_t, kTreeMaxBatch> exec_tree{nullptr, nullptr};
        hipGraphExec_t exec_spine_tail = nullptr;

        void destroy() noexcept {
            auto drop = [](hipGraphExec_t& e) {
                if (e) {
                    (void)hipGraphExecDestroy(e);
                    e = nullptr;
                }
            };
            for (auto& e : exec_b1_nologit) drop(e);
            for (auto& e : exec_b1_prob) drop(e);
            for (auto& e : exec_b1_logit) drop(e);
            for (auto& e : exec_chain) drop(e);
            for (auto& e : exec_tree) drop(e);
            drop(exec_spine_tail);
        }
        SplitGraphSlots() = default;
        ~SplitGraphSlots() { destroy(); }
        SplitGraphSlots(const SplitGraphSlots&) = delete;
        SplitGraphSlots& operator=(const SplitGraphSlots&) = delete;
    };

    struct SessionGraph {
        GraphKey key{};
        bool valid = false;
        bool capture_failed = false;
        std::unordered_map<int, std::unique_ptr<SplitGraphSlots>> by_splits;

        SplitGraphSlots& slots_for(int splits_key) {
            auto& ptr = by_splits[splits_key];
            if (!ptr) ptr = std::make_unique<SplitGraphSlots>();
            return *ptr;
        }

        void destroy() noexcept {
            by_splits.clear();
            valid = false;
        }
        SessionGraph() = default;
        ~SessionGraph() { destroy(); }
        SessionGraph(SessionGraph&&) noexcept = default;
        SessionGraph& operator=(SessionGraph&&) noexcept = default;
        SessionGraph(const SessionGraph&) = delete;
        SessionGraph& operator=(const SessionGraph&) = delete;
    };

    struct SessionRng {
        uint64_t state = 0;
        uint64_t seed = 0;
        bool seeded = false;
    };

    Gemma4_26B_MtpHost& host;
    MtpOptions opts;
    MtpInspection26B inspection{};
    float tree_branch_min_prob = 0.12f;

    // Device weights (single contiguous slab, ~225.21 MiB, 0 B KV cache).
    DeviceSlab weight_slab;
    const void* w_token_embd = nullptr;
    const float* w_output_norm = nullptr;
    const float* w_rope_freqs = nullptr;
    const void* w_pre_proj = nullptr;
    const void* w_post_proj = nullptr;
    std::array<BlockWeights, kMtp26B_Layers> blk{};

    // Device scratch (single contiguous slab, sized for B <= 2 depth-parallel tree drafting).
    DeviceSlab scratch_slab;
    uint32_t* d_tok = nullptr;                       // [2]
    uint32_t* d_pos0 = nullptr;                      // [2] (replicated [pos0, pos0])
    std::array<float*, 2> d_h_buf{nullptr, nullptr}; // each [2, 2816]
    float* d_xh = nullptr;                           // [2, 5632]
    float* d_cur = nullptr;                          // [2, 1024]
    float* d_norm = nullptr;                         // [2, 1024]
    float* d_res = nullptr;                          // [2, 1024]
    float* d_ffn_in = nullptr;                       // [2, 1024]
    float* d_q = nullptr;                            // [2, 8192]
    float* d_att_out = nullptr;                      // [2, 8192]
    float* d_att_proj = nullptr;                     // [2, 1024]
    float* d_ffn_act = nullptr;                      // [2, 8192]
    float* d_ffn_raw = nullptr;                      // [2, 1024]
    float* d_logits = nullptr;                       // [1, 262144] (only for stochastic / draft_one_step)
    int32_t* d_argmax_id = nullptr;                  // [1]
    float* d_argmax_val = nullptr;                   // [1]
    float* d_argmax_prob = nullptr;                  // [1]
    int32_t* d_draft_chain = nullptr;                // [8] ([0]=input_token, [1..7]=chained drafts)
    gpu::m26b::Top2Prob26B* d_top2_out = nullptr;    // [2]
    gpu::m26b::SpineTree8State26B* d_spine_state = nullptr;
    void* d_attn_ws = nullptr;
    size_t attn_ws_bytes = 0;
    void* d_argmax_ws = nullptr;
    size_t argmax_ws_bytes = 0;

    // Small pinned host staging block for low-latency scalar/metadata DMA transfers.
    PinnedSlab host_small_slab;
    uint32_t* h_tok = nullptr;                       // [2]
    uint32_t* h_pos0 = nullptr;                      // [2]
    int32_t* h_argmax_id = nullptr;                  // [1]
    float* h_argmax_val = nullptr;                   // [1]
    float* h_argmax_prob = nullptr;                  // [1]
    int32_t* h_draft_chain = nullptr;                // [8]
    int32_t* h_verify_ids = nullptr;                 // [8]
    gpu::m26b::Top2Prob26B* h_top2_out = nullptr;    // [2]
    gpu::m26b::SpineTree8State26B* h_spine_state = nullptr;

    // Lazily allocated pinned host slabs for full logits D2H (0 B in greedy mode!).
    PinnedSlab host_draft_logits_slab;
    PinnedSlab host_verify_logits_slab;

    // Per-session persistent HIP Graphs (split-bucketed, preserved across on_session_reset) & PRNGs.
    std::vector<SessionGraph> session_graphs;
    std::vector<SessionRng> session_rngs;

    // Telemetry.
    uint64_t stat_rounds = 0;
    uint64_t stat_drafted = 0;
    uint64_t stat_accepted = 0;
    uint64_t stat_emitted = 0;
    uint64_t stat_graph_captures = 0;

    Impl(Gemma4_26B_MtpHost& h, const GgufReader& gguf, const MtpOptions& o)
        : host(h), opts(o) {
        validate_mtp_options_26b(opts);
        inspection = inspect_gemma4_26b_mtp(gguf);

        if (host.sessions() == 0) {
            throw std::invalid_argument("MtpAssistant26B host must have >= 1 session");
        }
        if (host.target_token_embd_q4() == nullptr) {
            throw std::invalid_argument("MtpAssistant26B host target_token_embd_q4() is null");
        }

        if (const char* bp = std::getenv("G4_MTP_TREE_BRANCH_PROB"); bp && *bp) {
            const float v = std::strtof(bp, nullptr);
            if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) {
                tree_branch_min_prob = v;
            }
        }

        upload_weights(gguf);
        allocate_scratch();

        session_graphs.resize(host.sessions());
        session_rngs.resize(host.sessions());
    }

    ~Impl() {
        const hipStream_t stream = host.execution_stream();
        if (stream) {
            (void)hipStreamSynchronize(stream);
        }
        for (auto& g : session_graphs) {
            g.destroy();
        }
    }

    // Fast pinned-staging weight upload to GPU (225.21 MiB weights, 0 B KV cache).
    // Uses a temporary 16 MiB pinned slab to batch small tensors and stream large tensors
    // via DMA without retaining pinned host memory after initialization.
    void upload_weights(const GgufReader& gguf) {
        const auto expected = expected_mtp_tensors_26b();
        size_t total_aligned = 0;
        for (const auto& exp : expected) {
            const auto data = gguf.tensor_data(exp.name);
            total_aligned += align_up(data.size());
        }

        weight_slab = DeviceSlab(total_aligned);
        PinnedSlab staging(std::min(total_aligned, kPinnedUploadStagingBytes));
        auto* dev_base = static_cast<uint8_t*>(weight_slab.ptr);
        auto* host_buf = static_cast<uint8_t*>(staging.ptr);
        const hipStream_t stream = host.execution_stream();

        size_t dev_off = 0;
        size_t staged_used = 0;
        size_t staged_dev_start = 0;

        auto flush_staged = [&]() {
            if (staged_used == 0) return;
            hip_check(hipMemcpyAsync(dev_base + staged_dev_start, host_buf, staged_used,
                                     hipMemcpyHostToDevice, stream),
                      "hipMemcpyAsync(mtp26b staged weights)");
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b weight stage)");
            staged_used = 0;
        };

        auto upload_tensor = [&](std::string_view name) -> const void* {
            const TensorInfo* ti = gguf.find_tensor(name);
            if (!ti) throw std::out_of_range("GGUF: tensor not found: " + std::string(name));
            const uint64_t foff = gguf.data_offset() + ti->offset;
            const size_t sz = static_cast<size_t>(ti->byte_size);
            const size_t aligned_sz = align_up(sz);
            void* dst = dev_base + dev_off;

            if (aligned_sz <= staging.bytes) {
                if (staged_used + aligned_sz > staging.bytes) {
                    flush_staged();
                }
                if (staged_used == 0) {
                    staged_dev_start = dev_off;
                }
                gguf.read_at(foff, host_buf + staged_used, sz);
                gguf.drop_cache(foff, sz);
                if (aligned_sz > sz) {
                    std::memset(host_buf + staged_used + sz, 0, aligned_sz - sz);
                }
                staged_used += aligned_sz;
            } else {
                flush_staged();
                size_t copied = 0;
                while (copied < sz) {
                    const size_t chunk = std::min(sz - copied, staging.bytes);
                    gguf.read_at(foff + copied, host_buf, chunk);
                    hip_check(hipMemcpyAsync(dev_base + dev_off + copied, host_buf, chunk,
                                             hipMemcpyHostToDevice, stream),
                              "hipMemcpyAsync(mtp26b weight chunk)");
                    hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b weight chunk)");
                    gguf.drop_cache(foff + copied, chunk);
                    copied += chunk;
                }
            }
            dev_off += aligned_sz;
            return dst;
        };

        w_token_embd = upload_tensor("token_embd.weight");
        w_output_norm = static_cast<const float*>(upload_tensor("output_norm.weight"));
        w_rope_freqs = static_cast<const float*>(upload_tensor("rope_freqs.weight"));
        w_pre_proj = upload_tensor("nextn.pre_projection.weight");
        w_post_proj = upload_tensor("nextn.post_projection.weight");

        for (uint32_t il = 0; il < kMtp26B_Layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            auto& b = blk[il];
            b.attn_norm = static_cast<const float*>(upload_tensor(p + "attn_norm.weight"));
            b.attn_q = upload_tensor(p + "attn_q.weight");
            b.attn_q_norm = static_cast<const float*>(upload_tensor(p + "attn_q_norm.weight"));
            b.attn_output = upload_tensor(p + "attn_output.weight");
            b.post_attention_norm = static_cast<const float*>(upload_tensor(p + "post_attention_norm.weight"));
            b.ffn_norm = static_cast<const float*>(upload_tensor(p + "ffn_norm.weight"));
            b.ffn_gate = upload_tensor(p + "ffn_gate.weight");
            b.ffn_up = upload_tensor(p + "ffn_up.weight");
            b.ffn_down = upload_tensor(p + "ffn_down.weight");
            b.post_ffw_norm = static_cast<const float*>(upload_tensor(p + "post_ffw_norm.weight"));
            b.layer_output_scale = static_cast<const float*>(upload_tensor(p + "layer_output_scale.weight"));
        }

        flush_staged();
    }

    void allocate_scratch() {
        gpu::m26b::Attn26BParams local_p{};
        local_p.batch = kTreeMaxBatch;
        local_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        local_p.kv_heads = static_cast<int>(kMtp26B_LocalKvHeads);
        local_p.head_dim = static_cast<int>(kMtp26B_LocalHeadDim);
        local_p.window = kMtp26B_Window;
        local_p.ring = true;
        local_p.exclusive_kv_end = true;
        local_p.splits = kMtpLocalAttnMaxSplits;

        gpu::m26b::Attn26BParams global_b1{};
        global_b1.batch = 1;
        global_b1.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        global_b1.kv_heads = static_cast<int>(kMtp26B_GlobalKvHeads);
        global_b1.head_dim = static_cast<int>(kMtp26B_GlobalHeadDim);
        global_b1.window = 0;
        global_b1.ring = false;
        global_b1.exclusive_kv_end = true;
        global_b1.splits = kMtpGlobalAttnMaxSplits;

        gpu::m26b::Attn26BParams global_b2 = global_b1;
        global_b2.batch = kTreeMaxBatch;
        global_b2.splits = kMtpGlobalAttnMaxSplits;

        attn_ws_bytes = std::max({
            gpu::m26b::verify_attn_26b_ws_bytes(local_p),
            gpu::m26b::verify_attn_26b_ws_bytes(global_b1),
            gpu::m26b::verify_attn_26b_ws_bytes(global_b2),
        });
        argmax_ws_bytes = std::max(
            gpu::m26b::q4_verify_lm_head_ws_bytes_26b(static_cast<int>(kMtp26B_Vocab), 1),
            gpu::m26b::q4_lm_head_top2_batch_ws_bytes_26b(static_cast<int>(kMtp26B_Vocab), kTreeMaxBatch));

        size_t total = 0;
        auto reserve = [&](size_t bytes) -> size_t {
            const size_t o = total;
            total += align_up(bytes);
            return o;
        };

        const size_t o_tok = reserve(size_t(kTreeMaxBatch) * sizeof(uint32_t));
        const size_t o_pos0 = reserve(size_t(kTreeMaxBatch) * sizeof(uint32_t));
        const size_t o_h0 = reserve(size_t(kTreeMaxBatch) * kMtp26B_BackboneHidden * sizeof(float));
        const size_t o_h1 = reserve(size_t(kTreeMaxBatch) * kMtp26B_BackboneHidden * sizeof(float));
        const size_t o_xh = reserve(size_t(kTreeMaxBatch) * kMtp26B_PreProjIn * sizeof(float));
        const size_t o_cur = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_norm = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_res = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_ffn_in = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_q = reserve(size_t(kTreeMaxBatch) * kMtp26B_QueryHeads * kMtp26B_GlobalHeadDim * sizeof(float));
        const size_t o_att_out =
            reserve(size_t(kTreeMaxBatch) * kMtp26B_QueryHeads * kMtp26B_GlobalHeadDim * sizeof(float));
        const size_t o_att_proj = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_ffn_act = reserve(size_t(kTreeMaxBatch) * kMtp26B_Ffn * sizeof(float));
        const size_t o_ffn_raw = reserve(size_t(kTreeMaxBatch) * kMtp26B_Hidden * sizeof(float));
        const size_t o_logits = reserve(size_t(kMtp26B_Vocab) * sizeof(float));
        const size_t o_argmax_id = reserve(sizeof(int32_t));
        const size_t o_argmax_val = reserve(sizeof(float));
        const size_t o_argmax_prob = reserve(sizeof(float));
        const size_t o_draft_chain = reserve(kMtp26B_MaxVerifyBatch * sizeof(int32_t));
        const size_t o_top2_out = reserve(size_t(kTreeMaxBatch) * sizeof(gpu::m26b::Top2Prob26B));
        const size_t o_spine_state = reserve(sizeof(gpu::m26b::SpineTree8State26B));
        const size_t o_attn_ws = reserve(attn_ws_bytes);
        const size_t o_argmax_ws = reserve(argmax_ws_bytes);

        scratch_slab = DeviceSlab(total);
        auto* base = static_cast<uint8_t*>(scratch_slab.ptr);
        d_tok = reinterpret_cast<uint32_t*>(base + o_tok);
        d_pos0 = reinterpret_cast<uint32_t*>(base + o_pos0);
        d_h_buf[0] = reinterpret_cast<float*>(base + o_h0);
        d_h_buf[1] = reinterpret_cast<float*>(base + o_h1);
        d_xh = reinterpret_cast<float*>(base + o_xh);
        d_cur = reinterpret_cast<float*>(base + o_cur);
        d_norm = reinterpret_cast<float*>(base + o_norm);
        d_res = reinterpret_cast<float*>(base + o_res);
        d_ffn_in = reinterpret_cast<float*>(base + o_ffn_in);
        d_q = reinterpret_cast<float*>(base + o_q);
        d_att_out = reinterpret_cast<float*>(base + o_att_out);
        d_att_proj = reinterpret_cast<float*>(base + o_att_proj);
        d_ffn_act = reinterpret_cast<float*>(base + o_ffn_act);
        d_ffn_raw = reinterpret_cast<float*>(base + o_ffn_raw);
        d_logits = reinterpret_cast<float*>(base + o_logits);
        d_argmax_id = reinterpret_cast<int32_t*>(base + o_argmax_id);
        d_argmax_val = reinterpret_cast<float*>(base + o_argmax_val);
        d_argmax_prob = reinterpret_cast<float*>(base + o_argmax_prob);
        d_draft_chain = reinterpret_cast<int32_t*>(base + o_draft_chain);
        d_top2_out = reinterpret_cast<gpu::m26b::Top2Prob26B*>(base + o_top2_out);
        d_spine_state = reinterpret_cast<gpu::m26b::SpineTree8State26B*>(base + o_spine_state);
        d_attn_ws = base + o_attn_ws;
        d_argmax_ws = base + o_argmax_ws;

        // Small pinned host staging slab (64-byte aligned slots).
        host_small_slab = PinnedSlab(1024);
        auto* hbase = static_cast<uint8_t*>(host_small_slab.ptr);
        h_tok = reinterpret_cast<uint32_t*>(hbase + 0);
        h_pos0 = reinterpret_cast<uint32_t*>(hbase + 16);
        h_argmax_id = reinterpret_cast<int32_t*>(hbase + 32);
        h_argmax_val = reinterpret_cast<float*>(hbase + 48);
        h_argmax_prob = reinterpret_cast<float*>(hbase + 64);
        h_draft_chain = reinterpret_cast<int32_t*>(hbase + 128);
        h_verify_ids = reinterpret_cast<int32_t*>(hbase + 192);
        h_top2_out = reinterpret_cast<gpu::m26b::Top2Prob26B*>(hbase + 256);
        h_spine_state = reinterpret_cast<gpu::m26b::SpineTree8State26B*>(hbase + 384);
    }

    float* ensure_host_draft_logits() {
        if (!host_draft_logits_slab.ptr) {
            host_draft_logits_slab = PinnedSlab(size_t(kMtp26B_Vocab) * sizeof(float));
        }
        return static_cast<float*>(host_draft_logits_slab.ptr);
    }

    float* ensure_host_verify_logits() {
        if (!host_verify_logits_slab.ptr) {
            host_verify_logits_slab =
                PinnedSlab(size_t(kMtp26B_MaxVerifyBatch) * kMtp26B_Vocab * sizeof(float));
        }
        return static_cast<float*>(host_verify_logits_slab.ptr);
    }

    uint64_t& session_rng(uint32_t session, uint64_t seed) {
        auto& r = session_rngs.at(session);
        if (!r.seeded || r.seed != seed) {
            r.seed = seed;
            r.state = seed ^ ((uint64_t(session) + 1ull) * 0x9e3779b97f4a7c15ull);
            r.seeded = true;
        }
        return r.state;
    }

    GraphKey make_graph_key(uint32_t session,
                            const KvLayerView26B& v28,
                            const KvLayerView26B& v29,
                            hipStream_t stream) const noexcept {
        GraphKey k{};
        k.stream = stream;
        k.target_embd = host.target_token_embd_q4();
        k.l28_k = v28.cache_k;
        k.l28_v = v28.cache_v;
        k.l28_k_fmt = v28.k_fmt;
        k.l28_v_fmt = v28.v_fmt;
        k.l28_cap = v28.capacity;
        k.l28_win = v28.window;
        k.l28_ring = v28.ring;
        k.l28_session = v28.session;
        k.l28_rope_base = v28.rope_base;

        k.l29_k = v29.cache_k;
        k.l29_v = v29.cache_v;
        k.l29_k_fmt = v29.k_fmt;
        k.l29_v_fmt = v29.v_fmt;
        k.l29_cap = v29.capacity;
        k.l29_ring = v29.ring;
        k.l29_paged = v29.paged;
        k.l29_page_table = v29.page_table;
        k.l29_page_table_stride = v29.page_table_stride;
        k.l29_session = v29.session;
        k.l29_rope_base = v29.rope_base;
        k.session = session;
        return k;
    }

    void validate_kv_views(const KvLayerView26B& v28, const KvLayerView26B& v29) const {
        if (v28.is_global || v28.kv_heads != int(kMtp26B_LocalKvHeads) ||
            v28.head_dim != int(kMtp26B_LocalHeadDim) || !v28.cache_k || !v28.cache_v ||
            v28.capacity == 0) {
            throw std::runtime_error("Invalid target layer 28 local KV view for 26B MTP");
        }
        if (!v29.is_global || v29.ring || v29.kv_heads != int(kMtp26B_GlobalKvHeads) ||
            v29.head_dim != int(kMtp26B_GlobalHeadDim) || !v29.cache_k || !v29.cache_v) {
            throw std::runtime_error("Invalid target layer 29 global dual-KV view for 26B MTP");
        }
        if (v29.paged) {
            if (!v29.page_table || v29.page_table_stride == 0) {
                throw std::runtime_error("Target layer 29 paged view missing page_table");
            }
        } else if (v29.capacity == 0) {
            throw std::runtime_error("Target layer 29 linear view missing capacity");
        }
    }

    int choose_mtp_local_splits(const KvLayerView26B& v28, int batch, uint32_t pos0) const {
        uint32_t bucket = 128u;
        while (bucket < pos0 && bucket < v28.window) bucket *= 2u;
        gpu::m26b::Attn26BParams lp{};
        lp.batch = batch;
        lp.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        lp.kv_heads = v28.kv_heads;
        lp.head_dim = v28.head_dim;
        lp.capacity = v28.capacity;
        lp.position_upper_bound = std::min(v28.window, bucket);
        lp.window = v28.window;
        lp.ring = v28.ring;
        lp.exclusive_kv_end = true;
        lp.splits = 0;
        return std::min(gpu::m26b::verify_attn_26b_splits(lp), kMtpLocalAttnMaxSplits);
    }

    int choose_mtp_global_splits(const KvLayerView26B& v29, int batch, uint32_t pos0) const {
        uint32_t bucket = 128u;
        while (bucket < pos0 && bucket < (1u << 20)) bucket *= 2u;
        gpu::m26b::Attn26BParams gp{};
        gp.batch = batch;
        gp.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        gp.kv_heads = v29.kv_heads;
        gp.head_dim = v29.head_dim;
        gp.capacity = v29.capacity;
        gp.position_upper_bound = bucket;
        gp.window = 0;
        gp.ring = false;
        gp.exclusive_kv_end = true;
        gp.splits = 0;
        return std::min(gpu::m26b::verify_attn_26b_splits(gp), kMtpGlobalAttnMaxSplits);
    }

    void enqueue_draft_step_b1(const KvLayerView26B& v28,
                               const KvLayerView26B& v29,
                               const uint32_t* d_tok_ptr,
                               const float* d_h_in_ptr,
                               float* d_h_out_ptr,
                               int32_t* d_id_out_ptr,
                               float* d_val_out_ptr,
                               float* d_prob_out_ptr,
                               bool write_logits,
                               bool use_top2_head,
                               int local_splits,
                               int global_splits,
                               hipStream_t stream) const {
        // Step A: Target 26B token_embd * sqrt(2816) concat h_in[2816] -> [5632] -> [1024].
        const float emb_scale = std::sqrt(static_cast<float>(kMtp26B_BackboneHidden));
        gpu::m26b::embed_concat_26b(host.target_token_embd_q4(), d_tok_ptr, d_h_in_ptr, d_xh,
                                    1, static_cast<int>(kMtp26B_BackboneHidden), emb_scale, stream);
        gpu::m26b::q4_gemv_b1_26b(w_pre_proj, d_xh, d_cur,
                                  static_cast<int>(kMtp26B_Hidden),
                                  static_cast<int>(kMtp26B_PreProjIn), stream);

        gpu::m26b::rms_norm_26b(d_cur, blk[0].attn_norm, d_norm, nullptr, 1,
                                static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);

        // Local SWA cross-attention params (blk.0..2 -> target L28, exclusive_kv_end = pos0).
        gpu::m26b::Attn26BParams local_p{};
        local_p.batch = 1;
        local_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        local_p.kv_heads = v28.kv_heads;
        local_p.head_dim = v28.head_dim;
        local_p.capacity = v28.capacity;
        local_p.kv_begin = 0;
        local_p.window = v28.window;
        local_p.ring = v28.ring;
        local_p.exclusive_kv_end = true;
        local_p.splits = local_splits;
        local_p.session = v28.session;

        // Global dual-KV cross-attention params (blk.3 -> target L29, exclusive_kv_end = pos0).
        gpu::m26b::Attn26BParams global_p{};
        global_p.batch = 1;
        global_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        global_p.kv_heads = v29.kv_heads;
        global_p.head_dim = v29.head_dim;
        global_p.capacity = v29.capacity;
        global_p.kv_begin = 0;
        global_p.window = 0;
        global_p.ring = false;
        global_p.exclusive_kv_end = true;
        global_p.splits = global_splits;
        global_p.page_table = v29.paged ? v29.page_table : nullptr;
        global_p.page_table_stride = v29.paged ? v29.page_table_stride : 0;
        global_p.session = v29.session;

        // Step B: 4 Q-only blocks (81.21 MiB body + 8.0 MiB L28 KV stay MALL-resident!).
        for (uint32_t il = 0; il < kMtp26B_Layers; ++il) {
            const bool full = (il == kMtp26B_Layers - 1);
            const int head_dim = full ? static_cast<int>(kMtp26B_GlobalHeadDim)
                                      : static_cast<int>(kMtp26B_LocalHeadDim);
            const int q_dim = static_cast<int>(kMtp26B_QueryHeads) * head_dim;
            const auto& b = blk[il];

            gpu::m26b::q4_gemv_b1_26b(b.attn_q, d_norm, d_q, q_dim,
                                      static_cast<int>(kMtp26B_Hidden), stream);

            gpu::m26b::q_norm_rope_mtp_26b(d_q, b.attn_q_norm,
                                           full ? w_rope_freqs : nullptr,
                                           d_pos0, 1,
                                           static_cast<int>(kMtp26B_QueryHeads), head_dim,
                                           kMtp26B_RmsEps,
                                           full ? v29.rope_base : v28.rope_base,
                                           stream);

            if (!full) {
                gpu::m26b::verify_attn_local_26b(d_q, v28.cache_k, v28.cache_v,
                                                 v28.k_fmt, v28.v_fmt, d_pos0,
                                                 d_att_out, d_attn_ws, attn_ws_bytes,
                                                 local_p, stream);
            } else {
                gpu::m26b::verify_attn_global_26b(d_q, v29.cache_k, v29.cache_v,
                                                  v29.k_fmt, v29.v_fmt, d_pos0,
                                                  d_att_out, d_attn_ws, attn_ws_bytes,
                                                  global_p, stream);
            }

            gpu::m26b::q4_gemv_b1_26b(b.attn_output, d_att_out, d_att_proj,
                                      static_cast<int>(kMtp26B_Hidden), q_dim, stream);

            gpu::m26b::post_attn_norm_mtp_26b(d_att_proj, b.post_attention_norm, d_cur, b.ffn_norm,
                                              d_res, d_ffn_in, 1,
                                              static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);

            gpu::m26b::q4_verify_gate_up_gelu_26b(b.ffn_gate, b.ffn_up, d_ffn_in, d_ffn_act,
                                                  static_cast<int>(kMtp26B_Ffn),
                                                  static_cast<int>(kMtp26B_Hidden),
                                                  1, gpu::m26b::Verify26BOptions{}, stream);

            gpu::m26b::q4_gemv_b1_26b(b.ffn_down, d_ffn_act, d_ffn_raw,
                                      static_cast<int>(kMtp26B_Hidden),
                                      static_cast<int>(kMtp26B_Ffn), stream);

            const float* next_norm_w = full ? w_output_norm : blk[il + 1].attn_norm;
            gpu::m26b::ffn_finish_mtp_26b(d_ffn_raw, b.post_ffw_norm, d_res, b.layer_output_scale,
                                          next_norm_w, d_cur, d_norm, 1,
                                          static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);
        }

        // Step C: Output heads — optional post_proj + Non-Temporal 144 MiB Q4 LM head (NO softcap!).
        if (d_h_out_ptr != nullptr) {
            gpu::m26b::q4_gemv_b1_26b(w_post_proj, d_norm, d_h_out_ptr,
                                      static_cast<int>(kMtp26B_BackboneHidden),
                                      static_cast<int>(kMtp26B_Hidden), stream);
        }

        if (use_top2_head) {
            gpu::m26b::q4_lm_head_top2_batch_26b(w_token_embd, d_norm,
                                                 static_cast<int>(kMtp26B_Vocab),
                                                 static_cast<int>(kMtp26B_Hidden),
                                                 1, d_top2_out,
                                                 d_argmax_ws, argmax_ws_bytes,
                                                 /*nontemporal=*/true, stream);
        } else {
            gpu::m26b::q4_verify_lm_head_argmax_26b(w_token_embd, d_norm,
                                                    static_cast<int>(kMtp26B_Vocab),
                                                    static_cast<int>(kMtp26B_Hidden),
                                                    1,
                                                    d_id_out_ptr,
                                                    d_val_out_ptr,
                                                    d_prob_out_ptr,
                                                    d_argmax_ws, argmax_ws_bytes,
                                                    /*softcap=*/0.0f,
                                                    /*nontemporal=*/true,
                                                    write_logits ? d_logits : nullptr,
                                                    stream);
        }
    }

    void enqueue_draft_step_tree(const KvLayerView26B& v28,
                                 const KvLayerView26B& v29,
                                 int batch,
                                 const uint32_t* d_tok_ptr,
                                 const float* d_h_in_ptr,
                                 float* d_h_out_ptr,
                                 int local_splits,
                                 int global_splits,
                                 hipStream_t stream) const {
        if (batch == 1) {
            enqueue_draft_step_b1(v28, v29, d_tok_ptr, d_h_in_ptr, d_h_out_ptr,
                                  d_argmax_id, nullptr, nullptr,
                                  /*write_logits=*/false, /*use_top2_head=*/true,
                                  local_splits, global_splits, stream);
            return;
        }

        // Batch = 2 register-resident GEMV: reads 26B MTP's 81.2 MiB body ONCE for both branches!
        const float emb_scale = std::sqrt(static_cast<float>(kMtp26B_BackboneHidden));
        gpu::m26b::embed_concat_26b(host.target_token_embd_q4(), d_tok_ptr, d_h_in_ptr, d_xh,
                                    batch, static_cast<int>(kMtp26B_BackboneHidden), emb_scale, stream);
        gpu::m26b::q4_gemv_bn_26b(w_pre_proj, d_xh, d_cur,
                                  static_cast<int>(kMtp26B_Hidden),
                                  static_cast<int>(kMtp26B_PreProjIn), batch, stream);

        gpu::m26b::rms_norm_26b(d_cur, blk[0].attn_norm, d_norm, nullptr, batch,
                                static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);

        gpu::m26b::Attn26BParams local_p{};
        local_p.batch = batch;
        local_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        local_p.kv_heads = v28.kv_heads;
        local_p.head_dim = v28.head_dim;
        local_p.capacity = v28.capacity;
        local_p.kv_begin = 0;
        local_p.window = v28.window;
        local_p.ring = v28.ring;
        local_p.exclusive_kv_end = true;
        local_p.splits = local_splits;
        local_p.session = v28.session;

        gpu::m26b::Attn26BParams global_p{};
        global_p.batch = batch;
        global_p.query_heads = static_cast<int>(kMtp26B_QueryHeads);
        global_p.kv_heads = v29.kv_heads;
        global_p.head_dim = v29.head_dim;
        global_p.capacity = v29.capacity;
        global_p.kv_begin = 0;
        global_p.window = 0;
        global_p.ring = false;
        global_p.exclusive_kv_end = true;
        global_p.splits = global_splits;
        global_p.page_table = v29.paged ? v29.page_table : nullptr;
        global_p.page_table_stride = v29.paged ? v29.page_table_stride : 0;
        global_p.session = v29.session;

        for (uint32_t il = 0; il < kMtp26B_Layers; ++il) {
            const bool full = (il == kMtp26B_Layers - 1);
            const int head_dim = full ? static_cast<int>(kMtp26B_GlobalHeadDim)
                                      : static_cast<int>(kMtp26B_LocalHeadDim);
            const int q_dim = static_cast<int>(kMtp26B_QueryHeads) * head_dim;
            const auto& b = blk[il];

            gpu::m26b::q4_gemv_bn_26b(b.attn_q, d_norm, d_q, q_dim,
                                      static_cast<int>(kMtp26B_Hidden), batch, stream);
            gpu::m26b::q_norm_rope_mtp_26b(d_q, b.attn_q_norm,
                                           full ? w_rope_freqs : nullptr,
                                           d_pos0, batch,
                                           static_cast<int>(kMtp26B_QueryHeads), head_dim,
                                           kMtp26B_RmsEps,
                                           full ? v29.rope_base : v28.rope_base,
                                           stream);

            if (!full) {
                gpu::m26b::verify_attn_local_26b(d_q, v28.cache_k, v28.cache_v,
                                                 v28.k_fmt, v28.v_fmt, d_pos0,
                                                 d_att_out, d_attn_ws, attn_ws_bytes,
                                                 local_p, stream);
            } else {
                gpu::m26b::verify_attn_global_26b(d_q, v29.cache_k, v29.cache_v,
                                                  v29.k_fmt, v29.v_fmt, d_pos0,
                                                  d_att_out, d_attn_ws, attn_ws_bytes,
                                                  global_p, stream);
            }

            gpu::m26b::q4_gemv_bn_26b(b.attn_output, d_att_out, d_att_proj,
                                      static_cast<int>(kMtp26B_Hidden), q_dim, batch, stream);

            gpu::m26b::post_attn_norm_mtp_26b(d_att_proj, b.post_attention_norm, d_cur, b.ffn_norm,
                                              d_res, d_ffn_in, batch,
                                              static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);

            gpu::m26b::q4_verify_gate_up_gelu_26b(b.ffn_gate, b.ffn_up, d_ffn_in, d_ffn_act,
                                                  static_cast<int>(kMtp26B_Ffn),
                                                  static_cast<int>(kMtp26B_Hidden),
                                                  batch, gpu::m26b::Verify26BOptions{}, stream);

            gpu::m26b::q4_gemv_bn_26b(b.ffn_down, d_ffn_act, d_ffn_raw,
                                      static_cast<int>(kMtp26B_Hidden),
                                      static_cast<int>(kMtp26B_Ffn), batch, stream);

            const float* next_norm_w = full ? w_output_norm : blk[il + 1].attn_norm;
            gpu::m26b::ffn_finish_mtp_26b(d_ffn_raw, b.post_ffw_norm, d_res, b.layer_output_scale,
                                          next_norm_w, d_cur, d_norm, batch,
                                          static_cast<int>(kMtp26B_Hidden), kMtp26B_RmsEps, stream);
        }

        if (d_h_out_ptr != nullptr) {
            gpu::m26b::q4_gemv_bn_26b(w_post_proj, d_norm, d_h_out_ptr,
                                      static_cast<int>(kMtp26B_BackboneHidden),
                                      static_cast<int>(kMtp26B_Hidden), batch, stream);
        }

        gpu::m26b::q4_lm_head_top2_batch_26b(w_token_embd, d_norm,
                                             static_cast<int>(kMtp26B_Vocab),
                                             static_cast<int>(kMtp26B_Hidden),
                                             batch, d_top2_out,
                                             d_argmax_ws, argmax_ws_bytes,
                                             /*nontemporal=*/true, stream);
    }

    template <class SlotSelectorFn, class EnqueueFn>
    void capture_or_launch_graph(uint32_t session,
                                 const KvLayerView26B& v28,
                                 const KvLayerView26B& v29,
                                 int splits_key,
                                 SlotSelectorFn&& select_slot,
                                 hipStream_t stream,
                                 EnqueueFn&& enqueue_fn) {
        auto& sg = session_graphs.at(session);
        if (!opts.use_graph || sg.capture_failed) {
            enqueue_fn();
            return;
        }

        const GraphKey key = make_graph_key(session, v28, v29, stream);
        if (!sg.valid || !(sg.key == key)) {
            sg.destroy();
            sg.key = key;
            sg.valid = true;
        }

        hipGraphExec_t& slot = select_slot(sg.slots_for(splits_key));
        if (!slot) {
            hipGraph_t graph = nullptr;
            hipError_t begin_err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
            if (begin_err != hipSuccess) {
                (void)hipGetLastError();
                sg.capture_failed = true;
                enqueue_fn();
                return;
            }
            try {
                enqueue_fn();
            } catch (...) {
                hipGraph_t aborted = nullptr;
                (void)hipStreamEndCapture(stream, &aborted);
                if (aborted) (void)hipGraphDestroy(aborted);
                (void)hipGetLastError();
                throw;
            }
            hipError_t end_err = hipStreamEndCapture(stream, &graph);
            if (end_err != hipSuccess || !graph) {
                if (graph) (void)hipGraphDestroy(graph);
                (void)hipGetLastError();
                sg.capture_failed = true;
                enqueue_fn();
                return;
            }
            hipError_t inst_err = hipGraphInstantiate(&slot, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            if (inst_err != hipSuccess || !slot) {
                (void)hipGetLastError();
                slot = nullptr;
                sg.capture_failed = true;
                enqueue_fn();
                return;
            }
            ++stat_graph_captures;
        }

        hip_check(hipGraphLaunch(slot, stream), "hipGraphLaunch(mtp26b)");
    }

    void launch_draft_step_b1(uint32_t session,
                              const KvLayerView26B& v28,
                              const KvLayerView26B& v29,
                              uint32_t pos0,
                              int parity,
                              bool write_logits,
                              bool compute_max_prob,
                              hipStream_t stream) {
        const float* h_in = d_h_buf[parity];
        float* h_out = d_h_buf[1 - parity];
        const int local_splits = choose_mtp_local_splits(v28, 1, pos0);
        const int global_splits = choose_mtp_global_splits(v29, 1, pos0);
        const int splits_key = (local_splits << 8) | global_splits;
        capture_or_launch_graph(
            session, v28, v29, splits_key,
            [&](SplitGraphSlots& s) -> hipGraphExec_t& {
                return write_logits
                           ? s.exec_b1_logit[parity]
                           : (compute_max_prob ? s.exec_b1_prob[parity] : s.exec_b1_nologit[parity]);
            },
            stream,
            [&] {
                enqueue_draft_step_b1(v28, v29, d_tok, h_in, h_out,
                                      d_argmax_id, d_argmax_val,
                                      compute_max_prob ? d_argmax_prob : nullptr,
                                      write_logits, /*use_top2_head=*/false,
                                      local_splits, global_splits, stream);
            });
    }

    // All-in-One 0-Sync K-Step GPU-Chained Linear Graph (K = 1..7):
    //   Step k reads token directly from d_draft_chain[k] (seeded at [0] = input_token) and
    //   writes its NT argmax directly to d_draft_chain[k + 1] (0 extra chain kernels, 0 host syncs!).
    void launch_draft_chain_k(uint32_t session,
                              const KvLayerView26B& v28,
                              const KvLayerView26B& v29,
                              uint32_t pos0,
                              uint32_t k_steps,
                              hipStream_t stream) {
        const int local_splits = choose_mtp_local_splits(v28, 1, pos0);
        const int global_splits = choose_mtp_global_splits(v29, 1, pos0);
        const int splits_key = (local_splits << 8) | global_splits;
        capture_or_launch_graph(
            session, v28, v29, splits_key,
            [&](SplitGraphSlots& s) -> hipGraphExec_t& {
                return s.exec_chain.at(k_steps - 1u);
            },
            stream,
            [&] {
                for (uint32_t k = 0; k < k_steps; ++k) {
                    const int parity = static_cast<int>(k & 1u);
                    const bool is_last = (k + 1u == k_steps);
                    enqueue_draft_step_b1(
                        v28, v29,
                        reinterpret_cast<const uint32_t*>(d_draft_chain + k),
                        d_h_buf[parity],
                        is_last ? nullptr : d_h_buf[1 - parity],
                        d_draft_chain + (k + 1u),
                        nullptr,
                        nullptr,
                        /*write_logits=*/false,
                        /*use_top2_head=*/false,
                        local_splits, global_splits, stream);
                }
            });
    }

    void launch_draft_step_tree(uint32_t session,
                                const KvLayerView26B& v28,
                                const KvLayerView26B& v29,
                                uint32_t pos0,
                                int batch,
                                hipStream_t stream) {
        const int local_splits = choose_mtp_local_splits(v28, batch, pos0);
        const int global_splits = choose_mtp_global_splits(v29, batch, pos0);
        const int splits_key = (local_splits << 8) | global_splits;
        capture_or_launch_graph(
            session, v28, v29, splits_key,
            [&](SplitGraphSlots& s) -> hipGraphExec_t& {
                return s.exec_tree.at(static_cast<size_t>(batch - 1));
            },
            stream,
            [&] {
                enqueue_draft_step_tree(v28, v29, batch, d_tok, d_h_buf[0], d_h_buf[1],
                                        local_splits, global_splits, stream);
            });
    }

    // Captures SpineTree8 depths 1..4 (B=2) + mtp_spine_tree8_step_26b into a single persistent HIP Graph.
    // All inputs (d_spine_state->cur_tok, d_pos0, d_h_buf[0], d_spine_state) live at fixed device addresses,
    // while depth-0 mtp_spine_tree8_init_26b runs uncaptured with live (input_token, pos0).
    void launch_spine_tree8_tail_graph(uint32_t session,
                                       const KvLayerView26B& v28,
                                       const KvLayerView26B& v29,
                                       uint32_t pos0,
                                       hipStream_t stream) {
        const int local_splits = choose_mtp_local_splits(v28, 2, pos0);
        const int global_splits = choose_mtp_global_splits(v29, 2, pos0);
        const int splits_key = (local_splits << 8) | global_splits;
        capture_or_launch_graph(
            session, v28, v29, splits_key,
            [](SplitGraphSlots& s) -> hipGraphExec_t& { return s.exec_spine_tail; },
            stream,
            [&] {
                for (int d = 1; d <= 4; ++d) {
                    const bool final_depth = (d == 4);
                    enqueue_draft_step_tree(
                        v28, v29, 2,
                        d_spine_state->cur_tok,
                        d_h_buf[0],
                        final_depth ? nullptr : d_h_buf[1],
                        local_splits, global_splits, stream);
                    gpu::m26b::mtp_spine_tree8_step_26b(
                        d_spine_state, d_top2_out, d, final_depth,
                        final_depth ? nullptr : d_h_buf[1],
                        final_depth ? nullptr : d_h_buf[0],
                        static_cast<int>(kMtp26B_BackboneHidden), stream);
                }
            });
    }

    uint32_t draft_one_step(uint32_t session,
                            uint32_t tok_in,
                            uint32_t pos0,
                            const float* d_h_in,
                            float* d_h_out,
                            std::span<float> h_logits_out) {
        if (session >= host.sessions()) {
            throw std::out_of_range("26B MTP draft_one_step session out of range");
        }
        if (tok_in >= kMtp26B_Vocab) {
            throw std::invalid_argument("26B MTP draft_one_step token out of range");
        }
        if (pos0 == 0 || pos0 >= host.context_length()) {
            throw std::invalid_argument("26B MTP draft_one_step requires 1 <= pos0 < context_length");
        }
        if (!d_h_in || !d_h_out) {
            throw std::invalid_argument("26B MTP draft_one_step requires non-null d_h_in and d_h_out");
        }
        if (!h_logits_out.empty() && h_logits_out.size() != kMtp26B_Vocab) {
            throw std::invalid_argument("26B MTP draft_one_step h_logits_out size must equal 262144");
        }

        const KvLayerView26B v28 = host.kv_layer_view_28(session);
        const KvLayerView26B v29 = host.kv_layer_view_29(session);
        validate_kv_views(v28, v29);

        const hipStream_t stream = host.execution_stream();
        h_tok[0] = tok_in;
        h_pos0[0] = pos0;
        hip_check(hipMemcpyAsync(d_tok, h_tok, sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b tok)");
        hip_check(hipMemcpyAsync(d_pos0, h_pos0, sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b pos0)");
        hip_check(hipMemcpyAsync(d_h_buf[0], d_h_in, size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync(mtp26b h_in)");

        const bool want_logits = !h_logits_out.empty();
        launch_draft_step_b1(session, v28, v29, pos0, 0, want_logits, /*compute_max_prob=*/false, stream);

        hip_check(hipMemcpyAsync(d_h_out, d_h_buf[1], size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync(mtp26b h_out)");
        hip_check(hipMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "hipMemcpyAsync(mtp26b argmax_id)");
        if (want_logits) {
            float* pinned = ensure_host_draft_logits();
            hip_check(hipMemcpyAsync(pinned, d_logits, size_t(kMtp26B_Vocab) * sizeof(float),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync(mtp26b logits)");
        }
        hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b draft_one_step)");

        if (want_logits) {
            std::memcpy(h_logits_out.data(), host_draft_logits_slab.ptr,
                        size_t(kMtp26B_Vocab) * sizeof(float));
        }

        const int32_t chosen = *h_argmax_id;
        if (chosen < 0 || chosen >= static_cast<int32_t>(kMtp26B_Vocab)) {
            throw std::runtime_error("nonfinite MTP draft logits");
        }
        return static_cast<uint32_t>(chosen);
    }

    // 0-Sync GPU-Chained SpineTree8 (B <= 8, K=5 greedy spine + up to 2 Top-2 branch nodes):
    //   1) Depth 0 (B=1 captured graph) + mtp_spine_tree8_init_26b + Depths 1..4 (B=2 captured graph)
    //      -> 0 host syncs across all 5 draft depths!
    //   2) Immediately chained (0 host syncs!) into host.step_verify_tree_device(B=8)
    //   3) Single D2H + single hipStreamSynchronize + exact tree walk + O(1) compact_tree_kv!
    std::vector<uint32_t> speculative_step_spine_tree8(uint32_t session,
                                                       uint32_t input_token,
                                                       uint32_t max_remaining,
                                                       uint32_t pos0,
                                                       const float* d_pending_h,
                                                       const SamplingOptions& sampling,
                                                       const KvLayerView26B& v28,
                                                       const KvLayerView26B& v29) {
        constexpr uint32_t kTreeSlots = kMtp26B_MaxVerifyBatch; // 8
        const hipStream_t stream = host.execution_stream();

        h_tok[0] = input_token;
        h_pos0[0] = pos0;
        h_pos0[1] = pos0;
        hip_check(hipMemcpyAsync(d_tok, h_tok, sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b spine tok)");
        hip_check(hipMemcpyAsync(d_pos0, h_pos0, 2 * sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b spine pos0)");
        hip_check(hipMemcpyAsync(d_h_buf[0], d_pending_h,
                                 size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync(mtp26b spine pending_h)");

        // Phase 1: 5-depth GPU-chained SpineTree8 (0 host syncs!).
        launch_draft_step_tree(session, v28, v29, pos0, /*batch=*/1, stream);
        gpu::m26b::mtp_spine_tree8_init_26b(
            d_spine_state, d_top2_out, input_token, pos0, tree_branch_min_prob,
            d_h_buf[1], d_h_buf[0], static_cast<int>(kMtp26B_BackboneHidden), stream);
        launch_spine_tree8_tail_graph(session, v28, v29, pos0, stream);

        // Phase 2: Chain directly into Target 26B Device Tree Verify (still 0 host syncs!).
        DeviceTreeVerify26B dev_batch{};
        dev_batch.count = kTreeSlots;
        dev_batch.d_tokens = d_spine_state->tokens;
        dev_batch.d_positions = d_spine_state->positions;
        dev_batch.d_tree_mask = d_spine_state->tree_mask;
        dev_batch.d_tree_kv_base = &d_spine_state->pos0;
        dev_batch.max_depth = 5u;

        const bool want_fused_argmax = !sampling.has_penalties();
        const VerifyResult26B vr = host.step_verify_tree_device(session, dev_batch, want_fused_argmax);
        if (vr.batch != kTreeSlots || !vr.d_hidden || (!vr.d_greedy_ids && !vr.d_logits)) {
            throw std::runtime_error("26B MTP host step_verify_tree_device returned invalid VerifyResult26B");
        }

        TreeVerifyDecision26B decision{};
        uint32_t active_nodes = 0;
        try {
            // Single D2H + single hipStreamSynchronize for the entire round!
            hip_check(hipMemcpyAsync(h_spine_state, d_spine_state, sizeof(gpu::m26b::SpineTree8State26B),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync(mtp26b spine state D2H)");

            if (!sampling.has_penalties() && vr.d_greedy_ids != nullptr) {
                hip_check(hipMemcpyAsync(h_verify_ids, vr.d_greedy_ids,
                                         size_t(vr.batch) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b spine verify_ids D2H)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b spine_tree8)");

                active_nodes = h_spine_state->node_count;
                if (h_spine_state->any_bad != 0u || active_nodes < 2u || active_nodes > kTreeSlots) {
                    throw std::runtime_error("nonfinite MTP draft logits in SpineTree8");
                }
                for (uint32_t i = 0; i < active_nodes; ++i) {
                    if (h_spine_state->tokens[i] >= kMtp26B_Vocab) {
                        throw std::runtime_error("invalid MTP token in SpineTree8");
                    }
                    if (h_verify_ids[i] < 0 || h_verify_ids[i] >= static_cast<int32_t>(kMtp26B_Vocab)) {
                        throw std::runtime_error("nonfinite target verify logits");
                    }
                }

                decision.emitted.reserve(active_nodes);
                decision.accepted_nodes.reserve(active_nodes);
                decision.committed_tokens.reserve(active_nodes);

                uint32_t cur = 0;
                decision.accepted_nodes.push_back(0u);
                decision.committed_tokens.push_back(h_spine_state->tokens[0]);
                while (true) {
                    const uint32_t t = static_cast<uint32_t>(h_verify_ids[cur]);
                    int32_t matched_child = -1;
                    for (uint32_t c = cur + 1u; c < active_nodes; ++c) {
                        if (h_spine_state->parent[c] == static_cast<int32_t>(cur) &&
                            h_spine_state->tokens[c] == t) {
                            matched_child = static_cast<int32_t>(c);
                            break;
                        }
                    }
                    if (matched_child >= 0) {
                        decision.emitted.push_back(t);
                        ++decision.accepted_drafts;
                        if (host.is_stop(t) || decision.emitted.size() >= max_remaining) {
                            decision.h_row_index = cur;
                            decision.stopped_eos = host.is_stop(t);
                            break;
                        }
                        cur = static_cast<uint32_t>(matched_child);
                        decision.accepted_nodes.push_back(cur);
                        decision.committed_tokens.push_back(h_spine_state->tokens[cur]);
                    } else {
                        decision.emitted.push_back(t);
                        decision.h_row_index = cur;
                        decision.stopped_eos = host.is_stop(t);
                        break;
                    }
                }
            } else {
                if (!vr.d_logits) {
                    throw std::runtime_error("26B MTP tree verify requires d_logits when penalties are active");
                }
                float* pinned_verify = ensure_host_verify_logits();
                const size_t total_floats = size_t(vr.batch) * kMtp26B_Vocab;
                hip_check(hipMemcpyAsync(pinned_verify, vr.d_logits,
                                         total_floats * sizeof(float),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b spine verify logits D2H)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b spine_tree8 logits)");

                active_nodes = h_spine_state->node_count;
                if (h_spine_state->any_bad != 0u || active_nodes < 2u || active_nodes > kTreeSlots) {
                    throw std::runtime_error("nonfinite MTP draft logits in SpineTree8");
                }
                for (uint32_t i = 0; i < active_nodes; ++i) {
                    if (h_spine_state->tokens[i] >= kMtp26B_Vocab) {
                        throw std::runtime_error("invalid MTP token in SpineTree8");
                    }
                }

                decision = mtp_verify_tree_greedy_cpu_26b(
                    std::span<const float>(pinned_verify, size_t(active_nodes) * kMtp26B_Vocab),
                    kMtp26B_Vocab,
                    std::span<const uint32_t>(h_spine_state->tokens, active_nodes),
                    std::span<const int32_t>(h_spine_state->parent, active_nodes),
                    sampling,
                    host.recent_tokens(session),
                    [this](uint32_t tok) { return host.is_stop(tok); },
                    max_remaining,
                    kMtp26B_TargetSoftcap);
            }
        } catch (...) {
            host.invalidate_pending_hidden(session);
            (void)hipStreamSynchronize(stream);
            try {
                host.rollback_kv(session, pos0);
            } catch (...) {
            }
            throw;
        }

        // Phase 3: Save pending_h, O(1) KV compaction + rollback, commit accepted penalties & stats.
        host.set_pending_hidden_device(
            session,
            vr.d_hidden + size_t(decision.h_row_index) * kMtp26B_BackboneHidden);
        host.compact_tree_kv(session, pos0, decision.accepted_nodes);
        host.commit_recent_tokens(session, decision.committed_tokens);

        ++stat_rounds;
        stat_drafted += (active_nodes - 1u);
        stat_accepted += decision.accepted_drafts;
        stat_emitted += static_cast<uint32_t>(decision.emitted.size());
        return decision.emitted;
    }

    // Host-orchestrated speculative tree fallback (used when min_prob > 0 or ctx - pos0 < 8).
    std::vector<uint32_t> speculative_step_tree(uint32_t session,
                                                uint32_t input_token,
                                                uint32_t max_remaining,
                                                uint32_t pos0,
                                                const float* d_pending_h,
                                                const SamplingOptions& sampling,
                                                const KvLayerView26B& v28,
                                                const KvLayerView26B& v29) {
        const uint32_t ctx = host.context_length();
        const uint32_t max_nodes = std::min({
            opts.draft_tokens + 1u,
            kMtp26B_MaxVerifyBatch,
            ctx - pos0,
        });
        const uint32_t max_depth = std::min(ctx - pos0 - 1u, max_remaining - 1u);
        const hipStream_t stream = host.execution_stream();

        TreeVerifyBatch26B batch{};
        std::array<int32_t, TreeVerifyBatch26B::kMaxNodes> parent{};
        std::array<uint32_t, TreeVerifyBatch26B::kMaxNodes> depth{};
        batch.count = 1;
        batch.tokens[0] = input_token;
        batch.positions[0] = pos0;
        batch.attention_mask[0] = 1u;
        parent[0] = -1;
        depth[0] = 0;

        h_pos0[0] = pos0;
        h_pos0[1] = pos0;
        hip_check(hipMemcpyAsync(d_pos0, h_pos0, 2 * sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b tree pos0)");
        hip_check(hipMemcpyAsync(d_h_buf[0], d_pending_h,
                                 size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync(mtp26b tree pending_h)");

        std::array<uint32_t, kTreeMaxBatch> frontier_node{0u, 0u};
        std::array<float, kTreeMaxBatch> frontier_cum{1.0f, 0.0f};
        int f_count = 1;
        h_tok[0] = input_token;

        struct TreeCand {
            uint32_t tok;
            float prob;
            float cum;
            uint32_t parent_node;
            int parent_slot;
        };

        for (uint32_t d = 0; d < max_depth && batch.count < max_nodes && f_count > 0; ++d) {
            hip_check(hipMemcpyAsync(d_tok, h_tok, size_t(f_count) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream),
                      "hipMemcpyAsync(mtp26b tree tok)");
            launch_draft_step_tree(session, v28, v29, pos0, f_count, stream);
            hip_check(hipMemcpyAsync(h_top2_out, d_top2_out,
                                     size_t(f_count) * sizeof(gpu::m26b::Top2Prob26B),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync(mtp26b tree top2)");
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b tree depth)");

            std::vector<TreeCand> cands;
            cands.reserve(size_t(f_count) * 2u);
            for (int r = 0; r < f_count; ++r) {
                const auto& t2 = h_top2_out[r];
                if (t2.bad || t2.id0 < 0 || t2.id0 >= static_cast<int32_t>(kMtp26B_Vocab)) {
                    throw std::runtime_error("nonfinite MTP draft logits");
                }
                const uint32_t id0 = static_cast<uint32_t>(t2.id0);
                if (!host.is_stop(id0) && !(opts.min_prob > 0.0f && t2.p0 < opts.min_prob)) {
                    cands.push_back({id0, t2.p0, frontier_cum[r] * t2.p0, frontier_node[r], r});
                }
                if (t2.id1 >= 0 && t2.id1 < static_cast<int32_t>(kMtp26B_Vocab) && t2.id1 != t2.id0) {
                    const uint32_t id1 = static_cast<uint32_t>(t2.id1);
                    if (!host.is_stop(id1) &&
                        t2.p1 >= tree_branch_min_prob &&
                        t2.p1 >= 0.20f * t2.p0 &&
                        !(opts.min_prob > 0.0f && t2.p1 < opts.min_prob)) {
                        cands.push_back({id1, t2.p1, frontier_cum[r] * t2.p1, frontier_node[r], r});
                    }
                }
            }
            if (cands.empty()) break;

            std::sort(cands.begin(), cands.end(), [](const TreeCand& a, const TreeCand& b) {
                return (a.cum > b.cum) || (a.cum == b.cum && a.tok < b.tok);
            });

            const uint32_t rem = max_nodes - batch.count;
            const bool final_level = (d + 1u == max_depth) || (cands.size() >= rem);
            const size_t take = final_level
                                    ? std::min<size_t>(cands.size(), rem)
                                    : std::min<size_t>({cands.size(), size_t(rem), size_t(kTreeMaxBatch)});

            int next_f_count = 0;
            std::array<uint32_t, kTreeMaxBatch> next_f_node{};
            std::array<float, kTreeMaxBatch> next_f_cum{};
            std::array<int, kTreeMaxBatch> next_parent_slot{};

            for (size_t i = 0; i < take; ++i) {
                const auto& c = cands[i];
                const uint32_t idx = batch.count++;
                batch.tokens[idx] = c.tok;
                parent[idx] = static_cast<int32_t>(c.parent_node);
                depth[idx] = depth[c.parent_node] + 1u;
                batch.positions[idx] = pos0 + depth[idx];
                batch.attention_mask[idx] = batch.attention_mask[c.parent_node] | static_cast<uint16_t>(1u << idx);
                if (next_f_count < kTreeMaxBatch) {
                    next_f_node[next_f_count] = idx;
                    next_f_cum[next_f_count] = c.cum;
                    next_parent_slot[next_f_count] = c.parent_slot;
                    h_tok[next_f_count] = c.tok;
                    ++next_f_count;
                }
            }

            if (batch.count >= max_nodes || d + 1u >= max_depth) break;

            for (int r = 0; r < next_f_count; ++r) {
                const float* src_h = d_h_buf[1] + size_t(next_parent_slot[r]) * kMtp26B_BackboneHidden;
                float* dst_h = d_h_buf[0] + size_t(r) * kMtp26B_BackboneHidden;
                hip_check(hipMemcpyAsync(dst_h, src_h,
                                         size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream),
                          "hipMemcpyAsync(mtp26b tree stage h)");
            }
            frontier_node = next_f_node;
            frontier_cum = next_f_cum;
            f_count = next_f_count;
        }

        const uint32_t k_drafted = batch.count - 1u;
        if (k_drafted == 0) {
            const uint32_t tok = host.step_target_single(session, input_token);
            ++stat_rounds;
            ++stat_emitted;
            return {tok};
        }

        const bool want_fused_argmax = !sampling.has_penalties();
        const VerifyResult26B vr = host.step_verify_tree(session, batch, want_fused_argmax);
        if (vr.batch != batch.count || !vr.d_hidden || (!vr.d_greedy_ids && !vr.d_logits)) {
            throw std::runtime_error("26B MTP host step_verify_tree returned invalid VerifyResult26B");
        }

        TreeVerifyDecision26B decision{};
        try {
            if (!sampling.has_penalties() && vr.d_greedy_ids != nullptr) {
                hip_check(hipMemcpyAsync(h_verify_ids, vr.d_greedy_ids,
                                         size_t(vr.batch) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b tree verify_ids)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b tree verify)");

                for (uint32_t i = 0; i < vr.batch; ++i) {
                    if (h_verify_ids[i] < 0 || h_verify_ids[i] >= static_cast<int32_t>(kMtp26B_Vocab)) {
                        throw std::runtime_error("nonfinite target verify logits");
                    }
                }

                decision.emitted.reserve(vr.batch);
                decision.accepted_nodes.reserve(vr.batch);
                decision.committed_tokens.reserve(vr.batch);

                uint32_t cur = 0;
                decision.accepted_nodes.push_back(0u);
                decision.committed_tokens.push_back(batch.tokens[0]);
                while (true) {
                    const uint32_t t = static_cast<uint32_t>(h_verify_ids[cur]);
                    int32_t matched_child = -1;
                    for (uint32_t c = cur + 1u; c < batch.count; ++c) {
                        if (parent[c] == static_cast<int32_t>(cur) && batch.tokens[c] == t) {
                            matched_child = static_cast<int32_t>(c);
                            break;
                        }
                    }
                    if (matched_child >= 0) {
                        decision.emitted.push_back(t);
                        ++decision.accepted_drafts;
                        if (host.is_stop(t) || decision.emitted.size() >= max_remaining) {
                            decision.h_row_index = cur;
                            decision.stopped_eos = host.is_stop(t);
                            break;
                        }
                        cur = static_cast<uint32_t>(matched_child);
                        decision.accepted_nodes.push_back(cur);
                        decision.committed_tokens.push_back(batch.tokens[cur]);
                    } else {
                        decision.emitted.push_back(t);
                        decision.h_row_index = cur;
                        decision.stopped_eos = host.is_stop(t);
                        break;
                    }
                }
            } else {
                if (!vr.d_logits) {
                    throw std::runtime_error("26B MTP tree verify requires d_logits when penalties are active");
                }
                float* pinned_verify = ensure_host_verify_logits();
                const size_t total_floats = size_t(vr.batch) * kMtp26B_Vocab;
                hip_check(hipMemcpyAsync(pinned_verify, vr.d_logits,
                                         total_floats * sizeof(float),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b tree verify logits)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b tree verify logits)");

                decision = mtp_verify_tree_greedy_cpu_26b(
                    std::span<const float>(pinned_verify, total_floats),
                    kMtp26B_Vocab,
                    std::span<const uint32_t>(batch.tokens.data(), batch.count),
                    std::span<const int32_t>(parent.data(), batch.count),
                    sampling,
                    host.recent_tokens(session),
                    [this](uint32_t tok) { return host.is_stop(tok); },
                    max_remaining,
                    kMtp26B_TargetSoftcap);
            }
        } catch (...) {
            host.invalidate_pending_hidden(session);
            (void)hipStreamSynchronize(stream);
            try {
                host.rollback_kv(session, pos0);
            } catch (...) {
            }
            throw;
        }

        host.set_pending_hidden_device(
            session,
            vr.d_hidden + size_t(decision.h_row_index) * kMtp26B_BackboneHidden);
        host.compact_tree_kv(session, pos0, decision.accepted_nodes);
        host.commit_recent_tokens(session, decision.committed_tokens);

        ++stat_rounds;
        stat_drafted += k_drafted;
        stat_accepted += decision.accepted_drafts;
        stat_emitted += static_cast<uint32_t>(decision.emitted.size());
        return decision.emitted;
    }

    std::vector<uint32_t> step_burst(uint32_t session,
                                     uint32_t input_token,
                                     uint32_t max_remaining,
                                     const SamplingOptions& sampling) {
        if (session >= host.sessions()) {
            throw std::out_of_range("26B MTP step_burst session out of range");
        }
        if (input_token >= kMtp26B_Vocab) {
            throw std::invalid_argument("26B MTP step_burst input_token out of range");
        }
        if (max_remaining == 0) {
            throw std::invalid_argument("26B MTP step_burst requires max_remaining >= 1");
        }

        const uint32_t pos0 = host.position(session);
        const uint32_t ctx = host.context_length();
        if (pos0 >= ctx) {
            throw std::invalid_argument("26B MTP step_burst exceeds context_length");
        }

        const float* d_pending_h = host.pending_hidden_device(session);
        const uint32_t max_host_draft = kMtp26B_MaxVerifyBatch - 1u;
        const uint32_t k_budget = std::min({
            opts.draft_tokens,
            max_host_draft,
            (ctx > pos0 + 1u) ? (ctx - pos0 - 1u) : 0u,
            max_remaining - 1u,
        });

        // Clean single-token fallback when:
        //   - cold CPU MoE offload is active (Catch C6: Elastic VMM at 0/128 returns false!)
        //   - no fresh pending hidden state is available (after reset/truncate/prefix-cache hit)
        //   - KV is empty (pos0 == 0)
        //   - tail round has max_remaining == 1 or context has 1 slot left (k_budget == 0).
        if (host.is_offload_active() || !d_pending_h || pos0 == 0 || k_budget == 0) {
            const uint32_t tok = host.step_target_single(session, input_token);
            ++stat_rounds;
            ++stat_emitted;
            return {tok};
        }

        validate_sampling_options_26b(sampling);
        const bool greedy = sampling.is_greedy();

        const KvLayerView26B v28 = host.kv_layer_view_28(session);
        const KvLayerView26B v29 = host.kv_layer_view_29(session);
        validate_kv_views(v28, v29);

        // Lossless speculative tree path (greedy with or without penalties; stochastic uses unbiased linear).
        if (greedy && opts.use_tree && opts.draft_tokens >= 2u) {
            if (opts.min_prob == 0.0f && (ctx - pos0) >= kMtp26B_MaxVerifyBatch && max_remaining >= 3u) {
                return speculative_step_spine_tree8(session, input_token, max_remaining, pos0,
                                                    d_pending_h, sampling, v28, v29);
            }
            if ((ctx - pos0) >= 3u && max_remaining >= 3u) {
                return speculative_step_tree(session, input_token, max_remaining, pos0,
                                             d_pending_h, sampling, v28, v29);
            }
        }

        const hipStream_t stream = host.execution_stream();

        // --------------------------------------------------------------------
        // Phase 1: Autoregressively draft up to k_budget tokens at FIXED pos0.
        // --------------------------------------------------------------------
        std::vector<uint32_t> verify_tokens;
        verify_tokens.reserve(k_budget + 1u);
        verify_tokens.push_back(input_token);

        std::vector<SparseDist26B> draft_dists;
        if (!greedy) {
            draft_dists.reserve(k_budget);
        }

        h_pos0[0] = pos0;
        hip_check(hipMemcpyAsync(d_pos0, h_pos0, sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                  "hipMemcpyAsync(mtp26b pos0)");
        hip_check(hipMemcpyAsync(d_h_buf[0], d_pending_h,
                                 size_t(kMtp26B_BackboneHidden) * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync(mtp26b pending_h)");

        if (greedy && opts.min_prob == 0.0f) {
            // All-in-One 0-Sync K-Step GPU Draft Graph: ZERO CPU syncs between steps 0..K-1!
            h_draft_chain[0] = static_cast<int32_t>(input_token);
            hip_check(hipMemcpyAsync(d_draft_chain, h_draft_chain, sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream),
                      "hipMemcpyAsync(mtp26b chain root)");

            launch_draft_chain_k(session, v28, v29, pos0, k_budget, stream);

            hip_check(hipMemcpyAsync(h_draft_chain + 1, d_draft_chain + 1,
                                     size_t(k_budget) * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync(mtp26b chain ids)");
            hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b chain)");

            for (uint32_t k = 0; k < k_budget; ++k) {
                const int32_t id = h_draft_chain[k + 1u];
                if (id < 0 || id >= static_cast<int32_t>(kMtp26B_Vocab)) {
                    throw std::runtime_error("nonfinite MTP draft logits");
                }
                const uint32_t d_k = static_cast<uint32_t>(id);
                if (host.is_stop(d_k)) {
                    break;
                }
                verify_tokens.push_back(d_k);
            }
        } else {
            uint32_t cur_tok = input_token;
            float* pinned_draft_logits = (!greedy) ? ensure_host_draft_logits() : nullptr;

            for (uint32_t k = 0; k < k_budget; ++k) {
                const int parity = static_cast<int>(k & 1u);
                h_tok[0] = cur_tok;
                hip_check(hipMemcpyAsync(d_tok, h_tok, sizeof(uint32_t), hipMemcpyHostToDevice, stream),
                          "hipMemcpyAsync(mtp26b draft tok)");

                const bool write_logits = !greedy;
                const bool compute_prob = greedy && (opts.min_prob > 0.0f);
                launch_draft_step_b1(session, v28, v29, pos0, parity, write_logits, compute_prob, stream);

                hip_check(hipMemcpyAsync(h_argmax_id, d_argmax_id, sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b draft argmax_id)");
                if (compute_prob) {
                    hip_check(hipMemcpyAsync(h_argmax_prob, d_argmax_prob, sizeof(float),
                                             hipMemcpyDeviceToHost, stream),
                              "hipMemcpyAsync(mtp26b draft max_prob)");
                }
                if (write_logits) {
                    hip_check(hipMemcpyAsync(pinned_draft_logits, d_logits,
                                             size_t(kMtp26B_Vocab) * sizeof(float),
                                             hipMemcpyDeviceToHost, stream),
                              "hipMemcpyAsync(mtp26b draft logits)");
                }
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b draft step)");

                const int32_t argmax_id = *h_argmax_id;
                if (argmax_id < 0 || argmax_id >= static_cast<int32_t>(kMtp26B_Vocab)) {
                    throw std::runtime_error("nonfinite MTP draft logits");
                }

                uint32_t d_k = static_cast<uint32_t>(argmax_id);
                if (greedy) {
                    // Online LSE max_prob computed directly on GPU (0 B logits D2H!).
                    if (opts.min_prob > 0.0f && (*h_argmax_prob) < opts.min_prob) {
                        break;
                    }
                    if (host.is_stop(d_k)) {
                        break;
                    }
                    verify_tokens.push_back(d_k);
                    cur_tok = d_k;
                } else {
                    SamplingOptions draft_sampling = sampling;
                    draft_sampling.repeat_penalty = 1.0f;
                    draft_sampling.presence_penalty = 0.0f;
                    draft_sampling.frequency_penalty = 0.0f;
                    const SparseDist26B q_k = mtp_build_distribution_26b(
                        std::span<const float>(pinned_draft_logits, kMtp26B_Vocab),
                        draft_sampling, {}, /*softcap=*/0.0f);
                    if (opts.min_prob > 0.0f && q_k.max_prob < opts.min_prob) {
                        break;
                    }
                    auto& rng = session_rng(session, sampling.seed);
                    d_k = mtp_sample_sparse_26b(q_k, mtp_next_uniform_26b(rng));
                    if (host.is_stop(d_k)) {
                        break;
                    }
                    draft_dists.push_back(q_k);
                    verify_tokens.push_back(d_k);
                    cur_tok = d_k;
                }
            }
        }

        const uint32_t k_drafted = static_cast<uint32_t>(verify_tokens.size() - 1u);

        // If drafting early-stopped at k == 0 (e.g. p_max < min_prob or immediate EOS draft),
        // delegate directly to target B=1 single step.
        if (k_drafted == 0) {
            const uint32_t tok = host.step_target_single(session, input_token);
            ++stat_rounds;
            ++stat_emitted;
            return {tok};
        }

        // --------------------------------------------------------------------
        // Phase 2: Target 26B-A4B single-session causal batch verification.
        // --------------------------------------------------------------------
        const bool want_fused_argmax = greedy && !sampling.has_penalties();
        const VerifyResult26B vr = host.step_verify(session, verify_tokens, want_fused_argmax);
        if (vr.batch != verify_tokens.size() || !vr.d_hidden || (!vr.d_greedy_ids && !vr.d_logits)) {
            throw std::runtime_error("26B MTP host step_verify returned invalid VerifyResult26B");
        }

        VerifyDecision26B decision{};
        try {
            if (want_fused_argmax && vr.d_greedy_ids != nullptr) {
                // Fast 32-byte D2H path: fused NT target LM head + softcap=30 + earliest-ID argmax.
                hip_check(hipMemcpyAsync(h_verify_ids, vr.d_greedy_ids,
                                         size_t(vr.batch) * sizeof(int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b verify_ids)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b verify argmax)");

                for (uint32_t i = 0; i < vr.batch; ++i) {
                    if (h_verify_ids[i] < 0 || h_verify_ids[i] >= static_cast<int32_t>(kMtp26B_Vocab)) {
                        throw std::runtime_error("nonfinite target verify logits");
                    }
                }

                decision.emitted.reserve(vr.batch);
                bool mismatched_or_stopped = false;
                for (uint32_t i = 0; i < k_drafted; ++i) {
                    const uint32_t t_i = static_cast<uint32_t>(h_verify_ids[i]);
                    const uint32_t d_i = verify_tokens[i + 1u];
                    if (t_i == d_i) {
                        decision.emitted.push_back(d_i);
                        decision.accepted_drafts = i + 1u;
                        if (host.is_stop(d_i)) {
                            decision.h_row_index = i;
                            decision.stopped_eos = true;
                            mismatched_or_stopped = true;
                            break;
                        }
                    } else {
                        decision.emitted.push_back(t_i);
                        decision.h_row_index = i;
                        decision.stopped_eos = host.is_stop(t_i);
                        mismatched_or_stopped = true;
                        break;
                    }
                }
                if (!mismatched_or_stopped) {
                    const uint32_t t_bonus = static_cast<uint32_t>(h_verify_ids[k_drafted]);
                    decision.emitted.push_back(t_bonus);
                    decision.h_row_index = k_drafted;
                    decision.stopped_eos = host.is_stop(t_bonus);
                }
            } else {
                // Exact CPU verification path (greedy-with-penalties, stochastic rejection sampling,
                // or host fallback when vr.d_greedy_ids is not populated).
                if (!vr.d_logits) {
                    throw std::runtime_error("26B MTP verify requires d_logits when fused argmax is unused");
                }
                float* pinned_verify = ensure_host_verify_logits();
                const size_t total_floats = size_t(vr.batch) * kMtp26B_Vocab;
                hip_check(hipMemcpyAsync(pinned_verify, vr.d_logits,
                                         total_floats * sizeof(float),
                                         hipMemcpyDeviceToHost, stream),
                          "hipMemcpyAsync(mtp26b verify logits)");
                hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize(mtp26b verify logits)");

                auto& rng = session_rng(session, sampling.seed);
                const auto initial_recent = host.recent_tokens(session);
                decision = mtp_verify_logits_cpu_26b(
                    std::span<const float>(pinned_verify, total_floats),
                    kMtp26B_Vocab,
                    verify_tokens,
                    draft_dists,
                    sampling,
                    initial_recent,
                    [this](uint32_t tok) { return host.is_stop(tok); },
                    rng,
                    kMtp26B_TargetSoftcap);
            }
        } catch (...) {
            host.invalidate_pending_hidden(session);
            (void)hipStreamSynchronize(stream);
            try {
                host.rollback_kv(session, pos0);
            } catch (...) {
            }
            throw;
        }

        // --------------------------------------------------------------------
        // Phase 3: Commit pending_h, O(1) KV rollback, commit accepted penalties & stats.
        // --------------------------------------------------------------------
        const uint32_t m = static_cast<uint32_t>(decision.emitted.size());
        host.set_pending_hidden_device(
            session,
            vr.d_hidden + size_t(decision.h_row_index) * kMtp26B_BackboneHidden);

        const uint32_t new_pos = pos0 + m;
        if (new_pos < pos0 + vr.batch) {
            host.rollback_kv(session, new_pos);
        }

        // Commit ONLY the tokens remaining in KV: [input_token, e_0 .. e_{m-2}].
        host.commit_recent_tokens(session, std::span<const uint32_t>(verify_tokens.data(), m));

        ++stat_rounds;
        stat_drafted += k_drafted;
        stat_accepted += decision.accepted_drafts;
        stat_emitted += m;

        return decision.emitted;
    }

    MtpStats stats() const noexcept {
        MtpStats s{};
        s.attached = true;
        s.draft_tokens = opts.draft_tokens;
        s.weight_bytes = weight_slab.bytes;
        s.scratch_bytes = scratch_slab.bytes;
        s.rounds = stat_rounds;
        s.drafted_tokens = stat_drafted;
        s.accepted_tokens = stat_accepted;
        s.emitted_tokens = stat_emitted;
        s.acceptance_rate = (stat_drafted > 0)
                                ? static_cast<double>(stat_accepted) / static_cast<double>(stat_drafted)
                                : 0.0;
        s.avg_tokens_per_round = (stat_rounds > 0)
                                     ? static_cast<double>(stat_emitted) / static_cast<double>(stat_rounds)
                                     : 0.0;
        return s;
    }

    void reset_stats() noexcept {
        stat_rounds = 0;
        stat_drafted = 0;
        stat_accepted = 0;
        stat_emitted = 0;
    }

    void on_session_reset(uint32_t session) noexcept {
        // Keep valid captured MTP HIP Graphs alive across session resets: graph topology
        // depends only on stable device buffer pointers, KV formats, and split buckets
        // (validated on every launch via GraphKey), not session KV contents.
        if (session < session_rngs.size()) {
            session_rngs[session].seeded = false;
        }
    }
};

MtpAssistant26B::MtpAssistant26B(Gemma4_26B_MtpHost& host,
                                 const GgufReader& mtp_gguf,
                                 const MtpOptions& opts)
    : impl_(std::make_unique<Impl>(host, mtp_gguf, opts)) {}

MtpAssistant26B::~MtpAssistant26B() = default;

const MtpOptions& MtpAssistant26B::options() const noexcept {
    return impl_->opts;
}

MtpStats MtpAssistant26B::stats() const noexcept {
    return impl_->stats();
}

void MtpAssistant26B::reset_stats() noexcept {
    impl_->reset_stats();
}

void MtpAssistant26B::on_session_reset(uint32_t session) noexcept {
    impl_->on_session_reset(session);
}

std::vector<uint32_t> MtpAssistant26B::step_burst(uint32_t session,
                                                  uint32_t input_token,
                                                  uint32_t max_remaining,
                                                  const SamplingOptions& sampling) {
    return impl_->step_burst(session, input_token, max_remaining, sampling);
}

std::vector<uint32_t> MtpAssistant26B::speculative_step(uint32_t session,
                                                        uint32_t input_token,
                                                        uint32_t max_remaining) {
    return impl_->step_burst(session, input_token, max_remaining, impl_->host.session_sampling(session));
}

uint32_t MtpAssistant26B::draft_one_step(uint32_t session,
                                         uint32_t tok_in,
                                         uint32_t pos0,
                                         const float* d_h_in,
                                         float* d_h_out,
                                         std::span<float> h_logits_out) {
    return impl_->draft_one_step(session, tok_in, pos0, d_h_in, d_h_out, h_logits_out);
}

uint64_t MtpAssistant26B::weight_bytes() const noexcept {
    return impl_->weight_slab.bytes;
}

uint64_t MtpAssistant26B::scratch_bytes() const noexcept {
    return impl_->scratch_slab.bytes;
}

uint64_t MtpAssistant26B::graph_capture_count() const noexcept {
    return impl_->stat_graph_captures;
}

std::unique_ptr<IMtpAssistant26B> make_mtp_assistant_26b(Gemma4_26B_MtpHost& host,
                                                         const GgufReader& mtp_gguf,
                                                         const MtpOptions& opts) {
    return std::make_unique<MtpAssistant26B>(host, mtp_gguf, opts);
}

} // namespace g4
