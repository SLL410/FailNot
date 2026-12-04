#include "g4/models/gemma4_31b.hpp"
#include "g4/models/gemma4_31b_blas.hpp"
#include "g4/models/gemma4_31b_kernels.hpp"
#include "g4/models/gemma4_31b_wmma.hpp"
#include "g4/decode_control.hpp"
#include "g4/fast_misc.hpp"
#include "g4/prefill_kernels.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g4 {
namespace {

constexpr uint32_t kLayers = 60;
constexpr uint32_t kLocalLayers = 50;
constexpr uint32_t kGlobalLayers = 10;
constexpr uint32_t kH = 5376;
constexpr uint32_t kFfn = 21504;
constexpr uint32_t kQH = 32;
constexpr uint32_t kLocalKvh = 16;
constexpr uint32_t kGlobalKvh = 4;
constexpr uint32_t kLocalDim = 256;
constexpr uint32_t kGlobalDim = 512;
constexpr uint32_t kWindow = 1024;
constexpr uint32_t kLocalRingHeadroom = 32; // >= max(K_max=16) for O(1) lossless MTP rollback.
constexpr uint32_t kLocalRingCap = kWindow + kLocalRingHeadroom; // 1056 slots
constexpr uint32_t kVocab = 262144;
constexpr uint32_t kMaxBatch = 16; // Max single-session MTP verify batch (Linear K<=15 or SpineTree16 -> B<=16).
constexpr uint32_t kMaxSessions = 4;
constexpr uint32_t kMaxPenaltyTokens = 512;
constexpr uint32_t kPrefillTileCap = 1024;
constexpr uint32_t kPrefillAttnMaxQueries = 512;
constexpr float kRmsEps = 1e-6f;
constexpr float kSoftcap = 30.0f;
constexpr double kRopeBaseLocal = 10000.0;
constexpr double kRopeBaseGlobal = 1000000.0;

inline bool is_global_layer(uint32_t l) noexcept { return (l % 6u) == 5u; }
inline uint32_t global_layer_index(uint32_t l) noexcept { return l / 6u; }

inline uint32_t local_attention_begin_31b(uint32_t position) noexcept {
    return position >= kWindow ? position - (kWindow - 1u) : 0u;
}

inline uint32_t local_capacity_31b(const ModelOptions& o) noexcept {
    return std::min(o.context, kLocalRingCap);
}

inline uint64_t plus64(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("31B model memory sum overflow");
    return a + b;
}

inline uint64_t times64(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a) throw std::overflow_error("31B model memory product overflow");
    return a * b;
}

inline uint64_t aligned256(uint64_t n) {
    return times64(plus64(n, 255ull) / 256ull, 256ull);
}

inline void hip_check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

bool env_flag_31b(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

int env_int_31b(const char* name, int fallback, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    const int x = std::atoi(v);
    return (x >= lo && x <= hi) ? x : fallback;
}

struct DevBuffer {
    void* p = nullptr;
    DevBuffer() = default;
    explicit DevBuffer(uint64_t n) {
        if (n) hip_check(hipMalloc(&p, n));
    }
    ~DevBuffer() {
        if (p) (void)hipFree(p);
    }
    DevBuffer(DevBuffer&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
    DevBuffer& operator=(DevBuffer&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipFree(p);
            p = std::exchange(o.p, nullptr);
        }
        return *this;
    }
    DevBuffer(const DevBuffer&) = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;
};

struct PinnedBuffer {
    void* p = nullptr;
    PinnedBuffer() = default;
    explicit PinnedBuffer(uint64_t n) {
        if (n) hip_check(hipHostMalloc(&p, n));
    }
    ~PinnedBuffer() {
        if (p) (void)hipHostFree(p);
    }
    PinnedBuffer(PinnedBuffer&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
    PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (p) (void)hipHostFree(p);
            p = std::exchange(o.p, nullptr);
        }
        return *this;
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

void validate_sampling_options_31b(const SamplingOptions& s) {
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

void validate_mtp_options_31b(const MtpOptions& opts) {
    if (opts.draft_tokens == 0 || opts.draft_tokens >= kMaxBatch) {
        throw std::invalid_argument("MTP draft_tokens must be in 1..15 (B_verify = K + 1 <= 16)");
    }
    if (!std::isfinite(opts.min_prob) || opts.min_prob < 0.f || opts.min_prob > 1.f) {
        throw std::invalid_argument("MTP min_prob must be in [0, 1]");
    }
}

void require_uint(const GgufReader& r, const char* key, uint64_t expected) {
    if (r.get_uint(key) != expected) {
        throw std::runtime_error(std::string("unsupported 31B metadata: ") + key);
    }
}

void require_uint_zero_or_absent(const GgufReader& r, const char* key) {
    if (const auto v = r.get_uint(key); v.has_value() && *v != 0u) {
        throw std::runtime_error(std::string("unsupported 31B metadata (expected 0/absent): ") + key);
    }
}

struct SamplingDeviceLayout31B {
    uint64_t configs = aligned256(uint64_t(kMaxSessions) * sizeof(gpu::SampleConfig));
    uint64_t token_array = aligned256(uint64_t(kMaxSessions) * kMaxPenaltyTokens * sizeof(uint32_t));
    uint64_t lengths = aligned256(uint64_t(kMaxSessions) * sizeof(uint32_t));
    uint64_t penalty = aligned256(uint64_t(kMaxSessions) * sizeof(float));
    uint64_t bytes() const {
        return plus64(plus64(configs, times64(2ull, token_array)),
                      plus64(lengths, times64(3ull, penalty)));
    }
};

struct DecodeWorkspaceLayout31B {
    uint64_t x = 0, norm = 0, norm_fp16 = 0, q = 0, k = 0, v = 0, att = 0, tmp = 0;
    uint64_t ffn_gate = 0, logit = 0, pending_h = 0;
    uint64_t tokens = 0, positions = 0, next = 0, tree_mask = 0, tree_kv_base = 0, kv_ptrs = 0;
    uint64_t attn_ws = 0, attn_ws_bytes = 0;
    uint64_t total_bytes = 0;
};

DecodeWorkspaceLayout31B make_decode_layout_31b(const ModelOptions& o) {
    DecodeWorkspaceLayout31B L{};
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t p = off;
        off = plus64(off, aligned256(bytes));
        return p;
    };
    auto f32_rows = [&](uint64_t cols, uint64_t rows = kMaxBatch) {
        return times64(times64(rows, cols), 4ull);
    };
    L.x = take(f32_rows(kH));
    L.norm = take(f32_rows(kH));
    L.norm_fp16 = take(times64(times64(uint64_t(kMaxBatch), uint64_t(kH)), 2ull));
    L.q = take(f32_rows(uint64_t(kQH) * kGlobalDim)); // 16384
    L.k = take(f32_rows(uint64_t(kLocalKvh) * kLocalDim)); // 4096
    L.v = take(f32_rows(uint64_t(kLocalKvh) * kLocalDim)); // 4096
    L.att = take(f32_rows(uint64_t(kQH) * kGlobalDim)); // 16384
    L.tmp = take(f32_rows(kH));
    L.ffn_gate = take(f32_rows(kFfn)); // Also aliased as FP16 Q_eff [4, 128, 512] and FP16 GeGLU/att_o X
    L.logit = take(f32_rows(kVocab));
    L.pending_h = take(f32_rows(kH, o.sessions));
    L.tokens = take(uint64_t(kMaxBatch) * sizeof(uint32_t));
    L.positions = take(uint64_t(kMaxBatch) * sizeof(uint32_t));
    L.next = take(uint64_t(kMaxBatch) * sizeof(int32_t));
    L.tree_mask = take(uint64_t(kMaxBatch) * sizeof(uint16_t));
    L.tree_kv_base = take(sizeof(uint32_t));
    // Per-session device pointer tables for O(1) tree KV compaction:
    // [50 local K, 50 local V, 10 global K/S, 10 global V] = 120 void* per session.
    L.kv_ptrs = take(times64(times64(uint64_t(o.sessions), uint64_t(2 * kLayers)), sizeof(void*)));

    gpu::Attn31BParams ap_local{};
    ap_local.batch = int(kMaxBatch);
    ap_local.query_heads = int(kQH);
    ap_local.kv_heads = int(kLocalKvh);
    ap_local.head_dim = int(kLocalDim);
    ap_local.capacity = local_capacity_31b(o);
    ap_local.window = kWindow;
    ap_local.ring = true;
    ap_local.splits = 16;

    // decode_attn_31b_splits enforces batch * splits <= 512 across all B = 1..16
    // (B=1 -> S<=72, B=4 -> S<=72, B=16 -> S<=32). Never allocate 16*64=68 MiB!
    gpu::Attn31BParams ap_global_b1{};
    ap_global_b1.batch = 1;
    ap_global_b1.query_heads = int(kQH);
    ap_global_b1.kv_heads = int(kGlobalKvh);
    ap_global_b1.head_dim = int(kGlobalDim);
    ap_global_b1.capacity = o.context;
    ap_global_b1.position_upper_bound = o.context;
    ap_global_b1.window = 0;
    ap_global_b1.ring = false;
    ap_global_b1.keqv = o.keqv_global_kv;
    ap_global_b1.splits = 72;

    gpu::Attn31BParams ap_global_b16 = ap_global_b1;
    ap_global_b16.batch = int(kMaxBatch);
    ap_global_b16.splits = 32;

    const size_t attn_local_b = gpu::decode_attn_31b_workspace_bytes(ap_local);
    const size_t attn_global_b = std::max(gpu::decode_attn_31b_workspace_bytes(ap_global_b1),
                                          gpu::decode_attn_31b_workspace_bytes(ap_global_b16));
    const size_t argmax_b = std::max({gpu::argmax_fast_workspace_bytes(int(kVocab), int(kMaxBatch)),
                                      gpu::argmax_batch_31b_workspace_bytes(int(kVocab), int(kMaxBatch)),
                                      gpu::m31b::q4_verify_lm_head_ws_bytes_31b(int(kVocab), int(kMaxBatch))});
    const size_t sample_b = gpu::sample_fast_workspace_bytes(int(kVocab), int(kMaxSessions));
    L.attn_ws_bytes = aligned256(std::max({uint64_t(attn_local_b), uint64_t(attn_global_b),
                                           uint64_t(argmax_b), uint64_t(sample_b)}));
    L.attn_ws = take(L.attn_ws_bytes);
    L.total_bytes = off;
    return L;
}

inline uint32_t prefill_tile_rows_31b(const ModelOptions& o) noexcept {
    if (o.prefill_backend == PrefillBackend::sequential) return 0;
    return std::min<uint32_t>({o.context, o.prefill_chunk, kPrefillTileCap});
}

struct PrefillLaneLayout31B {
    uint32_t row_capacity = 0;
    uint32_t attn_max_queries = 0;
    // Persistent across layer phases.
    uint64_t x = 0, norm = 0, tokens = 0, status = 0;
    // Phase-aliased transient activations.
    uint64_t phase_base = 0;
    // Phase 1: QKV + staged local K/V + attention output ((k, v) aliased with att).
    uint64_t q = 0, k = 0, v = 0, att = 0, stage_k = 0, stage_v = 0;
    // Phase 2: Post-attn norm + Dense GeGLU FFN (fused WMMA needs no separate up buffer;
    // optional Q4Blas31B fallback aliases trailing Phase-1 space at up_alias).
    uint64_t tmp = 0, gate = 0, up_alias = 0;
    uint32_t up_alias_rows = 0;
    // Disjoint shared scratch for Q4Blas31B / BlasLocalAttn31B / BlasGlobalAttn31B.
    uint64_t shared_ws = 0, shared_ws_bytes = 0;
    uint64_t total_bytes = 0;
};

PrefillLaneLayout31B make_prefill_layout_31b(const ModelOptions& o) {
    PrefillLaneLayout31B L{};
    const uint32_t rows = prefill_tile_rows_31b(o);
    if (rows == 0) return L;
    L.row_capacity = rows;
    L.attn_max_queries = std::min<uint32_t>(rows, kPrefillAttnMaxQueries);
    uint64_t off = 0;
    auto take = [&](uint64_t bytes) {
        const uint64_t p = off;
        off = plus64(off, aligned256(bytes));
        return p;
    };
    auto sz = [&](uint64_t cols) { return aligned256(times64(times64(uint64_t(rows), cols), 4ull)); };

    L.x = take(sz(kH));
    L.norm = take(sz(kH));
    L.tokens = take(times64(uint64_t(rows), sizeof(uint32_t)));
    L.status = take(sizeof(uint32_t));
    L.phase_base = off;

    // Phase 1: Q[rows, 16384], then aliased (K[rows, 4096]+V[rows, 4096]) vs ATT[rows, 16384]
    // (K/V are dead after kvstore before attention writes ATT; ATT sits after Q so it stays
    // strictly disjoint from Phase-2 tmp during attn_output), plus stage_k and stage_v.
    uint64_t p1 = L.phase_base;
    auto take_p1 = [&](uint64_t bytes) {
        const uint64_t p = p1;
        p1 = plus64(p1, aligned256(bytes));
        return p;
    };
    L.q = take_p1(sz(uint64_t(kQH) * kGlobalDim));
    const uint64_t kv_or_att_base = p1;
    L.k = kv_or_att_base;
    L.v = plus64(L.k, aligned256(sz(uint64_t(kLocalKvh) * kLocalDim)));
    const uint64_t kv_end = plus64(L.v, aligned256(sz(uint64_t(kLocalKvh) * kLocalDim)));
    L.att = kv_or_att_base;
    const uint64_t att_end = plus64(L.att, aligned256(sz(uint64_t(kQH) * kGlobalDim)));
    p1 = std::max(kv_end, att_end);
    L.stage_k = take_p1(times64(uint64_t(rows), kv_token_bytes(o.effective_kv_k_format(), kLocalKvh, kLocalDim)));
    L.stage_v = take_p1(times64(uint64_t(rows), kv_token_bytes(o.effective_kv_v_format(), kLocalKvh, kLocalDim)));

    // Phase 2: tmp[rows, 5376], gate[rows, 21504] (no separate up allocation).
    uint64_t p2 = L.phase_base;
    auto take_p2 = [&](uint64_t bytes) {
        const uint64_t p = p2;
        p2 = plus64(p2, aligned256(bytes));
        return p;
    };
    L.tmp = take_p2(sz(kH));
    L.gate = take_p2(sz(kFfn));

    off = std::max(p1, p2);
    L.up_alias = p2;
    const uint64_t spare_p2_bytes = (off > p2) ? (off - p2) : 0ull;
    L.up_alias_rows = uint32_t(std::min<uint64_t>(rows, spare_p2_bytes / (uint64_t(kFfn) * 4ull)));

    // Keep BlasLocalAttn31B & BlasGlobalAttn31B subtiled at <= 512 queries so shared_ws never doubles.
    const size_t local_attn_b = gpu::BlasLocalAttn31B::workspace_bytes(int(L.attn_max_queries), 1024);
    const size_t global_attn_b = gpu::BlasGlobalAttn31B::workspace_bytes(int(L.attn_max_queries), 1024);
    L.shared_ws_bytes = aligned256(std::max({uint64_t(gpu::Q4Blas31B::workspace_bytes),
                                             uint64_t(local_attn_b),
                                             uint64_t(global_attn_b)}));
    L.shared_ws = take(L.shared_ws_bytes);
    L.total_bytes = off;
    return L;
}

uint32_t mm_staging_needed_tokens_31b(const ModelOptions& o) {
    if (o.vision_max_tokens == 0) return 0;
    const uint32_t cap = std::min(o.vision_max_tokens, o.context);
    if (o.prefill_backend == PrefillBackend::sequential) return cap;
    const uint32_t direct_limit = prefill_tile_rows_31b(o);
    if (cap <= direct_limit) return 0;
    return std::min(o.context, cap + 128u);
}

uint64_t mm_staging_bytes_31b(const ModelOptions& o, uint32_t max_tokens) {
    if (max_tokens == 0) return 0;
    const uint64_t x_b = aligned256(times64(times64(uint64_t(max_tokens), uint64_t(kH)), 4ull));
    const uint64_t k_b = aligned256(times64(uint64_t(max_tokens), kv_token_bytes(o.effective_kv_k_format(), kLocalKvh, kLocalDim)));
    const uint64_t v_b = aligned256(times64(uint64_t(max_tokens), kv_token_bytes(o.effective_kv_v_format(), kLocalKvh, kLocalDim)));
    const uint64_t tok_b = aligned256(times64(uint64_t(max_tokens), sizeof(uint32_t)));
    uint64_t extra_attn = 0;
    if (o.prefill_backend == PrefillBackend::sequential) {
        extra_attn = aligned256(gpu::BlasLocalAttn31B::workspace_bytes(1, int(std::min<uint32_t>(max_tokens, 1024u))));
    }
    return plus64(plus64(plus64(x_b, tok_b), plus64(k_b, v_b)), extra_attn);
}

uint64_t global_kv_bytes_per_token_31b(const ModelOptions& o) {
    const auto kf = o.effective_kv_k_format();
    const auto vf = o.effective_kv_v_format();
    const uint64_t k_per_layer = kv_token_bytes(kf, kGlobalKvh, kGlobalDim);
    if (o.keqv_global_kv) {
        return times64(uint64_t(kGlobalLayers), k_per_layer);
    }
    const uint64_t v_per_layer = kv_token_bytes(vf, kGlobalKvh, kGlobalDim);
    return times64(uint64_t(kGlobalLayers), plus64(k_per_layer, v_per_layer));
}

// ============================================================================
// Complete Gemma 4 31B Dense QAT Engine
// ============================================================================

class Gemma4_31B_Engine final : public IModelEngine, public Gemma4_31B_MtpHost {
public:
    explicit Gemma4_31B_Engine(const GgufReader& r, ModelOptions o)
        : options_(std::move(o)), plan_(inspect_gemma4_31b(r, options_)) {
        session_sampling_.assign(options_.sessions, options_.sampling);
        session_recent_tokens_.resize(options_.sessions);
        positions_.assign(options_.sessions, 0);
        failed_sessions_.assign(options_.sessions, false);
        local_ring_valid_from_.assign(options_.sessions, 0);
        session_image_spans_.resize(options_.sessions);
        pending_h_valid_.assign(options_.sessions, false);
        mtp_queue_.resize(options_.sessions);

        // Stop tokens: eos_token_id (1) + optional eot_token_id + <turn|> + <|tool_response>.
        require_uint(r, "tokenizer.ggml.eos_token_id", 1);
        auto add_stop = [&](uint32_t id) {
            if (std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) {
                stop_ids_.push_back(id);
            }
        };
        add_stop(1u);
        if (const auto eot = r.get_uint("tokenizer.ggml.eot_token_id"); eot && *eot < kVocab) {
            add_stop(uint32_t(*eot));
        }
        const auto tok_it = r.metadata().find("tokenizer.ggml.tokens");
        if (tok_it == r.metadata().end()) throw std::runtime_error("missing token vocabulary");
        const auto* arr = std::get_if<MetadataArray>(&tok_it->second.value);
        if (!arr || arr->values.size() != kVocab) throw std::runtime_error("invalid token vocabulary");
        for (uint32_t i = 0; i < kVocab; ++i) {
            if (const auto* sv = std::get_if<std::string_view>(&arr->values[i]);
                sv && (*sv == "<turn|>" || *sv == "<|tool_response>")) {
                add_stop(i);
            }
        }

        if (!options_.dump_dir.empty() && (options_.diagnostic_name.empty() || options_.sessions != 1)) {
            throw std::invalid_argument("tensor dump requires named single-session diagnostic");
        }

        // Strict VRAM admission check (31B Dense stays 100% GPU-resident; no CPU offload).
        size_t free_b = 0, total_b = 0;
        hip_check(hipMemGetInfo(&free_b, &total_b));
        const uint64_t avail_vram = options_.vram_budget_bytes > 0
            ? std::min<uint64_t>(uint64_t(free_b), options_.vram_budget_bytes)
            : uint64_t(free_b);
        require_memory(plan_, avail_vram);

        hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));

        // 1. Upload all 833 tensors into one contiguous 256B-aligned device arena using a
        //    reusable 64 MiB pinned host staging buffer so ROCm never locks 17+ GiB of unpinned
        //    mmap pages simultaneously and finished file pages are promptly released.
        weights_ = DevBuffer(plan_.weight_bytes);
        auto* w_base = static_cast<unsigned char*>(weights_.p);
        uint64_t w_off = 0;
        std::map<std::string, const void*> tensor_map;
        {
            size_t stage_bytes = 64ull << 20;
            if (const char* s = std::getenv("G4_STAGING_MIB")) {
                const long v = std::atol(s);
                if (v >= 4 && v <= 2048) stage_bytes = static_cast<size_t>(v) << 20;
            }
            void* stage_ptr = nullptr;
            hip_check(hipHostMalloc(&stage_ptr, stage_bytes));
            struct StageGuard {
                void* p;
                ~StageGuard() { if (p) (void)hipHostFree(p); }
            } stage_guard{stage_ptr};
            for (const auto& t : r.tensors()) {
                const uint64_t t_begin = r.data_offset() + t.offset;
                const size_t total = static_cast<size_t>(t.byte_size);
                size_t copied = 0;
                while (copied < total) {
                    const size_t n = std::min(stage_bytes, total - copied);
                    r.read_at(t_begin + copied, stage_ptr, n);
                    hip_check(hipMemcpyAsync(w_base + w_off + copied, stage_ptr, n,
                                             hipMemcpyHostToDevice, stream_));
                    hip_check(hipStreamSynchronize(stream_));
                    r.drop_cache(t_begin + copied, n);
                    copied += n;
                }
                tensor_map.emplace(std::string(t.name), w_base + w_off);
                w_off = plus64(w_off, aligned256(t.byte_size));
            }
        }
        embedding_ = tensor_map.at("token_embd.weight");
        output_norm_ = static_cast<const float*>(tensor_map.at("output_norm.weight"));
        rope_freqs_ = static_cast<const float*>(tensor_map.at("rope_freqs.weight"));
        for (uint32_t l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lw = layers_[l];
            lw.attn_norm = static_cast<const float*>(tensor_map.at(p + "attn_norm.weight"));
            lw.attn_q = tensor_map.at(p + "attn_q.weight");
            lw.attn_k = tensor_map.at(p + "attn_k.weight");
            if (!is_global_layer(l)) {
                lw.attn_v = tensor_map.at(p + "attn_v.weight");
            }
            lw.attn_output = tensor_map.at(p + "attn_output.weight");
            lw.attn_q_norm = static_cast<const float*>(tensor_map.at(p + "attn_q_norm.weight"));
            lw.attn_k_norm = static_cast<const float*>(tensor_map.at(p + "attn_k_norm.weight"));
            lw.post_attn_norm = static_cast<const float*>(tensor_map.at(p + "post_attention_norm.weight"));
            lw.ffn_norm = static_cast<const float*>(tensor_map.at(p + "ffn_norm.weight"));
            lw.ffn_gate = tensor_map.at(p + "ffn_gate.weight");
            lw.ffn_up = tensor_map.at(p + "ffn_up.weight");
            lw.ffn_down = tensor_map.at(p + "ffn_down.weight");
            lw.post_ffw_norm = static_cast<const float*>(tensor_map.at(p + "post_ffw_norm.weight"));
            lw.layer_output_scale = static_cast<const float*>(tensor_map.at(p + "layer_output_scale.weight"));
        }

        // 2. Allocate KV cache arena (native 1056-slot local SWA rings + linear or paged k_eq_v global KV).
        kv_k_fmt_ = options_.effective_kv_k_format();
        kv_v_fmt_ = options_.effective_kv_v_format();
        keqv_ = options_.keqv_global_kv;
        local_cap_ = local_capacity_31b(options_);
        use_paged_kv_ = options_.effective_paged_kv();

        kv_arena_ = DevBuffer(plan_.kv_bytes);
        auto* kv_base = static_cast<unsigned char*>(kv_arena_.p);
        uint64_t kv_off = 0;
        auto alloc_kv = [&](uint64_t bytes) -> void* {
            void* ptr = kv_base + kv_off;
            kv_off = plus64(kv_off, aligned256(bytes));
            return ptr;
        };

        kv_.resize(options_.sessions);
        const uint64_t local_k_layer_b = times64(uint64_t(local_cap_), kv_token_bytes(kv_k_fmt_, kLocalKvh, kLocalDim));
        const uint64_t local_v_layer_b = times64(uint64_t(local_cap_), kv_token_bytes(kv_v_fmt_, kLocalKvh, kLocalDim));
        for (uint32_t s = 0; s < options_.sessions; ++s) {
            for (uint32_t l = 0; l < kLayers; ++l) {
                if (!is_global_layer(l)) {
                    kv_[s][l] = {alloc_kv(local_k_layer_b), alloc_kv(local_v_layer_b)};
                }
            }
        }

        const uint64_t g_k_tok_b = kv_token_bytes(kv_k_fmt_, kGlobalKvh, kGlobalDim);
        const uint64_t g_v_tok_b = kv_token_bytes(kv_v_fmt_, kGlobalKvh, kGlobalDim);
        if (use_paged_kv_) {
            global_pool_pages_ = plan_.global_kv_pages;
            global_pool_tokens_ = global_pool_pages_ * kKvPageTokens;
            max_logical_pages_ = kv_pages_for_tokens(options_.context);
            const uint64_t pool_k_b = times64(uint64_t(global_pool_tokens_), g_k_tok_b);
            const uint64_t pool_v_b = times64(uint64_t(global_pool_tokens_), g_v_tok_b);
            for (uint32_t g = 0; g < kGlobalLayers; ++g) {
                void* p_k = alloc_kv(pool_k_b);
                void* p_v = keqv_ ? nullptr : alloc_kv(pool_v_b);
                global_pool_kv_[g] = {p_k, p_v};
            }
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                for (uint32_t l = 0; l < kLayers; ++l) {
                    if (is_global_layer(l)) {
                        kv_[s][l] = global_pool_kv_[global_layer_index(l)];
                    }
                }
            }
            const uint64_t pt_bytes = times64(times64(uint64_t(options_.sessions), uint64_t(max_logical_pages_)), sizeof(int32_t));
            d_page_table_ = static_cast<int32_t*>(alloc_kv(pt_bytes));
            hip_check(hipMemsetAsync(d_page_table_, 0, pt_bytes, stream_));
            session_global_pages_.resize(options_.sessions);
            free_global_pages_.resize(global_pool_pages_);
            for (uint32_t i = 0; i < global_pool_pages_; ++i) {
                free_global_pages_[i] = int32_t(global_pool_pages_ - 1u - i);
            }
        } else {
            const uint64_t lin_k_b = times64(uint64_t(options_.context), g_k_tok_b);
            const uint64_t lin_v_b = times64(uint64_t(options_.context), g_v_tok_b);
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                for (uint32_t l = 0; l < kLayers; ++l) {
                    if (is_global_layer(l)) {
                        void* p_k = alloc_kv(lin_k_b);
                        void* p_v = keqv_ ? nullptr : alloc_kv(lin_v_b);
                        kv_[s][l] = {p_k, p_v};
                    }
                }
            }
        }

        // 3. Allocate decode + verify workspace (sized for B <= 16).
        dec_layout_ = make_decode_layout_31b(options_);
        decode_work_ = DevBuffer(dec_layout_.total_bytes);
        auto* d_base = static_cast<unsigned char*>(decode_work_.p);
        auto df = [&](uint64_t off) { return reinterpret_cast<float*>(d_base + off); };
        d_x_ = df(dec_layout_.x);
        d_norm_ = df(dec_layout_.norm);
        d_norm_fp16_ = reinterpret_cast<_Float16*>(d_base + dec_layout_.norm_fp16);
        d_q_ = df(dec_layout_.q);
        d_k_ = df(dec_layout_.k);
        d_v_ = df(dec_layout_.v);
        d_att_ = df(dec_layout_.att);
        d_tmp_ = df(dec_layout_.tmp);
        d_ffn_gate_ = df(dec_layout_.ffn_gate);
        d_logit_ = df(dec_layout_.logit);
        d_pending_h_ = df(dec_layout_.pending_h);
        d_tokens_ = reinterpret_cast<uint32_t*>(d_base + dec_layout_.tokens);
        d_positions_ = reinterpret_cast<uint32_t*>(d_base + dec_layout_.positions);
        d_next_ = reinterpret_cast<int32_t*>(d_base + dec_layout_.next);
        d_tree_mask_ = reinterpret_cast<uint16_t*>(d_base + dec_layout_.tree_mask);
        d_tree_kv_base_ = reinterpret_cast<uint32_t*>(d_base + dec_layout_.tree_kv_base);
        d_kv_ptrs_ = reinterpret_cast<void**>(d_base + dec_layout_.kv_ptrs);
        d_attn_ws_ = d_base + dec_layout_.attn_ws;
        d_attn_ws_bytes_ = size_t(dec_layout_.attn_ws_bytes);

        // Upload per-session KV buffer pointer tables once for O(1) tree KV compaction.
        {
            std::vector<void*> host_kv_ptrs(size_t(options_.sessions) * (2 * kLayers), nullptr);
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                void** sp = host_kv_ptrs.data() + size_t(s) * (2 * kLayers);
                void** loc_k = sp;
                void** loc_v = sp + kLocalLayers;
                void** glob_k = sp + 2 * kLocalLayers;
                void** glob_v = sp + 2 * kLocalLayers + kGlobalLayers;
                uint32_t li = 0, gi = 0;
                for (uint32_t l = 0; l < kLayers; ++l) {
                    if (!is_global_layer(l)) {
                        loc_k[li] = kv_[s][l].first;
                        loc_v[li] = kv_[s][l].second;
                        ++li;
                    } else {
                        glob_k[gi] = kv_[s][l].first;
                        glob_v[gi] = kv_[s][l].second;
                        ++gi;
                    }
                }
            }
            hip_check(hipMemcpy(d_kv_ptrs_, host_kv_ptrs.data(),
                                host_kv_ptrs.size() * sizeof(void*),
                                hipMemcpyHostToDevice));
        }

        // 4. Allocate sampling/penalty device state.
        const SamplingDeviceLayout31B sl{};
        sample_state_buf_ = DevBuffer(sl.bytes());
        auto* sb = static_cast<unsigned char*>(sample_state_buf_.p);
        uint64_t so = 0;
        device_sample_cfgs_ = reinterpret_cast<gpu::SampleConfig*>(sb + so); so += sl.configs;
        device_pen_ids_ = reinterpret_cast<uint32_t*>(sb + so); so += sl.token_array;
        device_pen_counts_ = reinterpret_cast<uint32_t*>(sb + so); so += sl.token_array;
        device_pen_lens_ = reinterpret_cast<uint32_t*>(sb + so); so += sl.lengths;
        device_pen_rp_ = reinterpret_cast<float*>(sb + so); so += sl.penalty;
        device_pen_pp_ = reinterpret_cast<float*>(sb + so); so += sl.penalty;
        device_pen_fp_ = reinterpret_cast<float*>(sb + so);

        // 4b. Allocate pinned host staging slab for zero-stall H2D/D2H transfers.
        {
            uint64_t hoff = 0;
            auto htake = [&](uint64_t bytes) {
                const uint64_t p = hoff;
                hoff = plus64(hoff, aligned256(bytes));
                return p;
            };
            const uint64_t o_tok = htake(uint64_t(kMaxBatch) * sizeof(uint32_t));
            const uint64_t o_pos = htake(uint64_t(kMaxBatch) * sizeof(uint32_t));
            const uint64_t o_chosen = htake(uint64_t(kMaxBatch) * sizeof(int32_t));
            const uint64_t o_tmask = htake(uint64_t(kMaxBatch) * sizeof(uint16_t));
            const uint64_t o_tkvb = htake(sizeof(uint32_t));
            const uint64_t o_status = htake(sizeof(uint32_t));
            const uint64_t o_pf_pos = htake(sizeof(uint32_t));
            const uint64_t o_scfg = htake(uint64_t(kMaxSessions) * sizeof(gpu::SampleConfig));
            const uint64_t o_pids = htake(uint64_t(kMaxSessions) * kMaxPenaltyTokens * sizeof(uint32_t));
            const uint64_t o_pcnt = htake(uint64_t(kMaxSessions) * kMaxPenaltyTokens * sizeof(uint32_t));
            const uint64_t o_plen = htake(uint64_t(kMaxSessions) * sizeof(uint32_t));
            const uint64_t o_prp = htake(uint64_t(kMaxSessions) * sizeof(float));
            const uint64_t o_ppp = htake(uint64_t(kMaxSessions) * sizeof(float));
            const uint64_t o_pfp = htake(uint64_t(kMaxSessions) * sizeof(float));
            pinned_host_work_ = PinnedBuffer(hoff);
            auto* hb = static_cast<unsigned char*>(pinned_host_work_.p);
            std::memset(hb, 0, size_t(hoff));
            h_tokens_ = reinterpret_cast<uint32_t*>(hb + o_tok);
            h_positions_ = reinterpret_cast<uint32_t*>(hb + o_pos);
            h_chosen_ = reinterpret_cast<int32_t*>(hb + o_chosen);
            h_tree_mask_ = reinterpret_cast<uint16_t*>(hb + o_tmask);
            h_tree_kv_base_ = reinterpret_cast<uint32_t*>(hb + o_tkvb);
            h_status_ = reinterpret_cast<uint32_t*>(hb + o_status);
            h_prefill_last_pos_ = reinterpret_cast<uint32_t*>(hb + o_pf_pos);
            h_sample_cfgs_ = reinterpret_cast<gpu::SampleConfig*>(hb + o_scfg);
            h_pen_ids_ = reinterpret_cast<uint32_t*>(hb + o_pids);
            h_pen_counts_ = reinterpret_cast<uint32_t*>(hb + o_pcnt);
            h_pen_lens_ = reinterpret_cast<uint32_t*>(hb + o_plen);
            h_pen_rp_ = reinterpret_cast<float*>(hb + o_prp);
            h_pen_pp_ = reinterpret_cast<float*>(hb + o_ppp);
            h_pen_fp_ = reinterpret_cast<float*>(hb + o_pfp);
        }

        // 5. Allocate chunked prefill lane + Q4Blas31B + BlasLocalAttn31B + BlasGlobalAttn31B.
        has_wmma_arch_ = gpu::m31b::is_gfx11_device() || gpu::m31b::is_gfx12_device();
        prefill_fast_fp16_ = (options_.prefill_passes == 1) ||
                             env_flag_31b("G4_31B_SKIP_LO", false) ||
                             (env_int_31b("G4_FAST_WMMA_SKIP_LO",
                                          env_flag_31b("G4_ULTRA_FAST", false) ? 3 : 0, 0, 3) > 0);
        use_prefill_wmma_ = has_wmma_arch_ && env_flag_31b("G4_31B_PREFILL_WMMA", true);
        use_verify_wmma_ = has_wmma_arch_ && env_flag_31b("G4_31B_VERIFY_WMMA", true);
        verify_fast_fp16_ = env_flag_31b("G4_31B_VERIFY_FAST", false);
        verify_att_o_fp16_ = env_flag_31b("G4_31B_ATT_O_FP16", true);

        pf_layout_ = make_prefill_layout_31b(options_);
        if (pf_layout_.row_capacity > 0) {
            prefill_work_ = DevBuffer(pf_layout_.total_bytes);
            auto* pb = static_cast<unsigned char*>(prefill_work_.p);
            auto pf = [&](uint64_t off) { return reinterpret_cast<float*>(pb + off); };
            pf_x_ = pf(pf_layout_.x);
            pf_norm_ = pf(pf_layout_.norm);
            pf_tokens_ = reinterpret_cast<uint32_t*>(pb + pf_layout_.tokens);
            pf_status_ = reinterpret_cast<uint32_t*>(pb + pf_layout_.status);
            pf_q_ = pf(pf_layout_.q);
            pf_k_ = pf(pf_layout_.k);
            pf_v_ = pf(pf_layout_.v);
            pf_att_ = pf(pf_layout_.att);
            pf_stage_k_ = pb + pf_layout_.stage_k;
            pf_stage_v_ = pb + pf_layout_.stage_v;
            pf_tmp_ = pf(pf_layout_.tmp);
            pf_gate_ = pf(pf_layout_.gate);
            pf_up_alias_ = pf_layout_.up_alias_rows > 0 ? pf(pf_layout_.up_alias) : nullptr;
            pf_up_alias_rows_ = pf_layout_.up_alias_rows;
            void* shared_ws = pb + pf_layout_.shared_ws;
            const size_t shared_ws_b = size_t(pf_layout_.shared_ws_bytes);

            blas_ = std::make_unique<gpu::Q4Blas31B>(shared_ws, gpu::Q4Blas31B::workspace_bytes,
                                                     nullptr, false);
            blas_->set_fast_mode(prefill_fast_fp16_);
            blas_local_attn_ = std::make_unique<gpu::BlasLocalAttn31B>(
                int(pf_layout_.attn_max_queries), 1024, shared_ws, shared_ws_b, blas_->lt_handle());
            blas_global_attn_ = std::make_unique<gpu::BlasGlobalAttn31B>(
                int(pf_layout_.attn_max_queries), 1024, shared_ws, shared_ws_b, blas_->lt_handle());
        }

        // 6. Preallocate multimodal atomic staging arena when vision_max_tokens exceeds direct tile.
        if (const uint32_t mm_need = mm_staging_needed_tokens_31b(options_); mm_need > 0) {
            alloc_mm_staging(mm_need);
        }

        hip_check(hipStreamSynchronize(stream_));
    }

    ~Gemma4_31B_Engine() override {
        if (stream_) (void)hipStreamSynchronize(stream_);
        mtp_.reset();
        for (auto& [k, g] : decode_graphs_) {
            (void)k;
            if (g) (void)hipGraphExecDestroy(g);
        }
        decode_graphs_.clear();
        for (auto& [k, g] : verify_graphs_) {
            (void)k;
            if (g) (void)hipGraphExecDestroy(g);
        }
        verify_graphs_.clear();
        blas_global_attn_.reset();
        blas_local_attn_.reset();
        blas_.reset();
        mm_seq_local_attn_.reset();
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    // ========================================================================
    // IModelEngine interface
    // ========================================================================

    const ModelInspection& inspection() const override { return plan_; }
    bool healthy() const noexcept override { return !corrupted_.load(std::memory_order_acquire); }

    Model::PagedKvStats paged_kv_stats() const override {
        Model::PagedKvStats st{};
        st.enabled = use_paged_kv_;
        st.page_tokens = kKvPageTokens;
        st.total_pages = global_pool_pages_;
        st.free_pages = uint32_t(free_global_pages_.size());
        st.session_pages.resize(options_.sessions, 0);
        if (st.enabled) {
            for (uint32_t s = 0; s < options_.sessions; ++s) {
                st.session_pages[s] = uint32_t(session_global_pages_[s].size());
            }
        }
        return st;
    }

    void set_sampling(const SamplingOptions& s) override {
        validate_sampling_options_31b(s);
        for (uint32_t sid = 0; sid < options_.sessions; ++sid) flush_mtp_lookahead(sid);
        options_.sampling = s;
        for (auto& ss : session_sampling_) ss = s;
    }

    void set_session_sampling(uint32_t session, const SamplingOptions& s) override {
        if (session >= session_sampling_.size()) throw std::out_of_range("session ID");
        validate_sampling_options_31b(s);
        flush_mtp_lookahead(session);
        session_sampling_[session] = s;
    }

    SamplingOptions session_sampling(uint32_t session) const override {
        return session_sampling_.at(session);
    }

    void reset(uint32_t session) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) {
            hip_check(hipStreamSynchronize(stream_));
        }
        mtp_queue_[session].clear();
        release_global_pages(session);
        session_recent_tokens_[session].clear();
        session_image_spans_[session].clear();
        local_ring_valid_from_[session] = 0;
        positions_[session] = 0;
        failed_sessions_[session] = false;
        pending_h_valid_[session] = false;
        valid_logits_ = false;
        batch_rows_ = 0;
        if (mtp_) mtp_->on_session_reset(session);
    }

    uint32_t local_cache_capacity() const override { return local_cap_; }
    uint32_t multimodal_staging_capacity() const noexcept override { return mm_staging_tokens_; }
    uint32_t hidden_dim() const noexcept override { return kH; }
    hipStream_t execution_stream() const noexcept override { return stream_; }

    bool can_truncate(uint32_t session, uint32_t new_position) const override {
        if (corrupted_.load(std::memory_order_acquire) ||
            session >= positions_.size() || failed_sessions_[session]) {
            return false;
        }
        const uint32_t cur = position(session);
        if (new_position > cur) return false;
        if (new_position == 0) return true;
        if (!Model::is_valid_image_boundary(new_position, session_image_spans_[session])) return false;
        return local_ring_valid_from_[session] <= local_attention_begin_31b(new_position);
    }

    void truncate(uint32_t session, uint32_t new_position,
                  std::span<const uint32_t> retained_prefix_tail) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (new_position == 0) {
            reset(session);
            return;
        }
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before truncate");
        flush_mtp_lookahead(session);
        if (!can_truncate(session, new_position)) {
            throw std::invalid_argument(
                "cannot truncate session past intact local sliding-window ring or inside image span");
        }
        const uint32_t cur = positions_[session];
        if (use_paged_kv_) {
            const uint32_t need = kv_pages_for_tokens(new_position);
            auto& sp = session_global_pages_[session];
            while (sp.size() > need) {
                free_global_pages_.push_back(sp.back());
                sp.pop_back();
            }
        }
        auto& spans = session_image_spans_[session];
        while (!spans.empty() && spans.back().first >= new_position) spans.pop_back();
        auto& rec = session_recent_tokens_[session];
        if (!retained_prefix_tail.empty()) {
            constexpr size_t kKeepMax = 2048;
            const size_t keep = std::min<size_t>(retained_prefix_tail.size(), kKeepMax);
            rec.assign(retained_prefix_tail.end() - keep, retained_prefix_tail.end());
        } else if (cur > new_position) {
            const size_t delta = cur - new_position;
            if (delta >= rec.size()) rec.clear();
            else rec.resize(rec.size() - delta);
        }
        positions_[session] = new_position;
        pending_h_valid_[session] = false;
        valid_logits_ = false;
        batch_rows_ = 0;
        if (mtp_) mtp_->on_session_reset(session);
    }

    uint32_t position(uint32_t session) const override {
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (mtp_queue_[session].active) return mtp_queue_[session].logical_pos;
        return positions_[session];
    }

    bool is_stop(uint32_t token) const noexcept override {
        return std::find(stop_ids_.begin(), stop_ids_.end(), token) != stop_ids_.end();
    }

    uint32_t step(uint32_t session, uint32_t token) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");

        // Serve buffered verified tokens from an active MTP speculative round in O(1).
        if (mtp_queue_[session].active) {
            auto& q = mtp_queue_[session];
            if (token == q.expected_input && q.cursor < q.tokens.size()) {
                const uint32_t out = q.tokens[q.cursor++];
                q.logical_pos += 1u;
                if (q.cursor >= q.tokens.size()) {
                    q.clear();
                } else {
                    q.expected_input = out;
                }
                return out;
            }
            // Caller passed a divergent token: rewind unconsumed lookahead cleanly in O(1).
            flush_mtp_lookahead(session);
        }

        if (mtp_ && options_.dump_dir.empty()) {
            const uint32_t pos0 = positions_[session];
            validate_request(options_.context - pos0, std::span<const uint32_t>(&token, 1), 0);
            const uint32_t remaining = options_.context - pos0;
            if (remaining >= 2u && pending_h_valid_[session]) {
                auto emitted = mtp_->speculative_step(session, token, remaining);
                if (emitted.empty()) {
                    throw std::runtime_error("MTP speculative_step returned empty token list");
                }
                const uint32_t first = emitted[0];
                if (emitted.size() > 1u) {
                    auto& q = mtp_queue_[session];
                    q.active = true;
                    q.expected_input = first;
                    q.logical_pos = pos0 + 1u;
                    q.cursor = 0;
                    q.tokens.assign(emitted.begin() + 1, emitted.end());
                }
                return first;
            }
        }
        return step_target_single(session, token);
    }

    std::vector<uint32_t> step_burst(uint32_t session, uint32_t token, uint32_t max_remaining) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        if (max_remaining == 0) return {};

        if (mtp_queue_[session].active) {
            auto& q = mtp_queue_[session];
            if (token == q.expected_input && q.cursor < q.tokens.size()) {
                std::vector<uint32_t> out;
                const size_t avail = q.tokens.size() - q.cursor;
                const size_t take = std::min<size_t>(avail, size_t(max_remaining));
                out.reserve(take);
                for (size_t i = 0; i < take; ++i) {
                    const uint32_t t = q.tokens[q.cursor++];
                    q.logical_pos += 1u;
                    out.push_back(t);
                    if (is_stop(t)) break;
                }
                if (q.cursor >= q.tokens.size()) {
                    q.clear();
                } else {
                    q.expected_input = out.back();
                }
                return out;
            }
            flush_mtp_lookahead(session);
        }

        if (mtp_ && options_.dump_dir.empty()) {
            const uint32_t pos0 = positions_[session];
            validate_request(options_.context - pos0, std::span<const uint32_t>(&token, 1), 0);
            const uint32_t rem = std::min<uint32_t>(options_.context - pos0, max_remaining);
            if (rem >= 2u && pending_h_valid_[session]) {
                auto emitted = mtp_->speculative_step(session, token, rem);
                if (emitted.empty()) {
                    throw std::runtime_error("MTP speculative_step returned empty token list");
                }
                return emitted;
            }
        }
        return {step_target_single(session, token)};
    }

    std::vector<uint32_t> step_batch(std::span<const DecodeInput> inputs) override {
        require_healthy();
        if (inputs.empty() || inputs.size() > options_.sessions) {
            throw std::invalid_argument("batch size must be 1..configured sessions");
        }
        // Single-session decode automatically leverages attached MTP assistant.
        if (inputs.size() == 1 && mtp_ && options_.dump_dir.empty()) {
            return {step(inputs[0].session, inputs[0].token)};
        }
        for (const auto& in : inputs) {
            if (in.session < options_.sessions) flush_mtp_lookahead(in.session);
        }
        return run_target_step_batch(inputs);
    }

    std::vector<uint32_t> decode_fixed(uint32_t session, uint32_t token, uint32_t steps) override {
        require_healthy();
        if (!options_.decode_graph || options_.sessions != 1 || session != 0 ||
            options_.diagnostic_name.empty() || steps == 0) {
            throw std::invalid_argument("fixed GPU decode requires a named single-session graph diagnostic");
        }
        flush_mtp_lookahead(session);
        if (failed_sessions_[session]) throw std::logic_error("reset failed session before decode");
        if (token >= kVocab || steps > options_.context - positions_[session]) {
            throw std::invalid_argument("fixed decode exceeds capacity");
        }
        const uint32_t start = positions_[session];
        const std::pair<uint32_t, uint32_t> page_req{session, start + steps};
        ensure_global_pages_batch(std::span(&page_req, 1));
        DevBuffer outputs(size_t(steps) * sizeof(uint32_t));
        std::vector<uint32_t> result(steps);
        const uint32_t one_session = session;
        (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session, 1));
        h_tokens_[0] = token;
        h_positions_[0] = start;
        hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
        hip_check(hipMemcpyAsync(d_positions_, h_positions_, sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
        valid_logits_ = false;
        batch_rows_ = 0;
        pending_h_valid_[session] = false;
        try {
            for (uint32_t i = 0; i < steps; ++i) {
                const DecodeInput input{session, token};
                positions_[session] = start + i;
                run_decode_graph_or_eager(std::span(&input, 1));
                gpu::advance_decode(d_next_, d_tokens_, d_positions_,
                                    static_cast<uint32_t*>(outputs.p), i, stream_);
            }
            hip_check(hipMemcpyAsync(result.data(), outputs.p, size_t(steps) * sizeof(uint32_t),
                                     hipMemcpyDeviceToHost, stream_));
            hip_check(hipStreamSynchronize(stream_));
            for (uint32_t val : result) {
                if (val >= kVocab) throw std::runtime_error("nonfinite fixed decode output");
            }
            const uint32_t np = start + steps;
            positions_[session] = np;
            advance_local_ring_watermark(session, np);
            save_pending_hidden_from_row(session, d_norm_);
            valid_logits_ = true;
            batch_rows_ = 1;
            return result;
        } catch (...) {
            positions_[session] = start;
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    std::vector<float> batch_logits() const override {
        if (!batch_rows_) throw std::logic_error("no completed batch logits");
        std::vector<float> result(size_t(batch_rows_) * kVocab);
        hip_check(hipMemcpy(result.data(), d_logit_, result.size() * sizeof(float), hipMemcpyDeviceToHost));
        return result;
    }

    uint32_t prefill(uint32_t session, std::span<const uint32_t> tokens,
                     std::span<float> raw_logits = {}) override {
        return append_text(session, tokens, true, raw_logits);
    }

    uint32_t prefill_with_logits(uint32_t session, std::span<const uint32_t> tokens,
                                 const PrefillLogitSink& sink) override {
        if (!sink || options_.prefill_backend != PrefillBackend::wmma || !use_prefill_wmma_ ||
            tokens.size() > pf_layout_.row_capacity || !options_.dump_dir.empty() || mtp_) {
            throw std::invalid_argument("all-token logits require a sink and one WMMA text chunk without layer dumps or MTP");
        }
        return append_text(session, tokens, true, {}, sink);
    }

    uint32_t prefill_multimodal(uint32_t session,
                                std::span<const uint32_t> tokens,
                                std::span<const ImageEmbeddingSpan> image_spans,
                                std::span<float> raw_logits = {}) override {
        require_healthy();
        if (image_spans.empty()) return prefill(session, tokens, raw_logits);
        if (!raw_logits.empty() && raw_logits.size() != kVocab) {
            throw std::invalid_argument("prefill logits must match vocabulary size");
        }
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        flush_mtp_lookahead(session);
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        const uint32_t start = positions_[session];
        validate_request(options_.context - start, tokens, 0);
        if (!options_.vision_max_tokens) {
            throw std::invalid_argument("image embedding spans require vision_max_tokens > 0");
        }
        uint32_t prev_end = 0;
        for (const auto& sp : image_spans) {
            if (sp.token_count == 0) throw std::invalid_argument("image embedding span must have token_count > 0");
            if (sp.token_count > options_.vision_max_tokens) {
                throw std::invalid_argument("image embedding span exceeds vision_max_tokens");
            }
            if (sp.embedding_dim != kH) {
                throw std::invalid_argument("image embedding_dim mismatch: got " +
                                            std::to_string(sp.embedding_dim) + ", expected " +
                                            std::to_string(kH));
            }
            if (sp.token_offset < prev_end || sp.token_offset > tokens.size() ||
                sp.token_count > tokens.size() - sp.token_offset) {
                throw std::invalid_argument(
                    "image embedding spans must be sorted, non-overlapping, and within tokens");
            }
            if ((sp.host_embeddings == nullptr) == (sp.device_embeddings == nullptr)) {
                throw std::invalid_argument(
                    "image embedding span must provide exactly one of host_embeddings or device_embeddings");
            }
            if (sp.host_embeddings) {
                const size_t elems = size_t(sp.token_count) * kH;
                for (size_t k = 0; k < elems; ++k) {
                    if (!std::isfinite(sp.host_embeddings[k])) {
                        throw std::invalid_argument("nonfinite image embedding value");
                    }
                }
            }
            prev_end = sp.token_offset + sp.token_count;
        }
        const std::pair<uint32_t, uint32_t> page_req{session, start + uint32_t(tokens.size())};
        ensure_global_pages_batch(std::span(&page_req, 1));

        valid_logits_ = false;
        batch_rows_ = 0;
        pending_h_valid_[session] = false;
        record_recent_tokens(session, tokens);

        std::vector<uint32_t> host_starts(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) host_starts[i] = start + uint32_t(i);

        const bool chunked = (pf_layout_.row_capacity > 0);
        const uint32_t tile_limit = chunked ? pf_layout_.row_capacity : 1u;

        try {
            const uint32_t one_session = session;
            (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session, 1));
            if (chunked && pf_status_) hip_check(hipMemsetAsync(pf_status_, 0, sizeof(uint32_t), stream_));

            auto run_text_seg = [&](size_t seg_begin, size_t seg_end, bool is_final_seg) {
                if (seg_begin >= seg_end) return;
                const auto seg = tokens.subspan(seg_begin, seg_end - seg_begin);
                run_text_tokens_internal(session, start + uint32_t(seg_begin), seg,
                                         host_starts.data() + seg_begin, is_final_seg,
                                         is_final_seg ? raw_logits : std::span<float>{});
            };

            if (!chunked) {
                size_t cursor = 0;
                for (const auto& sp : image_spans) {
                    run_text_seg(cursor, sp.token_offset, false);
                    const uint32_t L = sp.token_count;
                    const bool is_final = (size_t(sp.token_offset) + L == tokens.size());
                    run_atomic_multimodal_span(session, start + sp.token_offset,
                                               tokens.subspan(sp.token_offset, L),
                                               host_starts.data() + sp.token_offset,
                                               std::span<const ImageEmbeddingSpan>(&sp, 1),
                                               sp.token_offset, is_final,
                                               is_final ? raw_logits : std::span<float>{});
                    cursor = size_t(sp.token_offset) + L;
                }
                run_text_seg(cursor, tokens.size(), true);
            } else {
                size_t cursor = 0;
                size_t idx = 0;
                while (cursor < tokens.size()) {
                    const size_t text_end = (idx < image_spans.size())
                        ? size_t(image_spans[idx].token_offset) : tokens.size();
                    if (text_end - cursor >= tile_limit) {
                        const size_t full_len = ((text_end - cursor) / tile_limit) * tile_limit;
                        const bool is_final = (cursor + full_len == tokens.size());
                        run_text_seg(cursor, cursor + full_len, is_final);
                        cursor += full_len;
                        continue;
                    }
                    if (idx >= image_spans.size()) {
                        run_text_seg(cursor, tokens.size(), true);
                        cursor = tokens.size();
                        break;
                    }
                    const auto& sp = image_spans[idx];
                    const size_t sp_off = size_t(sp.token_offset);
                    const size_t sp_end = sp_off + size_t(sp.token_count);
                    if (sp.token_count <= tile_limit) {
                        if (sp_end - cursor > tile_limit) {
                            run_text_seg(cursor, sp_off, false);
                            cursor = sp_off;
                        }
                        size_t chunk_end = std::min<size_t>(tokens.size(), cursor + tile_limit);
                        size_t j = idx;
                        while (j < image_spans.size()) {
                            const size_t j_off = size_t(image_spans[j].token_offset);
                            const size_t j_end = j_off + size_t(image_spans[j].token_count);
                            if (j_off >= chunk_end) break;
                            if (image_spans[j].token_count > tile_limit || j_end > chunk_end ||
                                (j - idx) >= size_t(gpu::kMaxBidirSpans)) {
                                chunk_end = j_off;
                                break;
                            }
                            ++j;
                        }
                        const size_t count = chunk_end - cursor;
                        const bool want_logits = (chunk_end == tokens.size());
                        run_chunked_prefill_tile(session, start + uint32_t(cursor),
                                                 tokens.subspan(cursor, count),
                                                 image_spans.subspan(idx, j - idx),
                                                 uint32_t(cursor), want_logits,
                                                 want_logits ? raw_logits : std::span<float>{});
                        cursor = chunk_end;
                        idx = j;
                    } else {
                        const size_t max_stage = std::max<size_t>(mm_staging_tokens_, size_t(sp.token_count));
                        if (sp_end - cursor > max_stage) {
                            run_text_seg(cursor, sp_off, false);
                            cursor = sp_off;
                        }
                        const size_t next_off = (idx + 1 < image_spans.size())
                            ? size_t(image_spans[idx + 1].token_offset) : tokens.size();
                        const size_t span_end = std::min<size_t>(next_off, cursor + max_stage);
                        const bool is_final = (span_end == tokens.size());
                        run_atomic_multimodal_span(session, start + uint32_t(cursor),
                                                   tokens.subspan(cursor, span_end - cursor),
                                                   host_starts.data() + cursor,
                                                   image_spans.subspan(idx, 1),
                                                   uint32_t(cursor), is_final,
                                                   is_final ? raw_logits : std::span<float>{});
                        cursor = span_end;
                        ++idx;
                    }
                }
            }

            *h_chosen_ = -1;
            *h_status_ = 0u;
            hip_check(hipMemcpyAsync(h_chosen_, d_next_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            if (pf_status_) {
                hip_check(hipMemcpyAsync(h_status_, pf_status_, sizeof(uint32_t), hipMemcpyDeviceToHost, stream_));
            }
            hip_check(hipStreamSynchronize(stream_));
            check_prefill_status_host(*h_status_);
            const int32_t chosen = *h_chosen_;
            if (chosen < 0 || chosen >= int32_t(kVocab)) throw std::runtime_error("nonfinite model logits");
            const uint32_t np = start + uint32_t(tokens.size());
            positions_[session] = np;
            advance_local_ring_watermark(session, np);
            auto& rec_spans = session_image_spans_[session];
            for (const auto& sp : image_spans) {
                rec_spans.emplace_back(start + sp.token_offset, start + sp.token_offset + sp.token_count);
            }
            valid_logits_ = true;
            batch_rows_ = 1;
            return uint32_t(chosen);
        } catch (...) {
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    uint32_t sample_prefill_logits(uint32_t session, std::span<const float> raw_logits) override {
        require_healthy();
        flush_mtp_lookahead(session);
        const uint32_t pos = positions_.at(session);
        if (!pos || failed_sessions_[session]) throw std::logic_error("no committed prompt for sampling");
        if (raw_logits.size() != kVocab) throw std::invalid_argument("prefill logits must match vocabulary size");
        valid_logits_ = false;
        batch_rows_ = 0;
        try {
            (void)prepare_sampling_rows(std::span(&session, 1));
            hip_check(hipMemcpyAsync(d_logit_, raw_logits.data(), raw_logits.size_bytes(),
                                     hipMemcpyHostToDevice, stream_));
            select_logits(1, nullptr, pos - 1u);
            *h_chosen_ = -1;
            hip_check(hipMemcpyAsync(h_chosen_, d_next_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            hip_check(hipStreamSynchronize(stream_));
            const int32_t chosen = *h_chosen_;
            if (chosen < 0 || chosen >= int32_t(kVocab)) throw std::runtime_error("nonfinite model logits");
            return uint32_t(chosen);
        } catch (...) {
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    GenerationResult generate(uint32_t session, std::span<const uint32_t> prompt,
                              uint32_t max_output) override {
        validate_request(options_.context, prompt, max_output);
        reset(session);
        GenerationResult result;
        if (!max_output) return result;
        result.tokens.reserve(max_output);
        const auto start = std::chrono::steady_clock::now();
        uint32_t token = prefill(session, prompt);
        const auto prefilled = std::chrono::steady_clock::now();
        result.prefill_seconds = std::chrono::duration<double>(prefilled - start).count();

        result.tokens.push_back(token);
        if (is_stop(token)) {
            result.stopped_eos = true;
            result.decode_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - prefilled).count();
            return result;
        }

        if (mtp_ && options_.dump_dir.empty()) {
            while (result.tokens.size() < max_output) {
                const uint32_t rem = max_output - uint32_t(result.tokens.size());
                if (rem < 2u || !pending_h_valid_[session]) {
                    token = step_target_single(session, token);
                    result.tokens.push_back(token);
                    if (is_stop(token)) {
                        result.stopped_eos = true;
                        break;
                    }
                    continue;
                }
                auto emitted = mtp_->speculative_step(session, token, rem);
                if (emitted.empty()) throw std::runtime_error("MTP speculative_step returned empty tokens");
                for (uint32_t tok : emitted) {
                    result.tokens.push_back(tok);
                    token = tok;
                    if (is_stop(tok)) {
                        result.stopped_eos = true;
                        break;
                    }
                    if (result.tokens.size() >= max_output) break;
                }
                if (result.stopped_eos) break;
            }
        } else {
            while (result.tokens.size() < max_output) {
                token = step_target_single(session, token);
                result.tokens.push_back(token);
                if (is_stop(token)) {
                    result.stopped_eos = true;
                    break;
                }
            }
        }
        result.decode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - prefilled).count();
        return result;
    }

    std::vector<GenerationResult> generate_batch(std::span<const GenerationRequest> requests) override {
        if (requests.empty() || requests.size() > options_.sessions) {
            throw std::invalid_argument("generation batch exceeds configured sessions");
        }
        std::array<bool, kMaxSessions> seen{};
        std::array<size_t, kMaxSessions> result_index{};
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& req = requests[i];
            if (req.session >= options_.sessions || seen[req.session]) {
                throw std::invalid_argument("invalid or duplicate generation session");
            }
            seen[req.session] = true;
            result_index[req.session] = i;
            validate_request(options_.context, req.prompt, req.max_output);
        }
        if (requests.size() == 1) {
            const auto& r = requests.front();
            return {generate(r.session, r.prompt, r.max_output)};
        }
        using Clock = std::chrono::steady_clock;
        std::vector<GenerationResult> results(requests.size());
        std::vector<DecodeInput> active;
        active.reserve(requests.size());
        for (size_t i = 0; i < requests.size(); ++i) reset(requests[i].session);
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& r = requests[i];
            auto& res = results[i];
            if (!r.max_output) continue;
            res.tokens.reserve(r.max_output);
            const auto t0 = Clock::now();
            const uint32_t tok = prefill(r.session, r.prompt);
            res.prefill_seconds = std::chrono::duration<double>(Clock::now() - t0).count();
            res.tokens.push_back(tok);
            res.stopped_eos = is_stop(tok);
            if (!res.stopped_eos && r.max_output > 1) active.push_back({r.session, tok});
        }
        const auto t_dec = Clock::now();
        while (!active.empty()) {
            const auto tokens = step_batch(active);
            const double elapsed = std::chrono::duration<double>(Clock::now() - t_dec).count();
            size_t live = 0;
            for (size_t row = 0; row < active.size(); ++row) {
                const uint32_t session = active[row].session;
                const size_t i = result_index[session];
                auto& res = results[i];
                res.tokens.push_back(tokens[row]);
                res.stopped_eos = is_stop(tokens[row]);
                res.decode_seconds = elapsed;
                if (!res.stopped_eos && res.tokens.size() < requests[i].max_output) {
                    active[live++] = {session, tokens[row]};
                }
            }
            active.resize(live);
        }
        return results;
    }

    std::vector<float> logits() const override {
        if (!valid_logits_) throw std::logic_error("no completed step logits");
        std::vector<float> v(kVocab);
        hip_check(hipMemcpy(v.data(), d_logit_, kVocab * sizeof(float), hipMemcpyDeviceToHost));
        return v;
    }

    std::vector<float> forward_logits(uint32_t session, uint32_t token) override {
        flush_mtp_lookahead(session);
        (void)step_target_single(session, token);
        return logits();
    }

    std::vector<float> final_hidden() const override {
        if (!valid_logits_) throw std::logic_error("no completed step hidden state");
        std::vector<float> v(kH);
        hip_check(hipMemcpy(v.data(), d_norm_, kH * sizeof(float), hipMemcpyDeviceToHost));
        return v;
    }

    void attach_mtp(const GgufReader& mtp_gguf, const MtpOptions& opts = {}) override {
        require_healthy();
        validate_mtp_options_31b(opts);
        for (uint32_t s = 0; s < options_.sessions; ++s) flush_mtp_lookahead(s);
        hip_check(hipStreamSynchronize(stream_));
        mtp_ = make_mtp_assistant_31b(*this, mtp_gguf, opts);
        const auto st = mtp_->stats();
        plan_.mtp_weight_bytes = st.weight_bytes;
        plan_.mtp_scratch_bytes = st.scratch_bytes;
    }

    bool has_mtp() const noexcept override { return mtp_ != nullptr; }

    MtpStats mtp_stats() const override {
        if (!mtp_) return {};
        return mtp_->stats();
    }

    // ========================================================================
    // Gemma4_31B_MtpHost interface
    // ========================================================================

    uint32_t context_length() const noexcept override { return options_.context; }
    uint32_t sessions() const noexcept override { return options_.sessions; }

    std::span<const uint32_t> recent_tokens(uint32_t session) const override {
        if (session >= session_recent_tokens_.size()) throw std::out_of_range("session ID");
        return session_recent_tokens_[session];
    }

    void commit_recent_tokens(uint32_t session, std::span<const uint32_t> tokens) override {
        if (session >= session_recent_tokens_.size()) throw std::out_of_range("session ID");
        record_recent_tokens(session, tokens);
    }

    const void* target_token_embd_q4() const noexcept override { return embedding_; }
    const float* target_rope_freqs() const noexcept override { return rope_freqs_; }

    KvLayerView31B kv_layer_view_58(uint32_t session) const override {
        if (session >= kv_.size()) throw std::out_of_range("session ID");
        KvLayerView31B v{};
        v.is_global = false;
        v.ring = true;
        v.keqv = false;
        v.paged = false;
        v.kv_heads = int(kLocalKvh);
        v.head_dim = int(kLocalDim);
        v.window = kWindow;
        v.capacity = local_cap_;
        v.k_fmt = kv_k_fmt_;
        v.v_fmt = kv_v_fmt_;
        v.cache_k = kv_[session][58].first;
        v.cache_v = kv_[session][58].second;
        v.w_k_norm = nullptr;
        v.page_table = nullptr;
        v.page_table_stride = 0;
        v.session = session;
        v.rope_base = kRopeBaseLocal;
        return v;
    }

    KvLayerView31B kv_layer_view_59(uint32_t session) const override {
        if (session >= kv_.size()) throw std::out_of_range("session ID");
        KvLayerView31B v{};
        v.is_global = true;
        v.ring = false;
        v.keqv = keqv_;
        v.paged = use_paged_kv_;
        v.kv_heads = int(kGlobalKvh);
        v.head_dim = int(kGlobalDim);
        v.window = 0;
        v.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
        v.k_fmt = kv_k_fmt_;
        v.v_fmt = kv_v_fmt_;
        v.cache_k = kv_[session][59].first;
        v.cache_v = kv_[session][59].second;
        v.w_k_norm = layers_[59].attn_k_norm;
        v.page_table = use_paged_kv_ ? d_page_table_ : nullptr;
        v.page_table_stride = use_paged_kv_ ? max_logical_pages_ : 0u;
        v.session = session;
        v.rope_base = kRopeBaseGlobal;
        return v;
    }

    const float* pending_hidden_device(uint32_t session) const override {
        if (session >= pending_h_valid_.size()) throw std::out_of_range("session ID");
        if (!pending_h_valid_[session]) return nullptr;
        return d_pending_h_ + size_t(session) * kH;
    }

    void set_pending_hidden_device(uint32_t session, const float* d_h5376) override {
        if (session >= pending_h_valid_.size()) throw std::out_of_range("session ID");
        if (!d_h5376) {
            pending_h_valid_[session] = false;
            return;
        }
        save_pending_hidden_from_row(session, d_h5376);
    }

    void invalidate_pending_hidden(uint32_t session) noexcept override {
        if (session < pending_h_valid_.size()) pending_h_valid_[session] = false;
    }

    uint32_t step_target_single(uint32_t session, uint32_t token) override {
        const DecodeInput in{session, token};
        return run_target_step_batch(std::span<const DecodeInput>(&in, 1))[0];
    }

    VerifyResult31B step_verify(uint32_t session,
                                std::span<const uint32_t> tokens,
                                bool fused_greedy_argmax = false) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        if (tokens.empty() || tokens.size() > kMaxBatch) {
            throw std::invalid_argument("step_verify batch must be in 1..16");
        }
        const uint32_t pos0 = positions_[session];
        validate_request(options_.context - pos0, tokens, 0);
        const uint32_t B = uint32_t(tokens.size());
        const std::pair<uint32_t, uint32_t> page_req{session, pos0 + B};
        ensure_global_pages_batch(std::span(&page_req, 1));

        for (uint32_t i = 0; i < B; ++i) {
            h_tokens_[i] = tokens[i];
            h_positions_[i] = pos0 + i;
        }
        valid_logits_ = false;
        batch_rows_ = 0;
        const bool use_fused_argmax = fused_greedy_argmax && (B <= 4u || use_verify_wmma_);
        try {
            hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, B * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(d_positions_, h_positions_, B * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));

            launch_verify_graph_or_eager(session, B, pos0 + B, /*is_tree=*/false, use_fused_argmax,
                                         d_tokens_, d_positions_, nullptr, nullptr);

            // Advance KV position and physical local ring overwrite watermark (high-water mark).
            positions_[session] = pos0 + B;
            advance_local_ring_watermark(session, pos0 + B);

            VerifyResult31B out{};
            out.d_logits = use_fused_argmax ? nullptr : d_logit_;
            out.d_greedy_ids = use_fused_argmax ? d_next_ : nullptr;
            out.d_hidden = d_norm_;
            out.batch = B;
            out.start_pos = pos0;
            return out;
        } catch (...) {
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    VerifyResult31B step_verify_tree(uint32_t session,
                                     const TreeVerifyBatch31B& batch,
                                     bool fused_greedy_argmax = false) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        if (batch.count == 0 || batch.count > kMaxBatch) {
            throw std::invalid_argument("step_verify_tree count must be in 1..16");
        }
        const uint32_t pos0 = positions_[session];
        const uint32_t B = batch.count;
        if (B > options_.context - pos0) {
            throw std::invalid_argument("step_verify_tree exceeds context capacity");
        }
        if (batch.positions[0] != pos0 || (batch.attention_mask[0] & 1u) == 0u) {
            throw std::invalid_argument("step_verify_tree node 0 must be root at pos0 with bit 0 set");
        }
        uint32_t max_pos = pos0;
        for (uint32_t i = 0; i < B; ++i) {
            if (batch.tokens[i] >= kVocab) {
                throw std::invalid_argument("step_verify_tree token out of range");
            }
            if (batch.positions[i] < pos0 || batch.positions[i] >= options_.context) {
                throw std::invalid_argument("step_verify_tree position out of range");
            }
            if (batch.positions[i] > max_pos) max_pos = batch.positions[i];
            h_tokens_[i] = batch.tokens[i];
            h_positions_[i] = batch.positions[i];
            h_tree_mask_[i] = batch.attention_mask[i];
        }
        *h_tree_kv_base_ = pos0;
        const uint32_t needed_slots = std::max(pos0 + B, max_pos + 1u);
        const std::pair<uint32_t, uint32_t> page_req{session, needed_slots};
        ensure_global_pages_batch(std::span(&page_req, 1));

        valid_logits_ = false;
        batch_rows_ = 0;
        const bool use_fused_argmax = fused_greedy_argmax && (B <= 4u || use_verify_wmma_);
        try {
            hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, B * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(d_positions_, h_positions_, B * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(d_tree_mask_, h_tree_mask_, B * sizeof(uint16_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(d_tree_kv_base_, h_tree_kv_base_, sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));

            launch_verify_graph_or_eager(session, B, needed_slots, /*is_tree=*/true, use_fused_argmax,
                                         d_tokens_, d_positions_, d_tree_mask_, d_tree_kv_base_);

            positions_[session] = pos0 + B;
            advance_local_ring_watermark(session, pos0 + B);

            VerifyResult31B out{};
            out.d_logits = use_fused_argmax ? nullptr : d_logit_;
            out.d_greedy_ids = use_fused_argmax ? d_next_ : nullptr;
            out.d_hidden = d_norm_;
            out.batch = B;
            out.start_pos = pos0;
            return out;
        } catch (...) {
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    VerifyResult31B step_verify_tree_device(uint32_t session,
                                            const DeviceTreeVerify31B& batch,
                                            bool fused_greedy_argmax = false) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        if (batch.count == 0 || batch.count > kMaxBatch) {
            throw std::invalid_argument("step_verify_tree_device count must be in 1..16");
        }
        if (!batch.d_tokens || !batch.d_positions || !batch.d_tree_mask || !batch.d_tree_kv_base) {
            throw std::invalid_argument("step_verify_tree_device requires non-null device buffers");
        }
        const uint32_t pos0 = positions_[session];
        const uint32_t B = batch.count;
        const uint32_t needed_delta = std::max(B, batch.max_depth + 1u);
        if (needed_delta > options_.context - pos0) {
            throw std::invalid_argument("step_verify_tree_device exceeds context capacity");
        }
        const uint32_t needed_slots = pos0 + needed_delta;
        const std::pair<uint32_t, uint32_t> page_req{session, needed_slots};
        ensure_global_pages_batch(std::span(&page_req, 1));

        valid_logits_ = false;
        batch_rows_ = 0;
        const bool use_fused_argmax = fused_greedy_argmax && (B <= 4u || use_verify_wmma_);
        try {
            launch_verify_graph_or_eager(session, B, needed_slots, /*is_tree=*/true, use_fused_argmax,
                                         batch.d_tokens, batch.d_positions,
                                         batch.d_tree_mask, batch.d_tree_kv_base);

            positions_[session] = pos0 + B;
            advance_local_ring_watermark(session, pos0 + B);

            VerifyResult31B out{};
            out.d_logits = use_fused_argmax ? nullptr : d_logit_;
            out.d_greedy_ids = use_fused_argmax ? d_next_ : nullptr;
            out.d_hidden = d_norm_;
            out.batch = B;
            out.start_pos = pos0;
            return out;
        } catch (...) {
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    void compact_tree_kv(uint32_t session,
                         uint32_t pos0,
                         std::span<const uint32_t> accepted_node_indices) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (accepted_node_indices.empty() || accepted_node_indices.size() > kMaxBatch) {
            throw std::invalid_argument("compact_tree_kv accepted_node_indices must have 1..16 elements");
        }
        if (accepted_node_indices[0] != 0u) {
            throw std::invalid_argument("compact_tree_kv must begin with root node 0");
        }
        const uint32_t cur_pos = positions_[session];
        for (size_t k = 0; k < accepted_node_indices.size(); ++k) {
            if (k > 0 && accepted_node_indices[k] <= accepted_node_indices[k - 1]) {
                throw std::invalid_argument("compact_tree_kv node indices must be strictly increasing");
            }
            if (accepted_node_indices[k] >= kMaxBatch || pos0 + accepted_node_indices[k] >= cur_pos) {
                throw std::invalid_argument("compact_tree_kv node index out of range");
            }
        }

        std::array<gpu::KvCompactMove31B, 15> local_moves{};
        std::array<gpu::KvCompactMove31B, 15> global_moves{};
        int num_moves = 0;
        for (uint32_t k = 0; k < uint32_t(accepted_node_indices.size()); ++k) {
            const uint32_t node_idx = accepted_node_indices[k];
            if (node_idx == k) continue;
            const uint32_t src_log = pos0 + node_idx;
            const uint32_t dst_log = pos0 + k;
            local_moves[num_moves] = {src_log % local_cap_, dst_log % local_cap_};
            if (use_paged_kv_) {
                const auto& sp = session_global_pages_[session];
                const uint32_t src_phys = uint32_t(sp[src_log >> kKvPageShift]) * kKvPageTokens +
                                          (src_log & kKvPageMask);
                const uint32_t dst_phys = uint32_t(sp[dst_log >> kKvPageShift]) * kKvPageTokens +
                                          (dst_log & kKvPageMask);
                global_moves[num_moves] = {src_phys, dst_phys};
            } else {
                global_moves[num_moves] = {src_log, dst_log};
            }
            ++num_moves;
        }

        if (num_moves > 0) {
            void* const* sp = d_kv_ptrs_ + size_t(session) * (2 * kLayers);
            void* const* loc_k = sp;
            void* const* loc_v = sp + kLocalLayers;
            void* const* glob_k = sp + 2 * kLocalLayers;
            void* const* glob_v = sp + 2 * kLocalLayers + kGlobalLayers;

            const size_t loc_k_b = kv_token_bytes(kv_k_fmt_, kLocalKvh, kLocalDim);
            const size_t loc_v_b = kv_token_bytes(kv_v_fmt_, kLocalKvh, kLocalDim);
            const size_t glob_k_b = kv_token_bytes(kv_k_fmt_, kGlobalKvh, kGlobalDim);
            gpu::compact_kv_slots_31b(loc_k, int(kLocalLayers), loc_k_b,
                                      local_moves.data(), num_moves, stream_);
            gpu::compact_kv_slots_31b(loc_v, int(kLocalLayers), loc_v_b,
                                      local_moves.data(), num_moves, stream_);
            gpu::compact_kv_slots_31b(glob_k, int(kGlobalLayers), glob_k_b,
                                      global_moves.data(), num_moves, stream_);
            if (!keqv_) {
                const size_t glob_v_b = kv_token_bytes(kv_v_fmt_, kGlobalKvh, kGlobalDim);
                gpu::compact_kv_slots_31b(glob_v, int(kGlobalLayers), glob_v_b,
                                          global_moves.data(), num_moves, stream_);
            }
        }

        rollback_kv(session, pos0 + uint32_t(accepted_node_indices.size()));
    }

    void rollback_kv(uint32_t session, uint32_t new_pos) override {
        require_healthy();
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        if (new_pos > positions_[session]) {
            throw std::invalid_argument("rollback_kv new_pos exceeds current KV position");
        }
        if (use_paged_kv_) {
            const uint32_t need = kv_pages_for_tokens(new_pos);
            auto& sp = session_global_pages_[session];
            while (sp.size() > need) {
                free_global_pages_.push_back(sp.back());
                sp.pop_back();
            }
        }
        positions_[session] = new_pos;
        valid_logits_ = false;
        batch_rows_ = 0;
    }

private:
    struct LayerWeights31B {
        const float* attn_norm = nullptr;
        const void* attn_q = nullptr;
        const void* attn_k = nullptr;
        const void* attn_v = nullptr; // nullptr on global layers (k_eq_v = true)
        const void* attn_output = nullptr;
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;
        const float* post_attn_norm = nullptr;
        const float* ffn_norm = nullptr;
        const void* ffn_gate = nullptr;
        const void* ffn_up = nullptr;
        const void* ffn_down = nullptr;
        const float* post_ffw_norm = nullptr;
        const float* layer_output_scale = nullptr;
    };

    struct MtpLookaheadQueue {
        bool active = false;
        uint32_t expected_input = 0;
        uint32_t logical_pos = 0;
        size_t cursor = 0;
        std::vector<uint32_t> tokens;
        void clear() noexcept {
            active = false;
            expected_input = 0;
            logical_pos = 0;
            cursor = 0;
            tokens.clear();
        }
    };

    void require_healthy() const {
        if (corrupted_.load(std::memory_order_acquire)) {
            throw std::runtime_error("31B model device state is corrupted (restart required)");
        }
    }

    void advance_local_ring_watermark(uint32_t session, uint32_t high_water_pos) noexcept {
        if (high_water_pos > local_cap_) {
            local_ring_valid_from_[session] = std::max(local_ring_valid_from_[session],
                                                       high_water_pos - local_cap_);
        }
    }

    void flush_mtp_lookahead(uint32_t session) {
        if (session >= mtp_queue_.size() || !mtp_queue_[session].active) return;
        const uint32_t target_pos = mtp_queue_[session].logical_pos;
        const uint32_t kv_pos = positions_[session];
        mtp_queue_[session].clear();
        if (kv_pos > target_pos) {
            rollback_kv(session, target_pos);
            auto& rec = session_recent_tokens_[session];
            const size_t delta = kv_pos - target_pos;
            if (delta >= rec.size()) rec.clear();
            else rec.resize(rec.size() - delta);
        }
        pending_h_valid_[session] = false;
    }

    void save_pending_hidden_from_row(uint32_t session, const float* d_src_h5376) {
        hip_check(hipMemcpyAsync(d_pending_h_ + size_t(session) * kH, d_src_h5376,
                                 kH * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        pending_h_valid_[session] = true;
    }

    void ensure_global_pages_batch(std::span<const std::pair<uint32_t, uint32_t>> reqs) {
        if (!use_paged_kv_) return;
        size_t extra_needed = 0;
        for (const auto& [s, needed_tokens] : reqs) {
            const uint32_t need = kv_pages_for_tokens(needed_tokens);
            if (need > max_logical_pages_) throw std::invalid_argument("paged KV request exceeds context");
            if (need > session_global_pages_[s].size()) {
                extra_needed += need - session_global_pages_[s].size();
            }
        }
        if (extra_needed > free_global_pages_.size()) {
            throw std::runtime_error("paged global KV pool exhausted: needed=" +
                                     std::to_string(extra_needed) + " pages, free=" +
                                     std::to_string(free_global_pages_.size()) + " (total=" +
                                     std::to_string(global_pool_pages_) + ")");
        }
        for (const auto& [s, needed_tokens] : reqs) {
            const uint32_t need = kv_pages_for_tokens(needed_tokens);
            auto& sp = session_global_pages_[s];
            if (need <= sp.size()) continue;
            const size_t old_sz = sp.size();
            while (sp.size() < need) {
                sp.push_back(free_global_pages_.back());
                free_global_pages_.pop_back();
            }
            hip_check(hipMemcpyAsync(d_page_table_ + size_t(s) * max_logical_pages_ + old_sz,
                                     sp.data() + old_sz, (need - old_sz) * sizeof(int32_t),
                                     hipMemcpyHostToDevice, stream_));
        }
    }

    void release_global_pages(uint32_t session) {
        if (!use_paged_kv_) return;
        auto& sp = session_global_pages_[session];
        for (auto it = sp.rbegin(); it != sp.rend(); ++it) {
            free_global_pages_.push_back(*it);
        }
        sp.clear();
    }

    void alloc_mm_staging(uint32_t max_tokens) {
        mm_staging_tokens_ = max_tokens;
        const uint64_t x_b = aligned256(times64(times64(uint64_t(max_tokens), uint64_t(kH)), 4ull));
        const uint64_t k_b = aligned256(times64(uint64_t(max_tokens), kv_token_bytes(kv_k_fmt_, kLocalKvh, kLocalDim)));
        const uint64_t v_b = aligned256(times64(uint64_t(max_tokens), kv_token_bytes(kv_v_fmt_, kLocalKvh, kLocalDim)));
        const uint64_t tok_b = aligned256(times64(uint64_t(max_tokens), sizeof(uint32_t)));
        uint64_t seq_attn_b = 0;
        if (options_.prefill_backend == PrefillBackend::sequential) {
            seq_attn_b = aligned256(gpu::BlasLocalAttn31B::workspace_bytes(
                1, int(std::min<uint32_t>(max_tokens, 1024u))));
        }
        mm_staging_buf_ = DevBuffer(plus64(plus64(plus64(x_b, tok_b), plus64(k_b, v_b)), seq_attn_b));
        auto* b = static_cast<unsigned char*>(mm_staging_buf_.p);
        uint64_t off = 0;
        mm_x_ = reinterpret_cast<float*>(b + off); off += x_b;
        mm_tokens_ = reinterpret_cast<uint32_t*>(b + off); off += tok_b;
        mm_stage_k_ = b + off; off += k_b;
        mm_stage_v_ = b + off; off += v_b;
        if (seq_attn_b > 0) {
            mm_seq_local_attn_ = std::make_unique<gpu::BlasLocalAttn31B>(
                1, int(std::min<uint32_t>(max_tokens, 1024u)), b + off, size_t(seq_attn_b), nullptr);
        }
    }

    void record_recent_tokens(uint32_t session, std::span<const uint32_t> tokens) {
        auto& rec = session_recent_tokens_[session];
        constexpr size_t kKeepMax = 2048;
        if (tokens.size() >= kKeepMax) {
            rec.assign(tokens.end() - kKeepMax, tokens.end());
            return;
        }
        rec.insert(rec.end(), tokens.begin(), tokens.end());
        if (rec.size() > kKeepMax) rec.erase(rec.begin(), rec.end() - kKeepMax);
    }

    bool prepare_sampling_rows(std::span<const uint32_t> row_sessions) {
        bool any_dyn = false;
        for (uint32_t s : row_sessions) {
            const auto& so = session_sampling_[s];
            if (!so.is_greedy() || so.has_penalties()) {
                any_dyn = true;
                break;
            }
        }
        active_dynamic_sampling_ = any_dyn;
        if (!any_dyn) return false;
        const size_t nrows = row_sessions.size();
        bool any_pen = false;
        for (size_t row = 0; row < nrows; ++row) {
            const auto& so = session_sampling_[row_sessions[row]];
            const bool has_pen = so.has_penalties() && !session_recent_tokens_[row_sessions[row]].empty();
            h_sample_cfgs_[row] = {so.is_greedy() ? 0.f : so.temperature,
                                   so.top_k, so.top_p, so.min_p,
                                   has_pen ? 0.f : kSoftcap, so.seed};
            h_pen_rp_[row] = so.repeat_penalty;
            h_pen_pp_[row] = so.presence_penalty;
            h_pen_fp_[row] = so.frequency_penalty;
            uint32_t n_unique = 0;
            if (has_pen) {
                const auto& rec = session_recent_tokens_[row_sessions[row]];
                const size_t win = so.repeat_last_n > 0 ? std::min<size_t>(rec.size(), so.repeat_last_n) : rec.size();
                const size_t start = rec.size() - win;
                auto* dst_ids = h_pen_ids_ + row * kMaxPenaltyTokens;
                auto* dst_cnt = h_pen_counts_ + row * kMaxPenaltyTokens;
                std::unordered_map<uint32_t, uint32_t> counts;
                counts.reserve(std::min<size_t>(win, kMaxPenaltyTokens));
                for (size_t i = start; i < rec.size(); ++i) ++counts[rec[i]];
                for (const auto& [tid, cnt] : counts) {
                    if (n_unique >= kMaxPenaltyTokens) break;
                    dst_ids[n_unique] = tid;
                    dst_cnt[n_unique] = cnt;
                    ++n_unique;
                }
                if (n_unique > 0) any_pen = true;
            }
            h_pen_lens_[row] = n_unique;
            if (n_unique == 0) h_sample_cfgs_[row].softcap = kSoftcap;
        }
        hip_check(hipMemcpyAsync(device_sample_cfgs_, h_sample_cfgs_,
                                 nrows * sizeof(gpu::SampleConfig), hipMemcpyHostToDevice, stream_));
        hip_check(hipMemcpyAsync(device_pen_lens_, h_pen_lens_,
                                 nrows * sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
        if (any_pen) {
            hip_check(hipMemcpyAsync(device_pen_ids_, h_pen_ids_,
                                     nrows * kMaxPenaltyTokens * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(device_pen_counts_, h_pen_counts_,
                                     nrows * kMaxPenaltyTokens * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(device_pen_rp_, h_pen_rp_,
                                     nrows * sizeof(float), hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(device_pen_pp_, h_pen_pp_,
                                     nrows * sizeof(float), hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(device_pen_fp_, h_pen_fp_,
                                     nrows * sizeof(float), hipMemcpyHostToDevice, stream_));
        }
        return true;
    }

    void select_logits(int rows, const uint32_t* token_positions, uint32_t position,
                       std::span<float> raw_logits = {}) {
        if (!raw_logits.empty()) {
            hip_check(hipMemcpyAsync(raw_logits.data(), d_logit_, raw_logits.size_bytes(),
                                     hipMemcpyDeviceToHost, stream_));
        }
        if (active_dynamic_sampling_) {
            gpu::apply_logit_penalties_batch(d_logit_, int(kVocab), rows,
                                             device_pen_ids_, device_pen_counts_,
                                             device_pen_lens_, int(kMaxPenaltyTokens),
                                             device_pen_rp_, device_pen_pp_, device_pen_fp_,
                                             kSoftcap, stream_);
            gpu::sample_batch_fast_checked_per_row(d_logit_, int(kVocab), d_next_, rows,
                                                   token_positions, position,
                                                   d_attn_ws_, d_attn_ws_bytes_,
                                                   device_sample_cfgs_, stream_);
        } else {
            gpu::argmax_batch_fast_checked(d_logit_, int(kVocab), d_next_, rows,
                                           d_attn_ws_, d_attn_ws_bytes_,
                                           nullptr, kSoftcap, stream_);
        }
    }

    template <class T>
    void dump_tensor(uint32_t position, const std::string& name, const T* device,
                     size_t count, bool apply_softcap = false) {
        if (options_.dump_dir.empty()) return;
        const auto dir = std::filesystem::path(options_.dump_dir) / ("token_" + std::to_string(position));
        std::filesystem::create_directories(dir);
        std::vector<T> values(count);
        hip_check(hipMemcpyAsync(values.data(), device, count * sizeof(T), hipMemcpyDeviceToHost, stream_));
        hip_check(hipStreamSynchronize(stream_));
        if constexpr (std::is_same_v<T, float>) {
            if (apply_softcap) {
                for (float& v : values) v = kSoftcap * std::tanh(v / kSoftcap);
            }
        }
        std::ofstream file(dir / name, std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()), std::streamsize(count * sizeof(T)));
        if (!file) throw std::runtime_error("failed diagnostic tensor dump");
    }

    void check_prefill_status_host(uint32_t status) {
        if (!pf_status_) return;
        // Bit 2: nonfinite activation/weight; Bit 4: FP16 activation overflow.
        // Bit 8 flags expected 1-ULP FP16 rounding of Q4_0 scale*nibble weights.
        if (status & ~8u) {
            throw std::runtime_error("31B Q4Blas numerical status=" + std::to_string(status));
        }
    }

    // Core dense 60-layer decode / multi-session decode pass (rows = 1..4).
    // Inputs d_tokens_[0..B-1] and d_positions_[0..B-1] are already on device.
    void run_decode_layers_and_select(std::span<const DecodeInput> inputs,
                                      uint32_t pos_upper_bound,
                                      bool compute_logits = true,
                                      std::span<float> raw_logits = {}) {
        const int B = int(inputs.size());
        const bool multi_sess = (B > 1);
        const uint32_t s0 = inputs[0].session;
        const gpu::m31b::Verify31BOptions vopts{
            verify_fast_fp16_ ? gpu::m31b::WmmaPrecision31B::fast_fp16
                              : gpu::m31b::WmmaPrecision31B::two_pass,
            nullptr};
        const bool use_fast_fp16_x = (B >= 2) && use_verify_wmma_ && verify_fast_fp16_;
        _Float16* d_norm_fp16 = use_fast_fp16_x ? d_norm_fp16_ : nullptr;
        _Float16* d_ffn_fp16 = use_fast_fp16_x ? reinterpret_cast<_Float16*>(d_ffn_gate_) : nullptr;

        gpu::embed_lookup_scaled_31b(embedding_, d_tokens_, d_x_, B, int(kVocab), int(kH),
                                     std::sqrt(float(kH)), stream_);
        gpu::rms_norm_31b(d_x_, layers_[0].attn_norm, d_norm_, B, int(kH), kRmsEps, stream_, d_norm_fp16);

        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const bool full = is_global_layer(l);
            const int dim = full ? int(kGlobalDim) : int(kLocalDim);
            const int kvh = full ? int(kGlobalKvh) : int(kLocalKvh);
            const int q_cols = int(kQH) * dim;
            const int kv_cols = kvh * dim;

            if (B == 1) {
                gpu::m31b::QkvProj31B qkv{};
                qkv.w_q = lw.attn_q;
                qkv.w_k = lw.attn_k;
                qkv.w_v = full ? nullptr : lw.attn_v;
                qkv.y_q = d_q_;
                qkv.y_k = d_k_;
                qkv.y_v = full ? nullptr : d_v_;
                qkv.rows_q = q_cols;
                qkv.rows_k = kv_cols;
                qkv.rows_v = full ? 0 : kv_cols;
                gpu::m31b::q4_qkv_b1_31b(qkv, d_norm_, int(kH), stream_);
            } else if (use_verify_wmma_) {
                gpu::m31b::QkvProj31B qkv{};
                qkv.w_q = lw.attn_q;
                qkv.w_k = lw.attn_k;
                qkv.w_v = full ? nullptr : lw.attn_v;
                qkv.y_q = d_q_;
                qkv.y_k = d_k_;
                qkv.y_v = full ? nullptr : d_v_;
                qkv.rows_q = q_cols;
                qkv.rows_k = kv_cols;
                qkv.rows_v = full ? 0 : kv_cols;
                gpu::m31b::q4_verify_qkv_31b(qkv, d_norm_, int(kH), B, vopts, stream_, d_norm_fp16);
            } else if (!full) {
                const gpu::Q4Proj31B projs[3] = {
                    {lw.attn_q, d_q_, q_cols},
                    {lw.attn_k, d_k_, kv_cols},
                    {lw.attn_v, d_v_, kv_cols},
                };
                gpu::q4_multi_proj_31b(projs, 3, d_norm_, int(kH), B, stream_);
            } else {
                const gpu::Q4Proj31B projs[2] = {
                    {lw.attn_q, d_q_, q_cols},
                    {lw.attn_k, d_k_, kv_cols},
                };
                gpu::q4_multi_proj_31b(projs, 2, d_norm_, int(kH), B, stream_);
            }

            void* base_k = kv_[s0][l].first;
            void* base_v = kv_[s0][l].second;

            gpu::KvStore31BParams kp{};
            kp.batch = B;
            kp.query_heads = int(kQH);
            kp.kv_heads = kvh;
            kp.head_dim = dim;
            kp.capacity = full ? (use_paged_kv_ ? global_pool_tokens_ : options_.context) : local_cap_;
            kp.ring = !full;
            kp.separate_caches = multi_sess;
            kp.keqv = full && keqv_;
            kp.k_fmt = kv_k_fmt_;
            kp.v_fmt = kv_v_fmt_;
            kp.eps = kRmsEps;
            kp.rope_base = full ? kRopeBaseGlobal : kRopeBaseLocal;
            if (full && use_paged_kv_) {
                kp.page_table = d_page_table_;
                kp.page_table_stride = max_logical_pages_;
                for (int r = 0; r < B; ++r) kp.sessions[r] = inputs[r].session;
            } else if (multi_sess) {
                for (int r = 0; r < B; ++r) {
                    const uint32_t sid = inputs[r].session;
                    kp.cache_k_byte_offsets[r] = static_cast<const unsigned char*>(kv_[sid][l].first) -
                                                 static_cast<const unsigned char*>(base_k);
                    if (base_v && kv_[sid][l].second) {
                        kp.cache_v_byte_offsets[r] = static_cast<const unsigned char*>(kv_[sid][l].second) -
                                                     static_cast<const unsigned char*>(base_v);
                    }
                }
            }

            gpu::Attn31BParams ap{};
            ap.batch = B;
            ap.query_heads = int(kQH);
            ap.kv_heads = kvh;
            ap.head_dim = dim;
            ap.capacity = kp.capacity;
            ap.position_upper_bound = pos_upper_bound;
            ap.window = full ? 0u : kWindow;
            ap.ring = !full;
            ap.separate_caches = multi_sess;
            ap.exclusive_kv_end = false;
            ap.keqv = kp.keqv;
            ap.rope_base = kp.rope_base;
            ap.page_table = kp.page_table;
            ap.page_table_stride = kp.page_table_stride;
            for (int r = 0; r < B; ++r) {
                ap.cache_k_byte_offsets[r] = kp.cache_k_byte_offsets[r];
                ap.cache_v_byte_offsets[r] = kp.cache_v_byte_offsets[r];
                ap.sessions[r] = kp.sessions[r];
            }
            if (options_.decode_graph) {
                ap.splits = gpu::decode_attn_31b_splits(ap);
            }

            if (!full) {
                gpu::qkv_norm_rope_kvstore_local_31b(d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                                                     base_k, base_v, d_positions_, kp, stream_);
                gpu::decode_attn_local_31b(d_q_, base_k, base_v, kv_k_fmt_, kv_v_fmt_,
                                           d_positions_, d_att_, d_attn_ws_, d_attn_ws_bytes_,
                                           ap, stream_);
            } else {
                gpu::qkv_norm_rope_kvstore_global_keqv_31b(d_q_, d_k_, lw.attn_q_norm, lw.attn_k_norm,
                                                           rope_freqs_, base_k, base_v, d_positions_,
                                                           kp, stream_);
                gpu::decode_attn_global_keqv_31b(d_q_, base_k, lw.attn_k_norm, kv_k_fmt_,
                                                 d_positions_, d_att_, d_attn_ws_, d_attn_ws_bytes_,
                                                 ap, stream_, base_v, kv_v_fmt_);
            }

            if (B == 1) {
                gpu::m31b::q4_gemv_b1_31b(lw.attn_output, d_att_, d_tmp_, int(kH), q_cols, stream_);
            } else if (use_verify_wmma_) {
                gpu::m31b::q4_verify_gemm_31b(lw.attn_output, d_att_, d_tmp_, int(kH), q_cols, B, vopts, stream_);
            } else {
                gpu::q4_matvec_batch_31b(lw.attn_output, d_att_, d_tmp_, int(kH), q_cols, B, stream_);
            }
            gpu::post_attn_norm_dense_31b(d_tmp_, lw.post_attn_norm, d_x_, lw.ffn_norm,
                                          d_x_, d_tmp_, B, int(kH), kRmsEps, stream_, d_norm_fp16);
            if (B == 1) {
                gpu::m31b::q4_gate_up_gelu_b1_31b(lw.ffn_gate, lw.ffn_up, d_tmp_, d_ffn_gate_,
                                                 int(kFfn), int(kH), stream_);
                gpu::m31b::q4_gemv_b1_31b(lw.ffn_down, d_ffn_gate_, d_tmp_, int(kH), int(kFfn), stream_);
            } else if (use_verify_wmma_) {
                gpu::m31b::q4_verify_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, d_tmp_,
                                                     use_fast_fp16_x ? nullptr : d_ffn_gate_,
                                                     int(kFfn), int(kH), B, vopts, stream_,
                                                     d_norm_fp16, d_ffn_fp16);
                gpu::m31b::q4_verify_gemm_31b(lw.ffn_down,
                                              use_fast_fp16_x ? nullptr : d_ffn_gate_,
                                              d_tmp_, int(kH), int(kFfn), B, vopts, stream_,
                                              d_ffn_fp16);
            } else {
                gpu::q4_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, d_tmp_, d_ffn_gate_,
                                         int(kFfn), int(kH), B, stream_);
                gpu::q4_matvec_batch_31b(lw.ffn_down, d_ffn_gate_, d_tmp_, int(kH), int(kFfn), B, stream_);
            }
            const float* next_norm_w = (l + 1u < kLayers) ? layers_[l + 1u].attn_norm : output_norm_;
            gpu::ffn_finish_dense_31b(d_tmp_, lw.post_ffw_norm, d_x_, lw.layer_output_scale,
                                      next_norm_w, d_x_, d_norm_, B, int(kH), kRmsEps, stream_,
                                      (l + 1u < kLayers) ? d_norm_fp16 : nullptr);
        }

        if (compute_logits) {
            if (B == 1) {
                gpu::m31b::q4_gemv_b1_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), stream_);
            } else if (use_verify_wmma_) {
                gpu::m31b::q4_verify_gemm_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), B, vopts, stream_);
            } else {
                gpu::q4_matvec_batch_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), B, stream_);
            }
            if (!options_.dump_dir.empty() && B == 1) {
                dump_tensor(positions_[s0], "final_hidden.f32", d_norm_, kH);
                dump_tensor(positions_[s0], "raw_logits.f32", d_logit_, kVocab);
                dump_tensor(positions_[s0], "logits.f32", d_logit_, kVocab, true);
            }
            select_logits(B, d_positions_, positions_[s0], raw_logits);
        }
    }

    // Single-session causal or tree verify pass for B = 1..16 tokens (MTP verifier or short prefill).
    // Uses device-resident tokens/positions/(optional tree_mask & kv_base) so BOTH causal and tree
    // verify capture cleanly into a single HIP Graph with 0 host syncs.
    void run_verify_layers(uint32_t session, int B, uint32_t pos_upper_bound, bool use_wmma,
                           gpu::m31b::WmmaPrecision31B wmma_prec,
                           bool compute_all_logits,
                           bool is_tree,
                           bool fused_greedy_argmax,
                           const uint32_t* tok_ptr,
                           const uint32_t* pos_ptr,
                           const uint16_t* mask_ptr,
                           const uint32_t* kv_base_ptr) {
        const gpu::m31b::Verify31BOptions vopts{wmma_prec, nullptr};
        const bool use_fast_fp16_x = use_wmma && (wmma_prec == gpu::m31b::WmmaPrecision31B::fast_fp16) && (B >= 2);
        _Float16* d_norm_fp16 = use_fast_fp16_x ? d_norm_fp16_ : nullptr;
        _Float16* d_ffn_fp16 = use_fast_fp16_x ? reinterpret_cast<_Float16*>(d_ffn_gate_) : nullptr;
        _Float16* d_q_eff_buf = (keqv_ && B >= 2 && kv_k_fmt_ != KvFormat::f32 && has_wmma_arch_)
                                    ? reinterpret_cast<_Float16*>(d_ffn_gate_)
                                    : nullptr;

        auto proj = [&](const void* w, const float* x, float* y, int rows, int cols,
                        const _Float16* x_fp16 = nullptr) {
            if (B == 1) {
                gpu::m31b::q4_gemv_b1_31b(w, x, y, rows, cols, stream_);
            } else if (use_wmma) {
                gpu::m31b::q4_verify_gemm_31b(w, x, y, rows, cols, B, vopts, stream_, x_fp16);
            } else {
                gpu::q4_matvec_batch_31b(w, x, y, rows, cols, B, stream_);
            }
        };

        gpu::embed_lookup_scaled_31b(embedding_, tok_ptr, d_x_, B, int(kVocab), int(kH),
                                     std::sqrt(float(kH)), stream_);
        gpu::rms_norm_31b(d_x_, layers_[0].attn_norm, d_norm_, B, int(kH), kRmsEps, stream_, d_norm_fp16);

        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const bool full = is_global_layer(l);
            const int dim = full ? int(kGlobalDim) : int(kLocalDim);
            const int kvh = full ? int(kGlobalKvh) : int(kLocalKvh);
            const int q_cols = int(kQH) * dim;
            const int kv_cols = kvh * dim;

            if (B == 1 || use_wmma) {
                gpu::m31b::QkvProj31B qkv{};
                qkv.w_q = lw.attn_q;
                qkv.w_k = lw.attn_k;
                qkv.w_v = full ? nullptr : lw.attn_v;
                qkv.y_q = d_q_;
                qkv.y_k = d_k_;
                qkv.y_v = full ? nullptr : d_v_;
                qkv.rows_q = q_cols;
                qkv.rows_k = kv_cols;
                qkv.rows_v = full ? 0 : kv_cols;
                if (B == 1) {
                    gpu::m31b::q4_qkv_b1_31b(qkv, d_norm_, int(kH), stream_);
                } else {
                    gpu::m31b::q4_verify_qkv_31b(qkv, d_norm_, int(kH), B, vopts, stream_, d_norm_fp16);
                }
            } else if (!full) {
                const gpu::Q4Proj31B projs[3] = {
                    {lw.attn_q, d_q_, q_cols},
                    {lw.attn_k, d_k_, kv_cols},
                    {lw.attn_v, d_v_, kv_cols},
                };
                gpu::q4_multi_proj_31b(projs, 3, d_norm_, int(kH), B, stream_);
            } else {
                const gpu::Q4Proj31B projs[2] = {
                    {lw.attn_q, d_q_, q_cols},
                    {lw.attn_k, d_k_, kv_cols},
                };
                gpu::q4_multi_proj_31b(projs, 2, d_norm_, int(kH), B, stream_);
            }

            void* base_k = kv_[session][l].first;
            void* base_v = kv_[session][l].second;

            gpu::KvStore31BParams kp{};
            kp.batch = B;
            kp.query_heads = int(kQH);
            kp.kv_heads = kvh;
            kp.head_dim = dim;
            kp.capacity = full ? (use_paged_kv_ ? global_pool_tokens_ : options_.context) : local_cap_;
            kp.ring = !full;
            kp.separate_caches = false; // Single-session causal/tree verify!
            kp.keqv = full && keqv_;
            kp.k_fmt = kv_k_fmt_;
            kp.v_fmt = kv_v_fmt_;
            kp.eps = kRmsEps;
            kp.rope_base = full ? kRopeBaseGlobal : kRopeBaseLocal;
            if (is_tree) {
                kp.separate_kv_slot_pos = true;
                kp.d_kv_slot_base = kv_base_ptr;
            }
            if (full && use_paged_kv_) {
                kp.page_table = d_page_table_;
                kp.page_table_stride = max_logical_pages_;
                for (int r = 0; r < B; ++r) kp.sessions[r] = session;
            }

            gpu::Attn31BParams ap{};
            ap.batch = B;
            ap.query_heads = int(kQH);
            ap.kv_heads = kvh;
            ap.head_dim = dim;
            ap.capacity = kp.capacity;
            ap.position_upper_bound = pos_upper_bound;
            ap.window = full ? 0u : kWindow;
            ap.ring = !full;
            ap.separate_caches = false; // Single-session causal/tree verify!
            ap.exclusive_kv_end = false;
            ap.keqv = kp.keqv;
            ap.rope_base = kp.rope_base;
            ap.page_table = kp.page_table;
            ap.page_table_stride = kp.page_table_stride;
            for (int r = 0; r < B; ++r) ap.sessions[r] = session;
            if (is_tree) {
                ap.use_tree_mask = true;
                ap.d_tree_mask = mask_ptr;
                ap.d_tree_kv_base = kv_base_ptr;
            }
            if (options_.decode_graph) {
                ap.splits = gpu::decode_attn_31b_splits(ap);
            }

            const bool want_att_fp16 = use_fast_fp16_x && verify_att_o_fp16_ && B >= 3;
            const bool fused_att_fp16 = want_att_fp16 &&
                                        (full ? (keqv_ && d_q_eff_buf != nullptr && kv_k_fmt_ != KvFormat::f32)
                                              : (kv_k_fmt_ == kv_v_fmt_ && kv_k_fmt_ != KvFormat::f32));
            _Float16* att_fp16 = fused_att_fp16 ? reinterpret_cast<_Float16*>(d_att_) : nullptr;
            ap.out_fp16 = att_fp16;

            if (!full) {
                gpu::qkv_norm_rope_kvstore_local_31b(d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                                                     base_k, base_v, pos_ptr, kp, stream_);
                gpu::decode_attn_local_31b(d_q_, base_k, base_v, kv_k_fmt_, kv_v_fmt_,
                                           pos_ptr, fused_att_fp16 ? nullptr : d_att_,
                                           d_attn_ws_, d_attn_ws_bytes_, ap, stream_);
            } else {
                kp.q_eff_out = d_q_eff_buf;
                ap.q_eff = d_q_eff_buf;
                gpu::qkv_norm_rope_kvstore_global_keqv_31b(d_q_, d_k_, lw.attn_q_norm, lw.attn_k_norm,
                                                           rope_freqs_, base_k, base_v, pos_ptr,
                                                           kp, stream_, d_q_eff_buf);
                gpu::decode_attn_global_keqv_31b(d_q_, base_k, lw.attn_k_norm, kv_k_fmt_,
                                                 pos_ptr, fused_att_fp16 ? nullptr : d_att_,
                                                 d_attn_ws_, d_attn_ws_bytes_,
                                                 ap, stream_, base_v, kv_v_fmt_);
            }

            if (fused_att_fp16) {
                // Attention wrote FP16 directly into d_att_ (0 cast launch, 0 FP32 write!).
                proj(lw.attn_output, nullptr, d_tmp_, int(kH), q_cols, att_fp16);
            } else if (want_att_fp16) {
                gpu::cast_fp32_to_half_31b(d_att_, reinterpret_cast<__half*>(d_ffn_gate_),
                                           size_t(B) * size_t(q_cols), nullptr, stream_);
                proj(lw.attn_output, nullptr, d_tmp_, int(kH), q_cols,
                     reinterpret_cast<const _Float16*>(d_ffn_gate_));
            } else {
                proj(lw.attn_output, d_att_, d_tmp_, int(kH), q_cols);
            }
            gpu::post_attn_norm_dense_31b(d_tmp_, lw.post_attn_norm, d_x_, lw.ffn_norm,
                                          d_x_, use_fast_fp16_x ? nullptr : d_tmp_,
                                          B, int(kH), kRmsEps, stream_, d_norm_fp16);

            if (B == 1) {
                gpu::m31b::q4_gate_up_gelu_b1_31b(lw.ffn_gate, lw.ffn_up, d_tmp_, d_ffn_gate_,
                                                 int(kFfn), int(kH), stream_);
                proj(lw.ffn_down, d_ffn_gate_, d_tmp_, int(kH), int(kFfn));
            } else if (use_wmma) {
                gpu::m31b::q4_verify_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up,
                                                     use_fast_fp16_x ? nullptr : d_tmp_,
                                                     use_fast_fp16_x ? nullptr : d_ffn_gate_,
                                                     int(kFfn), int(kH), B, vopts, stream_,
                                                     d_norm_fp16, d_ffn_fp16);
                proj(lw.ffn_down, use_fast_fp16_x ? nullptr : d_ffn_gate_, d_tmp_,
                     int(kH), int(kFfn), d_ffn_fp16);
            } else {
                gpu::q4_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, d_tmp_, d_ffn_gate_,
                                         int(kFfn), int(kH), B, stream_);
                proj(lw.ffn_down, d_ffn_gate_, d_tmp_, int(kH), int(kFfn));
            }
            const float* next_norm_w = (l + 1u < kLayers) ? layers_[l + 1u].attn_norm : output_norm_;
            const bool want_lm_fp16 = use_fast_fp16_x && compute_all_logits && fused_greedy_argmax && (B >= 5);
            gpu::ffn_finish_dense_31b(d_tmp_, lw.post_ffw_norm, d_x_, lw.layer_output_scale,
                                      next_norm_w, d_x_,
                                      (use_fast_fp16_x && l + 1u < kLayers) ? nullptr : d_norm_,
                                      B, int(kH), kRmsEps, stream_,
                                      (l + 1u < kLayers || want_lm_fp16) ? d_norm_fp16 : nullptr);
        }

        if (compute_all_logits) {
            if (fused_greedy_argmax && (B <= 4 || use_wmma)) {
                const bool use_lm_fp16 = use_fast_fp16_x && (B >= 5);
                gpu::m31b::q4_verify_lm_head_argmax_31b(embedding_, d_norm_, int(kVocab), int(kH), B,
                                                        d_next_, d_attn_ws_, d_attn_ws_bytes_,
                                                        kSoftcap, /*nontemporal=*/true, stream_,
                                                        wmma_prec, use_lm_fp16 ? d_norm_fp16 : nullptr);
            } else {
                proj(embedding_, d_norm_, d_logit_, int(kVocab), int(kH));
            }
        }
    }

    void launch_verify_graph_or_eager(uint32_t session, uint32_t B, uint32_t pos_upper_bound,
                                      bool is_tree, bool fused_greedy_argmax,
                                      const uint32_t* tok_ptr, const uint32_t* pos_ptr,
                                      const uint16_t* mask_ptr, const uint32_t* kv_base_ptr) {
        const bool use_wmma = use_verify_wmma_ && (B >= 2u);
        const auto vprec = verify_fast_fp16_ ? gpu::m31b::WmmaPrecision31B::fast_fp16
                                             : gpu::m31b::WmmaPrecision31B::two_pass;
        if (options_.decode_graph && options_.dump_dir.empty()) {
            uint32_t bucket = 256;
            while (bucket < pos_upper_bound) bucket *= 2u;
            VerifyGraphKey key{};
            key.session = session;
            key.batch = B;
            key.bucket = bucket;
            key.fast_fp16 = verify_fast_fp16_;
            key.use_wmma = use_wmma;
            key.paged_kv = use_paged_kv_;
            key.keqv = keqv_;
            key.is_tree = is_tree;
            key.fused_argmax = fused_greedy_argmax;
            key.tok_ptr = reinterpret_cast<uintptr_t>(tok_ptr);
            key.pos_ptr = reinterpret_cast<uintptr_t>(pos_ptr);
            key.mask_ptr = reinterpret_cast<uintptr_t>(mask_ptr);
            key.kv_base_ptr = reinterpret_cast<uintptr_t>(kv_base_ptr);
            auto it = verify_graphs_.find(key);
            if (it == verify_graphs_.end()) {
                hipGraph_t graph = nullptr;
                hip_check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                try {
                    run_verify_layers(session, int(B), bucket, use_wmma, vprec,
                                      /*compute_all_logits=*/true, is_tree, fused_greedy_argmax,
                                      tok_ptr, pos_ptr, mask_ptr, kv_base_ptr);
                } catch (...) {
                    (void)hipStreamEndCapture(stream_, &graph);
                    if (graph) (void)hipGraphDestroy(graph);
                    throw;
                }
                hip_check(hipStreamEndCapture(stream_, &graph));
                hipGraphExec_t exec = nullptr;
                const hipError_t st = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                (void)hipGraphDestroy(graph);
                hip_check(st);
                it = verify_graphs_.emplace(key, exec).first;
            }
            hip_check(hipGraphLaunch(it->second, stream_));
        } else {
            run_verify_layers(session, int(B), pos_upper_bound, use_wmma, vprec,
                              /*compute_all_logits=*/true, is_tree, fused_greedy_argmax,
                              tok_ptr, pos_ptr, mask_ptr, kv_base_ptr);
        }
    }

    void run_decode_graph_or_eager(std::span<const DecodeInput> inputs) {
        if (!options_.decode_graph || !options_.dump_dir.empty()) {
            uint32_t maximum = 0;
            for (const auto& in : inputs) maximum = std::max(maximum, positions_[in.session] + 1u);
            run_decode_layers_and_select(inputs, maximum, true);
            return;
        }
        uint32_t maximum = 0;
        uint32_t bucket = 256;
        uint64_t sig = inputs.size();
        for (const auto& in : inputs) {
            maximum = std::max(maximum, positions_[in.session] + 1u);
            sig = (sig << 3) | (in.session + 1u);
        }
        while (bucket < maximum) bucket *= 2u;
        const uint64_t key = (sig << 33) | (uint64_t(bucket) << 3) |
                             (uint64_t(active_dynamic_sampling_ ? 1u : 0u) << 2) |
                             (uint64_t(use_paged_kv_ ? 1u : 0u) << 1) | uint64_t(keqv_ ? 1u : 0u);
        auto it = decode_graphs_.find(key);
        if (it == decode_graphs_.end()) {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
            try {
                run_decode_layers_and_select(inputs, bucket, true);
            } catch (...) {
                (void)hipStreamEndCapture(stream_, &graph);
                if (graph) (void)hipGraphDestroy(graph);
                throw;
            }
            hip_check(hipStreamEndCapture(stream_, &graph));
            hipGraphExec_t exec = nullptr;
            const hipError_t st = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
            hip_check(st);
            it = decode_graphs_.emplace(key, exec).first;
        }
        hip_check(hipGraphLaunch(it->second, stream_));
    }

    std::vector<uint32_t> run_target_step_batch(std::span<const DecodeInput> inputs) {
        require_healthy();
        if (inputs.empty() || inputs.size() > options_.sessions) {
            throw std::invalid_argument("batch size must be 1..configured sessions");
        }
        std::array<bool, kMaxSessions> seen{};
        std::array<uint32_t, kMaxSessions> tokens{}, starts{};
        std::array<uint32_t, kMaxSessions> row_sessions{};
        for (size_t row = 0; row < inputs.size(); ++row) {
            const auto [session, token] = inputs[row];
            if (session >= positions_.size()) throw std::out_of_range("session ID");
            if (seen[session]) throw std::invalid_argument("duplicate batch session");
            seen[session] = true;
            if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
            validate_request(options_.context - positions_[session], std::span(&token, 1), 0);
            tokens[row] = token;
            starts[row] = positions_[session];
            row_sessions[row] = session;
        }
        std::array<std::pair<uint32_t, uint32_t>, kMaxSessions> page_reqs{};
        for (size_t row = 0; row < inputs.size(); ++row) {
            page_reqs[row] = {inputs[row].session, starts[row] + 1u};
        }
        ensure_global_pages_batch(std::span(page_reqs).first(inputs.size()));

        std::vector<uint32_t> result(inputs.size());
        valid_logits_ = false;
        batch_rows_ = 0;
        for (size_t row = 0; row < inputs.size(); ++row) {
            h_tokens_[row] = tokens[row];
            h_positions_[row] = starts[row];
            record_recent_tokens(inputs[row].session, std::span<const uint32_t>(&inputs[row].token, 1));
        }
        try {
            (void)prepare_sampling_rows(std::span(row_sessions).first(inputs.size()));
            hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, inputs.size() * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            hip_check(hipMemcpyAsync(d_positions_, h_positions_, inputs.size() * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            run_decode_graph_or_eager(inputs);
            for (size_t row = 0; row < inputs.size(); ++row) {
                save_pending_hidden_from_row(inputs[row].session, d_norm_ + row * kH);
            }
            hip_check(hipMemcpyAsync(h_chosen_, d_next_, inputs.size() * sizeof(int32_t),
                                     hipMemcpyDeviceToHost, stream_));
            hip_check(hipStreamSynchronize(stream_));
            for (size_t row = 0; row < inputs.size(); ++row) {
                if (h_chosen_[row] < 0 || h_chosen_[row] >= int32_t(kVocab)) {
                    throw std::runtime_error("nonfinite model logits");
                }
                result[row] = uint32_t(h_chosen_[row]);
            }
            for (size_t row = 0; row < inputs.size(); ++row) {
                const uint32_t np = starts[row] + 1u;
                positions_[inputs[row].session] = np;
                advance_local_ring_watermark(inputs[row].session, np);
            }
            batch_rows_ = uint32_t(inputs.size());
            valid_logits_ = (batch_rows_ == 1);
            return result;
        } catch (...) {
            for (const auto& in : inputs) failed_sessions_[in.session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    void copy_image_spans_into_x(float* dst_x, uint32_t base_token_offset,
                                 std::span<const ImageEmbeddingSpan> spans) {
        for (const auto& sp : spans) {
            const uint32_t rel = sp.token_offset - base_token_offset;
            float* dst = dst_x + size_t(rel) * kH;
            const size_t bytes = size_t(sp.token_count) * kH * sizeof(float);
            if (sp.device_embeddings) {
                hip_check(hipMemcpyAsync(dst, sp.device_embeddings, bytes, hipMemcpyDeviceToDevice, stream_));
            } else {
                hip_check(hipMemcpyAsync(dst, sp.host_embeddings, bytes, hipMemcpyHostToDevice, stream_));
            }
        }
    }

    void enqueue_local_attn_subtiled(gpu::BlasLocalAttn31B* attn,
                                     const float* q, const void* cache_k, const void* cache_v,
                                     float* out, const gpu::PrefillAttn31BParams& base_pap) {
        const size_t q_stride = size_t(base_pap.query_heads) * size_t(base_pap.head_dim);
        const int max_q = int(kPrefillAttnMaxQueries);
        for (int n0 = 0; n0 < base_pap.N; n0 += max_q) {
            const int n_cur = std::min(max_q, base_pap.N - n0);
            gpu::PrefillAttn31BParams sub = base_pap;
            sub.start_position = base_pap.start_position + uint32_t(n0);
            sub.N = n_cur;
            sub.kv_begin = std::max(base_pap.kv_begin, local_attention_begin_31b(sub.start_position));
            attn->enqueue(q + size_t(n0) * q_stride, cache_k, cache_v,
                          out + size_t(n0) * q_stride, sub, stream_);
        }
    }

    void enqueue_global_attn_subtiled(gpu::BlasGlobalAttn31B* attn,
                                      const float* q, const void* cache_s,
                                      const float* w_k_norm, const float* rope_freqs,
                                      float* out, const gpu::PrefillAttn31BParams& base_pap,
                                      const void* cache_v_dual) {
        const size_t q_stride = size_t(base_pap.query_heads) * size_t(base_pap.head_dim);
        const int max_q = int(kPrefillAttnMaxQueries);
        for (int n0 = 0; n0 < base_pap.N; n0 += max_q) {
            const int n_cur = std::min(max_q, base_pap.N - n0);
            gpu::PrefillAttn31BParams sub = base_pap;
            sub.start_position = base_pap.start_position + uint32_t(n0);
            sub.N = n_cur;
            attn->enqueue(q + size_t(n0) * q_stride, cache_s, w_k_norm, rope_freqs,
                          out + size_t(n0) * q_stride, sub, stream_, cache_v_dual);
        }
    }

    void run_q4blas_gate_up_gelu_fallback(const LayerWeights31B& lw,
                                          const float* in_x, float* out_gate, int rows) {
        if (pf_up_alias_ && pf_up_alias_rows_ > 0u) {
            const int step = int(pf_up_alias_rows_);
            for (int r0 = 0; r0 < rows; r0 += step) {
                const int rc = std::min(step, rows - r0);
                const float* x_sub = in_x + size_t(r0) * kH;
                float* g_sub = out_gate + size_t(r0) * kFfn;
                blas_->enqueue(lw.ffn_gate, x_sub, g_sub, size_t(rc), size_t(kFfn), size_t(kH), pf_status_, stream_);
                blas_->enqueue(lw.ffn_up, x_sub, pf_up_alias_, size_t(rc), size_t(kFfn), size_t(kH), pf_status_, stream_);
                gpu::gelu_gate_31b(g_sub, pf_up_alias_, g_sub, size_t(rc) * kFfn, stream_);
            }
        } else {
            gpu::q4_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, in_x, out_gate, int(kFfn), int(kH), rows, stream_);
        }
    }

    // Runs layer 59 (last global layer) for the single final token row (B = 1) after all N
    // rows' K have already been written into kv_[session][59]. Writes post-output_norm hidden
    // state directly into d_norm_.
    void run_l59_final_row_b1(uint32_t session, uint32_t last_pos,
                              const float* norm_last, const float* x_last,
                              void* base_k, void* base_v) {
        const auto& lw = layers_[kLayers - 1u];
        constexpr int dim = int(kGlobalDim);
        constexpr int kvh = int(kGlobalKvh);
        constexpr int q_cols = int(kQH) * dim;

        *h_prefill_last_pos_ = last_pos;
        hip_check(hipMemcpyAsync(d_positions_, h_prefill_last_pos_, sizeof(uint32_t),
                                 hipMemcpyHostToDevice, stream_));

        gpu::m31b::q4_gemv_b1_31b(lw.attn_q, norm_last, d_q_, q_cols, int(kH), stream_);
        gpu::q_norm_rope_mtp_31b(d_q_, lw.attn_q_norm, rope_freqs_, d_positions_,
                                 1, int(kQH), dim, kRmsEps, kRopeBaseGlobal, stream_);

        gpu::Attn31BParams ap{};
        ap.batch = 1;
        ap.query_heads = int(kQH);
        ap.kv_heads = kvh;
        ap.head_dim = dim;
        ap.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
        ap.position_upper_bound = last_pos + 1u;
        ap.window = 0u;
        ap.ring = false;
        ap.separate_caches = false;
        ap.exclusive_kv_end = false;
        ap.keqv = keqv_;
        ap.rope_base = kRopeBaseGlobal;
        if (use_paged_kv_) {
            ap.page_table = d_page_table_;
            ap.page_table_stride = max_logical_pages_;
            ap.sessions[0] = session;
        }
        gpu::decode_attn_global_keqv_31b(d_q_, base_k, lw.attn_k_norm, kv_k_fmt_,
                                         d_positions_, d_att_, d_attn_ws_, d_attn_ws_bytes_,
                                         ap, stream_, base_v, kv_v_fmt_);

        gpu::m31b::q4_gemv_b1_31b(lw.attn_output, d_att_, d_tmp_, int(kH), q_cols, stream_);
        gpu::post_attn_norm_dense_31b(d_tmp_, lw.post_attn_norm, x_last, lw.ffn_norm,
                                      d_x_, d_tmp_, 1, int(kH), kRmsEps, stream_);
        gpu::m31b::q4_gate_up_gelu_b1_31b(lw.ffn_gate, lw.ffn_up, d_tmp_, d_ffn_gate_,
                                         int(kFfn), int(kH), stream_);
        gpu::m31b::q4_gemv_b1_31b(lw.ffn_down, d_ffn_gate_, d_tmp_, int(kH), int(kFfn), stream_);
        gpu::ffn_finish_dense_31b(d_tmp_, lw.post_ffw_norm, d_x_, lw.layer_output_scale,
                                  output_norm_, d_x_, d_norm_, 1, int(kH), kRmsEps, stream_);
    }

    // Runs one chunked prefill tile (1 <= N <= pf_layout_.row_capacity <= 1024), with optional
    // intra-image bidirectional spans. Stages local KV into pf_stage_k_/pf_stage_v_ so the
    // permanent local ring stays at 1056 slots without any live-history overwrite!
    void run_chunked_prefill_tile(uint32_t session, uint32_t abs_start,
                                  std::span<const uint32_t> tokens,
                                  std::span<const ImageEmbeddingSpan> spans,
                                  uint32_t spans_base_offset,
                                  bool compute_logits,
                                  std::span<float> raw_logits,
                                  const PrefillLogitSink& logit_sink = {}) {
        const int N = int(tokens.size());
        const bool pure_img = (spans.size() == 1 &&
                               spans[0].token_offset == spans_base_offset &&
                               spans[0].token_count == uint32_t(N));
        if (!pure_img) {
            hip_check(hipMemcpyAsync(pf_tokens_, tokens.data(), size_t(N) * sizeof(uint32_t),
                                     hipMemcpyHostToDevice, stream_));
            gpu::embed_lookup_scaled_31b(embedding_, pf_tokens_, pf_x_, N, int(kVocab), int(kH),
                                         std::sqrt(float(kH)), stream_);
        }
        if (!spans.empty()) {
            copy_image_spans_into_x(pf_x_, spans_base_offset, spans);
        }

        gpu::rms_norm_31b(pf_x_, layers_[0].attn_norm, pf_norm_, N, int(kH), kRmsEps, stream_);

        const int32_t* sess_page_table = use_paged_kv_
            ? (d_page_table_ + size_t(session) * max_logical_pages_) : nullptr;

        const auto pf_prec = prefill_fast_fp16_ ? gpu::m31b::WmmaPrecision31B::fast_fp16
                                                : gpu::m31b::WmmaPrecision31B::two_pass;
        const gpu::m31b::Prefill31BOptions popts{pf_prec, pf_status_};
        const gpu::m31b::Verify31BOptions vopts{pf_prec, pf_status_};
        auto pf_gemm = [&](const void* w, const float* x, float* y, int out_m, int in_k) {
            if (use_prefill_wmma_ && N >= 16) {
                gpu::m31b::q4_prefill_gemm_31b(w, x, y, out_m, N, in_k, popts, stream_);
            } else if (use_prefill_wmma_) {
                gpu::m31b::q4_verify_gemm_31b(w, x, y, out_m, in_k, N, vopts, stream_);
            } else {
                blas_->enqueue(w, x, y, size_t(N), size_t(out_m), size_t(in_k), pf_status_, stream_);
            }
        };

        bool last_row_in_d_norm = false;
        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const bool full = is_global_layer(l);
            const int dim = full ? int(kGlobalDim) : int(kLocalDim);
            const int kvh = full ? int(kGlobalKvh) : int(kLocalKvh);
            const int q_cols = int(kQH) * dim;
            const int kv_cols = kvh * dim;

            void* base_k = kv_[session][l].first;
            void* base_v = kv_[session][l].second;

            // [P4] L59 prefill tail skip (gated on dump_dir.empty()):
            // Non-final chunks only populate kv_[session][59] (needed by future chunks & MTP).
            // Final chunk populates kv_[session][59] for all N rows, then runs Q/Attn/O/FFN
            // ONLY on the final row N-1 (B=1).
            if (l + 1u == kLayers && options_.dump_dir.empty() && !logit_sink) {
                pf_gemm(lw.attn_k, pf_norm_, pf_k_, kv_cols, int(kH));
                gpu::KvStore31BParams kp{};
                kp.batch = N;
                kp.query_heads = 0;
                kp.kv_heads = kvh;
                kp.head_dim = dim;
                kp.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
                kp.start_position = abs_start;
                kp.ring = false;
                kp.stage_write = false;
                kp.separate_caches = false;
                kp.keqv = keqv_;
                kp.k_fmt = kv_k_fmt_;
                kp.v_fmt = kv_v_fmt_;
                kp.eps = kRmsEps;
                kp.rope_base = kRopeBaseGlobal;
                if (use_paged_kv_) {
                    kp.page_table = d_page_table_;
                    kp.page_table_stride = max_logical_pages_;
                    kp.sessions[0] = session;
                }
                gpu::qkv_norm_rope_kvstore_global_keqv_31b(nullptr, pf_k_,
                                                           lw.attn_q_norm, lw.attn_k_norm,
                                                           rope_freqs_, base_k, base_v,
                                                           nullptr, kp, stream_);
                if (!compute_logits) {
                    break;
                }
                const float* norm_last = pf_norm_ + size_t(N - 1) * kH;
                const float* x_last = pf_x_ + size_t(N - 1) * kH;
                const uint32_t last_pos = abs_start + uint32_t(N - 1);
                run_l59_final_row_b1(session, last_pos, norm_last, x_last, base_k, base_v);
                last_row_in_d_norm = true;
                break;
            }

            if (use_prefill_wmma_) {
                gpu::m31b::QkvProj31B qkv{};
                qkv.w_q = lw.attn_q;
                qkv.w_k = lw.attn_k;
                qkv.w_v = full ? nullptr : lw.attn_v;
                qkv.y_q = pf_q_;
                qkv.y_k = pf_k_;
                qkv.y_v = full ? nullptr : pf_v_;
                qkv.rows_q = q_cols;
                qkv.rows_k = kv_cols;
                qkv.rows_v = full ? 0 : kv_cols;
                if (N >= 16) {
                    gpu::m31b::q4_prefill_qkv_31b(qkv, pf_norm_, N, int(kH), popts, stream_);
                } else {
                    gpu::m31b::q4_verify_qkv_31b(qkv, pf_norm_, int(kH), N, vopts, stream_);
                }
            } else {
                pf_gemm(lw.attn_q, pf_norm_, pf_q_, q_cols, int(kH));
                pf_gemm(lw.attn_k, pf_norm_, pf_k_, kv_cols, int(kH));
                if (!full) {
                    pf_gemm(lw.attn_v, pf_norm_, pf_v_, kv_cols, int(kH));
                }
            }

            gpu::KvStore31BParams kp{};
            kp.batch = N;
            kp.query_heads = int(kQH);
            kp.kv_heads = kvh;
            kp.head_dim = dim;
            kp.start_position = abs_start;
            kp.separate_caches = false;
            kp.k_fmt = kv_k_fmt_;
            kp.v_fmt = kv_v_fmt_;
            kp.eps = kRmsEps;

            gpu::PrefillAttn31BParams pap{};
            pap.query_heads = int(kQH);
            pap.kv_heads = kvh;
            pap.head_dim = dim;
            pap.start_position = abs_start;
            pap.N = N;
            pap.kv_end = abs_start + uint32_t(N);
            pap.k_fmt = kv_k_fmt_;
            pap.v_fmt = kv_v_fmt_;

            if (!full) {
                kp.capacity = uint32_t(N);
                kp.ring = false;
                kp.stage_write = true;
                kp.keqv = false;
                kp.rope_base = kRopeBaseLocal;
                gpu::qkv_norm_rope_kvstore_local_31b(pf_q_, pf_k_, pf_v_,
                                                     lw.attn_q_norm, lw.attn_k_norm,
                                                     pf_stage_k_, pf_stage_v_,
                                                     nullptr, kp, stream_);

                pap.kv_begin = local_attention_begin_31b(abs_start);
                pap.capacity = local_cap_;
                pap.window = kWindow;
                pap.ring = true;
                pap.keqv = false;
                pap.rope_base = kRopeBaseLocal;
                pap.stage_k = pf_stage_k_;
                pap.stage_v = pf_stage_v_;
                pap.stage_begin = abs_start;
                pap.stage_count = uint32_t(N);
                pap.bidir_span_count = uint32_t(spans.size());
                for (size_t si = 0; si < spans.size(); ++si) {
                    const uint32_t s_abs = abs_start + (spans[si].token_offset - spans_base_offset);
                    pap.bidir_spans[si] = {s_abs, s_abs + spans[si].token_count};
                }
                enqueue_local_attn_subtiled(blas_local_attn_.get(), pf_q_, base_k, base_v, pf_att_, pap);
                gpu::kv_commit_staged_to_cache(pf_stage_k_, pf_stage_v_, base_k, base_v,
                                               kv_k_fmt_, kv_v_fmt_, int(kLocalKvh), int(kLocalDim),
                                               0u, abs_start, uint32_t(N), local_cap_, true, stream_);
            } else {
                kp.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
                kp.ring = false;
                kp.stage_write = false;
                kp.keqv = keqv_;
                kp.rope_base = kRopeBaseGlobal;
                if (use_paged_kv_) {
                    kp.page_table = d_page_table_;
                    kp.page_table_stride = max_logical_pages_;
                    kp.sessions[0] = session;
                }
                gpu::qkv_norm_rope_kvstore_global_keqv_31b(pf_q_, pf_k_,
                                                           lw.attn_q_norm, lw.attn_k_norm,
                                                           rope_freqs_, base_k, base_v,
                                                           nullptr, kp, stream_);

                pap.kv_begin = 0u;
                pap.capacity = kp.capacity;
                pap.window = 0u;
                pap.ring = false;
                pap.keqv = keqv_;
                pap.rope_base = kRopeBaseGlobal;
                pap.page_table = sess_page_table;
                enqueue_global_attn_subtiled(blas_global_attn_.get(), pf_q_, base_k,
                                             lw.attn_k_norm, rope_freqs_, pf_att_, pap, base_v);
            }

            pf_gemm(lw.attn_output, pf_att_, pf_tmp_, int(kH), q_cols);
            gpu::post_attn_norm_dense_31b(pf_tmp_, lw.post_attn_norm, pf_x_, lw.ffn_norm,
                                          pf_x_, pf_tmp_, N, int(kH), kRmsEps, stream_);

            if (use_prefill_wmma_ && N >= 16) {
                gpu::m31b::q4_prefill_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, pf_tmp_, pf_gate_,
                                                       int(kFfn), N, int(kH), popts, stream_);
            } else if (use_prefill_wmma_) {
                gpu::m31b::q4_verify_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, pf_tmp_, pf_gate_,
                                                     int(kFfn), int(kH), N, vopts, stream_);
            } else {
                run_q4blas_gate_up_gelu_fallback(lw, pf_tmp_, pf_gate_, N);
            }
            pf_gemm(lw.ffn_down, pf_gate_, pf_tmp_, int(kH), int(kFfn));

            const float* next_norm_w = (l + 1u < kLayers) ? layers_[l + 1u].attn_norm : output_norm_;
            gpu::ffn_finish_dense_31b(pf_tmp_, lw.post_ffw_norm, pf_x_, lw.layer_output_scale,
                                      next_norm_w, pf_x_, pf_norm_, N, int(kH), kRmsEps, stream_);
        }

        if (compute_logits) {
            if (logit_sink) {
                std::vector<float> row_logits(kVocab);
                for (int row = 0; row < N; ++row) {
                    const float* hidden = pf_norm_ + size_t(row) * kH;
                    gpu::m31b::q4_gemv_b1_31b(embedding_, hidden, d_logit_, int(kVocab), int(kH), stream_);
                    hip_check(hipMemcpyAsync(row_logits.data(), d_logit_, kVocab * sizeof(float),
                                             hipMemcpyDeviceToHost, stream_));
                    hip_check(hipStreamSynchronize(stream_));
                    logit_sink(row_logits);
                }
            }
            if (!last_row_in_d_norm) {
                const float* h_last = pf_norm_ + size_t(N - 1) * kH;
                hip_check(hipMemcpyAsync(d_norm_, h_last, kH * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            }
            save_pending_hidden_from_row(session, d_norm_);
            if (!logit_sink) {
                gpu::m31b::q4_gemv_b1_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), stream_);
            }
            const uint32_t last_pos = abs_start + uint32_t(N - 1);
            if (!options_.dump_dir.empty()) {
                dump_tensor(last_pos, "final_hidden.f32", d_norm_, kH);
                dump_tensor(last_pos, "raw_logits.f32", d_logit_, kVocab);
                dump_tensor(last_pos, "logits.f32", d_logit_, kVocab, true);
            }
            select_logits(1, nullptr, last_pos, raw_logits);
        }
    }

    // Runs an atomic multimodal span (e.g. 560/1120 soft tokens + optional coalesced text)
    // layer-by-layer using mm_staging_buf_ so every image token sees bidirectional K/V over
    // the full image span without overflowing or overwriting the 1056-slot local ring.
    void run_atomic_multimodal_span(uint32_t session, uint32_t abs_start,
                                    std::span<const uint32_t> tokens,
                                    const uint32_t* host_positions,
                                    std::span<const ImageEmbeddingSpan> spans,
                                    uint32_t spans_base_offset,
                                    bool compute_logits,
                                    std::span<float> raw_logits) {
        const uint32_t L = uint32_t(tokens.size());
        if (L > mm_staging_tokens_) {
            throw std::runtime_error("atomic multimodal span exceeds preallocated staging capacity");
        }
        const bool chunked = (pf_layout_.row_capacity > 0);
        const uint32_t subtile = chunked ? pf_layout_.row_capacity : 1u;
        const size_t local_k_tok_b = kv_token_bytes(kv_k_fmt_, kLocalKvh, kLocalDim);
        const size_t local_v_tok_b = kv_token_bytes(kv_v_fmt_, kLocalKvh, kLocalDim);

        hip_check(hipMemcpyAsync(mm_tokens_, tokens.data(), size_t(L) * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, stream_));
        gpu::embed_lookup_scaled_31b(embedding_, mm_tokens_, mm_x_, int(L), int(kVocab), int(kH),
                                     std::sqrt(float(kH)), stream_);
        copy_image_spans_into_x(mm_x_, spans_base_offset, spans);
        // Reuse mm_tokens_ to hold absolute device positions [abs_start .. abs_start + L) for Q-RoPE.
        hip_check(hipMemcpyAsync(mm_tokens_, host_positions, size_t(L) * sizeof(uint32_t),
                                 hipMemcpyHostToDevice, stream_));

        const int32_t* sess_page_table = use_paged_kv_
            ? (d_page_table_ + size_t(session) * max_logical_pages_) : nullptr;

        const auto pf_prec = prefill_fast_fp16_ ? gpu::m31b::WmmaPrecision31B::fast_fp16
                                                : gpu::m31b::WmmaPrecision31B::two_pass;
        const gpu::m31b::Prefill31BOptions popts{pf_prec, pf_status_};
        const gpu::m31b::Verify31BOptions vopts{pf_prec, pf_status_};
        auto proj = [&](const void* w, const float* x, float* y, int rows, int out_rows, int in_cols) {
            if (chunked && use_prefill_wmma_ && rows >= 16) {
                gpu::m31b::q4_prefill_gemm_31b(w, x, y, out_rows, rows, in_cols, popts, stream_);
            } else if (chunked && use_prefill_wmma_) {
                gpu::m31b::q4_verify_gemm_31b(w, x, y, out_rows, in_cols, rows, vopts, stream_);
            } else if (chunked) {
                blas_->enqueue(w, x, y, size_t(rows), size_t(out_rows), size_t(in_cols), pf_status_, stream_);
            } else if (rows == 1) {
                gpu::m31b::q4_gemv_b1_31b(w, x, y, out_rows, in_cols, stream_);
            } else {
                gpu::q4_matvec_batch_31b(w, x, y, out_rows, in_cols, rows, stream_);
            }
        };

        float* work_norm = chunked ? pf_norm_ : d_norm_;
        float* work_q = chunked ? pf_q_ : d_q_;
        float* work_k = chunked ? pf_k_ : d_k_;
        float* work_v = chunked ? pf_v_ : d_v_;
        float* work_att = chunked ? pf_att_ : d_att_;
        float* work_tmp = chunked ? pf_tmp_ : d_tmp_;
        float* work_gate = chunked ? pf_gate_ : d_ffn_gate_;
        gpu::BlasLocalAttn31B* local_attn = chunked ? blas_local_attn_.get() : mm_seq_local_attn_.get();

        bool last_row_in_d_norm = false;
        for (uint32_t l = 0; l < kLayers; ++l) {
            const auto& lw = layers_[l];
            const bool full = is_global_layer(l);
            const int dim = full ? int(kGlobalDim) : int(kLocalDim);
            const int kvh = full ? int(kGlobalKvh) : int(kLocalKvh);
            const int q_cols = int(kQH) * dim;
            const int kv_cols = kvh * dim;
            void* base_k = kv_[session][l].first;
            void* base_v = kv_[session][l].second;

            if (!full) {
                // Sub-pass 1: materialize all L local K/V into mm_stage_k_ / mm_stage_v_.
                for (uint32_t b = 0; b < L; b += subtile) {
                    const int c = int(std::min<uint32_t>(subtile, L - b));
                    float* x_sub = mm_x_ + size_t(b) * kH;
                    gpu::rms_norm_31b(x_sub, lw.attn_norm, work_norm, c, int(kH), kRmsEps, stream_);
                    if (chunked && use_prefill_wmma_) {
                        gpu::m31b::QkvProj31B kv2{};
                        kv2.w_q = lw.attn_k;
                        kv2.w_k = lw.attn_v;
                        kv2.y_q = work_k;
                        kv2.y_k = work_v;
                        kv2.rows_q = kv_cols;
                        kv2.rows_k = kv_cols;
                        if (c >= 16) {
                            gpu::m31b::q4_prefill_qkv_31b(kv2, work_norm, c, int(kH), popts, stream_);
                        } else {
                            gpu::m31b::q4_verify_qkv_31b(kv2, work_norm, int(kH), c, vopts, stream_);
                        }
                    } else {
                        proj(lw.attn_k, work_norm, work_k, c, kv_cols, int(kH));
                        proj(lw.attn_v, work_norm, work_v, c, kv_cols, int(kH));
                    }
                    gpu::KvStore31BParams kp{};
                    kp.batch = c;
                    kp.query_heads = int(kQH);
                    kp.kv_heads = kvh;
                    kp.head_dim = dim;
                    kp.capacity = uint32_t(c);
                    kp.start_position = abs_start + b;
                    kp.ring = false;
                    kp.stage_write = true;
                    kp.separate_caches = false;
                    kp.keqv = false;
                    kp.k_fmt = kv_k_fmt_;
                    kp.v_fmt = kv_v_fmt_;
                    kp.eps = kRmsEps;
                    kp.rope_base = kRopeBaseLocal;
                    void* dst_sk = static_cast<unsigned char*>(mm_stage_k_) + size_t(b) * local_k_tok_b;
                    void* dst_sv = static_cast<unsigned char*>(mm_stage_v_) + size_t(b) * local_v_tok_b;
                    gpu::qkv_norm_rope_kvstore_local_31b(nullptr, work_k, work_v,
                                                         lw.attn_q_norm, lw.attn_k_norm,
                                                         dst_sk, dst_sv, nullptr, kp, stream_);
                }
                // Sub-pass 2: bidirectional local attention over [ring history + full mm_stage] + FFN.
                for (uint32_t b = 0; b < L; b += subtile) {
                    const int c = int(std::min<uint32_t>(subtile, L - b));
                    const uint32_t sub_pos = abs_start + b;
                    float* x_sub = mm_x_ + size_t(b) * kH;
                    gpu::rms_norm_31b(x_sub, lw.attn_norm, work_norm, c, int(kH), kRmsEps, stream_);
                    proj(lw.attn_q, work_norm, work_q, c, q_cols, int(kH));
                    gpu::q_norm_rope_mtp_31b(work_q, lw.attn_q_norm, nullptr, mm_tokens_ + b,
                                             c, int(kQH), dim, kRmsEps, kRopeBaseLocal, stream_);

                    gpu::PrefillAttn31BParams pap{};
                    pap.query_heads = int(kQH);
                    pap.kv_heads = kvh;
                    pap.head_dim = dim;
                    pap.start_position = sub_pos;
                    pap.N = c;
                    pap.kv_begin = local_attention_begin_31b(sub_pos);
                    pap.kv_end = abs_start + L;
                    pap.capacity = local_cap_;
                    pap.window = kWindow;
                    pap.ring = true;
                    pap.keqv = false;
                    pap.rope_base = kRopeBaseLocal;
                    pap.k_fmt = kv_k_fmt_;
                    pap.v_fmt = kv_v_fmt_;
                    pap.stage_k = mm_stage_k_;
                    pap.stage_v = mm_stage_v_;
                    pap.stage_begin = abs_start;
                    pap.stage_count = L;
                    pap.bidir_span_count = uint32_t(spans.size());
                    for (size_t si = 0; si < spans.size(); ++si) {
                        const uint32_t s_abs = abs_start + (spans[si].token_offset - spans_base_offset);
                        pap.bidir_spans[si] = {s_abs, s_abs + spans[si].token_count};
                    }
                    enqueue_local_attn_subtiled(local_attn, work_q, base_k, base_v, work_att, pap);

                    proj(lw.attn_output, work_att, work_tmp, c, int(kH), q_cols);
                    gpu::post_attn_norm_dense_31b(work_tmp, lw.post_attn_norm, x_sub, lw.ffn_norm,
                                                  x_sub, work_tmp, c, int(kH), kRmsEps, stream_);
                    if (chunked && use_prefill_wmma_ && c >= 16) {
                        gpu::m31b::q4_prefill_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                               int(kFfn), c, int(kH), popts, stream_);
                    } else if (chunked && use_prefill_wmma_) {
                        gpu::m31b::q4_verify_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                             int(kFfn), int(kH), c, vopts, stream_);
                    } else if (chunked) {
                        run_q4blas_gate_up_gelu_fallback(lw, work_tmp, work_gate, c);
                    } else if (c == 1) {
                        gpu::m31b::q4_gate_up_gelu_b1_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                         int(kFfn), int(kH), stream_);
                    } else {
                        gpu::q4_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                 int(kFfn), int(kH), c, stream_);
                    }
                    proj(lw.ffn_down, work_gate, work_tmp, c, int(kH), int(kFfn));
                    gpu::ffn_finish_dense_31b(work_tmp, lw.post_ffw_norm, x_sub, lw.layer_output_scale,
                                              nullptr, x_sub, nullptr, c, int(kH), kRmsEps, stream_);
                }
                // Sub-pass 3: commit last min(L, local_cap_) staged local KV entries into the ring.
                const uint32_t keep = std::min<uint32_t>(L, local_cap_);
                const uint32_t src_off = L - keep;
                gpu::kv_commit_staged_to_cache(mm_stage_k_, mm_stage_v_, base_k, base_v,
                                               kv_k_fmt_, kv_v_fmt_, int(kLocalKvh), int(kLocalDim),
                                               src_off, abs_start + src_off, keep, local_cap_, true, stream_);
            } else if (l + 1u == kLayers && options_.dump_dir.empty()) {
                // [P4] L59 tail skip for atomic multimodal span: populate kv_[session][59] for all L rows,
                // and run Q/Attn/O/FFN ONLY on the final row L-1 when compute_logits == true.
                for (uint32_t b = 0; b < L; b += subtile) {
                    const int c = int(std::min<uint32_t>(subtile, L - b));
                    const uint32_t sub_pos = abs_start + b;
                    float* x_sub = mm_x_ + size_t(b) * kH;
                    gpu::rms_norm_31b(x_sub, lw.attn_norm, work_norm, c, int(kH), kRmsEps, stream_);
                    proj(lw.attn_k, work_norm, work_k, c, kv_cols, int(kH));
                    gpu::KvStore31BParams kp{};
                    kp.batch = c;
                    kp.query_heads = 0;
                    kp.kv_heads = kvh;
                    kp.head_dim = dim;
                    kp.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
                    kp.start_position = sub_pos;
                    kp.ring = false;
                    kp.stage_write = false;
                    kp.separate_caches = false;
                    kp.keqv = keqv_;
                    kp.k_fmt = kv_k_fmt_;
                    kp.v_fmt = kv_v_fmt_;
                    kp.eps = kRmsEps;
                    kp.rope_base = kRopeBaseGlobal;
                    if (use_paged_kv_) {
                        kp.page_table = d_page_table_;
                        kp.page_table_stride = max_logical_pages_;
                        kp.sessions[0] = session;
                    }
                    gpu::qkv_norm_rope_kvstore_global_keqv_31b(nullptr, work_k,
                                                               lw.attn_q_norm, lw.attn_k_norm,
                                                               rope_freqs_, base_k, base_v,
                                                               nullptr, kp, stream_);
                }
                if (compute_logits) {
                    const float* x_last = mm_x_ + size_t(L - 1u) * kH;
                    gpu::rms_norm_31b(x_last, lw.attn_norm, d_norm_, 1, int(kH), kRmsEps, stream_);
                    run_l59_final_row_b1(session, abs_start + L - 1u, d_norm_, x_last, base_k, base_v);
                    last_row_in_d_norm = true;
                }
                break;
            } else {
                // Global layers are strictly causal even inside image spans.
                for (uint32_t b = 0; b < L; b += subtile) {
                    const int c = int(std::min<uint32_t>(subtile, L - b));
                    const uint32_t sub_pos = abs_start + b;
                    float* x_sub = mm_x_ + size_t(b) * kH;
                    gpu::rms_norm_31b(x_sub, lw.attn_norm, work_norm, c, int(kH), kRmsEps, stream_);
                    if (chunked && use_prefill_wmma_) {
                        gpu::m31b::QkvProj31B qk{};
                        qk.w_q = lw.attn_q;
                        qk.w_k = lw.attn_k;
                        qk.y_q = work_q;
                        qk.y_k = work_k;
                        qk.rows_q = q_cols;
                        qk.rows_k = kv_cols;
                        if (c >= 16) {
                            gpu::m31b::q4_prefill_qkv_31b(qk, work_norm, c, int(kH), popts, stream_);
                        } else {
                            gpu::m31b::q4_verify_qkv_31b(qk, work_norm, int(kH), c, vopts, stream_);
                        }
                    } else {
                        proj(lw.attn_q, work_norm, work_q, c, q_cols, int(kH));
                        proj(lw.attn_k, work_norm, work_k, c, kv_cols, int(kH));
                    }

                    gpu::KvStore31BParams kp{};
                    kp.batch = c;
                    kp.query_heads = int(kQH);
                    kp.kv_heads = kvh;
                    kp.head_dim = dim;
                    kp.capacity = use_paged_kv_ ? global_pool_tokens_ : options_.context;
                    kp.start_position = sub_pos;
                    kp.ring = false;
                    kp.stage_write = false;
                    kp.separate_caches = false;
                    kp.keqv = keqv_;
                    kp.k_fmt = kv_k_fmt_;
                    kp.v_fmt = kv_v_fmt_;
                    kp.eps = kRmsEps;
                    kp.rope_base = kRopeBaseGlobal;
                    if (use_paged_kv_) {
                        kp.page_table = d_page_table_;
                        kp.page_table_stride = max_logical_pages_;
                        kp.sessions[0] = session;
                    }
                    gpu::qkv_norm_rope_kvstore_global_keqv_31b(work_q, work_k,
                                                               lw.attn_q_norm, lw.attn_k_norm,
                                                               rope_freqs_, base_k, base_v,
                                                               nullptr, kp, stream_);

                    if (chunked) {
                        gpu::PrefillAttn31BParams pap{};
                        pap.query_heads = int(kQH);
                        pap.kv_heads = kvh;
                        pap.head_dim = dim;
                        pap.start_position = sub_pos;
                        pap.N = c;
                        pap.kv_begin = 0u;
                        pap.kv_end = sub_pos + uint32_t(c);
                        pap.capacity = kp.capacity;
                        pap.window = 0u;
                        pap.ring = false;
                        pap.keqv = keqv_;
                        pap.rope_base = kRopeBaseGlobal;
                        pap.k_fmt = kv_k_fmt_;
                        pap.v_fmt = kv_v_fmt_;
                        pap.page_table = sess_page_table;
                        enqueue_global_attn_subtiled(blas_global_attn_.get(), work_q, base_k,
                                                     lw.attn_k_norm, rope_freqs_, work_att, pap, base_v);
                    } else {
                        gpu::Attn31BParams ap{};
                        ap.batch = 1;
                        ap.query_heads = int(kQH);
                        ap.kv_heads = kvh;
                        ap.head_dim = dim;
                        ap.capacity = kp.capacity;
                        ap.position_upper_bound = sub_pos + 1u;
                        ap.window = 0u;
                        ap.ring = false;
                        ap.separate_caches = false;
                        ap.keqv = keqv_;
                        ap.rope_base = kRopeBaseGlobal;
                        ap.page_table = kp.page_table;
                        ap.page_table_stride = kp.page_table_stride;
                        ap.sessions[0] = session;
                        gpu::decode_attn_global_keqv_31b(work_q, base_k, lw.attn_k_norm, kv_k_fmt_,
                                                         mm_tokens_ + b, work_att, d_attn_ws_,
                                                         d_attn_ws_bytes_, ap, stream_, base_v, kv_v_fmt_);
                    }

                    proj(lw.attn_output, work_att, work_tmp, c, int(kH), q_cols);
                    gpu::post_attn_norm_dense_31b(work_tmp, lw.post_attn_norm, x_sub, lw.ffn_norm,
                                                  x_sub, work_tmp, c, int(kH), kRmsEps, stream_);
                    if (chunked && use_prefill_wmma_ && c >= 16) {
                        gpu::m31b::q4_prefill_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                               int(kFfn), c, int(kH), popts, stream_);
                    } else if (chunked && use_prefill_wmma_) {
                        gpu::m31b::q4_verify_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                             int(kFfn), int(kH), c, vopts, stream_);
                    } else if (chunked) {
                        run_q4blas_gate_up_gelu_fallback(lw, work_tmp, work_gate, c);
                    } else if (c == 1) {
                        gpu::m31b::q4_gate_up_gelu_b1_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                         int(kFfn), int(kH), stream_);
                    } else {
                        gpu::q4_gate_up_gelu_31b(lw.ffn_gate, lw.ffn_up, work_tmp, work_gate,
                                                 int(kFfn), int(kH), c, stream_);
                    }
                    proj(lw.ffn_down, work_gate, work_tmp, c, int(kH), int(kFfn));
                    gpu::ffn_finish_dense_31b(work_tmp, lw.post_ffw_norm, x_sub, lw.layer_output_scale,
                                              nullptr, x_sub, nullptr, c, int(kH), kRmsEps, stream_);
                }
            }
        }

        if (compute_logits) {
            if (!last_row_in_d_norm) {
                const float* last_x = mm_x_ + size_t(L - 1u) * kH;
                gpu::rms_norm_31b(last_x, output_norm_, d_norm_, 1, int(kH), kRmsEps, stream_);
            }
            save_pending_hidden_from_row(session, d_norm_);
            gpu::m31b::q4_gemv_b1_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), stream_);
            select_logits(1, nullptr, abs_start + L - 1u, raw_logits);
        }
    }

    void run_text_tokens_internal(uint32_t session, uint32_t start_pos,
                                  std::span<const uint32_t> tokens,
                                  const uint32_t* host_positions,
                                  bool compute_final_logits,
                                  std::span<float> raw_logits,
                                  const PrefillLogitSink& logit_sink = {}) {
        if (pf_layout_.row_capacity > 0) {
            const size_t tile = pf_layout_.row_capacity;
            for (size_t off = 0; off < tokens.size(); off += tile) {
                const size_t count = std::min<size_t>(tile, tokens.size() - off);
                const bool want = compute_final_logits && (off + count == tokens.size());
                // For very small text tiles (N <= 8), single-weight-read Q4 matvec avoids
                // Q4Blas31B full-weight FP16 dequant traffic (~14x faster on short prompts).
                // Reads directly from caller-retained tokens/host_positions so back-to-back
                // short segments in prefill_multimodal never overwrite in-flight H2D buffers.
                if (count <= kMaxBatch && options_.dump_dir.empty() && !logit_sink) {
                    const uint32_t sub_start = start_pos + uint32_t(off);
                    hip_check(hipMemcpyAsync(d_tokens_, tokens.data() + off,
                                             count * sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
                    hip_check(hipMemcpyAsync(d_positions_, host_positions + off,
                                             count * sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
                    const auto pf_prec = prefill_fast_fp16_ ? gpu::m31b::WmmaPrecision31B::fast_fp16
                                                            : gpu::m31b::WmmaPrecision31B::two_pass;
                    run_verify_layers(session, int(count), sub_start + uint32_t(count),
                                      use_verify_wmma_ && (count >= 2u), pf_prec,
                                      /*compute_all_logits=*/false, /*is_tree=*/false,
                                      /*fused_greedy_argmax=*/false,
                                      d_tokens_, d_positions_, nullptr, nullptr);
                    if (want) {
                        const float* h_last = d_norm_ + (count - 1) * kH;
                        if (count > 1) {
                            hip_check(hipMemcpyAsync(d_norm_, h_last, kH * sizeof(float),
                                                     hipMemcpyDeviceToDevice, stream_));
                        }
                        save_pending_hidden_from_row(session, d_norm_);
                        gpu::m31b::q4_gemv_b1_31b(embedding_, d_norm_, d_logit_, int(kVocab), int(kH), stream_);
                        select_logits(1, nullptr, sub_start + uint32_t(count - 1), raw_logits);
                    }
                } else {
                    run_chunked_prefill_tile(session, start_pos + uint32_t(off),
                                             tokens.subspan(off, count), {}, 0u, want,
                                             want ? raw_logits : std::span<float>{}, logit_sink);
                }
            }
        } else {
            for (size_t off = 0; off < tokens.size(); ++off) {
                const uint32_t tok = tokens[off];
                const uint32_t pos = start_pos + uint32_t(off);
                const bool want = compute_final_logits && (off + 1 == tokens.size());
                const DecodeInput in{session, tok};
                h_tokens_[0] = tok;
                h_positions_[0] = pos;
                hip_check(hipMemcpyAsync(d_tokens_, h_tokens_, sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
                hip_check(hipMemcpyAsync(d_positions_, h_positions_, sizeof(uint32_t), hipMemcpyHostToDevice, stream_));
                hip_check(hipStreamSynchronize(stream_));
                const uint32_t saved_pos = positions_[session];
                positions_[session] = pos;
                try {
                    run_decode_layers_and_select(std::span(&in, 1), pos + 1u, want,
                                                 want ? raw_logits : std::span<float>{});
                } catch (...) {
                    positions_[session] = saved_pos;
                    throw;
                }
                positions_[session] = saved_pos;
                if (want) save_pending_hidden_from_row(session, d_norm_);
            }
        }
    }

    uint32_t append_text(uint32_t session, std::span<const uint32_t> tokens,
                         bool use_prefill, std::span<float> raw_logits,
                         const PrefillLogitSink& logit_sink = {}) {
        require_healthy();
        if (!raw_logits.empty() && raw_logits.size() != kVocab) {
            throw std::invalid_argument("prefill logits must match vocabulary size");
        }
        if (session >= positions_.size()) throw std::out_of_range("session ID");
        flush_mtp_lookahead(session);
        if (!use_prefill && tokens.size() == 1) {
            return step_target_single(session, tokens[0]);
        }
        if (failed_sessions_[session]) throw std::logic_error("session execution failed; reset required");
        const uint32_t start = positions_[session];
        validate_request(options_.context - start, tokens, 0);
        const std::pair<uint32_t, uint32_t> page_req{session, start + uint32_t(tokens.size())};
        ensure_global_pages_batch(std::span(&page_req, 1));

        valid_logits_ = false;
        batch_rows_ = 0;
        pending_h_valid_[session] = false;
        record_recent_tokens(session, tokens);

        std::vector<uint32_t> host_starts;
        if (pf_layout_.row_capacity > 0) {
            host_starts.resize(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) host_starts[i] = start + uint32_t(i);
        }

        try {
            const uint32_t one_session = session;
            (void)prepare_sampling_rows(std::span<const uint32_t>(&one_session, 1));
            if (pf_layout_.row_capacity > 0 && pf_status_) {
                hip_check(hipMemsetAsync(pf_status_, 0, sizeof(uint32_t), stream_));
            }
            run_text_tokens_internal(session, start, tokens, host_starts.data(), true, raw_logits, logit_sink);

            *h_chosen_ = -1;
            *h_status_ = 0u;
            hip_check(hipMemcpyAsync(h_chosen_, d_next_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            if (pf_status_) {
                hip_check(hipMemcpyAsync(h_status_, pf_status_, sizeof(uint32_t), hipMemcpyDeviceToHost, stream_));
            }
            hip_check(hipStreamSynchronize(stream_));
            check_prefill_status_host(*h_status_);
            const int32_t chosen = *h_chosen_;
            if (chosen < 0 || chosen >= int32_t(kVocab)) throw std::runtime_error("nonfinite model logits");
            const uint32_t np = start + uint32_t(tokens.size());
            positions_[session] = np;
            advance_local_ring_watermark(session, np);
            valid_logits_ = true;
            batch_rows_ = 1;
            return uint32_t(chosen);
        } catch (...) {
            failed_sessions_[session] = true;
            (void)hipStreamSynchronize(stream_);
            throw;
        }
    }

    ModelOptions options_;
    ModelInspection plan_;
    hipStream_t stream_ = nullptr;
    std::atomic<bool> corrupted_{false};

    DevBuffer weights_;
    const void* embedding_ = nullptr;
    const float* output_norm_ = nullptr;
    const float* rope_freqs_ = nullptr;
    std::array<LayerWeights31B, kLayers> layers_{};

    KvFormat kv_k_fmt_ = KvFormat::f16;
    KvFormat kv_v_fmt_ = KvFormat::f16;
    bool keqv_ = true;
    uint32_t local_cap_ = kLocalRingCap;
    bool use_paged_kv_ = false;
    uint32_t global_pool_pages_ = 0;
    uint32_t global_pool_tokens_ = 0;
    uint32_t max_logical_pages_ = 0;
    DevBuffer kv_arena_;
    std::vector<std::array<std::pair<void*, void*>, kLayers>> kv_;
    std::array<std::pair<void*, void*>, kGlobalLayers> global_pool_kv_{};
    int32_t* d_page_table_ = nullptr;
    std::vector<int32_t> free_global_pages_;
    std::vector<std::vector<int32_t>> session_global_pages_;

    DecodeWorkspaceLayout31B dec_layout_{};
    DevBuffer decode_work_;
    float *d_x_ = nullptr, *d_norm_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr;
    _Float16* d_norm_fp16_ = nullptr;
    float *d_att_ = nullptr, *d_tmp_ = nullptr, *d_ffn_gate_ = nullptr;
    float *d_logit_ = nullptr, *d_pending_h_ = nullptr;
    uint32_t *d_tokens_ = nullptr, *d_positions_ = nullptr;
    int32_t* d_next_ = nullptr;
    uint16_t* d_tree_mask_ = nullptr;
    uint32_t* d_tree_kv_base_ = nullptr;
    void** d_kv_ptrs_ = nullptr;
    void* d_attn_ws_ = nullptr;
    size_t d_attn_ws_bytes_ = 0;

    DevBuffer sample_state_buf_;
    gpu::SampleConfig* device_sample_cfgs_ = nullptr;
    uint32_t* device_pen_ids_ = nullptr;
    uint32_t* device_pen_counts_ = nullptr;
    uint32_t* device_pen_lens_ = nullptr;
    float *device_pen_rp_ = nullptr, *device_pen_pp_ = nullptr, *device_pen_fp_ = nullptr;

    PinnedBuffer pinned_host_work_;
    uint32_t* h_tokens_ = nullptr;
    uint32_t* h_positions_ = nullptr;
    int32_t* h_chosen_ = nullptr;
    uint16_t* h_tree_mask_ = nullptr;
    uint32_t* h_tree_kv_base_ = nullptr;
    uint32_t* h_status_ = nullptr;
    uint32_t* h_prefill_last_pos_ = nullptr;
    gpu::SampleConfig* h_sample_cfgs_ = nullptr;
    uint32_t* h_pen_ids_ = nullptr;
    uint32_t* h_pen_counts_ = nullptr;
    uint32_t* h_pen_lens_ = nullptr;
    float *h_pen_rp_ = nullptr, *h_pen_pp_ = nullptr, *h_pen_fp_ = nullptr;
    bool active_dynamic_sampling_ = false;

    PrefillLaneLayout31B pf_layout_{};
    DevBuffer prefill_work_;
    float *pf_x_ = nullptr, *pf_norm_ = nullptr, *pf_q_ = nullptr, *pf_k_ = nullptr, *pf_v_ = nullptr;
    float *pf_att_ = nullptr, *pf_tmp_ = nullptr, *pf_gate_ = nullptr, *pf_up_alias_ = nullptr;
    uint32_t pf_up_alias_rows_ = 0;
    uint32_t *pf_tokens_ = nullptr, *pf_status_ = nullptr;
    void *pf_stage_k_ = nullptr, *pf_stage_v_ = nullptr;
    std::unique_ptr<gpu::Q4Blas31B> blas_;
    std::unique_ptr<gpu::BlasLocalAttn31B> blas_local_attn_;
    std::unique_ptr<gpu::BlasGlobalAttn31B> blas_global_attn_;

    DevBuffer mm_staging_buf_;
    uint32_t mm_staging_tokens_ = 0;
    float* mm_x_ = nullptr;
    uint32_t* mm_tokens_ = nullptr;
    void *mm_stage_k_ = nullptr, *mm_stage_v_ = nullptr;
    std::unique_ptr<gpu::BlasLocalAttn31B> mm_seq_local_attn_;

    struct VerifyGraphKey {
        uint32_t session = 0;
        uint32_t batch = 0;
        uint32_t bucket = 0;
        bool fast_fp16 = false;
        bool use_wmma = false;
        bool paged_kv = false;
        bool keqv = false;
        bool is_tree = false;
        bool fused_argmax = false;
        uintptr_t tok_ptr = 0;
        uintptr_t pos_ptr = 0;
        uintptr_t mask_ptr = 0;
        uintptr_t kv_base_ptr = 0;
        auto operator<=>(const VerifyGraphKey&) const = default;
    };

    bool has_wmma_arch_ = false;
    bool prefill_fast_fp16_ = false;
    bool use_prefill_wmma_ = false;
    bool use_verify_wmma_ = false;
    bool verify_fast_fp16_ = false;
    bool verify_att_o_fp16_ = true;
    std::map<uint64_t, hipGraphExec_t> decode_graphs_;
    std::map<VerifyGraphKey, hipGraphExec_t> verify_graphs_;

    std::vector<uint32_t> stop_ids_;
    std::vector<uint32_t> positions_;
    std::vector<bool> failed_sessions_;
    std::vector<uint32_t> local_ring_valid_from_;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> session_image_spans_;
    std::vector<SamplingOptions> session_sampling_;
    std::vector<std::vector<uint32_t>> session_recent_tokens_;
    std::vector<bool> pending_h_valid_;
    std::vector<MtpLookaheadQueue> mtp_queue_;
    bool valid_logits_ = false;
    uint32_t batch_rows_ = 0;

    std::unique_ptr<IMtpAssistant31B> mtp_;
};

} // namespace

ModelInspection inspect_gemma4_31b(const GgufReader& r, const ModelOptions& o) {
    if (!o.context || o.context > 262144 || !o.sessions || o.sessions > kMaxSessions) {
        throw std::invalid_argument("context must be 1..262144 and sessions 1..4");
    }
    if (o.vision_max_tokens > 262144) {
        throw std::invalid_argument("vision_max_tokens exceeds 262144");
    }
    if (o.prefill_backend == PrefillBackend::ggml) {
        throw std::invalid_argument("ggml prefill is not supported on Gemma 4 31B Dense");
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
    if (o.offload_experts_per_layer > 0) {
        throw std::invalid_argument("CPU MoE offload is not supported for dense Gemma 4 31B");
    }
    const auto kv_k_fmt = o.effective_kv_k_format();
    const auto kv_v_fmt = o.effective_kv_v_format();
    auto valid_kv = [](KvFormat f) {
        return f == KvFormat::f16 || f == KvFormat::f32 || f == KvFormat::q8_0 || f == KvFormat::q4_0;
    };
    if (!valid_kv(kv_k_fmt) || !valid_kv(kv_v_fmt)) {
        throw std::invalid_argument("unsupported KV format");
    }
    if (o.kv_transform != KvTransform::none) {
        throw std::invalid_argument("kv_transform is only supported on Qwen4-35B-A3B");
    }
    validate_sampling_options_31b(o.sampling);
    if ((kv_k_fmt == KvFormat::f32 || kv_v_fmt == KvFormat::f32) && o.diagnostic_name.empty()) {
        throw std::invalid_argument("FP32 KV requires a named diagnostic");
    }
    if (o.local_attention_splits < 2 || o.local_attention_splits > 128 ||
        o.global_attention_splits < 2 || o.global_attention_splits > 128) {
        throw std::invalid_argument("attention splits must be 2..128");
    }

    // Strict Gemma 4 31B Dense QAT metadata validation.
    if (r.get_string("general.architecture") != "gemma4") {
        throw std::runtime_error("unsupported architecture for Gemma 4 31B");
    }
    for (auto [k, v] : std::initializer_list<std::pair<const char*, uint64_t>>{
             {"gemma4.block_count", kLayers},
             {"gemma4.context_length", 262144},
             {"gemma4.embedding_length", kH},
             {"gemma4.feed_forward_length", kFfn},
             {"gemma4.attention.head_count", kQH},
             {"gemma4.attention.sliding_window", kWindow},
             {"gemma4.attention.shared_kv_layers", 0},
             {"gemma4.embedding_length_per_layer_input", 0},
             {"gemma4.attention.key_length", kGlobalDim},
             {"gemma4.attention.value_length", kGlobalDim},
             {"gemma4.attention.key_length_swa", kLocalDim},
             {"gemma4.attention.value_length_swa", kLocalDim},
             {"gemma4.rope.dimension_count", kGlobalDim},
             {"gemma4.rope.dimension_count_swa", kLocalDim}}) {
        require_uint(r, k, v);
    }
    require_uint_zero_or_absent(r, "gemma4.expert_count");
    require_uint_zero_or_absent(r, "gemma4.expert_used_count");

    for (auto [k, v] : std::initializer_list<std::pair<const char*, double>>{
             {"gemma4.rope.freq_base", kRopeBaseGlobal},
             {"gemma4.rope.freq_base_swa", kRopeBaseLocal},
             {"gemma4.final_logit_softcapping", double(kSoftcap)},
             {"gemma4.attention.layer_norm_rms_epsilon", double(kRmsEps)}}) {
        const auto x = r.get_float(k);
        if (!x || !std::isfinite(*x) || std::abs(*x - v) > std::abs(v) * 1e-6) {
            throw std::runtime_error(std::string("unsupported 31B metadata: ") + k);
        }
    }
    for (const auto& [key, entry] : r.metadata()) {
        if (key.starts_with("clip.") || key.starts_with("draft.") || key.starts_with("mtp.")) {
            throw std::runtime_error("unsupported embedded image/drafting metadata in 31B checkpoint");
        }
        (void)entry;
    }

    auto check_pattern = [&](const char* key, bool boolean) {
        const auto it = r.metadata().find(key);
        if (it == r.metadata().end()) throw std::runtime_error(std::string("missing ") + key);
        const auto* a = std::get_if<MetadataArray>(&it->second.value);
        if (!a || a->values.size() != kLayers) throw std::runtime_error("invalid 31B layer pattern");
        for (uint32_t i = 0; i < kLayers; ++i) {
            const bool ok = std::visit(
                [&](auto x) {
                    using T = decltype(x);
                    if constexpr (std::is_arithmetic_v<T>) {
                        return boolean ? (double(x) == double(!is_global_layer(i)))
                                       : (double(x) == double(is_global_layer(i) ? kGlobalKvh : kLocalKvh));
                    } else {
                        return false;
                    }
                },
                a->values[i]);
            if (!ok) throw std::runtime_error("unsupported 31B attention layer pattern");
        }
    };
    check_pattern("gemma4.attention.head_count_kv", false);
    check_pattern("gemma4.attention.sliding_window_pattern", true);

    // Exact 833-tensor manifest validation (pure Q4_0 + F32).
    std::map<std::string, std::pair<std::vector<uint64_t>, uint32_t>> expected;
    auto add = [&](std::string n, std::initializer_list<uint64_t> dims, uint32_t dtype) {
        expected.emplace(std::move(n), std::make_pair(std::vector<uint64_t>(dims), dtype));
    };
    add("token_embd.weight", {kH, kVocab}, 2);
    add("output_norm.weight", {kH}, 0);
    add("rope_freqs.weight", {256}, 0);
    for (uint32_t i = 0; i < kLayers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const bool full = is_global_layer(i);
        const uint64_t d = full ? kGlobalDim : kLocalDim;
        const uint64_t kvh = full ? kGlobalKvh : kLocalKvh;
        add(p + "attn_q.weight", {kH, uint64_t(kQH) * d}, 2);
        add(p + "attn_k.weight", {kH, kvh * d}, 2);
        if (!full) add(p + "attn_v.weight", {kH, kvh * d}, 2);
        add(p + "attn_output.weight", {uint64_t(kQH) * d, kH}, 2);
        add(p + "attn_q_norm.weight", {d}, 0);
        add(p + "attn_k_norm.weight", {d}, 0);
        add(p + "attn_norm.weight", {kH}, 0);
        add(p + "post_attention_norm.weight", {kH}, 0);
        add(p + "ffn_norm.weight", {kH}, 0);
        add(p + "post_ffw_norm.weight", {kH}, 0);
        add(p + "layer_output_scale.weight", {1}, 0);
        add(p + "ffn_gate.weight", {kH, kFfn}, 2);
        add(p + "ffn_up.weight", {kH, kFfn}, 2);
        add(p + "ffn_down.weight", {kFfn, kH}, 2);
    }
    if (expected.size() != r.tensors().size()) {
        throw std::runtime_error("unsupported 31B tensor count: got " +
                                 std::to_string(r.tensors().size()) + ", expected " +
                                 std::to_string(expected.size()));
    }

    ModelInspection out{};
    out.context = o.context;
    out.sessions = o.sessions;
    out.reserve_bytes = o.reserve_bytes;
    out.architecture = "gemma4";
    out.size_label = std::string(r.get_string("general.size_label").value_or("31B"));
    out.block_count = kLayers;
    out.hidden_dim = kH;
    out.expert_count = 0;
    out.keqv_global_kv = o.keqv_global_kv;

    for (const auto& t : r.tensors()) {
        const auto it = expected.find(std::string(t.name));
        if (it == expected.end() || it->second.first != t.dimensions || it->second.second != t.dtype) {
            throw std::runtime_error("unsupported 31B tensor layout: " + std::string(t.name));
        }
        uint64_t elements = 1;
        for (uint64_t dim : t.dimensions) elements = times64(elements, dim);
        const uint64_t bytes = (t.dtype == 0) ? times64(elements, 4ull) : times64(elements / 32ull, 18ull);
        if (bytes != t.byte_size) throw std::runtime_error("invalid packed 31B tensor byte size");
        out.weight_bytes = plus64(out.weight_bytes, aligned256(bytes));
    }

    // Validate proportional RoPE factor table: [1.0 x 64, 1e30 x 192].
    const auto factors = r.tensor_data("rope_freqs.weight");
    for (size_t j = 0; j < 256; ++j) {
        float factor = 0.f;
        std::memcpy(&factor, factors.data() + j * 4, 4);
        if (!std::isfinite(factor) || (j < 64 ? factor != 1.f : std::abs(factor / 1e30f - 1.f) > 1e-6f)) {
            throw std::runtime_error("unsupported 31B proportional RoPE factor table");
        }
    }

    // Exact KV memory budget (matching constructor allocation 100%).
    const uint32_t lcap = local_capacity_31b(o);
    const uint64_t local_k_layer = aligned256(times64(uint64_t(lcap), kv_token_bytes(kv_k_fmt, kLocalKvh, kLocalDim)));
    const uint64_t local_v_layer = aligned256(times64(uint64_t(lcap), kv_token_bytes(kv_v_fmt, kLocalKvh, kLocalDim)));
    const uint64_t local_per_sess = times64(uint64_t(kLocalLayers), plus64(local_k_layer, local_v_layer));
    const uint64_t local_total = times64(uint64_t(o.sessions), local_per_sess);

    const uint64_t g_k_tok = kv_token_bytes(kv_k_fmt, kGlobalKvh, kGlobalDim);
    const uint64_t g_v_tok = kv_token_bytes(kv_v_fmt, kGlobalKvh, kGlobalDim);
    if (o.effective_paged_kv()) {
        const uint64_t max_pool_tokens = times64(uint64_t(o.sessions), uint64_t(o.context));
        const uint64_t req_tokens = o.kv_pool_tokens ? uint64_t(o.kv_pool_tokens) : max_pool_tokens;
        if (req_tokens == 0 || req_tokens > max_pool_tokens) {
            throw std::invalid_argument("kv_pool_tokens must be in 1..sessions*context");
        }
        const uint64_t pages = (req_tokens + kKvPageMask) >> kKvPageShift;
        if (pages > UINT32_MAX) throw std::overflow_error("global KV page count overflow");
        out.global_kv_pages = uint32_t(pages);
        const uint64_t phys_tokens = times64(pages, uint64_t(kKvPageTokens));
        const uint64_t g_k_layer = aligned256(times64(phys_tokens, g_k_tok));
        const uint64_t g_v_layer = o.keqv_global_kv ? 0ull : aligned256(times64(phys_tokens, g_v_tok));
        const uint64_t global_total = times64(uint64_t(kGlobalLayers), plus64(g_k_layer, g_v_layer));
        const uint64_t pt_bytes = aligned256(times64(
            times64(uint64_t(o.sessions), uint64_t(kv_pages_for_tokens(o.context))), sizeof(int32_t)));
        out.kv_bytes = plus64(plus64(local_total, global_total), pt_bytes);
    } else {
        const uint64_t g_k_layer = aligned256(times64(uint64_t(o.context), g_k_tok));
        const uint64_t g_v_layer = o.keqv_global_kv ? 0ull : aligned256(times64(uint64_t(o.context), g_v_tok));
        const uint64_t global_per_sess = times64(uint64_t(kGlobalLayers), plus64(g_k_layer, g_v_layer));
        out.kv_bytes = plus64(local_total, times64(uint64_t(o.sessions), global_per_sess));
    }

    // Exact workspace budget (decode/verify + sampling + optional prefill + optional multimodal staging).
    out.workspace_bytes = plus64(make_decode_layout_31b(o).total_bytes, SamplingDeviceLayout31B{}.bytes());
    if (const auto pf = make_prefill_layout_31b(o); pf.total_bytes > 0) {
        out.workspace_bytes = plus64(out.workspace_bytes, pf.total_bytes);
    }
    if (const uint32_t mm_stage = mm_staging_needed_tokens_31b(o); mm_stage > 0) {
        out.workspace_bytes = plus64(out.workspace_bytes, mm_staging_bytes_31b(o, mm_stage));
    }
    (void)out.total_bytes();
    return out;
}

uint32_t recommend_paged_kv_pool_tokens_31b(const GgufReader& r, const ModelOptions& o,
                                            uint64_t available_bytes) {
    const uint64_t max_tokens = times64(uint64_t(o.sessions), uint64_t(o.context));
    ModelOptions probe = o;
    probe.paged_kv = true;
    probe.kv_pool_tokens = uint32_t(std::min<uint64_t>(max_tokens, uint64_t(kKvPageTokens)));
    const auto base = inspect_gemma4_31b(r, probe);
    const uint64_t per_page_bytes = times64(uint64_t(kKvPageTokens), global_kv_bytes_per_token_31b(probe));
    const uint64_t fixed_bytes = base.total_bytes() - per_page_bytes;
    if (available_bytes <= fixed_bytes || available_bytes - fixed_bytes < per_page_bytes) {
        throw std::runtime_error("insufficient device memory for even 1 paged 31B global KV page");
    }
    const uint64_t max_pages = (max_tokens + kKvPageMask) >> kKvPageShift;
    const uint64_t fit_pages = std::min(max_pages, (available_bytes - fixed_bytes) / per_page_bytes);
    const uint64_t fit_tokens = std::min(max_tokens, times64(fit_pages, uint64_t(kKvPageTokens)));
    return uint32_t(fit_tokens);
}

std::unique_ptr<IModelEngine> make_gemma4_31b_engine(const GgufReader& r, ModelOptions o) {
    return std::make_unique<Gemma4_31B_Engine>(r, std::move(o));
}

} // namespace g4
