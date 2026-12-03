#include "g4/gguf.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/models/gemma4_26b_mtp.hpp"
#include "g4/tokenizer.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("gemma4_26b_mtp_test failed: ") + msg);
    }
}

template <class Fn>
void require_throws(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const std::exception&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error(std::string("expected exception not thrown: ") + msg);
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        ::setenv(name, val, 1);
    } else {
        ::unsetenv(name);
    }
#endif
}

std::vector<float> make_synthetic_logits(uint32_t vocab, uint32_t prev_tok, uint32_t step_idx) {
    std::vector<float> logits(vocab, -4.0f);
    uint64_t s = (uint64_t(prev_tok) + 17ull) * 0x9e3779b97f4a7c15ull ^
                 (uint64_t(step_idx) + 3ull) * 0xbf58476d1ce4e5b9ull;
    for (uint32_t i = 0; i < vocab; ++i) {
        const float u = g4::mtp_next_uniform_26b(s);
        logits[i] = -3.0f + 8.0f * u;
    }
    const uint32_t top0 = (prev_tok * 7u + step_idx * 3u + 1u) % vocab;
    const uint32_t top1 = (top0 + 5u) % vocab;
    const uint32_t top2 = (top0 + 11u) % vocab;
    logits[top0] = 6.2f;
    logits[top1] = 5.9f;
    logits[top2] = 5.4f;
    return logits;
}

// ============================================================================
// 1. CPU Unit Tests (Zero GPU / Zero Checkpoint Required)
// ============================================================================

void test_draft_greedy_min_prob_26b() {
    std::vector<float> sharp(64, 0.0f);
    sharp[3] = 20.0f;
    auto pick = g4::mtp_pick_draft_greedy_26b(sharp, true);
    require(pick.token == 3, "sharp argmax");
    require(pick.max_prob > 0.9999f, "sharp max_prob ~ 1");

    std::vector<float> flat(8, 2.5f);
    auto pick_flat = g4::mtp_pick_draft_greedy_26b(flat, true);
    require(pick_flat.token == 0, "flat earliest-ID tie break");
    require(std::abs(pick_flat.max_prob - 0.125f) < 1e-6f, "flat max_prob == 1/8");

    sharp[17] = std::numeric_limits<float>::quiet_NaN();
    require_throws([&] { (void)g4::mtp_pick_draft_greedy_26b(sharp, false); }, "NaN draft logits");
    sharp[17] = std::numeric_limits<float>::infinity();
    require_throws([&] { (void)g4::mtp_pick_draft_greedy_26b(sharp, true); }, "Inf draft logits");

    std::cout << "[PASS] test_draft_greedy_min_prob_26b\n";
}

void test_greedy_exact_parity_no_penalties_26b() {
    constexpr uint32_t V = 64;
    g4::SamplingOptions greedy{};
    greedy.greedy = true;
    uint64_t rng = 12345;
    auto is_stop = [](uint32_t t) { return t == 1u || t == 50u; };

    // Softcap saturation earliest-ID tie break.
    {
        std::vector<float> raw(V, -10.0f);
        raw[0] = 1000.0f;
        raw[5] = 2000.0f;
        auto dist = g4::mtp_build_distribution_26b(raw, greedy, {}, 30.0f);
        require(dist.count == 1 && dist.entries[0].id == 0, "softcap saturation earliest-ID tie-break");
    }

    // All K=4 drafts accepted + bonus token.
    {
        const std::vector<uint32_t> verify_toks{10, 20, 21, 22, 23};
        std::vector<float> raw(5 * V, -5.0f);
        raw[0 * V + 20] = 9.0f;
        raw[1 * V + 21] = 9.0f;
        raw[2 * V + 22] = 9.0f;
        raw[3 * V + 23] = 9.0f;
        raw[4 * V + 44] = 9.0f;

        auto dec = g4::mtp_verify_logits_cpu_26b(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 4, "all 4 drafts accepted");
        require(dec.h_row_index == 4, "h_row_index == 4");
        require(!dec.stopped_eos, "bonus not stop");
        const std::vector<uint32_t> exp{20, 21, 22, 23, 44};
        require(dec.emitted == exp, "emitted all 4 + bonus");
    }

    // Partial acceptance + stop token termination.
    {
        const std::vector<uint32_t> verify_toks{10, 20, 50, 22};
        std::vector<float> raw(4 * V, -5.0f);
        raw[0 * V + 20] = 9.0f;
        raw[1 * V + 50] = 9.0f; // stop token accepted
        raw[2 * V + 22] = 9.0f;
        raw[3 * V + 33] = 9.0f;

        auto dec = g4::mtp_verify_logits_cpu_26b(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 2, "2 drafts accepted including stop");
        require(dec.h_row_index == 1, "h_row_index == 1 at stop");
        require(dec.stopped_eos, "stopped_eos set");
        const std::vector<uint32_t> exp{20, 50};
        require(dec.emitted == exp, "emitted [20, 50]");
    }

    std::cout << "[PASS] test_greedy_exact_parity_no_penalties_26b\n";
}

void test_greedy_penalties_incremental_26b() {
    constexpr uint32_t V = 64;
    g4::SamplingOptions s{};
    s.greedy = true;
    s.repeat_penalty = 1.15f;
    s.presence_penalty = 0.4f;
    s.frequency_penalty = 0.25f;
    s.repeat_last_n = 16;

    const std::vector<uint32_t> init_recent{3, 7, 11, 3, 20};
    const std::vector<uint32_t> verify_toks{11, 20, 21, 22, 23};
    std::vector<float> raw(verify_toks.size() * V);
    for (size_t i = 0; i < verify_toks.size(); ++i) {
        auto row = make_synthetic_logits(V, verify_toks[i], uint32_t(i));
        std::copy(row.begin(), row.end(), raw.begin() + ptrdiff_t(i * V));
    }

    // Build sequential ground truth.
    std::vector<uint32_t> expected;
    std::vector<uint32_t> rec = init_recent;
    for (size_t i = 0; i < verify_toks.size(); ++i) {
        rec.push_back(verify_toks[i]);
        auto dist = g4::mtp_build_distribution_26b(
            std::span<const float>(raw.data() + i * V, V), s, rec, 30.0f);
        const uint32_t t = dist.entries[0].id;
        expected.push_back(t);
        if (i + 1 < verify_toks.size() && t != verify_toks[i + 1]) break;
    }

    uint64_t rng = 777;
    auto dec = g4::mtp_verify_logits_cpu_26b(
        raw, V, verify_toks, {}, s, init_recent, [](uint32_t) { return false; }, rng, 30.0f);
    require(dec.emitted == expected, "incremental penalty parity exact");
    std::cout << "[PASS] test_greedy_penalties_incremental_26b\n";
}

void test_tree_greedy_verify_26b() {
    constexpr uint32_t V = 32;
    g4::SamplingOptions greedy{};
    greedy.greedy = true;
    // Tree: 0(root=10) -> 1(20) -> 3(30); 0 -> 2(21) -> 4(31)
    const std::vector<uint32_t> toks{10, 20, 21, 30, 31};
    const std::vector<int32_t> parent{-1, 0, 0, 1, 2};
    std::vector<float> raw(5 * V, -5.0f);
    raw[0 * V + 21] = 8.0f; // target picks branch node 2 (token 21)!
    raw[2 * V + 31] = 8.0f; // target picks child node 4 (token 31)!
    raw[4 * V + 15] = 8.0f; // bonus token 15

    auto dec = g4::mtp_verify_tree_greedy_cpu_26b(
        raw, V, toks, parent, greedy, {}, [](uint32_t) { return false; }, 10u, 30.0f);
    const std::vector<uint32_t> exp_emit{21, 31, 15};
    const std::vector<uint32_t> exp_nodes{0, 2, 4};
    require(dec.emitted == exp_emit, "tree branch emitted [21, 31, 15]");
    require(dec.accepted_nodes == exp_nodes, "tree accepted_nodes [0, 2, 4]");
    require(dec.h_row_index == 4, "tree h_row_index == 4");
    require(dec.accepted_drafts == 2, "tree accepted_drafts == 2");
    std::cout << "[PASS] test_tree_greedy_verify_26b\n";
}

// ============================================================================
// 2. Real 26B MTP GGUF Inspection + Mock Host GPU Tests
// ============================================================================

void test_mtp_gguf_inspection_26b(const std::filesystem::path& mtp_path) {
    g4::GgufReader r(mtp_path);
    require(g4::is_mtp_model(r), "is_mtp_model true for 26B MTP");
    require(g4::is_gemma4_26b_mtp(r), "is_gemma4_26b_mtp true");
    const auto insp_any = g4::inspect_mtp(r);
    const auto insp_26b = g4::inspect_gemma4_26b_mtp(r);
    require(insp_any.backbone_hidden_dim == 2816u, "backbone_hidden_dim == 2816");
    require(insp_any.block_count == 4u, "block_count == 4");
    require(insp_any.hidden_dim == 1024u, "hidden_dim == 1024");
    require(insp_any.ffn_dim == 8192u, "ffn_dim == 8192");
    require(insp_any.query_heads == 16u, "query_heads == 16");
    require(insp_any.vocab_size == 262144u, "vocab_size == 262144");
    require(insp_any.tensor_count == 49u, "tensor_count == 49");
    require(insp_any.weight_bytes == 236152848ull, "exact 225.21 MiB weight bytes");
    require(insp_any.kv_bytes == 0ull, "kv_bytes == 0");
    require(insp_any.weight_bytes == insp_26b.weight_bytes, "inspect_mtp matches inspect_gemma4_26b_mtp");
    std::cout << "[PASS] test_mtp_gguf_inspection_26b (49 tensors, "
              << (insp_any.weight_bytes >> 20) << " MiB weights, 0 B KV)\n";
}

class MockMtpHost26B final : public g4::Gemma4_26B_MtpHost {
public:
    hipStream_t stream = nullptr;
    void* dummy_embd = nullptr;
    float* dummy_rope = nullptr;
    void* dummy_l28_k = nullptr;
    void* dummy_l28_v = nullptr;
    void* dummy_l29_k = nullptr;
    void* dummy_l29_v = nullptr;
    float* dummy_h = nullptr;
    float* dummy_h_out = nullptr;
    uint32_t pos = 16;
    bool has_pending = true;
    bool offload_cold = false;
    uint32_t single_step_calls = 0;
    std::vector<uint32_t> recent;
    g4::SamplingOptions samp{};

    MockMtpHost26B() {
        require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess, "stream");
        // Allocate small valid zero-initialized buffers for 1-step draft_one_step on mock token 0.
        const size_t embd_row_b = (kHidden / 32u) * 18u;
        require(hipMalloc(&dummy_embd, embd_row_b * 16u) == hipSuccess, "embd");
        require(hipMemset(dummy_embd, 0, embd_row_b * 16u) == hipSuccess, "embd zero");
        require(hipMalloc(&dummy_rope, 256u * sizeof(float)) == hipSuccess, "rope");
        std::vector<float> h_rope(256u, 1e30f);
        for (int i = 0; i < 64; ++i) h_rope[size_t(i)] = 1.0f;
        require(hipMemcpy(dummy_rope, h_rope.data(), 256u * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "rope H2D");
        const size_t l28_b = 256ull * 8ull * 256ull * 2ull;
        const size_t l29_b = 256ull * 2ull * 512ull * 2ull;
        require(hipMalloc(&dummy_l28_k, l28_b) == hipSuccess, "l28_k");
        require(hipMalloc(&dummy_l28_v, l28_b) == hipSuccess, "l28_v");
        require(hipMalloc(&dummy_l29_k, l29_b) == hipSuccess, "l29_k");
        require(hipMalloc(&dummy_l29_v, l29_b) == hipSuccess, "l29_v");
        require(hipMemset(dummy_l28_k, 0, l28_b) == hipSuccess, "l28_k zero");
        require(hipMemset(dummy_l28_v, 0, l28_b) == hipSuccess, "l28_v zero");
        require(hipMemset(dummy_l29_k, 0, l29_b) == hipSuccess, "l29_k zero");
        require(hipMemset(dummy_l29_v, 0, l29_b) == hipSuccess, "l29_v zero");
        require(hipMalloc(&dummy_h, kHidden * sizeof(float)) == hipSuccess, "h");
        require(hipMalloc(&dummy_h_out, kHidden * sizeof(float)) == hipSuccess, "h_out");
        require(hipMemset(dummy_h, 0, kHidden * sizeof(float)) == hipSuccess, "h zero");
        require(hipMemset(dummy_h_out, 0, kHidden * sizeof(float)) == hipSuccess, "h_out zero");
    }
    ~MockMtpHost26B() override {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
        }
        (void)hipFree(dummy_embd);
        (void)hipFree(dummy_rope);
        (void)hipFree(dummy_l28_k);
        (void)hipFree(dummy_l28_v);
        (void)hipFree(dummy_l29_k);
        (void)hipFree(dummy_l29_v);
        (void)hipFree(dummy_h);
        (void)hipFree(dummy_h_out);
    }

    uint32_t context_length() const noexcept override { return 4096; }
    uint32_t sessions() const noexcept override { return 1; }
    uint32_t position(uint32_t) const override { return pos; }
    bool is_stop(uint32_t t) const noexcept override { return t == 1u; }
    g4::SamplingOptions session_sampling(uint32_t) const override { return samp; }
    bool is_offload_active() const noexcept override { return offload_cold; }
    std::span<const uint32_t> recent_tokens(uint32_t) const override { return recent; }
    void commit_recent_tokens(uint32_t, std::span<const uint32_t> toks) override {
        recent.insert(recent.end(), toks.begin(), toks.end());
    }
    hipStream_t execution_stream() const noexcept override { return stream; }
    const void* target_token_embd_q4() const noexcept override { return dummy_embd; }
    const float* target_rope_freqs() const noexcept override { return dummy_rope; }
    g4::KvLayerView26B kv_layer_view_28(uint32_t) const override {
        g4::KvLayerView26B v{};
        v.is_global = false; v.ring = true; v.paged = false;
        v.kv_heads = 8; v.head_dim = 256; v.window = 1024; v.capacity = 256;
        v.k_fmt = g4::KvFormat::f16; v.v_fmt = g4::KvFormat::f16;
        v.cache_k = dummy_l28_k; v.cache_v = dummy_l28_v; v.rope_base = 10000.0;
        return v;
    }
    g4::KvLayerView26B kv_layer_view_29(uint32_t) const override {
        g4::KvLayerView26B v{};
        v.is_global = true; v.ring = false; v.paged = false;
        v.kv_heads = 2; v.head_dim = 512; v.window = 0; v.capacity = 256;
        v.k_fmt = g4::KvFormat::f16; v.v_fmt = g4::KvFormat::f16;
        v.cache_k = dummy_l29_k; v.cache_v = dummy_l29_v; v.rope_base = 1000000.0;
        return v;
    }
    const float* pending_hidden_device(uint32_t) const override { return has_pending ? dummy_h : nullptr; }
    void set_pending_hidden_device(uint32_t, const float*) override { has_pending = true; }
    void invalidate_pending_hidden(uint32_t) noexcept override { has_pending = false; }
    uint32_t step_target_single(uint32_t, uint32_t token) override {
        ++single_step_calls;
        recent.push_back(token);
        ++pos;
        has_pending = true;
        return (token + 1u) % kVocab;
    }
    g4::VerifyResult26B step_verify(uint32_t, std::span<const uint32_t>, bool = false) override {
        throw std::logic_error("MockMtpHost26B::step_verify not expected");
    }
    g4::VerifyResult26B step_verify_tree(uint32_t, const g4::TreeVerifyBatch26B&, bool = false) override {
        throw std::logic_error("MockMtpHost26B::step_verify_tree not expected");
    }
    g4::VerifyResult26B step_verify_tree_device(uint32_t, const g4::DeviceTreeVerify26B&, bool = false) override {
        throw std::logic_error("MockMtpHost26B::step_verify_tree_device not expected");
    }
    void compact_tree_kv(uint32_t, uint32_t pos0, std::span<const uint32_t> acc) override {
        pos = pos0 + uint32_t(acc.size());
    }
    void rollback_kv(uint32_t, uint32_t new_pos) override { pos = new_pos; }
};

void test_mtp_gpu_load_and_mock_host_26b(const std::filesystem::path& mtp_path) {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::cout << "[SKIP] test_mtp_gpu_load_and_mock_host_26b (no HIP device visible)\n";
        return;
    }
    g4::GgufReader mtp_r(mtp_path);
    MockMtpHost26B host;

    // Invalid MtpOptions rejected before GPU allocation.
    {
        g4::MtpOptions bad{};
        bad.draft_tokens = 0;
        require_throws([&] { (void)g4::make_mtp_assistant_26b(host, mtp_r, bad); }, "draft_tokens=0");
        bad.draft_tokens = 8;
        require_throws([&] { (void)g4::make_mtp_assistant_26b(host, mtp_r, bad); }, "draft_tokens=8");
        bad.draft_tokens = 4;
        bad.min_prob = -0.1f;
        require_throws([&] { (void)g4::make_mtp_assistant_26b(host, mtp_r, bad); }, "min_prob<0");
        bad.min_prob = 1.1f;
        require_throws([&] { (void)g4::make_mtp_assistant_26b(host, mtp_r, bad); }, "min_prob>1");
    }

    {
        g4::MtpOptions opts = g4::default_mtp_options_26b();
        g4::MtpAssistant26B mtp(host, mtp_r, opts);
        const auto st0 = mtp.stats();
        require(st0.attached && st0.draft_tokens == 4u, "26B MTP attached with default K=4");
        require(st0.weight_bytes >= 236152848ull && st0.weight_bytes < (236ull << 20), "weight slab ~225 MiB");

        // Fallback 1: pending_h invalid.
        host.pos = 16; host.has_pending = false;
        auto o1 = mtp.step_burst(0, 5, 10, host.samp);
        require(o1.size() == 1 && o1[0] == 6 && host.single_step_calls == 1, "pending_h invalid fallback");

        // Fallback 2: max_remaining == 1 (zero tail-round overshoot).
        auto o2 = mtp.step_burst(0, 6, 1, host.samp);
        require(o2.size() == 1 && o2[0] == 7 && host.single_step_calls == 2, "rem=1 fallback");

        // Fallback 3: cold offload active.
        host.offload_cold = true;
        auto o3 = mtp.step_burst(0, 7, 10, host.samp);
        require(o3.size() == 1 && o3[0] == 8 && host.single_step_calls == 3, "cold offload fallback");
        host.offload_cold = false;

        // Sequential reset graph reuse test (0 re-captures!).
        const uint32_t d0 = mtp.draft_one_step(0, 0, 16, host.dummy_h, host.dummy_h_out);
        const uint64_t cap1 = mtp.graph_capture_count();
        require(cap1 == 1, "captured 1st draft graph");
        mtp.on_session_reset(0);
        const uint32_t d1 = mtp.draft_one_step(0, 0, 16, host.dummy_h, host.dummy_h_out);
        require(d1 == d0 && mtp.graph_capture_count() == cap1, "0 re-captures after reset");
    }
    std::cout << "[PASS] test_mtp_gpu_load_and_mock_host_26b\n";
}

// ============================================================================
// 3. Real Gemma 4 26B-A4B + 26B MTP End-to-End Integration Tests on GPU
// ============================================================================

std::vector<uint32_t> encode_chat_u32(const g4::Tokenizer& tok, std::string_view text) {
    const auto ids = tok.encode_chat_user(text);
    std::vector<uint32_t> out;
    out.reserve(ids.size());
    for (g4::TokenId id : ids) {
        require(id >= 0, "negative token id");
        out.push_back(static_cast<uint32_t>(id));
    }
    return out;
}

void test_real_26b_mtp_full_parity(const std::filesystem::path& model_path,
                                   const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);

    g4::ModelOptions opts{};
    opts.sessions = 1;
    opts.context = 4096;
    opts.diagnostic_name = "mtp26b_parity";
    opts.kv_format = g4::KvFormat::f16;
    opts.prefill_backend = g4::PrefillBackend::wmma;
    opts.prefill_chunk = 512;
    opts.decode_graph = true;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;
    opts.sampling.greedy = true;

    std::cout << "Loading Gemma 4 26B-A4B QAT...\n";
    g4::Model model(model_r, opts);
    require(!model.has_mtp(), "MTP initially detached");
    require(model.inspection().mtp_weight_bytes == 0 && model.inspection().mtp_scratch_bytes == 0,
            "0 B MTP overhead when detached");

    const auto short_prompt = encode_chat_u32(
        tok, "Write a clean C++20 thread-safe ring buffer template with brief explanation.");
    std::string long_text;
    for (int i = 0; i < 120; ++i) {
        long_text += "Section " + std::to_string(i) +
                     ": Sliding window attention wraps modulo ring capacity after 1024 tokens. ";
    }
    long_text += "\nSummarize the key invariant in two concise sentences.";
    const auto long_prompt = encode_chat_u32(tok, long_text);
    require(long_prompt.size() > 1100 && long_prompt.size() < 3500, "long prompt > 1024 SWA window");

    constexpr uint32_t kShortGen = 48;
    constexpr uint32_t kLongGen = 32;

    // 1. Capture exact Target B=1 baselines before attaching MTP.
    const auto base_short = model.generate(0, short_prompt, kShortGen);
    require(base_short.tokens.size() == kShortGen || base_short.stopped_eos, "baseline short");

    const auto base_long = model.generate(0, long_prompt, kLongGen);
    require(base_long.tokens.size() == kLongGen || base_long.stopped_eos, "baseline long");

    g4::SamplingOptions pen_s{};
    pen_s.greedy = true;
    pen_s.repeat_penalty = 1.12f;
    pen_s.presence_penalty = 0.25f;
    pen_s.frequency_penalty = 0.15f;
    pen_s.repeat_last_n = 64;
    model.set_sampling(pen_s);
    const auto base_pen = model.generate(0, short_prompt, 32);
    require(base_pen.tokens.size() == 32 || base_pen.stopped_eos, "baseline penalties");

    g4::SamplingOptions greedy{};
    greedy.greedy = true;
    model.set_sampling(greedy);

    // 2. Attach 26B MTP and test Linear K = 1..7 (two_pass).
    set_env_var("G4_26B_VERIFY_FAST", "0");
    for (uint32_t K = 1; K <= 7; ++K) {
        g4::MtpOptions mo{};
        mo.draft_tokens = K;
        mo.use_graph = true;
        mo.use_tree = false;
        model.attach_mtp(mtp_r, mo);
        require(model.has_mtp(), "MTP attached");
        const auto r = model.generate(0, short_prompt, kShortGen);
        require(r.tokens == base_short.tokens, "100% EXACT greedy parity (Linear K=1..7 two_pass)");
        const auto st = model.mtp_stats();
        require(st.rounds > 0 && st.drafted_tokens > 0, "MTP actually drafted");
        std::cout << "  [PASS] Linear K=" << K << " two_pass: exact=" << r.tokens.size()
                  << "/" << base_short.tokens.size()
                  << " accept=" << std::fixed << std::setprecision(1) << (st.acceptance_rate * 100.0)
                  << "% tok/rnd=" << std::setprecision(2) << st.avg_tokens_per_round
                  << " speed=" << std::setprecision(1)
                  << (double(r.tokens.size() - 1) / std::max(r.decode_seconds, 1e-9)) << " tok/s\n";
    }

    // 3. Test fast_fp16 (Linear K=4) + sequential reset() reuse.
    {
        set_env_var("G4_26B_VERIFY_FAST", "1");
        g4::MtpOptions mo{};
        mo.draft_tokens = 4;
        mo.use_graph = true;
        mo.use_tree = false;
        model.attach_mtp(mtp_r, mo);
        const auto r1 = model.generate(0, short_prompt, kShortGen);
        require(r1.tokens == base_short.tokens, "100% EXACT greedy parity (Linear K=4 fast_fp16)");
        const auto r2 = model.generate(0, short_prompt, kShortGen);
        require(r2.tokens == base_short.tokens, "100% EXACT greedy parity after reset() reuse");
        std::cout << "  [PASS] Linear K=4 fast_fp16 + reset() reuse: speed="
                  << std::fixed << std::setprecision(1)
                  << (double(r2.tokens.size() - 1) / std::max(r2.decode_seconds, 1e-9)) << " tok/s\n";
    }

    // 4. Test SpineTree8 (two_pass AND fast_fp16) + >1024 SWA ring wrap!
    for (const char* fast_v : {"0", "1"}) {
        set_env_var("G4_26B_VERIFY_FAST", fast_v);
        g4::MtpOptions mo{};
        mo.draft_tokens = 5;
        mo.use_graph = true;
        mo.use_tree = true;
        model.attach_mtp(mtp_r, mo);
        const auto rs = model.generate(0, short_prompt, kShortGen);
        require(rs.tokens == base_short.tokens, "100% EXACT greedy parity (SpineTree8 short)");
        const auto rl = model.generate(0, long_prompt, kLongGen);
        require(rl.tokens == base_long.tokens, "100% EXACT greedy parity (SpineTree8 >1024 ring wrap)");
        const auto st = model.mtp_stats();
        std::cout << "  [PASS] SpineTree8 fast=" << fast_v
                  << ": short & >1024 long 100% EXACT, tok/rnd=" << std::fixed << std::setprecision(2)
                  << st.avg_tokens_per_round << "\n";
    }

    // 5. Test >1024 ring wrap Linear K=4 + Penalties + step_burst(rem=1) + truncate() + sample_prefill_logits().
    set_env_var("G4_26B_VERIFY_FAST", "0");
    {
        g4::MtpOptions mo{};
        mo.draft_tokens = 4;
        mo.use_graph = true;
        mo.use_tree = false;
        model.attach_mtp(mtp_r, mo);

        const auto rl = model.generate(0, long_prompt, kLongGen);
        require(rl.tokens == base_long.tokens, "100% EXACT greedy parity (Linear K=4 >1024 ring wrap)");

        // Penalties parity.
        model.set_sampling(pen_s);
        const auto rp = model.generate(0, short_prompt, 32);
        require(rp.tokens == base_pen.tokens, "100% EXACT greedy parity WITH penalties");
        model.set_sampling(greedy);

        // step_burst(rem=1) drafts 0 tokens.
        model.reset(0);
        const uint32_t t0 = model.prefill(0, short_prompt);
        require(t0 == base_short.tokens[0], "prefill token 0 matches");
        const auto st_before = model.mtp_stats();
        const auto b1 = model.step_burst(0, t0, 1u);
        const auto st_after = model.mtp_stats();
        require(b1.size() == 1 && b1[0] == base_short.tokens[1], "step_burst(rem=1) exact token");
        require(st_after.drafted_tokens == st_before.drafted_tokens, "step_burst(rem=1) drafted 0 tokens");

        // truncate() invalidates pending_h and continues 100% exact.
        const uint32_t p_after_b1 = model.position(0);
        auto b2 = model.step_burst(0, b1[0], 10u);
        require(b2.size() >= 1 && b2[0] == base_short.tokens[2], "burst after b1 matches");
        require(model.can_truncate(0, p_after_b1), "can_truncate back to p_after_b1");
        model.truncate(0, p_after_b1);
        std::vector<uint32_t> cont;
        uint32_t cur = b1[0];
        while (cont.size() < 12) {
            auto bt = model.step_burst(0, cur, 12u - uint32_t(cont.size()));
            for (uint32_t x : bt) {
                cont.push_back(x);
                cur = x;
            }
        }
        for (size_t i = 0; i < cont.size(); ++i) {
            require(cont[i] == base_short.tokens[2 + i], "post-truncate MTP continuation 100% exact");
        }

        // Prefix-cache hit (sample_prefill_logits) invalidates pending_h and resumes MTP cleanly.
        model.reset(0);
        std::vector<float> raw_logits(262144);
        const uint32_t tp = model.prefill(0, short_prompt, raw_logits);
        require(tp == base_short.tokens[0], "prefill with raw_logits matches");
        const uint32_t tc = model.sample_prefill_logits(0, raw_logits);
        require(tc == base_short.tokens[0], "sample_prefill_logits matches");
        // First step after sample_prefill_logits refreshes pending_h (B=1), next steps use MTP.
        std::vector<uint32_t> pc_toks{tc};
        uint32_t cur_pc = tc;
        while (pc_toks.size() < 16) {
            auto bt = model.step_burst(0, cur_pc, 16u - uint32_t(pc_toks.size()));
            for (uint32_t x : bt) {
                pc_toks.push_back(x);
                cur_pc = x;
            }
        }
        for (size_t i = 0; i < pc_toks.size(); ++i) {
            require(pc_toks[i] == base_short.tokens[i], "post-sample_prefill_logits parity exact");
        }
        std::cout << "  [PASS] >1024 Linear, Penalties, step_burst(rem=1), truncate(), sample_prefill_logits()\n";
    }
    set_env_var("G4_26B_VERIFY_FAST", nullptr);
}

void test_real_26b_sequential_swa_backup(const std::filesystem::path& model_path,
                                         const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);

    // Sequential prefill -> local_cap == 1024 (ZERO native ring slack!), triggers SWA backup/restore!
    g4::ModelOptions opts{};
    opts.sessions = 1;
    opts.context = 2048;
    opts.diagnostic_name = "mtp26b_swa_backup";
    opts.kv_format = g4::KvFormat::f16;
    opts.prefill_backend = g4::PrefillBackend::sequential;
    opts.decode_graph = true;
    opts.fast_attention = true;
    opts.sampling.greedy = true;

    std::cout << "Testing sequential prefill (local_cap=1024) SWA ring backup/restore...\n";
    g4::Model model(model_r, opts);
    require(model.local_cache_capacity() == 1024u, "sequential prefill local_cap == 1024");

    std::string text;
    std::vector<uint32_t> prompt;
    for (int i = 0; i < 200; ++i) {
        text += "Row " + std::to_string(i) + ": verify exact ring rollback past 1024 tokens without slack. ";
        if (i >= 50 && (i % 5 == 0)) {
            prompt = encode_chat_u32(tok, text);
            if (prompt.size() >= 1040) break;
        }
    }
    require(prompt.size() >= 1040 && prompt.size() < 1800, "prompt in [1040, 1800) tokens");

    const auto base = model.generate(0, prompt, 24);
    for (bool tree : {false, true}) {
        g4::MtpOptions mo{};
        mo.draft_tokens = 5;
        mo.use_graph = true;
        mo.use_tree = tree;
        model.attach_mtp(mtp_r, mo);
        const auto got = model.generate(0, prompt, 24);
        require(got.tokens == base.tokens, "100% EXACT parity under local_cap=1024 SWA backup/restore");
    }
    std::cout << "[PASS] test_real_26b_sequential_swa_backup (Linear & SpineTree8 @ local_cap=1024)\n";
}

void test_real_26b_paged_q8_and_tight_pool(const std::filesystem::path& model_path,
                                           const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);

    // 1. Paged Q8_0 KV parity (Linear & SpineTree8).
    {
        g4::ModelOptions opts{};
        opts.sessions = 1;
        opts.context = 4096;
        opts.diagnostic_name = "mtp26b_paged_q8";
        opts.kv_format = g4::KvFormat::q8_0;
        opts.paged_kv = true;
        opts.kv_pool_tokens = 2048;
        opts.prefill_backend = g4::PrefillBackend::wmma;
        opts.prefill_chunk = 512;
        opts.decode_graph = true;
        opts.fast_attention = true;
        opts.tiled_prefill_attention = true;
        opts.sampling.greedy = true;

        std::cout << "Testing Paged Q8_0 KV + MTP...\n";
        g4::Model model(model_r, opts);
        const auto prompt = encode_chat_u32(tok, "List 5 key properties of B-trees in databases.");
        const auto base = model.generate(0, prompt, 36);
        const uint32_t init_free = model.paged_kv_stats().total_pages;

        for (bool tree : {false, true}) {
            g4::MtpOptions mo{};
            mo.draft_tokens = 4;
            mo.use_graph = true;
            mo.use_tree = tree;
            model.attach_mtp(mtp_r, mo);
            const auto got = model.generate(0, prompt, 36);
            require(got.tokens == base.tokens, "100% EXACT parity on Paged Q8_0 KV");
            model.reset(0);
            require(model.paged_kv_stats().free_pages == init_free, "0 leaked pages after reset");
        }
        std::cout << "[PASS] Paged Q8_0 KV parity + 0 leaked pages\n";
    }

    // 2. Tight KV pool (kv_pool_tokens = 64 -> 1 global page total, context = 4096).
    {
        g4::ModelOptions opts{};
        opts.sessions = 1;
        opts.context = 4096;
        opts.diagnostic_name = "mtp26b_tight_pool";
        opts.kv_format = g4::KvFormat::f16;
        opts.paged_kv = true;
        opts.kv_pool_tokens = 64;
        opts.prefill_backend = g4::PrefillBackend::wmma;
        opts.prefill_chunk = 512;
        opts.decode_graph = true;
        opts.fast_attention = true;
        opts.tiled_prefill_attention = true;
        opts.sampling.greedy = true;

        std::cout << "Testing tight kv_pool=64 + MTP...\n";
        g4::Model model(model_r, opts);
        const auto prompt = encode_chat_u32(tok, "Hi!");
        require(prompt.size() < 32, "short prompt fits in 64-token tight pool");
        const uint32_t max_out = 64u - uint32_t(prompt.size());
        const auto base = model.generate(0, prompt, max_out);

        g4::MtpOptions mo{};
        mo.draft_tokens = 4;
        mo.use_graph = true;
        mo.use_tree = false;
        model.attach_mtp(mtp_r, mo);
        const auto got = model.generate(0, prompt, max_out);
        require(got.tokens == base.tokens, "100% EXACT parity under tight kv_pool=64");
        model.reset(0);
        require(model.paged_kv_stats().free_pages == 1u, "tight kv_pool=64 free_pages restored to 1");
        std::cout << "[PASS] Tight kv_pool=64 exact parity\n";
    }
}

void test_real_26b_elastic_vmm_0_of_128(const std::filesystem::path& model_path,
                                        const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);

    // Configure a 4-session 200K paged pool with a tight vram_budget_bytes (~18.0 GiB)
    // so Elastic VMM activates with 0/128 initial cold experts (all 128 experts GPU-resident in VMM slabs!).
    g4::ModelOptions opts{};
    opts.sessions = 4;
    opts.context = 200000;
    opts.diagnostic_name = "mtp26b_elastic_0";
    opts.kv_format = g4::KvFormat::f16;
    opts.paged_kv = true;
    opts.kv_pool_tokens = 409600; // 400K tokens worst-case -> forces Elastic VMM!
    opts.auto_offload = true;
    opts.elastic_offload = true;
    opts.vram_budget_bytes = 18ull << 30;
    opts.prefill_backend = g4::PrefillBackend::wmma;
    opts.prefill_chunk = 512;
    opts.decode_graph = true;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;
    opts.sampling.greedy = true;

    std::cout << "Testing Elastic VMM (0/128 cold) native MTP pointer-table execution...\n";
    g4::Model model(model_r, opts);
    const auto es = model.elastic_stats();
    require(es.active, "Elastic VMM activated");
    require(es.active_offloaded_experts == 0u, "Elastic VMM starts at 0/128 cold experts");

    const auto prompt = encode_chat_u32(tok, "Explain virtual memory management in three sentences.");
    const auto base = model.generate(0, prompt, 36);

    g4::MtpOptions mo{};
    mo.draft_tokens = 4;
    mo.use_graph = true;
    mo.use_tree = false;
    model.attach_mtp(mtp_r, mo);
    const auto got = model.generate(0, prompt, 36);
    require(got.tokens == base.tokens, "100% EXACT parity on Elastic VMM 0/128");
    const auto st = model.mtp_stats();
    require(st.drafted_tokens > 0, "MTP executed natively on Elastic VMM 0/128 (not bypassed!)");
    std::cout << "[PASS] Elastic VMM 0/128 native MTP: exact parity, drafted=" << st.drafted_tokens
              << ", accept=" << std::fixed << std::setprecision(1) << (st.acceptance_rate * 100.0) << "%\n";
}

void test_real_26b_quant_b1_decode_parity(const std::filesystem::path& model_path) {
    struct BackendGuard {
        g4::gpu::LinearBackend prev = g4::gpu::linear_backend();
        BackendGuard() { g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4); }
        ~BackendGuard() { g4::gpu::set_linear_backend(prev); }
    } backend_guard;

    g4::GgufReader model_r(model_path);
    g4::Tokenizer tok(model_r);

    const auto short_prompt = encode_chat_u32(
        tok, "Write a concise C++20 binary search function with clear boundary comments.");
    std::string long_text;
    std::vector<uint32_t> long_prompt;
    for (int i = 0; i < 200; ++i) {
        long_text += "Item " + std::to_string(i) +
                     ": verify exact B=1 quantized KV decode parity across local SWA 1024 ring wrap. ";
        if (i >= 50 && (i % 5 == 0)) {
            long_prompt = encode_chat_u32(tok, long_text);
            if (long_prompt.size() >= 1080) break;
        }
    }
    require(long_prompt.size() >= 1080 && long_prompt.size() < 2000,
            "quant B=1 ring-wrap prompt in [1080, 2000) tokens");

    struct QuantCase {
        const char* label;
        g4::KvFormat fmt;
        bool paged;
    };
    const std::array<QuantCase, 3> cases{{
        {"q8_0 linear", g4::KvFormat::q8_0, false},
        {"q8_0 paged", g4::KvFormat::q8_0, true},
        {"q4_0 linear", g4::KvFormat::q4_0, false},
    }};

    for (const auto& c : cases) {
        g4::ModelOptions opts{};
        opts.sessions = 1;
        opts.context = 4096;
        opts.diagnostic_name = std::string("b1_quant_") + c.label;
        opts.kv_format = c.fmt;
        opts.paged_kv = c.paged;
        opts.kv_pool_tokens = c.paged ? 2048u : 0u;
        opts.prefill_backend = g4::PrefillBackend::wmma;
        opts.prefill_chunk = 512;
        opts.decode_graph = true;
        opts.fast_attention = true;
        opts.tiled_prefill_attention = true;
        opts.sampling.greedy = true;

        std::vector<uint32_t> ref_short, ref_long;
        double ref_tps = 0.0;
        {
            set_env_var("G4_26B_QUANT_B1_VERIFY_ATTN", "0");
            g4::Model ref_model(model_r, opts);
            const auto rs = ref_model.generate(0, short_prompt, 36);
            const auto rl = ref_model.generate(0, long_prompt, 32);
            ref_short = rs.tokens;
            ref_long = rl.tokens;
            ref_tps = double(rl.tokens.size() - 1) / std::max(rl.decode_seconds, 1e-9);
        }

        double fast_tps = 0.0;
        {
            set_env_var("G4_26B_QUANT_B1_VERIFY_ATTN", "1");
            g4::Model fast_model(model_r, opts);
            const uint32_t init_free = c.paged ? fast_model.paged_kv_stats().total_pages : 0u;
            const auto gs = fast_model.generate(0, short_prompt, 36);
            require(gs.tokens == ref_short, "100% EXACT B=1 quant decode parity (short)");
            const auto gl = fast_model.generate(0, long_prompt, 32);
            require(gl.tokens == ref_long, "100% EXACT B=1 quant decode parity (>1024 ring wrap)");
            fast_tps = double(gl.tokens.size() - 1) / std::max(gl.decode_seconds, 1e-9);
            if (c.paged) {
                fast_model.reset(0);
                require(fast_model.paged_kv_stats().free_pages == init_free,
                        "0 leaked pages after B=1 quant paged reset");
            }
        }
        set_env_var("G4_26B_QUANT_B1_VERIFY_ATTN", nullptr);
        std::cout << "  [PASS] B=1 " << c.label
                  << " short & >1024 SWA ring-wrap 100% EXACT parity (legacy="
                  << std::fixed << std::setprecision(1) << ref_tps
                  << " -> fast=" << fast_tps << " tok/s)\n";
    }
    std::cout << "[PASS] test_real_26b_quant_b1_decode_parity (q8_0 linear/paged + q4_0 linear)\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_draft_greedy_min_prob_26b();
        test_greedy_exact_parity_no_penalties_26b();
        test_greedy_penalties_incremental_26b();
        test_tree_greedy_verify_26b();

        if (argc == 2) {
            const std::filesystem::path mtp_path(argv[1]);
            test_mtp_gguf_inspection_26b(mtp_path);
            test_mtp_gpu_load_and_mock_host_26b(mtp_path);
        } else if (argc >= 3) {
            const std::filesystem::path model_path(argv[1]);
            const std::filesystem::path mtp_path(argv[2]);
            test_mtp_gguf_inspection_26b(mtp_path);
            test_mtp_gpu_load_and_mock_host_26b(mtp_path);
            test_real_26b_quant_b1_decode_parity(model_path);
            test_real_26b_mtp_full_parity(model_path, mtp_path);
            test_real_26b_sequential_swa_backup(model_path, mtp_path);
            test_real_26b_paged_q8_and_tight_pool(model_path, mtp_path);
            test_real_26b_elastic_vmm_0_of_128(model_path, mtp_path);
        }
        std::cout << "ALL gemma4_26b_mtp_test checks PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
