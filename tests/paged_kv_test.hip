#include "g4/blas_attention.hpp"
#include "g4/decode_gqa.hpp"
#include "g4/kv_quant.hpp"
#include "g4/model.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("HIP: ") + hipGetErrorString(e));
}
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { check(hipMalloc(&p, std::max<size_t>(bytes, 256))); }
    ~DevBuf() { if (p) (void)hipFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "size mismatch");
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void test_paged_kernels_and_graph() {
    constexpr int B = 4;
    constexpr int QH = 16, KVH = 2, D = 512;
    constexpr uint32_t max_ctx = 256; // 4 logical pages/session
    constexpr uint32_t max_pages = max_ctx / g4::kKvPageTokens;
    constexpr uint32_t total_pages = B * max_pages; // 16 physical pages
    constexpr uint32_t pool_tokens = total_pages * g4::kKvPageTokens;

    // Asymmetric lengths across page boundaries (64 tokens/page)
    const uint32_t prefill_lens[B] = {205, 63, 128, 70};

    // Scrambled non-contiguous physical page table
    std::vector<int32_t> perm(total_pages);
    for (uint32_t i = 0; i < total_pages; ++i) perm[i] = int32_t(i);
    std::mt19937 rng(20261129);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int32_t> h_pt(B * max_pages, 0);
    for (int s = 0; s < B; ++s)
        for (uint32_t lp = 0; lp < max_pages; ++lp)
            h_pt[s * max_pages + lp] = perm[s * max_pages + lp];

    DevBuf d_pt(h_pt.size() * sizeof(int32_t));
    check(hipMemcpy(d_pt.p, h_pt.data(), h_pt.size() * sizeof(int32_t), hipMemcpyHostToDevice));

    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<std::vector<float>> h_k(B), h_v(B);
    for (int s = 0; s < B; ++s) {
        h_k[s].resize(size_t(prefill_lens[s] + 2) * KVH * D);
        h_v[s].resize(size_t(prefill_lens[s] + 2) * KVH * D);
        for (float& x : h_k[s]) x = dist(rng);
        for (float& x : h_v[s]) x = dist(rng);
    }
    std::vector<float> h_q(size_t(B) * QH * D);
    for (float& x : h_q) x = dist(rng);

    DevBuf d_q(h_q.size() * sizeof(float));
    check(hipMemcpy(d_q.p, h_q.data(), h_q.size() * sizeof(float), hipMemcpyHostToDevice));
    DevBuf d_k_step(size_t(B) * KVH * D * sizeof(float));
    DevBuf d_v_step(size_t(B) * KVH * D * sizeof(float));
    DevBuf d_pos(B * sizeof(uint32_t));
    DevBuf d_out_contig(h_q.size() * sizeof(float));
    DevBuf d_out_paged(h_q.size() * sizeof(float));
    const size_t ws_bytes = size_t(B) * QH * 64 * (D + 2) * sizeof(float);
    DevBuf d_ws(ws_bytes);

    hipStream_t stream = nullptr;
    check(hipStreamCreate(&stream));

    const std::vector<std::pair<g4::KvFormat, g4::KvFormat>> pairs = {
        {g4::KvFormat::f16,  g4::KvFormat::f16},
        {g4::KvFormat::f16,  g4::KvFormat::q8_0},
        {g4::KvFormat::q8_0, g4::KvFormat::q8_0},
        {g4::KvFormat::q8_0, g4::KvFormat::q4_0},
        {g4::KvFormat::q4_0, g4::KvFormat::q4_0},
    };

    for (auto [kf, vf] : pairs) {
        const size_t k_tok_b = g4::kv_token_bytes(kf, KVH, D);
        const size_t v_tok_b = g4::kv_token_bytes(vf, KVH, D);
        const size_t sess_k_b = size_t(max_ctx) * k_tok_b;
        const size_t sess_v_b = size_t(max_ctx) * v_tok_b;
        DevBuf d_ck_contig(size_t(B) * sess_k_b);
        DevBuf d_cv_contig(size_t(B) * sess_v_b);
        DevBuf d_ck_paged(size_t(pool_tokens) * k_tok_b);
        DevBuf d_cv_paged(size_t(pool_tokens) * v_tok_b);

        // 1. Prefill store into contiguous vs scrambled paged pool
        for (int s = 0; s < B; ++s) {
            const uint32_t plen = prefill_lens[s];
            DevBuf dk(size_t(plen) * KVH * D * sizeof(float));
            DevBuf dv(size_t(plen) * KVH * D * sizeof(float));
            check(hipMemcpy(dk.p, h_k[s].data(), size_t(plen) * KVH * D * sizeof(float), hipMemcpyHostToDevice));
            check(hipMemcpy(dv.p, h_v[s].data(), size_t(plen) * KVH * D * sizeof(float), hipMemcpyHostToDevice));
            auto* cks = static_cast<unsigned char*>(d_ck_contig.p) + size_t(s) * sess_k_b;
            auto* cvs = static_cast<unsigned char*>(d_cv_contig.p) + size_t(s) * sess_v_b;
            g4::gpu::kv_store_prefill_quant(static_cast<const float*>(dk.p), static_cast<const float*>(dv.p),
                cks, cvs, kf, vf, KVH, D, 0, int(plen), max_ctx, false, stream, nullptr);
            g4::gpu::kv_store_prefill_quant(static_cast<const float*>(dk.p), static_cast<const float*>(dv.p),
                d_ck_paged.p, d_cv_paged.p, kf, vf, KVH, D, 0, int(plen), pool_tokens, false, stream,
                static_cast<const int32_t*>(d_pt.p) + size_t(s) * max_pages);
        }

        // 2. Decode store 1 token per session (crosses page boundary on s=1: pos 63 -> 64!)
        std::vector<float> step_k(size_t(B) * KVH * D), step_v(size_t(B) * KVH * D);
        uint32_t h_pos[B];
        for (int s = 0; s < B; ++s) {
            h_pos[s] = prefill_lens[s];
            std::copy_n(h_k[s].data() + size_t(h_pos[s]) * KVH * D, KVH * D, step_k.data() + size_t(s) * KVH * D);
            std::copy_n(h_v[s].data() + size_t(h_pos[s]) * KVH * D, KVH * D, step_v.data() + size_t(s) * KVH * D);
        }
        check(hipMemcpy(d_k_step.p, step_k.data(), step_k.size() * sizeof(float), hipMemcpyHostToDevice));
        check(hipMemcpy(d_v_step.p, step_v.data(), step_v.size() * sizeof(float), hipMemcpyHostToDevice));
        check(hipMemcpy(d_pos.p, h_pos, sizeof(h_pos), hipMemcpyHostToDevice));

        g4::gpu::KvStoreDecodeParams sp_c{};
        sp_c.batch = B; sp_c.kv_heads = KVH; sp_c.head_dim = D; sp_c.capacity = max_ctx; sp_c.ring = false;
        sp_c.k_fmt = kf; sp_c.v_fmt = vf;
        for (int s = 0; s < B; ++s) { sp_c.cache_k_byte_offsets[s] = int64_t(s * sess_k_b); sp_c.cache_v_byte_offsets[s] = int64_t(s * sess_v_b); }
        g4::gpu::kv_store_decode_quant(static_cast<const float*>(d_k_step.p), static_cast<const float*>(d_v_step.p),
            d_ck_contig.p, d_cv_contig.p, static_cast<const uint32_t*>(d_pos.p), sp_c, stream);

        g4::gpu::KvStoreDecodeParams sp_p = sp_c;
        sp_p.capacity = pool_tokens;
        sp_p.page_table = static_cast<const int32_t*>(d_pt.p);
        sp_p.page_table_stride = max_pages;
        for (int s = 0; s < B; ++s) { sp_p.cache_k_byte_offsets[s] = 0; sp_p.cache_v_byte_offsets[s] = 0; sp_p.sessions[s] = uint32_t(s); }
        g4::gpu::kv_store_decode_quant(static_cast<const float*>(d_k_step.p), static_cast<const float*>(d_v_step.p),
            d_ck_paged.p, d_cv_paged.p, static_cast<const uint32_t*>(d_pos.p), sp_p, stream);

        // 3. Compare decode_attention_quant (contiguous vs paged)
        g4::gpu::DecodeAttnQuantParams dp_c{};
        dp_c.batch = B; dp_c.query_heads = QH; dp_c.kv_heads = KVH; dp_c.head_dim = D;
        dp_c.capacity = max_ctx; dp_c.position_upper_bound = max_ctx; dp_c.splits = 32;
        dp_c.k_fmt = kf; dp_c.v_fmt = vf;
        for (int s = 0; s < B; ++s) { dp_c.cache_k_byte_offsets[s] = int64_t(s * sess_k_b); dp_c.cache_v_byte_offsets[s] = int64_t(s * sess_v_b); }
        g4::gpu::decode_attention_quant(static_cast<const float*>(d_q.p), d_ck_contig.p, d_cv_contig.p,
            static_cast<const uint32_t*>(d_pos.p), static_cast<float*>(d_out_contig.p), d_ws.p, ws_bytes, dp_c, stream);

        g4::gpu::DecodeAttnQuantParams dp_p = dp_c;
        dp_p.page_table = static_cast<const int32_t*>(d_pt.p);
        dp_p.page_table_stride = max_pages;
        for (int s = 0; s < B; ++s) { dp_p.cache_k_byte_offsets[s] = 0; dp_p.cache_v_byte_offsets[s] = 0; dp_p.sessions[s] = uint32_t(s); }
        g4::gpu::decode_attention_quant(static_cast<const float*>(d_q.p), d_ck_paged.p, d_cv_paged.p,
            static_cast<const uint32_t*>(d_pos.p), static_cast<float*>(d_out_paged.p), d_ws.p, ws_bytes, dp_p, stream);

        check(hipStreamSynchronize(stream));
        std::vector<float> out_c(h_q.size()), out_p(h_q.size());
        check(hipMemcpy(out_c.data(), d_out_contig.p, out_c.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(out_p.data(), d_out_paged.p, out_p.size() * sizeof(float), hipMemcpyDeviceToHost));
        const float err = max_abs_diff(out_c, out_p);
        if (err > 1e-6f)
            throw std::runtime_error("paged decode_attention_quant mismatch: err=" + std::to_string(err));

        // 4. For f16/f16, also test fast_attention_gqa_wave + HIP Graph replay with remapped pages!
        if (kf == g4::KvFormat::f16 && vf == g4::KvFormat::f16) {
            g4::gpu::FastAttention fa_c{};
            fa_c.query_heads = QH; fa_c.kv_heads = KVH; fa_c.key_dim = D; fa_c.value_dim = D;
            fa_c.queries = B; fa_c.capacity = max_ctx; fa_c.position_upper_bound = max_ctx;
            fa_c.splits = 32; fa_c.separate_caches = true;
            for (int s = 0; s < B; ++s) fa_c.cache_row_offsets[s] = uint64_t(s) * max_ctx * KVH * D;
            g4::gpu::fast_attention_gqa_wave(static_cast<const float*>(d_q.p),
                static_cast<const __half*>(d_ck_contig.p), static_cast<const __half*>(d_cv_contig.p),
                static_cast<const uint32_t*>(d_pos.p), static_cast<float*>(d_out_contig.p),
                d_ws.p, ws_bytes, fa_c, 8, stream);

            g4::gpu::FastAttention fa_p = fa_c;
            fa_p.separate_caches = false;
            fa_p.page_table = static_cast<const int32_t*>(d_pt.p);
            fa_p.page_table_stride = max_pages;
            for (int s = 0; s < B; ++s) { fa_p.cache_row_offsets[s] = 0; fa_p.page_sessions[s] = uint32_t(s); }

            // Capture paged store + paged fast_attention_gqa_wave in a HIP Graph!
            hipGraph_t graph = nullptr;
            check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            g4::gpu::kv_store_decode_quant(static_cast<const float*>(d_k_step.p), static_cast<const float*>(d_v_step.p),
                d_ck_paged.p, d_cv_paged.p, static_cast<const uint32_t*>(d_pos.p), sp_p, stream);
            g4::gpu::fast_attention_gqa_wave(static_cast<const float*>(d_q.p),
                static_cast<const __half*>(d_ck_paged.p), static_cast<const __half*>(d_cv_paged.p),
                static_cast<const uint32_t*>(d_pos.p), static_cast<float*>(d_out_paged.p),
                d_ws.p, ws_bytes, fa_p, 8, stream);
            check(hipStreamEndCapture(stream, &graph));
            hipGraphExec_t exec = nullptr;
            check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            check(hipGraphDestroy(graph));

            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(out_c.data(), d_out_contig.p, out_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(out_p.data(), d_out_paged.p, out_p.size() * sizeof(float), hipMemcpyDeviceToHost));
            const float gqa_err = max_abs_diff(out_c, out_p);
            if (gqa_err > 1e-5f)
                throw std::runtime_error("paged fast_attention_gqa_wave graph mismatch: err=" + std::to_string(gqa_err));
            check(hipGraphExecDestroy(exec));
        }

        // 5. Compare BlasAttention WMMA prefill (contiguous vs paged) on session 0 (len=205)
        {
            g4::gpu::BlasAttentionConfig bc{};
            bc.enabled = true; bc.max_queries = 256; bc.include_local = false; bc.online_softmax = true;
            const size_t bws_bytes = g4::gpu::BlasAttention::workspace_bytes(bc);
            DevBuf bws(bws_bytes);
            g4::gpu::BlasAttention ba(bc, bws.p, bws_bytes, stream, nullptr, true);

            const int N = 128; // N>=64 triggers WMMA path, start_position=77 -> kv_end=205 crosses 3 page boundaries!
            const uint32_t start_pos = prefill_lens[0] - uint32_t(N);
            std::vector<float> q_pf(size_t(N) * QH * D);
            for (float& x : q_pf) x = dist(rng);
            DevBuf dq_pf(q_pf.size() * sizeof(float));
            check(hipMemcpy(dq_pf.p, q_pf.data(), q_pf.size() * sizeof(float), hipMemcpyHostToDevice));
            DevBuf do_c(q_pf.size() * sizeof(float)), do_p(q_pf.size() * sizeof(float));

            g4::gpu::PrefillAttention pa{};
            pa.query_heads = QH; pa.kv_heads = KVH; pa.key_dim = D; pa.value_dim = D;
            pa.N = N; pa.start_position = start_pos; pa.kv_begin = 0; pa.kv_end = prefill_lens[0];
            pa.capacity = max_ctx; pa.window = 0; pa.ring = false;
            auto pa_paged = pa; pa_paged.capacity = pool_tokens;

            ba.enqueue_quant(static_cast<const float*>(dq_pf.p), d_ck_contig.p, d_cv_contig.p,
                             kf, vf, static_cast<float*>(do_c.p), pa, nullptr);
            ba.enqueue_quant(static_cast<const float*>(dq_pf.p), d_ck_paged.p, d_cv_paged.p,
                             kf, vf, static_cast<float*>(do_p.p), pa_paged, static_cast<const int32_t*>(d_pt.p));
            check(hipStreamSynchronize(stream));
            std::vector<float> ho_c(q_pf.size()), ho_p(q_pf.size());
            check(hipMemcpy(ho_c.data(), do_c.p, ho_c.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(ho_p.data(), do_p.p, ho_p.size() * sizeof(float), hipMemcpyDeviceToHost));
            const float pf_err = max_abs_diff(ho_c, ho_p);
            if (pf_err > 1e-5f)
                throw std::runtime_error("paged BlasAttention prefill mismatch: err=" + std::to_string(pf_err));
        }
    }

    check(hipStreamDestroy(stream));
    std::cout << "PASS paged_kv kernels + fast_attention_gqa_wave + HIP-Graph + BlasAttention WMMA (all 5 K/V pairs, B=4)\n";
}

void test_auto_pool_sizing(const g4::GgufReader& reader) {
    g4::ModelOptions opts{};
    opts.context = 32768;
    opts.diagnostic_name = "paged-auto";
    opts.paged_kv = true;
    opts.kv_pool_tokens = g4::kKvPageTokens;
    opts.prefill_backend = g4::PrefillBackend::wmma;
    opts.prefill_chunk = 1024;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;
    const auto one_page = g4::inspect_model(reader, opts);
    opts.kv_pool_tokens *= 2;
    const auto two_pages = g4::inspect_model(reader, opts);
    const auto page_bytes = two_pages.total_bytes() - one_page.total_bytes();
    const auto full_pool = uint64_t(opts.context) * opts.sessions;
    const auto fixed_bytes = one_page.total_bytes() - page_bytes;
    const auto expected_tokens = [&](uint64_t available) {
        return std::min(full_pool, (available - fixed_bytes) / page_bytes * g4::kKvPageTokens);
    };

    const auto before = one_page.total_bytes() + one_page.second_lane_bytes;
    for (const auto available : {one_page.total_bytes(), two_pages.total_bytes(), before, before + 1}) {
        require(g4::recommend_paged_kv_pool_tokens(reader, opts, available) == expected_tokens(available),
                "auto KV pool did not select the largest fitting page count");
    }
    const auto full_bytes = fixed_bytes + full_pool / g4::kKvPageTokens * page_bytes;
    require(g4::recommend_paged_kv_pool_tokens(reader, opts, full_bytes + one_page.second_lane_bytes) == full_pool,
            "auto KV pool did not reach sessions * context");

    opts.sessions = 1;
    opts.context = g4::kKvPageTokens - 1;
    opts.kv_pool_tokens = 0;
    const auto small_pool = g4::inspect_model(reader, opts);
    require(g4::recommend_paged_kv_pool_tokens(reader, opts, small_pool.total_bytes()) == opts.context,
            "auto KV pool did not fit a context smaller than one page");
}

void test_paged_model_asymmetric_sharing(const std::string& model_path) {
    g4::GgufReader reader(model_path);
    test_auto_pool_sizing(reader);
    g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);

    // Reference non-paged B=1 model (context=2048) to verify exact greedy parity
    std::vector<uint32_t> long_prompt(1500, 100);
    long_prompt[0] = 2; // BOS
    for (size_t i = 1; i < long_prompt.size(); ++i) long_prompt[i] = uint32_t(100 + (i * 37) % 5000);
    std::vector<uint32_t> short_prompt(150, 200);
    short_prompt[0] = 2;
    for (size_t i = 1; i < short_prompt.size(); ++i) short_prompt[i] = uint32_t(500 + (i * 29) % 5000);

    std::vector<uint32_t> ref_tokens;
    {
        g4::ModelOptions ro{};
        ro.sessions = 1; ro.context = 2048; ro.diagnostic_name = "paged-ref";
        ro.kv_format = g4::KvFormat::f16;
        ro.prefill_backend = g4::PrefillBackend::wmma; ro.prefill_chunk = 1024;
        ro.fast_attention = true; ro.tiled_prefill_attention = true; ro.decode_graph = true;
        ro.sampling.greedy = true;
        g4::Model ref(reader, ro);
        uint32_t tok = ref.prefill(0, long_prompt);
        ref_tokens.push_back(tok);
        for (int i = 0; i < 8; ++i) { tok = ref.step(0, tok); ref_tokens.push_back(tok); }
    }

    // Paged B=4 model with context=4096/session, but ONLY 2048 shared global tokens (32 pages)!
    // Without paged KV, 4 x 4096 = 16,384 global slots; with paged KV, 32 shared pages serve
    // 1500 (24p) + 150 (3p) + 150 (3p) + 100 (2p) = 32 pages simultaneously!
    g4::ModelOptions po{};
    po.sessions = 4; po.context = 4096; po.diagnostic_name = "paged-share";
    po.kv_format = g4::KvFormat::f16;
    po.paged_kv = true; po.kv_pool_tokens = 2048;
    po.prefill_backend = g4::PrefillBackend::wmma; po.prefill_chunk = 1024;
    po.fast_attention = true; po.tiled_prefill_attention = true; po.decode_graph = true;
    po.sampling.greedy = true;

    const auto plan = g4::inspect_model(reader, po);
    require(plan.global_kv_pages == 32, "expected 32 shared global pages for 2048 tokens");

    g4::Model model(reader, po);
    auto st = model.paged_kv_stats();
    require(st.enabled && st.total_pages == 32 && st.free_pages == 32, "initial paged stats mismatch");

    std::vector<uint32_t> tiny_prompt(short_prompt.begin(), short_prompt.begin() + 100);
    uint32_t t0 = model.prefill(0, long_prompt);   // 1500 -> 24 pages
    uint32_t t1 = model.prefill(1, short_prompt);  // 150  -> 3 pages
    uint32_t t2 = model.prefill(2, short_prompt);  // 150  -> 3 pages
    uint32_t t3 = model.prefill(3, tiny_prompt);   // 100  -> 2 pages
    st = model.paged_kv_stats();
    require(st.session_pages[0] == 24 && st.session_pages[1] == 3 &&
            st.session_pages[2] == 3 && st.session_pages[3] == 2 && st.free_pages == 0,
            "asymmetric page allocation mismatch");

    // Batched decode across all 4 asymmetric sessions (stays inside allocated page boundaries)
    std::vector<uint32_t> paged_tokens{t0};
    for (int i = 0; i < 8; ++i) {
        std::vector<g4::DecodeInput> batch{{0, t0}, {1, t1}, {2, t2}, {3, t3}};
        auto out = model.step_batch(batch);
        t0 = out[0]; t1 = out[1]; t2 = out[2]; t3 = out[3];
        paged_tokens.push_back(t0);
    }
    require(paged_tokens == ref_tokens, "paged asymmetric B=4 greedy tokens diverged from contiguous B=1 reference!");

    // Verify clean rejection on pool exhaustion (free_pages == 0, requesting new page on s=0)
    bool exhausted_rejected = false;
    try {
        std::vector<uint32_t> extra(100, 100);
        (void)model.prefill(0, extra);
    } catch (const std::runtime_error&) {
        exhausted_rejected = true;
    }
    require(exhausted_rejected, "expected clean rejection when paged KV pool is exhausted");

    // Verify immediate reclamation on reset(0) and flexible reuse by session 1!
    model.reset(0);
    st = model.paged_kv_stats();
    require(st.session_pages[0] == 0 && st.free_pages == 24, "reset(0) did not immediately reclaim 24 pages");

    model.reset(1);
    uint32_t s1_tok = model.prefill(1, long_prompt);
    std::vector<uint32_t> s1_tokens{s1_tok};
    for (int i = 0; i < 8; ++i) { s1_tok = model.step(1, s1_tok); s1_tokens.push_back(s1_tok); }
    require(s1_tokens == ref_tokens, "reclaimed-page session 1 greedy tokens diverged from reference!");

    // Prefix cache truncation parity (pre-wrap: P=1508 <= local_cap=1535)
    require(model.local_cache_capacity() == 1535, "expected local_cache_capacity==1535 for WMMA chunk=1024");
    require(model.can_truncate(1, 1499) && model.can_truncate(1, 1000) && model.can_truncate(1, 200),
            "expected pre-wrap truncate targets to be valid");
    require(!model.can_truncate(1, 1509), "expected truncate past position to be rejected");

    // 1-token decode-graph cache hit replay (1499 cached + 1 step)
    model.truncate(1, 1499, std::span<const uint32_t>(long_prompt).first(1499));
    require(model.position(1) == 1499, "truncate(1499) position mismatch");
    uint32_t hit1_tok = model.step(1, long_prompt[1499]);
    std::vector<uint32_t> hit1_tokens{hit1_tok};
    for (int i = 0; i < 8; ++i) { hit1_tok = model.step(1, hit1_tok); hit1_tokens.push_back(hit1_tok); }
    require(hit1_tokens == ref_tokens, "1-token prefix cache hit diverged from reference!");

    // Multi-token incremental prefill cache hit (1000 cached + 500 suffix) + page reclamation check
    const uint32_t pages_before_trunc = model.paged_kv_stats().session_pages[1];
    model.truncate(1, 1000, std::span<const uint32_t>(long_prompt).first(1000));
    const uint32_t pages_after_trunc = model.paged_kv_stats().session_pages[1];
    require(pages_before_trunc == 24 && pages_after_trunc == 16,
            "truncate(1000) did not release 8 excess global KV pages");
    uint32_t hit500_tok = model.prefill(1, std::span<const uint32_t>(long_prompt).subspan(1000));
    std::vector<uint32_t> hit500_tokens{hit500_tok};
    for (int i = 0; i < 8; ++i) { hit500_tok = model.step(1, hit500_tok); hit500_tokens.push_back(hit500_tok); }
    require(hit500_tokens == ref_tokens, "500-token suffix prefix cache hit diverged from reference!");

    // Post-wrap local ring boundary parity (P=1808 > local_cap=1535)
    model.reset(1); model.reset(2); model.reset(3);
    std::vector<uint32_t> wrap_prompt = long_prompt;
    for (size_t i = 0; i < 300; ++i) wrap_prompt.push_back(short_prompt[i % short_prompt.size()]);
    require(wrap_prompt.size() == 1800, "wrap_prompt size mismatch");
    // Use the same prefill chunk shapes for both the reference and boundary rewind.
    constexpr uint32_t rewind_boundary = 1296;
    (void)model.prefill(1, std::span<const uint32_t>(wrap_prompt).first(rewind_boundary));
    uint32_t wref_tok = model.prefill(1, std::span<const uint32_t>(wrap_prompt).subspan(rewind_boundary));
    std::vector<uint32_t> wrap_ref{wref_tok};
    for (int i = 0; i < 8; ++i) { wref_tok = model.step(1, wref_tok); wrap_ref.push_back(wref_tok); }
    // The first new query includes its own key and 1023 retained keys.
    // The oldest valid key is 1808 - 1535 = 273, so the earliest query can be 1296.
    require(model.position(1) == 1808, "wrap position mismatch");
    require(model.can_truncate(1, 1296), "expected exact post-wrap boundary 1296 to be valid");
    require(!model.can_truncate(1, 1295), "expected post-wrap overwritten boundary 1295 to be rejected");
    bool bad_trunc_threw = false;
    try { model.truncate(1, 1295); } catch (const std::invalid_argument&) { bad_trunc_threw = true; }
    require(bad_trunc_threw, "truncate past local ring wrap did not throw");

    // Rewind twice before replaying from the first query with a complete window.
    model.truncate(1, 1500, std::span<const uint32_t>(wrap_prompt).first(1500));
    require(model.paged_kv_stats().session_pages[1] == 24, "post-wrap truncate(1500) page count mismatch");
    // Even though position is now 1500 <= local_cap(1535), slots [0..272] were overwritten when
    // the session reached 1808. A second consecutive rewind below 1296 must still be rejected.
    require(model.can_truncate(1, 1296), "consecutive rewind to exact watermark boundary 1296 should be valid");
    require(!model.can_truncate(1, 1295), "consecutive rewind past overwritten ring (1295) must be rejected");
    require(!model.can_truncate(1, 200), "consecutive rewind to overwritten slot 200 must be rejected");
    bool consec_trunc_threw = false;
    try { model.truncate(1, 200); } catch (const std::invalid_argument&) { consec_trunc_threw = true; }
    require(consec_trunc_threw, "consecutive rewind to overwritten local KV did not throw");

    model.truncate(1, rewind_boundary, std::span<const uint32_t>(wrap_prompt).first(rewind_boundary));
    uint32_t whit_tok = model.prefill(1, std::span<const uint32_t>(wrap_prompt).subspan(rewind_boundary));
    std::vector<uint32_t> wrap_hit{whit_tok};
    for (int i = 0; i < 8; ++i) { whit_tok = model.step(1, whit_tok); wrap_hit.push_back(whit_tok); }
    require(wrap_hit == wrap_ref, "post-wrap rewind prefix cache hit diverged from reference!");

    // 2) Post-wrap multi-turn continuation (1808 -> 1800) + 120-token follow-up turn vs cold reference
    std::vector<uint32_t> turn2_suffix(short_prompt.begin() + 1, short_prompt.begin() + 121);
    model.truncate(1, 1800, wrap_prompt);
    require(model.paged_kv_stats().session_pages[1] == 29, "post-wrap truncate(1800) page count mismatch");
    uint32_t t2_hit_tok = model.prefill(1, turn2_suffix);
    std::vector<uint32_t> turn2_hit{t2_hit_tok};
    for (int i = 0; i < 8; ++i) { t2_hit_tok = model.step(1, t2_hit_tok); turn2_hit.push_back(t2_hit_tok); }

    model.reset(1);
    (void)model.prefill(1, std::span<const uint32_t>(wrap_prompt).first(rewind_boundary));
    (void)model.prefill(1, std::span<const uint32_t>(wrap_prompt).subspan(rewind_boundary));
    uint32_t t2_ref_tok = model.prefill(1, turn2_suffix);
    std::vector<uint32_t> turn2_ref{t2_ref_tok};
    for (int i = 0; i < 8; ++i) { t2_ref_tok = model.step(1, t2_ref_tok); turn2_ref.push_back(t2_ref_tok); }
    require(turn2_hit == turn2_ref, "post-wrap multi-turn continuation cache hit diverged from cold reference!");

    std::cout << "PASS paged_kv real-model asymmetric sharing + reclamation + pre/post-wrap prefix cache exact parity\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_paged_kernels_and_graph();
        if (argc > 1) test_paged_model_asymmetric_sharing(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL paged_kv_test: " << e.what() << '\n';
        return 1;
    }
}
