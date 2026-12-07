#include "g4/gguf.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAIL: " + msg);
}

struct DecodeBenchResult {
    std::vector<uint32_t> tokens;
    double median_tok_s = 0.0;
};

DecodeBenchResult run_greedy_decode(g4::Model& model, uint32_t session,
                                    const std::vector<uint32_t>& prompt,
                                    uint32_t gen_steps, int trials) {
    DecodeBenchResult out;
    std::vector<double> speeds;
    for (int t = 0; t < trials; ++t) {
        model.reset(session);
        uint32_t tok = model.prefill(session, prompt);
        std::vector<uint32_t> seq;
        seq.reserve(gen_steps);
        seq.push_back(tok);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 1; i < gen_steps; ++i) {
            tok = model.step(session, tok);
            seq.push_back(tok);
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        speeds.push_back(double(gen_steps - 1) / sec);
        if (t == 0) {
            out.tokens = std::move(seq);
        } else {
            require(seq == out.tokens, "non-deterministic greedy output across trials");
        }
    }
    std::sort(speeds.begin(), speeds.end());
    out.median_tok_s = speeds[speeds.size() / 2];
    return out;
}

void run_lifecycle_test(const g4::GgufReader& reader,
                        const std::vector<uint32_t>& prompt,
                        const std::vector<uint32_t>& ref_tokens,
                        bool lazy_mode) {
    if (lazy_mode) {
#ifdef _WIN32
        _putenv_s("G4_ELASTIC_LAZY_D2H", "1");
#else
        setenv("G4_ELASTIC_LAZY_D2H", "1", 1);
#endif
    } else {
#ifdef _WIN32
        _putenv_s("G4_ELASTIC_LAZY_D2H", "");
#else
        unsetenv("G4_ELASTIC_LAZY_D2H");
#endif
    }

    const std::string tag = lazy_mode ? "lazy-d2h" : "pre-mirrored";
    std::cout << "\n=== Elastic VMM Lifecycle Test (" << tag << ") ===\n";

    g4::ModelOptions opts;
    opts.diagnostic_name = "elastic_vmm_lifecycle";
    opts.sessions = 2;
    opts.context = 32768;
    opts.kv_format = g4::KvFormat::f16;
    opts.auto_offload = true;
    opts.elastic_offload = true;
    opts.decode_graph = true;
    opts.fast_attention = true;
    opts.tiled_prefill_attention = true;
    opts.prefill_backend = g4::PrefillBackend::wmma;
    opts.prefill_chunk = 512;
    // Tight VRAM cap forces Elastic VMM to activate with ~4 initial KV slabs (~6.6K tokens)
    // while starting at 0/128 offloaded so filling 1 session (~10K tokens) deterministically
    // triggers 0 -> >=2 evicted slabs -> rebalance -> reclaimed back to 0/128!
    opts.vram_budget_bytes = 14800ull << 20;

    g4::Model model(reader, opts);
    const auto& insp = model.inspection();
    const auto es0 = model.elastic_stats();
    std::cout << "  startup: elastic=" << es0.active
              << " pre_mirrored=" << es0.pre_mirrored
              << " total_slabs=" << es0.total_slabs
              << " exp_slabs=" << es0.expert_slabs
              << " init_evicted=" << es0.evicted_slabs
              << " init_kv_pages=" << es0.mapped_kv_pages
              << " max_kv_pages=" << es0.max_kv_pages
              << " mode=" << insp.elastic_host_mirror_mode << "\n";

    require(es0.active, tag + ": elastic pool did not activate");
    require(es0.pre_mirrored == !lazy_mode, tag + ": unexpected pre_mirrored flag");
    require(es0.evicted_slabs == 0, tag + ": expected 0 initial evicted slabs");
    require(es0.active_offloaded_experts == 0, tag + ": expected 0 initial offloaded experts");

    // Stage A: 0/128 offloaded -> full GPU-resident speed + exact 32/32 parity.
    const auto r_a = run_greedy_decode(model, 0, prompt, 32, 3);
    require(r_a.tokens == ref_tokens, tag + " Stage A (0/128) greedy parity mismatch");
    const auto es_a = model.elastic_stats();
    require(es_a.evictions == 0 && es_a.evicted_slabs == 0, tag + " Stage A unexpected eviction");
    std::cout << "  Stage A (0/128 resident): 32/32 EXACT parity, median=" << r_a.median_tok_s << " tok/s\n";

    // Stage B: Grow session 1 past initial mapped KV pages to force >=2 automatic VMM evictions!
    const uint32_t target_tokens = std::min<uint32_t>(
        opts.context - 64,
        (es0.mapped_kv_pages + insp.elastic_pages_per_slab * 2u + 4u) * g4::kKvPageTokens);
    std::vector<uint32_t> filler(target_tokens);
    for (size_t i = 0; i < filler.size(); ++i) filler[i] = prompt[i % prompt.size()];
    model.reset(1);
    const auto t_ev0 = std::chrono::steady_clock::now();
    (void)model.prefill(1, filler);
    const double fill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
    const auto es_b = model.elastic_stats();
    std::cout << "  Stage B (grew session 1 to " << target_tokens << " tokens in " << fill_sec << "s): "
              << "evicted_slabs=" << es_b.evicted_slabs
              << " active_offloaded=" << es_b.active_offloaded_experts
              << " mapped_kv_pages=" << es_b.mapped_kv_pages
              << " evictions=" << es_b.evictions << "\n";
    require(es_b.evicted_slabs >= 2, tag + " Stage B expected >=2 evicted slabs");
    require(es_b.evictions >= 2, tag + " Stage B expected >=2 evictions");
    require(es_b.active_offloaded_experts >= 2u * insp.elastic_experts_per_slab,
            tag + " Stage B active_offloaded_experts too low");
    require(!model.elastic_reclaim_deadline(), tag + " Stage B scheduled reclamation of a live tail slab");

    // Verify 32/32 exact greedy parity on session 0 while slabs are evicted (under --decode-graph!).
    const auto r_b = run_greedy_decode(model, 0, prompt, 32, 3);
    require(r_b.tokens == ref_tokens, tag + " Stage B (evicted) greedy parity mismatch");
    std::cout << "  Stage B (evicted decode): 32/32 EXACT parity, median=" << r_b.median_tok_s << " tok/s\n";

    // Verify quiescent rebalance + W-TinyLFU aging while evicted preserves exact parity!
    const uint32_t swaps = model.rebalance_expert_cache();
    const auto r_b2 = run_greedy_decode(model, 0, prompt, 32, 1);
    require(r_b2.tokens == ref_tokens, tag + " Stage B (post-rebalance) greedy parity mismatch");
    std::cout << "  Stage B (post-rebalance swaps=" << swaps << "): 32/32 EXACT parity\n";

    // Stage C: Reset sessions and reclaim ALL evicted slabs back to GPU!
    model.reset(0);
    model.reset(1);
    const auto deadline = model.elastic_reclaim_deadline();
    require(deadline.has_value(), tag + " Stage C missing reclamation deadline");
    std::this_thread::sleep_until(*deadline);
    require(model.elastic_reclaim_deadline() == deadline, tag + " Stage C lost the expired deadline");
    const uint32_t reclaimed = model.reclaim_elastic_expert_slabs();
    const auto es_c = model.elastic_stats();
    std::cout << "  Stage C (reclaimed=" << reclaimed << "): evicted_slabs=" << es_c.evicted_slabs
              << " active_offloaded=" << es_c.active_offloaded_experts
              << " mapped_kv_pages=" << es_c.mapped_kv_pages
              << " promotions=" << es_c.promotions << "\n";
    require(reclaimed == es_b.evicted_slabs, tag + " Stage C did not reclaim all evicted slabs");
    require(es_c.evicted_slabs == 0, tag + " Stage C evicted_slabs != 0");
    require(es_c.active_offloaded_experts == 0, tag + " Stage C active_offloaded_experts != 0");

    // Verify restored 0/128 GPU-resident speed and 32/32 exact parity!
    const auto r_c = run_greedy_decode(model, 0, prompt, 32, 3);
    require(r_c.tokens == ref_tokens, tag + " Stage C (reclaimed 0/128) greedy parity mismatch");
    std::cout << "  Stage C (restored 0/128): 32/32 EXACT parity, median=" << r_c.median_tok_s << " tok/s\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: elastic_vmm_test <model.gguf>\n";
        return 1;
    }
    try {
        int dev = 0;
        int vmm_supported = 0;
        if (hipGetDevice(&dev) != hipSuccess ||
            hipDeviceGetAttribute(&vmm_supported, hipDeviceAttributeVirtualMemoryManagementSupported, dev) != hipSuccess ||
            !vmm_supported) {
            std::cout << "[SKIP] elastic_vmm_test: ROCm VMM is unsupported on this device/driver\n";
            return 77;
        }
        g4::gpu::set_linear_backend(g4::gpu::LinearBackend::packed4);
        g4::GgufReader reader(argv[1]);
        g4::Tokenizer tok(reader);
        const std::string prompt_text =
            "Explain how virtual memory slab remapping eliminates fragmentation in GPU KV caches in three concise sentences.";
        std::vector<uint32_t> prompt = {2u}; // BOS
        auto enc = tok.encode(prompt_text);
        prompt.insert(prompt.end(), enc.begin(), enc.end());
        std::vector<uint32_t> short_prompt(prompt.begin(), prompt.begin() + std::min<size_t>(7, prompt.size()));
        std::cout << "Prompt tokens: " << prompt.size() << " (short tail test: " << short_prompt.size() << ")\n";

        // 0. 100% GPU-resident reference baseline (long prompt + short n<16 prompt).
        std::vector<uint32_t> ref_tokens, ref_short_tokens;
        double ref_speed = 0.0;
        {
            g4::ModelOptions ref_opts;
            ref_opts.diagnostic_name = "elastic_vmm_ref";
            ref_opts.sessions = 1;
            ref_opts.context = 4096;
            ref_opts.kv_format = g4::KvFormat::f16;
            ref_opts.decode_graph = true;
            ref_opts.fast_attention = true;
            ref_opts.tiled_prefill_attention = true;
            ref_opts.prefill_backend = g4::PrefillBackend::wmma;
            ref_opts.prefill_chunk = 512;
            g4::Model ref_model(reader, ref_opts);
            const auto r = run_greedy_decode(ref_model, 0, prompt, 32, 5);
            ref_tokens = r.tokens;
            ref_speed = r.median_tok_s;
            ref_short_tokens = run_greedy_decode(ref_model, 0, short_prompt, 16, 1).tokens;
            std::cout << "Reference 100% GPU-resident: median=" << ref_speed << " tok/s\n";
        }

        // 1. Real 4x200K f16/f16 admission, short tail-chunk (n<16) GPU WMMA parity,
        //    B=1 decode benchmark, AND B=4 simultaneous 4-session decode benchmark on 24 GiB!
        {
#ifdef _WIN32
            _putenv_s("G4_ELASTIC_LAZY_D2H", "");
#else
            unsetenv("G4_ELASTIC_LAZY_D2H");
#endif
            std::cout << "\n=== Real 4x200K f16/f16 Elastic VMM Test (24 GiB) ===\n";
            g4::ModelOptions opts;
            opts.sessions = 4;
            opts.context = 200000;
            opts.kv_format = g4::KvFormat::f16;
            opts.auto_offload = true;
            opts.elastic_offload = true;
            opts.decode_graph = true;
            opts.fast_attention = true;
            opts.tiled_prefill_attention = true;
            opts.prefill_backend = g4::PrefillBackend::wmma;
            opts.prefill_chunk = 512;
            g4::Model model(reader, opts);
            const auto es = model.elastic_stats();
            std::cout << "  4x200K f16/f16: elastic=" << es.active
                      << " pre_mirrored=" << es.pre_mirrored
                      << " total_slabs=" << es.total_slabs
                      << " exp_slabs=" << es.expert_slabs
                      << " evicted=" << es.evicted_slabs
                      << " init_kv_tokens=" << (uint64_t(es.mapped_kv_pages) * g4::kKvPageTokens)
                      << " max_kv_tokens=" << (uint64_t(es.max_kv_pages) * g4::kKvPageTokens) << "\n";
            require(es.active, "4x200K f16/f16 should activate elastic VMM");
            require(es.evicted_slabs == 0, "4x200K f16/f16 should start with 0/128 offloaded");
            require(es.mapped_kv_pages * g4::kKvPageTokens >= 300000u,
                    "4x200K f16/f16 should have >=300K initial KV tokens before first eviction");

            // Verify short tail-chunk (n=7 < 16) 0/128 WMMA prefill matches 100% GPU reference!
            const auto r_short = run_greedy_decode(model, 0, short_prompt, 16, 1);
            require(r_short.tokens == ref_short_tokens,
                    "4x200K f16/f16 Elastic short tail-chunk (n<16) prefill parity mismatch");
            std::cout << "  4x200K f16/f16 Elastic short tail-chunk (n=" << short_prompt.size()
                      << " < 16): 16/16 EXACT parity\n";

            // B=1 decode (5 trials)
            const auto r = run_greedy_decode(model, 0, prompt, 32, 5);
            require(r.tokens == ref_tokens, "4x200K f16/f16 Elastic B=1 greedy parity mismatch");
            std::cout << "  4x200K f16/f16 Elastic B=1 (0/128): 32/32 EXACT parity, 5-trial median="
                      << r.median_tok_s << " tok/s (vs GPU ref " << ref_speed << " tok/s)\n";

            // B=4 simultaneous 4-session decode (5 trials, 32 steps each = 128 tokens/trial)
            std::vector<double> b4_agg_speeds;
            for (int t = 0; t < 5; ++t) {
                std::array<uint32_t, 4> cur_tok{};
                std::array<std::vector<uint32_t>, 4> seqs;
                for (uint32_t s = 0; s < 4; ++s) {
                    model.reset(s);
                    cur_tok[s] = model.prefill(s, prompt);
                    seqs[s].reserve(32);
                    seqs[s].push_back(cur_tok[s]);
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t step = 1; step < 32; ++step) {
                    std::array<g4::DecodeInput, 4> batch = {{
                        {0u, cur_tok[0]}, {1u, cur_tok[1]}, {2u, cur_tok[2]}, {3u, cur_tok[3]}
                    }};
                    const auto nexts = model.step_batch(batch);
                    for (uint32_t s = 0; s < 4; ++s) {
                        cur_tok[s] = nexts[s];
                        seqs[s].push_back(cur_tok[s]);
                    }
                }
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                b4_agg_speeds.push_back(double(4 * 31) / sec);
                for (uint32_t s = 0; s < 4; ++s) {
                    require(seqs[s] == ref_tokens,
                            "4x200K f16/f16 Elastic B=4 session " + std::to_string(s) + " greedy parity mismatch");
                }
            }
            std::sort(b4_agg_speeds.begin(), b4_agg_speeds.end());
            std::cout << "  4x200K f16/f16 Elastic B=4 simultaneous (0/128): 4x 32/32 EXACT parity, "
                      << "5-trial median=" << b4_agg_speeds[2] << " agg tok/s ("
                      << (b4_agg_speeds[2] / 4.0) << " tok/s/session)\n";
        }

        // 2. Full Eviction -> Rebalance -> Reclamation lifecycle (Pre-Mirrored AND Lazy-D2H).
        run_lifecycle_test(reader, prompt, ref_tokens, false);
        run_lifecycle_test(reader, prompt, ref_tokens, true);

        std::cout << "\nALL ELASTIC VMM TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
