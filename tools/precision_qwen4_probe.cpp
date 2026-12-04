// Gate 3 end-to-end precision verification & 5-trial bottleneck profiler for Qwen4-35B-A3B.
// Compares native Qwen4_35B_Engine against Gate 0 vendor/llama.cpp reference oracle artifacts
// (Cases 1..4) and measures RX 7900 XTX B=1 decode & chunked prefill speed.

#include "g4/gguf.hpp"
#include "g4/json.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include "qwen4_35b_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr size_t kVocab = 248320;

struct ProbeArgs {
    std::string model_path = "qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    std::string ref_dir = "/home/user/.gemini/antigravity/brain/3d641f7c-153d-40c6-be94-27b6e5f71528/scratch/qwen4_gate0";
    std::string mode = "parity"; // parity | bench | all
    std::string prefill_backend = "wmma"; // wmma | sequential | rocblas
    uint32_t prefill_chunk = 1024;
    std::string kv_format = "f16";
    uint64_t ple_cache_mib = 0;
    bool paged_kv = true;
    uint32_t context = 8192;
    std::set<int> cases = {1, 2, 3, 4};
    int bench_trials = 5;
    int bench_decode_steps = 64;
    int bench_decode_warmup = 8;
    bool bench_skip_decode = false;
    bool bench_skip_prefill = false;
    int bench_long_ctx = 0; // if > 0, also benchmark decode after prefilling this many tokens
    std::vector<int> bench_prefill_lens = {2052, 4096};
};

g4::KvFormat parse_kv_format(std::string_view s) {
    if (s == "f16") return g4::KvFormat::f16;
    if (s == "q8_0") return g4::KvFormat::q8_0;
    if (s == "q4_0") return g4::KvFormat::q4_0;
    if (s == "f32") return g4::KvFormat::f32;
    throw std::invalid_argument("unsupported kv format: " + std::string(s));
}

g4::PrefillBackend parse_prefill_backend(std::string_view s) {
    if (s == "wmma") return g4::PrefillBackend::wmma;
    if (s == "rocblas") return g4::PrefillBackend::rocblas;
    if (s == "sequential") return g4::PrefillBackend::sequential;
    throw std::invalid_argument("unsupported prefill backend: " + std::string(s));
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

ProbeArgs parse_args(int argc, char** argv) {
    ProbeArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string_view k = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(k));
            return argv[++i];
        };
        if (k == "--model") a.model_path = need();
        else if (k == "--ref-dir") a.ref_dir = need();
        else if (k == "--mode") a.mode = need();
        else if (k == "--prefill-backend") a.prefill_backend = need();
        else if (k == "--prefill-chunk") a.prefill_chunk = static_cast<uint32_t>(std::stoul(need()));
        else if (k == "--kv-format") a.kv_format = need();
        else if (k == "--ple-cache-mib") a.ple_cache_mib = std::stoull(need());
        else if (k == "--paged-kv") a.paged_kv = (std::stoi(need()) != 0);
        else if (k == "--context") a.context = static_cast<uint32_t>(std::stoul(need()));
        else if (k == "--cases") {
            a.cases.clear();
            for (int c : parse_csv_ints(need())) a.cases.insert(c);
        } else if (k == "--bench-trials") a.bench_trials = std::stoi(need());
        else if (k == "--bench-decode-steps") a.bench_decode_steps = std::stoi(need());
        else if (k == "--bench-decode-warmup") a.bench_decode_warmup = std::stoi(need());
        else if (k == "--bench-skip-decode") a.bench_skip_decode = true;
        else if (k == "--bench-skip-prefill") a.bench_skip_prefill = true;
        else if (k == "--bench-long-ctx") a.bench_long_ctx = std::stoi(need());
        else if (k == "--bench-prefill-lens") a.bench_prefill_lens = parse_csv_ints(need());
        else if (k == "--help" || k == "-h") {
            std::cout
                << "usage: precision_qwen4_probe [options]\n"
                << "  --model <path>              Qwen4-35B shard-1 GGUF path\n"
                << "  --ref-dir <dir>             Gate 0 reference oracle directory\n"
                << "  --mode parity|bench|all     Execution mode (default: parity)\n"
                << "  --prefill-backend wmma|sequential|rocblas (default: wmma)\n"
                << "  --prefill-chunk <N>         Prefill chunk size (default: 1024, max 2048)\n"
                << "  --kv-format f16|q8_0|q4_0   KV format (default: f16)\n"
                << "  --ple-cache-mib <N>         PLE hot-row cache MiB (default: 0 = pure NVMe)\n"
                << "  --paged-kv 0|1              Enable paged KV (default: 1)\n"
                << "  --context <N>               Context size (default: 8192)\n"
                << "  --cases 1,2,3,4             Parity cases to run (default: 1,2,3,4)\n"
                << "  --bench-trials <N>          Speed benchmark trials (default: 5)\n"
                << "  --bench-decode-steps <N>    Decode steps per trial (default: 64)\n"
                << "  --bench-skip-decode         Skip short-ctx decode benchmark\n"
                << "  --bench-skip-prefill        Skip prefill benchmarks\n"
                << "  --bench-long-ctx <N>        Also run decode benchmark at context N (0=off)\n"
                << "  --bench-prefill-lens <csv>  Prefill lengths (default: 2052,4096)\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(k));
        }
    }
    if (!std::filesystem::exists(a.model_path)) {
        const std::string fallback =
            "/home/user/바탕화면/gemma4-optimize/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
        if (std::filesystem::exists(fallback)) a.model_path = fallback;
    }
    return a;
}

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open binary file: " + p.string());
    const std::streamsize sz = in.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0) {
        throw std::runtime_error("invalid binary file size: " + p.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<T> v(static_cast<size_t>(sz) / sizeof(T));
    if (!in.read(reinterpret_cast<char*>(v.data()), sz)) {
        throw std::runtime_error("failed reading binary file: " + p.string());
    }
    return v;
}

std::vector<uint32_t> read_tokens_bin(const std::filesystem::path& p) {
    const auto raw = read_bin<int32_t>(p);
    std::vector<uint32_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] < 0) throw std::runtime_error("negative token ID in " + p.string());
        out[i] = static_cast<uint32_t>(raw[i]);
    }
    return out;
}

std::vector<uint32_t> read_greedy_json_ids(const std::filesystem::path& p) {
    std::ifstream in(p);
    if (!in) throw std::runtime_error("cannot open json file: " + p.string());
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const auto root = g4::parse_json(text);
    const auto* toks = root.find("tokens");
    if (!toks || !toks->is_array()) throw std::runtime_error("missing tokens array in " + p.string());
    std::vector<uint32_t> ids;
    for (const auto& item : toks->as_array()) {
        const auto* idv = item.find("id");
        if (!idv) throw std::runtime_error("missing id in tokens array of " + p.string());
        ids.push_back(static_cast<uint32_t>(idv->as_int()));
    }
    return ids;
}

struct LogitMetrics {
    int non_finite = 0;
    double cosine = 0.0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double l2_rel = 0.0;
    double kld_ref_to_test = 0.0;
    double kld_test_to_ref = 0.0;
    uint32_t ref_top1_id = 0;
    float ref_top1_val = 0.0f;
    uint32_t test_top1_id = 0;
    float test_top1_val = 0.0f;
    bool top1_match = false;
    int top5_overlap = 0;
};

LogitMetrics compare_logits(std::span<const float> ref, std::span<const float> test) {
    if (ref.size() != kVocab || test.size() != kVocab) {
        throw std::runtime_error("compare_logits: unexpected vocab size");
    }
    LogitMetrics m{};
    double dot = 0.0, nr2 = 0.0, nt2 = 0.0, diff2 = 0.0, sum_abs = 0.0;
    double max_r = -std::numeric_limits<double>::infinity();
    double max_t = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < kVocab; ++i) {
        const float r = ref[i];
        const float t = test[i];
        if (!std::isfinite(t)) {
            ++m.non_finite;
            continue;
        }
        const double dr = static_cast<double>(r);
        const double dt = static_cast<double>(t);
        dot += dr * dt;
        nr2 += dr * dr;
        nt2 += dt * dt;
        const double d = std::abs(dt - dr);
        if (d > m.max_abs) m.max_abs = d;
        sum_abs += d;
        diff2 += d * d;
        if (dr > max_r) { max_r = dr; m.ref_top1_id = static_cast<uint32_t>(i); m.ref_top1_val = r; }
        if (dt > max_t) { max_t = dt; m.test_top1_id = static_cast<uint32_t>(i); m.test_top1_val = t; }
    }
    m.cosine = (nr2 > 0.0 && nt2 > 0.0) ? (dot / (std::sqrt(nr2) * std::sqrt(nt2))) : 0.0;
    m.mean_abs = sum_abs / static_cast<double>(kVocab);
    m.l2_rel = (nr2 > 0.0) ? std::sqrt(diff2 / nr2) : 0.0;
    m.top1_match = (m.ref_top1_id == m.test_top1_id);

    // Exact FP64 KLD(p_ref || p_test) and KLD(p_test || p_ref)
    double z_r = 0.0, z_t = 0.0;
    for (size_t i = 0; i < kVocab; ++i) {
        z_r += std::exp(static_cast<double>(ref[i]) - max_r);
        z_t += std::exp(static_cast<double>(test[i]) - max_t);
    }
    const double lse_r = max_r + std::log(z_r);
    const double lse_t = max_t + std::log(z_t);
    double kl_rt = 0.0, kl_tr = 0.0;
    for (size_t i = 0; i < kVocab; ++i) {
        const double lr = static_cast<double>(ref[i]) - lse_r;
        const double lt = static_cast<double>(test[i]) - lse_t;
        const double pr = std::exp(lr);
        const double pt = std::exp(lt);
        if (pr > 0.0) kl_rt += pr * (lr - lt);
        if (pt > 0.0) kl_tr += pt * (lt - lr);
    }
    m.kld_ref_to_test = kl_rt;
    m.kld_test_to_ref = kl_tr;

    // Top-5 overlap
    auto top5 = [](std::span<const float> x) {
        std::vector<uint32_t> idx(kVocab);
        std::iota(idx.begin(), idx.end(), 0u);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](uint32_t a, uint32_t b) { return x[a] > x[b]; });
        idx.resize(5);
        return idx;
    };
    const auto r5 = top5(ref);
    const auto t5 = top5(test);
    for (uint32_t id : t5) {
        if (std::find(r5.begin(), r5.end(), id) != r5.end()) ++m.top5_overlap;
    }
    return m;
}

void print_metrics(const char* label, const LogitMetrics& m) {
    std::printf(
        "[%s] non_finite=%d cosine=%.7f max_abs=%.4f mean_abs=%.5f l2_rel=%.5f "
        "KLD(ref||test)=%.6f KLD(test||ref)=%.6f top1=%s (ref=%u:%.4f test=%u:%.4f) top5=%d/5\n",
        label, m.non_finite, m.cosine, m.max_abs, m.mean_abs, m.l2_rel,
        m.kld_ref_to_test, m.kld_test_to_ref,
        m.top1_match ? "MATCH" : "MISMATCH",
        m.ref_top1_id, m.ref_top1_val, m.test_top1_id, m.test_top1_val,
        m.top5_overlap);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string decode_u32(const g4::Tokenizer& tok, const std::vector<uint32_t>& ids) {
    std::vector<g4::TokenId> tmp(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) tmp[i] = static_cast<g4::TokenId>(ids[i]);
    return tok.decode(tmp, false);
}

void run_parity(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a) {
    const std::filesystem::path ref_dir(a.ref_dir);
    std::vector<float> logits(kVocab);

    if (a.cases.count(1)) {
        const auto tokens = read_tokens_bin(ref_dir / "case1_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case1_logits.bin");
        const auto ref_greedy16 = read_greedy_json_ids(ref_dir / "case1_greedy16.json");

        model.reset(0);
        const uint32_t tok0 = model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case1_short_enko", m);

        std::vector<uint32_t> got;
        got.reserve(ref_greedy16.size());
        got.push_back(tok0);
        uint32_t cur = tok0;
        for (size_t i = 1; i < ref_greedy16.size(); ++i) {
            cur = model.step(0, cur);
            got.push_back(cur);
        }
        size_t exact = 0;
        for (size_t i = 0; i < ref_greedy16.size(); ++i) {
            if (got[i] == ref_greedy16[i]) ++exact;
        }
        std::printf("[Case1_greedy16] match=%zu/%zu text=\"%s\"\n",
                    exact, ref_greedy16.size(), decode_u32(tok, got).c_str());
        if (exact != ref_greedy16.size()) {
            std::printf("  ref_ids: ");
            for (uint32_t id : ref_greedy16) std::printf("%u ", id);
            std::printf("\n  got_ids: ");
            for (uint32_t id : got) std::printf("%u ", id);
            std::printf("\n");
        }
    }

    if (a.cases.count(2)) {
        const auto tokens = read_tokens_bin(ref_dir / "case2_tokens.bin");
        const auto ref_ple_rows = read_bin<int32_t>(ref_dir / "case2_ple_rows.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case2_logits.bin");

        // Verify exact PLE 16-row hash IDs across all 20 tokens (320 rows).
        std::vector<int32_t> tok_i32(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) tok_i32[i] = static_cast<int32_t>(tokens[i]);
        std::vector<int32_t> got_rows(tokens.size() * g4::qwen4::kPleNumHeads);
        g4::qwen4::PleTokenHistory hist{};
        g4::qwen4::PleHashConfig cfg{};
        g4::qwen4::compute_ple_row_ids(tok_i32.data(), static_cast<int>(tokens.size()), hist, cfg, got_rows.data());
        size_t row_match = 0;
        for (size_t i = 0; i < ref_ple_rows.size() && i < got_rows.size(); ++i) {
            if (got_rows[i] == ref_ple_rows[i]) ++row_match;
        }
        std::printf("[Case2_ple_rows] match=%zu/%zu\n", row_match, ref_ple_rows.size());

        model.reset(0);
        (void)model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case2_ple_eos_boundary", m);
    }

    if (a.cases.count(3)) {
        const auto tokens = read_tokens_bin(ref_dir / "case3_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case3_2052_logits.bin");
        const auto ref_greedy4 = read_greedy_json_ids(ref_dir / "case3_greedy4.json");

        model.reset(0);
        const uint32_t tok0 = model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case3_qsa_2052_evict", m);

        std::vector<uint32_t> got;
        got.reserve(ref_greedy4.size());
        got.push_back(tok0);
        uint32_t cur = tok0;
        for (size_t i = 1; i < ref_greedy4.size(); ++i) {
            cur = model.step(0, cur);
            got.push_back(cur);
        }
        size_t exact = 0;
        for (size_t i = 0; i < ref_greedy4.size(); ++i) {
            if (got[i] == ref_greedy4[i]) ++exact;
        }
        std::printf("[Case3_greedy4] match=%zu/%zu text=\"%s\"\n",
                    exact, ref_greedy4.size(), decode_u32(tok, got).c_str());
        if (exact != ref_greedy4.size()) {
            std::printf("  ref_ids: ");
            for (uint32_t id : ref_greedy4) std::printf("%u ", id);
            std::printf("\n  got_ids: ");
            for (uint32_t id : got) std::printf("%u ", id);
            std::printf("\n");
        }
    }

    if (a.cases.count(4)) {
        const auto tokens = read_tokens_bin(ref_dir / "case4_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case4_2055_logits.bin");

        model.reset(0);
        (void)model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case4_qsa_2055_tail", m);
    }
}

void run_bench(g4::Model& model, const ProbeArgs& a) {
    const std::filesystem::path ref_dir(a.ref_dir);
    const auto case1_tokens = read_tokens_bin(ref_dir / "case1_tokens.bin");
    const auto case3_tokens = read_tokens_bin(ref_dir / "case3_tokens.bin");

    // 1. Short-context B=1 decode 5-trial benchmark.
    if (!a.bench_skip_decode) {
        std::vector<double> dec_tok_s;
        std::vector<double> dec_ms_tok;
        for (int trial = 0; trial < a.bench_trials; ++trial) {
            if (!model.can_truncate(0, 0)) throw std::runtime_error("can_truncate(0,0) returned false");
            model.truncate(0, 0);
            uint32_t tok = model.prefill(0, case1_tokens);
            for (int w = 0; w < a.bench_decode_warmup; ++w) {
                tok = model.step(0, tok);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < a.bench_decode_steps; ++s) {
                tok = model.step(0, tok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double tps = static_cast<double>(a.bench_decode_steps) / sec;
            const double mpt = (sec * 1000.0) / static_cast<double>(a.bench_decode_steps);
            dec_tok_s.push_back(tps);
            dec_ms_tok.push_back(mpt);
            std::printf("[Bench-Decode] trial=%d/%d steps=%d elapsed=%.4fs speed=%.2f tok/s (%.3f ms/tok)\n",
                        trial + 1, a.bench_trials, a.bench_decode_steps, sec, tps, mpt);
        }
        const double med_tps = median_of(dec_tok_s);
        const double mean_tps = std::accumulate(dec_tok_s.begin(), dec_tok_s.end(), 0.0) / dec_tok_s.size();
        const auto [min_it, max_it] = std::minmax_element(dec_tok_s.begin(), dec_tok_s.end());
        std::printf("[Bench-Decode-Summary] trials=%d median=%.2f tok/s mean=%.2f tok/s min=%.2f max=%.2f (median %.3f ms/tok)\n",
                    a.bench_trials, med_tps, mean_tps, *min_it, *max_it, median_of(dec_ms_tok));
    }

    // 1b. Optional long-context B=1 decode benchmark (e.g. QSA sparse eviction active at ctx >= 2052).
    if (a.bench_long_ctx > 0 && static_cast<uint32_t>(a.bench_long_ctx + a.bench_decode_steps + a.bench_decode_warmup + 4) <= a.context) {
        std::vector<uint32_t> long_prompt;
        long_prompt.reserve(static_cast<size_t>(a.bench_long_ctx));
        while (long_prompt.size() < static_cast<size_t>(a.bench_long_ctx)) {
            const size_t take = std::min(case3_tokens.size(), static_cast<size_t>(a.bench_long_ctx) - long_prompt.size());
            long_prompt.insert(long_prompt.end(), case3_tokens.begin(), case3_tokens.begin() + static_cast<std::ptrdiff_t>(take));
        }
        std::vector<double> ldec_tps, ldec_mpt;
        for (int trial = 0; trial < a.bench_trials; ++trial) {
            model.reset(0);
            uint32_t tok = model.prefill(0, long_prompt);
            for (int w = 0; w < a.bench_decode_warmup; ++w) tok = model.step(0, tok);
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < a.bench_decode_steps; ++s) tok = model.step(0, tok);
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            const double tps = static_cast<double>(a.bench_decode_steps) / sec;
            const double mpt = (sec * 1000.0) / static_cast<double>(a.bench_decode_steps);
            ldec_tps.push_back(tps);
            ldec_mpt.push_back(mpt);
            std::printf("[Bench-Decode-LongCtx ctx=%d] trial=%d/%d steps=%d elapsed=%.4fs speed=%.2f tok/s (%.3f ms/tok)\n",
                        a.bench_long_ctx, trial + 1, a.bench_trials, a.bench_decode_steps, sec, tps, mpt);
        }
        const auto [mn, mx] = std::minmax_element(ldec_tps.begin(), ldec_tps.end());
        std::printf("[Bench-Decode-LongCtx-Summary ctx=%d] trials=%d median=%.2f tok/s min=%.2f max=%.2f (median %.3f ms/tok)\n",
                    a.bench_long_ctx, a.bench_trials, median_of(ldec_tps), *mn, *mx, median_of(ldec_mpt));
    }

    // 2. Prefill 5-trial benchmarks (e.g. P=2052, P=4096).
    if (!a.bench_skip_prefill) {
        for (int plen : a.bench_prefill_lens) {
            if (plen <= 0 || static_cast<uint32_t>(plen) > a.context) continue;
            std::vector<uint32_t> prompt;
            prompt.reserve(static_cast<size_t>(plen));
            while (prompt.size() < static_cast<size_t>(plen)) {
                const size_t take = std::min(case3_tokens.size(), static_cast<size_t>(plen) - prompt.size());
                prompt.insert(prompt.end(), case3_tokens.begin(), case3_tokens.begin() + static_cast<std::ptrdiff_t>(take));
            }

            // Warmup
            model.reset(0);
            (void)model.prefill(0, prompt);

            std::vector<double> pf_tps;
            for (int trial = 0; trial < a.bench_trials; ++trial) {
                model.reset(0);
                const auto t0 = std::chrono::steady_clock::now();
                (void)model.prefill(0, prompt);
                const auto t1 = std::chrono::steady_clock::now();
                const double sec = std::chrono::duration<double>(t1 - t0).count();
                const double tps = static_cast<double>(plen) / sec;
                pf_tps.push_back(tps);
                std::printf("[Bench-Prefill P=%d chunk=%u] trial=%d/%d elapsed=%.4fs speed=%.2f tok/s\n",
                            plen, a.prefill_chunk, trial + 1, a.bench_trials, sec, tps);
            }
            const double med = median_of(pf_tps);
            const double mean = std::accumulate(pf_tps.begin(), pf_tps.end(), 0.0) / pf_tps.size();
            const auto [mn, mx] = std::minmax_element(pf_tps.begin(), pf_tps.end());
            std::printf("[Bench-Prefill-Summary P=%d chunk=%u] trials=%d median=%.2f tok/s mean=%.2f tok/s min=%.2f max=%.2f\n",
                        plen, a.prefill_chunk, a.bench_trials, med, mean, *mn, *mx);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const ProbeArgs a = parse_args(argc, argv);

        hipDeviceProp_t gpu{};
        if (hipGetDeviceProperties(&gpu, 0) != hipSuccess) {
            throw std::runtime_error("failed to query HIP device 0");
        }
        const char* act_env = std::getenv("G4_QWEN4_ACT_MODE");
        const char* graph_env = std::getenv("G4_QWEN4_GRAPH");
        const char* fast_env = std::getenv("G4_QWEN4_BLAS_FAST");
        const char* scat_env = std::getenv("G4_QWEN4_MOE_SCATTER");
        const char* preq_env = std::getenv("G4_QWEN4_MOE_DOWN_PREQUANT");
        std::printf("Device: %s (%s)\n", gpu.name, gpu.gcnArchName);
        std::printf("Config: mode=%s prefill=%s chunk=%u kv=%s paged=%d ple_cache_mib=%llu act=%s graph=%s blas_fast=%s moe_scatter=%s moe_preq=%s ctx=%u\n",
                    a.mode.c_str(), a.prefill_backend.c_str(), a.prefill_chunk, a.kv_format.c_str(),
                    a.paged_kv ? 1 : 0, static_cast<unsigned long long>(a.ple_cache_mib),
                    (act_env && *act_env) ? act_env : "q8_1(default)",
                    (graph_env && *graph_env) ? graph_env : "1(default)",
                    (fast_env && *fast_env) ? fast_env : "1(default)",
                    (scat_env && *scat_env) ? scat_env : "0(default)",
                    (preq_env && *preq_env) ? preq_env : "0(default)",
                    a.context);

        const auto load_t0 = std::chrono::steady_clock::now();
        g4::GgufReader reader(a.model_path);
        g4::Tokenizer tok(reader);

        g4::ModelOptions opt{};
        opt.context = a.context;
        opt.sessions = 1;
        opt.diagnostic_name = "qwen4_gate3_probe";
        opt.kv_format = parse_kv_format(a.kv_format);
        opt.paged_kv = a.paged_kv;
        opt.prefill_backend = parse_prefill_backend(a.prefill_backend);
        opt.prefill_chunk = a.prefill_chunk;
        opt.ple_cache_mib = a.ple_cache_mib;
        opt.auto_offload = false;
        opt.sampling.greedy = true;

        g4::Model model(reader, opt);
        const auto load_t1 = std::chrono::steady_clock::now();
        const double load_s = std::chrono::duration<double>(load_t1 - load_t0).count();
        std::printf("Loaded Qwen4-35B-A3B in %.2fs (weights=%.2f GiB, kv=%.2f MiB, ws=%.2f MiB)\n",
                    load_s,
                    static_cast<double>(model.inspection().weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(model.inspection().kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(model.inspection().workspace_bytes) / (1024.0 * 1024.0));

        if (a.mode == "parity" || a.mode == "all") {
            run_parity(model, tok, a);
        }
        if (a.mode == "bench" || a.mode == "all") {
            run_bench(model, a);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "precision_qwen4_probe ERROR: %s\n", e.what());
        return 1;
    }
}
