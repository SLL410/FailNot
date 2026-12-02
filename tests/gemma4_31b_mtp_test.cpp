#include "g4/gguf.hpp"
#include "g4/model.hpp"
#include "g4/models/gemma4_31b.hpp"
#include "g4/models/gemma4_31b_mtp.hpp"
#include "g4/tokenizer.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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
        throw std::runtime_error(std::string("gemma4_31b_mtp_test failed: ") + msg);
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

double median_of(std::vector<double> vals) {
    require(!vals.empty(), "median_of empty");
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

// Deterministic synthetic target logit generator conditioned on last token and step index.
std::vector<float> make_synthetic_logits(uint32_t vocab, uint32_t prev_tok, uint32_t step_idx) {
    std::vector<float> logits(vocab, -4.0f);
    uint64_t s = (uint64_t(prev_tok) + 17ull) * 0x9e3779b97f4a7c15ull ^
                 (uint64_t(step_idx) + 3ull) * 0xbf58476d1ce4e5b9ull;
    for (uint32_t i = 0; i < vocab; ++i) {
        const float u = g4::mtp_next_uniform(s);
        logits[i] = -3.0f + 8.0f * u;
    }
    // Create a few prominent logits so penalties can flip winners meaningfully.
    const uint32_t top0 = (prev_tok * 7u + step_idx * 3u + 1u) % vocab;
    const uint32_t top1 = (top0 + 5u) % vocab;
    const uint32_t top2 = (top0 + 11u) % vocab;
    logits[top0] = 6.2f;
    logits[top1] = 5.9f;
    logits[top2] = 5.4f;
    return logits;
}

// ============================================================================
// 1. Synthetic Unit Tests (Zero GPU / Zero Checkpoint Required)
// ============================================================================

void test_draft_greedy_min_prob() {
    // Sharp peak: logit[3] = 20, others = 0 -> argmax = 3, max_prob ~ 1.0
    std::vector<float> sharp(64, 0.0f);
    sharp[3] = 20.0f;
    auto pick = g4::mtp_pick_draft_greedy(sharp, true);
    require(pick.token == 3, "sharp argmax");
    require(pick.max_prob > 0.9999f, "sharp max_prob ~ 1");

    // Uniform 8-way tie: earliest ID (0) must win, max_prob == 0.125
    std::vector<float> flat(8, 2.5f);
    auto pick_flat = g4::mtp_pick_draft_greedy(flat, true);
    require(pick_flat.token == 0, "flat earliest-ID tie break");
    require(std::abs(pick_flat.max_prob - 0.125f) < 1e-6f, "flat max_prob == 1/8");

    // Nonfinite rejection.
    sharp[17] = std::numeric_limits<float>::quiet_NaN();
    require_throws([&] { (void)g4::mtp_pick_draft_greedy(sharp, false); }, "NaN draft logits");
    sharp[17] = std::numeric_limits<float>::infinity();
    require_throws([&] { (void)g4::mtp_pick_draft_greedy(sharp, true); }, "Inf draft logits");

    std::cout << "[PASS] test_draft_greedy_min_prob\n";
}

void test_greedy_exact_parity_no_penalties() {
    constexpr uint32_t V = 64;
    constexpr uint32_t kStop = 1;
    g4::SamplingOptions greedy{};
    greedy.greedy = true;
    uint64_t rng = 12345;
    auto is_stop = [](uint32_t t) { return t == kStop || t == 50; };

    // Case A: Softcap saturation earliest-ID tie break (1000.f vs 2000.f both saturate to 30.f -> ID 0 wins).
    {
        std::vector<float> raw(V, -10.0f);
        raw[0] = 1000.0f;
        raw[5] = 2000.0f;
        auto dist = g4::mtp_build_distribution(raw, greedy, {}, 30.0f);
        require(dist.count == 1 && dist.entries[0].id == 0,
                "softcap saturation earliest-ID tie-break");
    }

    // Case A2: High-magnitude near-softcap logits (199.5f..200.0f under softcap=30.0f, and 61.0f under softcap=10.0f)
    // must NOT be skipped by safe_raw_lower_bound() when a penalized or earlier entry saturates near +softcap.
    {
        // Penalized ID 50 sits at 199.5f (with tiny negative penalty=0.0f/repeat=1.0000001f -> triggers pen pass),
        // while earlier unpenalized ID 3 sits at 199.5f (exact tie -> earliest ID 3 must win) and ID 7 at 199.8f.
        g4::SamplingOptions pen_greedy{};
        pen_greedy.greedy = true;
        pen_greedy.presence_penalty = 1e-7f; // tiny positive penalty so ID 50 enters heap first with ~29.9999008f
        const std::vector<uint32_t> recent{50u};

        std::vector<float> raw(V, -10.0f);
        raw[50] = 199.5f;
        raw[3] = 199.5f;
        auto dist_tie = g4::mtp_build_distribution(raw, pen_greedy, recent, 30.0f);
        require(dist_tie.count == 1 && dist_tie.entries[0].id == 3,
                "near-softcap 199.5f unpenalized earlier ID must beat penalized 199.5f");

        raw[7] = 199.8f;
        auto dist_hi = g4::mtp_build_distribution(raw, pen_greedy, recent, 30.0f);
        // Compare against brute-force reference applying 30 * tanh(x / 30) to every element.
        float best_v = -std::numeric_limits<float>::infinity();
        uint32_t best_id = 0;
        for (uint32_t i = 0; i < V; ++i) {
            float v = 30.0f * std::tanh(raw[i] / 30.0f);
            if (i == 50) v -= pen_greedy.presence_penalty;
            if (v > best_v || (v == best_v && i < best_id)) {
                best_v = v;
                best_id = i;
            }
        }
        require(dist_hi.count == 1 && dist_hi.entries[0].id == best_id,
                "near-softcap 199.5f..199.8f matches brute-force softcap argmax");

        // Also check smaller softcap = 10.0f around raw = 61.0f..62.0f.
        std::vector<float> raw10(V, -10.0f);
        raw10[50] = 61.0f;
        raw10[2] = 61.5f;
        auto dist10 = g4::mtp_build_distribution(raw10, pen_greedy, recent, 10.0f);
        require(dist10.count == 1 && dist10.entries[0].id == 2,
                "smaller softcap=10.0f near-saturation candidate at 61.5f not skipped");
    }

    // Case B: All K=4 drafts accepted + bonus token emitted.
    {
        const std::vector<uint32_t> verify_toks{10, 20, 21, 22, 23}; // id_last=10, drafts=[20,21,22,23]
        std::vector<float> raw(5 * V, -5.0f);
        raw[0 * V + 20] = 9.0f; // accepts d_0=20
        raw[1 * V + 21] = 9.0f; // accepts d_1=21
        raw[2 * V + 22] = 9.0f; // accepts d_2=22
        raw[3 * V + 23] = 9.0f; // accepts d_3=23
        raw[4 * V + 44] = 9.0f; // bonus token = 44

        auto dec = g4::mtp_verify_logits_cpu(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 4, "all 4 drafts accepted");
        require(dec.h_row_index == 4, "h_row_index == 4");
        require(!dec.stopped_eos, "bonus not stop");
        const std::vector<uint32_t> exp{20, 21, 22, 23, 44};
        require(dec.emitted == exp, "emitted all 4 + bonus");
    }

    // Case C: Partial acceptance (accept d_0, d_1; mismatch at d_2 -> emit correction t_2).
    {
        const std::vector<uint32_t> verify_toks{10, 20, 21, 22, 23};
        std::vector<float> raw(5 * V, -5.0f);
        raw[0 * V + 20] = 9.0f; // accepts d_0=20
        raw[1 * V + 21] = 9.0f; // accepts d_1=21
        raw[2 * V + 37] = 9.0f; // mismatch: target wants 37, draft had 22
        raw[3 * V + 23] = 9.0f; // ignored
        raw[4 * V + 44] = 9.0f; // ignored

        auto dec = g4::mtp_verify_logits_cpu(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 2, "2 drafts accepted");
        require(dec.h_row_index == 2, "h_row_index == 2 for rollback pos0 + 3");
        require(!dec.stopped_eos, "correction not stop");
        const std::vector<uint32_t> exp{20, 21, 37};
        require(dec.emitted == exp, "emitted [20, 21, 37]");
    }

    // Case D: Immediate mismatch at i=0 (0 accepted -> emit t_0, h_row_index == 0).
    {
        const std::vector<uint32_t> verify_toks{10, 20, 21};
        std::vector<float> raw(3 * V, -5.0f);
        raw[0 * V + 15] = 9.0f; // mismatch at i=0
        raw[1 * V + 21] = 9.0f;
        raw[2 * V + 33] = 9.0f;

        auto dec = g4::mtp_verify_logits_cpu(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 0, "0 drafts accepted");
        require(dec.h_row_index == 0, "h_row_index == 0");
        const std::vector<uint32_t> exp{15};
        require(dec.emitted == exp, "emitted [15]");
    }

    // Case E: Stop token accepted mid-chain (must stop immediately and NOT emit subsequent tokens).
    {
        const std::vector<uint32_t> verify_toks{10, 20, kStop, 22};
        std::vector<float> raw(4 * V, -5.0f);
        raw[0 * V + 20] = 9.0f;
        raw[1 * V + kStop] = 9.0f;
        raw[2 * V + 22] = 9.0f;
        raw[3 * V + 33] = 9.0f;

        auto dec = g4::mtp_verify_logits_cpu(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f);
        require(dec.accepted_drafts == 2, "accepted d_0 and stop d_1");
        require(dec.stopped_eos, "stopped_eos true");
        require(dec.h_row_index == 1, "h_row_index == 1 (KV excludes stop token)");
        const std::vector<uint32_t> exp{20, kStop};
        require(dec.emitted == exp, "emitted stops at EOS");
    }

    // Case F: Nonfinite target verify logits must throw.
    {
        const std::vector<uint32_t> verify_toks{10, 20};
        std::vector<float> raw(2 * V, 0.0f);
        raw[13] = std::numeric_limits<float>::quiet_NaN();
        require_throws(
            [&] { (void)g4::mtp_verify_logits_cpu(raw, V, verify_toks, {}, greedy, {}, is_stop, rng, 30.0f); },
            "NaN target verify logits");
    }

    std::cout << "[PASS] test_greedy_exact_parity_no_penalties\n";
}

void test_greedy_incremental_penalties_parity() {
    constexpr uint32_t V = 64;
    constexpr uint32_t kTotalSteps = 64;
    constexpr uint32_t kDraftK = 6;

    g4::SamplingOptions sampling{};
    sampling.greedy = true;
    sampling.repeat_penalty = 1.18f;
    sampling.presence_penalty = 0.45f;
    sampling.frequency_penalty = 0.25f;
    sampling.repeat_last_n = 24;

    const std::vector<uint32_t> prompt{2, 5, 9, 13, 5, 2, 19, 23};
    auto is_stop = [](uint32_t) { return false; };

    // Reference: target-only 1-token-at-a-time greedy with penalties.
    std::vector<uint32_t> ref_tokens;
    std::vector<uint32_t> ref_recent = prompt;
    uint32_t ref_cur = 7; // initial token after prefill
    for (uint32_t step = 0; step < kTotalSteps; ++step) {
        ref_recent.push_back(ref_cur);
        const auto logits = make_synthetic_logits(V, ref_cur, step);
        const auto dist = g4::mtp_build_distribution(logits, sampling, ref_recent, 30.0f);
        const uint32_t next_tok = dist.entries[0].id;
        ref_tokens.push_back(next_tok);
        ref_cur = next_tok;
    }

    // Speculative: draft K=6 tokens (some matching target, some intentionally wrong) and verify in batches.
    std::vector<uint32_t> spec_tokens;
    std::vector<uint32_t> spec_recent = prompt;
    uint32_t spec_cur = 7;
    uint32_t step = 0;
    uint64_t draft_rng = 777;
    uint64_t verify_rng = 999;

    while (step < kTotalSteps) {
        const uint32_t k_eff = std::min(kDraftK, kTotalSteps - step - 1);
        std::vector<uint32_t> verify_toks;
        verify_toks.reserve(k_eff + 1);
        verify_toks.push_back(spec_cur);

        // Produce synthetic drafts that agree ~60% of the time and disagree ~40% of the time.
        uint32_t d_prev = spec_cur;
        std::vector<uint32_t> sim_recent = spec_recent;
        for (uint32_t k = 0; k < k_eff; ++k) {
            sim_recent.push_back(d_prev);
            const auto true_logits = make_synthetic_logits(V, d_prev, step + k);
            const uint32_t true_tok = g4::mtp_build_distribution(true_logits, sampling, sim_recent, 30.0f).entries[0].id;
            const bool make_match = (g4::mtp_next_uniform(draft_rng) < 0.6f);
            const uint32_t d_k = make_match ? true_tok : ((true_tok + 1u) % V);
            verify_toks.push_back(d_k);
            d_prev = d_k;
        }

        // Compute target raw logits for every row i = 0 .. k_eff.
        std::vector<float> batch_logits((k_eff + 1) * V);
        for (uint32_t i = 0; i <= k_eff; ++i) {
            const auto row = make_synthetic_logits(V, verify_toks[i], step + i);
            std::copy(row.begin(), row.end(), batch_logits.begin() + size_t(i) * V);
        }

        const auto dec = g4::mtp_verify_logits_cpu(
            batch_logits, V, verify_toks, {}, sampling, spec_recent, is_stop, verify_rng, 30.0f);

        const uint32_t m = static_cast<uint32_t>(dec.emitted.size());
        require(m >= 1 && m <= k_eff + 1, "valid emitted count");
        require(dec.h_row_index == m - 1, "h_row_index == m - 1");

        // Commit ONLY [verify_toks[0 .. m-1]] into recent history (exact rollback contract).
        spec_recent.insert(spec_recent.end(), verify_toks.begin(), verify_toks.begin() + m);
        spec_tokens.insert(spec_tokens.end(), dec.emitted.begin(), dec.emitted.end());
        spec_cur = dec.emitted.back();
        step += m;
    }

    require(spec_tokens == ref_tokens,
            "greedy speculative with incremental penalties must be 100% bit-identical to target-only");
    require(spec_recent == ref_recent,
            "committed recent token history must be 100% identical to target-only");

    std::cout << "[PASS] test_greedy_incremental_penalties_parity (64/64 exact with penalties)\n";
}

void test_stochastic_rejection_sampling_unbiased() {
    // Verify mathematical exactness of rejection sampling + residual norm(max(0, p - q)):
    // Over N=200,000 single-draft trials with skewed/adversarial q, empirical distribution MUST equal p.
    constexpr uint32_t V = 16;
    constexpr uint64_t kTrials = 200000;

    g4::SamplingOptions sampling{};
    sampling.greedy = false;
    sampling.temperature = 0.8f;
    sampling.top_k = 12;
    sampling.top_p = 0.95f;
    sampling.min_p = 0.02f;

    const std::vector<float> target_raw{
        4.2f, 3.8f, 3.5f, 3.1f, 2.7f, 2.4f, 2.0f, 1.8f,
        1.5f, 1.1f, 0.5f, 0.2f, -3.0f, -4.0f, -5.0f, -6.0f
    };
    // Deliberately skewed draft logits: over-weights tokens 1, 4, 12 (token 12 has p == 0!)
    // and under-weights tokens 0, 2, 3 (and gives near-zero mass to token 5).
    const std::vector<float> draft_raw{
        1.5f, 5.5f, 1.0f, 0.8f, 4.8f, -9.0f, 2.1f, 2.5f,
        0.3f, 0.9f, 0.1f, -2.0f, 4.0f, -5.0f, -5.0f, -5.0f
    };

    const g4::SparseDist31B p = g4::mtp_build_distribution(target_raw, sampling, {}, 30.0f);
    const g4::SparseDist31B q = g4::mtp_build_distribution(draft_raw, sampling, {}, 0.0f);
    require(p.count >= 6, "target distribution has broad support");
    require(q.prob(12) > 0.01f && p.prob(12) == 0.0f, "draft includes out-of-support token 12");

    std::array<uint64_t, V> counts{};
    uint64_t rng = 0x123456789abcdef0ull;
    auto no_stop = [](uint32_t) { return false; };

    // Build 2-row verify logits where row 0 is target_raw (for testing d_0) and row 1 is dummy.
    std::vector<float> two_rows(2 * V);
    std::copy(target_raw.begin(), target_raw.end(), two_rows.begin());
    std::copy(target_raw.begin(), target_raw.end(), two_rows.begin() + V);

    uint64_t accepted_count = 0;
    for (uint64_t t = 0; t < kTrials; ++t) {
        const uint32_t d0 = g4::mtp_sample_sparse(q, g4::mtp_next_uniform(rng));
        const std::array<uint32_t, 2> vtoks{0u, d0};
        const std::array<g4::SparseDist31B, 1> q_arr{q};
        const auto dec = g4::mtp_verify_logits_cpu(
            two_rows, V, vtoks, q_arr, sampling, {}, no_stop, rng, 30.0f);
        // The token emitted for position 0 is always dec.emitted[0] (either accepted d0 or residual t0).
        const uint32_t emitted0 = dec.emitted[0];
        require(emitted0 < V, "emitted token in range");
        ++counts[emitted0];
        accepted_count += dec.accepted_drafts;
    }

    // Verify zero mass on tokens outside supp(p) and chi-squared goodness-of-fit on supp(p).
    double max_abs_err = 0.0;
    double chi2 = 0.0;
    uint32_t dof = 0;
    for (uint32_t i = 0; i < V; ++i) {
        const double expected_p = static_cast<double>(p.prob(i));
        const double observed_p = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
        if (expected_p == 0.0) {
            require(counts[i] == 0, "out-of-support token must have exact 0 empirical probability");
        } else {
            const double exp_cnt = expected_p * static_cast<double>(kTrials);
            const double diff = static_cast<double>(counts[i]) - exp_cnt;
            chi2 += (diff * diff) / exp_cnt;
            ++dof;
            max_abs_err = std::max(max_abs_err, std::abs(observed_p - expected_p));
        }
    }
    // Expected theoretical acceptance rate = sum_x min(p(x), q(x)).
    double expected_alpha = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        expected_alpha += std::min(double(p.prob(i)), double(q.prob(i)));
    }
    const double observed_alpha = double(accepted_count) / double(kTrials);
    require(std::abs(observed_alpha - expected_alpha) < 0.006,
            "empirical acceptance rate matches sum min(p, q)");
    require(max_abs_err < 0.004, "empirical distribution matches exact target p");
    // For dof <= 12, chi2 < 35.0 corresponds to p > 0.0005 (practically zero false failure rate).
    require(chi2 < 40.0, "chi-squared goodness-of-fit passes");

    std::cout << "[PASS] test_stochastic_rejection_sampling_unbiased"
              << " (N=" << kTrials << ", max_abs_err=" << std::fixed << std::setprecision(5)
              << max_abs_err << ", chi2=" << std::setprecision(2) << chi2
              << ", dof=" << (dof > 0 ? dof - 1 : 0)
              << ", alpha=" << std::setprecision(4) << observed_alpha
              << " vs theory=" << expected_alpha << ")\n";
}

void test_tree_greedy_and_penalties_parity() {
    constexpr uint32_t V = 64;
    constexpr uint32_t kStop = 1;
    auto is_stop = [](uint32_t t) { return t == kStop; };

    // 1. Non-contiguous Top-2 alternate branch recovery:
    // Tree: 0(root=10) -> {1(20), 2(25)}; 1 -> {3(30), 4(31)}; 2 -> {5(40), 6(41)}; 5 -> {7(45)}
    {
        g4::SamplingOptions greedy{};
        greedy.greedy = true;
        const std::vector<uint32_t> tokens{10, 20, 25, 30, 31, 40, 41, 45};
        const std::vector<int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 5};
        std::vector<float> raw(8 * V, -5.0f);
        raw[0 * V + 25] = 9.0f; // root picks alternate child 2 (tok 25)!
        raw[2 * V + 40] = 9.0f; // node 2 picks child 5 (tok 40)!
        raw[5 * V + 45] = 9.0f; // node 5 picks child 7 (tok 45)!
        raw[7 * V + 55] = 9.0f; // leaf 7 emits bonus tok 55!

        const auto dec = g4::mtp_verify_tree_greedy_cpu(raw, V, tokens, parent, greedy, {}, is_stop, 8, 30.0f);
        const std::vector<uint32_t> exp_emit{25, 40, 45, 55};
        const std::vector<uint32_t> exp_nodes{0, 2, 5, 7};
        const std::vector<uint32_t> exp_commit{10, 25, 40, 45};
        require(dec.emitted == exp_emit, "tree alt-branch emitted [25, 40, 45, 55]");
        require(dec.accepted_nodes == exp_nodes, "tree alt-branch accepted_nodes [0, 2, 5, 7]");
        require(dec.committed_tokens == exp_commit, "tree alt-branch committed_tokens");
        require(dec.accepted_drafts == 3 && dec.h_row_index == 7 && !dec.stopped_eos,
                "tree alt-branch counts and h_row_index");
    }

    // 2. EOS mid-tree stops immediately and excludes EOS node from KV compaction.
    {
        g4::SamplingOptions greedy{};
        greedy.greedy = true;
        const std::vector<uint32_t> tokens{10, 20, 25, kStop, 35};
        const std::vector<int32_t> parent{-1, 0, 0, 2, 2};
        std::vector<float> raw(5 * V, -5.0f);
        raw[0 * V + 25] = 9.0f;
        raw[2 * V + kStop] = 9.0f;
        raw[3 * V + 44] = 9.0f;
        const auto dec = g4::mtp_verify_tree_greedy_cpu(raw, V, tokens, parent, greedy, {}, is_stop, 8, 30.0f);
        const std::vector<uint32_t> exp_emit{25, kStop};
        const std::vector<uint32_t> exp_nodes{0, 2};
        require(dec.emitted == exp_emit && dec.accepted_nodes == exp_nodes, "tree EOS mid-path");
        require(dec.h_row_index == 2 && dec.stopped_eos, "tree EOS h_row_index excludes stop node");
    }

    // 3. 64-step incremental repeat/presence/frequency penalties tree parity vs target-only.
    {
        g4::SamplingOptions sampling{};
        sampling.greedy = true;
        sampling.repeat_penalty = 1.15f;
        sampling.presence_penalty = 0.35f;
        sampling.frequency_penalty = 0.20f;
        sampling.repeat_last_n = 24;

        const std::vector<uint32_t> prompt{2, 5, 9, 13, 5, 2, 19, 23};
        auto no_stop = [](uint32_t) { return false; };
        constexpr uint32_t kTotalSteps = 64;

        std::vector<uint32_t> ref_tokens;
        std::vector<uint32_t> ref_recent = prompt;
        uint32_t ref_cur = 7;
        for (uint32_t step = 0; step < kTotalSteps; ++step) {
            ref_recent.push_back(ref_cur);
            const auto logits = make_synthetic_logits(V, ref_cur, step);
            const uint32_t next_tok = g4::mtp_build_distribution(logits, sampling, ref_recent, 30.0f).entries[0].id;
            ref_tokens.push_back(next_tok);
            ref_cur = next_tok;
        }

        std::vector<uint32_t> tree_out;
        std::vector<uint32_t> tree_recent = prompt;
        uint32_t cur = 7;
        uint32_t step = 0;
        uint64_t rng = 31337;
        while (step < kTotalSteps) {
            const uint32_t rem = kTotalSteps - step;
            // Build an 8-node branching tree where alternate children sometimes contain the true token.
            const std::vector<int32_t> parent{-1, 0, 0, 1, 1, 2, 2, 5};
            const std::vector<uint32_t> depth{0, 1, 1, 2, 2, 2, 2, 3};
            std::vector<uint32_t> t_toks(8, 0);
            t_toks[0] = cur;
            for (size_t i = 1; i < 8; ++i) {
                const uint32_t p_tok = t_toks[size_t(parent[i])];
                const auto l = make_synthetic_logits(V, p_tok, step + depth[size_t(parent[i])]);
                const uint32_t guess = g4::mtp_build_distribution(l, sampling, tree_recent, 30.0f).entries[0].id;
                t_toks[i] = (g4::mtp_next_uniform(rng) < 0.5f) ? guess : ((guess + uint32_t(i)) % V);
            }
            std::vector<float> batch_logits(8 * V);
            for (size_t i = 0; i < 8; ++i) {
                const auto row = make_synthetic_logits(V, t_toks[i], step + depth[i]);
                std::copy(row.begin(), row.end(), batch_logits.begin() + i * V);
            }
            const auto dec = g4::mtp_verify_tree_greedy_cpu(
                batch_logits, V, t_toks, parent, sampling, tree_recent, no_stop, rem, 30.0f);
            require(!dec.emitted.empty() && dec.emitted.size() == dec.accepted_nodes.size(),
                    "tree emitted size == accepted_nodes size");
            tree_recent.insert(tree_recent.end(), dec.committed_tokens.begin(), dec.committed_tokens.end());
            tree_out.insert(tree_out.end(), dec.emitted.begin(), dec.emitted.end());
            cur = dec.emitted.back();
            step += static_cast<uint32_t>(dec.emitted.size());
        }
        require(tree_out == ref_tokens, "tree greedy with penalties must be 100% identical to target-only");
        require(tree_recent == ref_recent, "tree committed recent history matches target-only");
    }

    std::cout << "[PASS] test_tree_greedy_and_penalties_parity (alt-branch + EOS + 64/64 penalties exact)\n";
}

// ============================================================================
// 2. Real MTP GGUF Validation & Admission Checks
// ============================================================================

void test_mtp_gguf_validation(const std::filesystem::path& mtp_path) {
    g4::GgufReader r(mtp_path);
    require(g4::is_gemma4_31b_mtp(r), "is_gemma4_31b_mtp returns true");
    const auto insp = g4::inspect_gemma4_31b_mtp(r);
    require(insp.block_count == 4, "MTP block_count == 4");
    require(insp.hidden_dim == 1024, "MTP hidden_dim == 1024");
    require(insp.backbone_hidden_dim == 5376, "MTP backbone_hidden_dim == 5376");
    require(insp.ffn_dim == 8192, "MTP ffn_dim == 8192");
    require(insp.query_heads == 32, "MTP query_heads == 32");
    require(insp.vocab_size == 262144, "MTP vocab_size == 262144");
    require(insp.tensor_count == 49, "MTP tensor_count == 49");
    require(insp.kv_bytes == 0, "MTP has ZERO own KV cache");
    require(insp.weight_bytes == 264169488ull, "MTP exact tensor weight bytes == 264,169,488");

    std::cout << "[PASS] test_mtp_gguf_validation ("
              << std::fixed << std::setprecision(2)
              << double(insp.weight_bytes) / double(1ull << 20)
              << " MiB, 49 tensors, 0 B KV)\n";
}

class MockMtpHost final : public g4::Gemma4_31B_MtpHost {
public:
    hipStream_t stream = nullptr;
    void* dummy_embd = nullptr;
    float* dummy_h = nullptr;
    float* dummy_h_out = nullptr;
    void* dummy_l58_k = nullptr;
    void* dummy_l58_v = nullptr;
    void* dummy_l59_s = nullptr;
    float* dummy_l59_knorm = nullptr;
    uint32_t pos = 0;
    bool has_pending = false;
    uint32_t single_step_calls = 0;
    g4::SamplingOptions sampling{};
    std::vector<uint32_t> recent;

    MockMtpHost() {
        require(hipStreamCreate(&stream) == hipSuccess, "hipStreamCreate");
        // Allocate enough Q4_0 rows for token ID 0..3 (each row: 5376/32 * 18 = 3024 B).
        const size_t embd_b = 4ull * (kHidden / 32u) * 18u;
        const size_t l58_b = 1056ull * 16u * 256u * 2u;
        const size_t l59_b = 256ull * 4u * 512u * 2u;
        require(hipMalloc(&dummy_embd, embd_b) == hipSuccess, "hipMalloc dummy_embd");
        require(hipMalloc(&dummy_h, kHidden * sizeof(float)) == hipSuccess, "hipMalloc dummy_h");
        require(hipMalloc(&dummy_h_out, kHidden * sizeof(float)) == hipSuccess, "hipMalloc dummy_h_out");
        require(hipMalloc(&dummy_l58_k, l58_b) == hipSuccess, "hipMalloc dummy_l58_k");
        require(hipMalloc(&dummy_l58_v, l58_b) == hipSuccess, "hipMalloc dummy_l58_v");
        require(hipMalloc(&dummy_l59_s, l59_b) == hipSuccess, "hipMalloc dummy_l59_s");
        require(hipMalloc(&dummy_l59_knorm, 512u * sizeof(float)) == hipSuccess, "hipMalloc dummy_l59_knorm");
        require(hipMemset(dummy_embd, 0, embd_b) == hipSuccess, "hipMemset dummy_embd");
        require(hipMemset(dummy_h, 0, kHidden * sizeof(float)) == hipSuccess, "hipMemset dummy_h");
        require(hipMemset(dummy_h_out, 0, kHidden * sizeof(float)) == hipSuccess, "hipMemset dummy_h_out");
        require(hipMemset(dummy_l58_k, 0, l58_b) == hipSuccess, "hipMemset dummy_l58_k");
        require(hipMemset(dummy_l58_v, 0, l58_b) == hipSuccess, "hipMemset dummy_l58_v");
        require(hipMemset(dummy_l59_s, 0, l59_b) == hipSuccess, "hipMemset dummy_l59_s");
        std::vector<float> ones(512u, 1.0f);
        require(hipMemcpy(dummy_l59_knorm, ones.data(), ones.size() * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess, "hipMemcpy dummy_l59_knorm");
    }
    ~MockMtpHost() override {
        if (dummy_l59_knorm) (void)hipFree(dummy_l59_knorm);
        if (dummy_l59_s) (void)hipFree(dummy_l59_s);
        if (dummy_l58_v) (void)hipFree(dummy_l58_v);
        if (dummy_l58_k) (void)hipFree(dummy_l58_k);
        if (dummy_h_out) (void)hipFree(dummy_h_out);
        if (dummy_h) (void)hipFree(dummy_h);
        if (dummy_embd) (void)hipFree(dummy_embd);
        if (stream) (void)hipStreamDestroy(stream);
    }

    uint32_t context_length() const noexcept override { return 4096; }
    uint32_t sessions() const noexcept override { return 1; }
    uint32_t position(uint32_t) const override { return pos; }
    bool is_stop(uint32_t t) const noexcept override { return t == 1 || t == 50 || t == 106; }
    g4::SamplingOptions session_sampling(uint32_t) const override { return sampling; }
    std::span<const uint32_t> recent_tokens(uint32_t) const override { return recent; }
    void commit_recent_tokens(uint32_t, std::span<const uint32_t> toks) override {
        recent.insert(recent.end(), toks.begin(), toks.end());
    }
    hipStream_t execution_stream() const noexcept override { return stream; }
    const void* target_token_embd_q4() const noexcept override { return dummy_embd; }
    const float* target_rope_freqs() const noexcept override { return nullptr; }
    g4::KvLayerView31B kv_layer_view_58(uint32_t) const override {
        g4::KvLayerView31B v{};
        v.is_global = false;
        v.ring = true;
        v.keqv = false;
        v.paged = false;
        v.kv_heads = 16;
        v.head_dim = 256;
        v.window = 1024;
        v.capacity = 1056;
        v.k_fmt = g4::KvFormat::f16;
        v.v_fmt = g4::KvFormat::f16;
        v.cache_k = dummy_l58_k;
        v.cache_v = dummy_l58_v;
        v.rope_base = 10000.0;
        return v;
    }
    g4::KvLayerView31B kv_layer_view_59(uint32_t) const override {
        g4::KvLayerView31B v{};
        v.is_global = true;
        v.ring = false;
        v.keqv = true;
        v.paged = false;
        v.kv_heads = 4;
        v.head_dim = 512;
        v.window = 0;
        v.capacity = 256;
        v.k_fmt = g4::KvFormat::f16;
        v.v_fmt = g4::KvFormat::f16;
        v.cache_k = dummy_l59_s;
        v.w_k_norm = dummy_l59_knorm;
        v.rope_base = 1000000.0;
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
    g4::VerifyResult31B step_verify(uint32_t, std::span<const uint32_t>, bool = false) override {
        throw std::logic_error("MockMtpHost::step_verify not expected in fallback test");
    }
    g4::VerifyResult31B step_verify_tree(uint32_t, const g4::TreeVerifyBatch31B&, bool = false) override {
        throw std::logic_error("MockMtpHost::step_verify_tree not expected in fallback test");
    }
    g4::VerifyResult31B step_verify_tree_device(uint32_t, const g4::DeviceTreeVerify31B&, bool = false) override {
        throw std::logic_error("MockMtpHost::step_verify_tree_device not expected in fallback test");
    }
    void compact_tree_kv(uint32_t, uint32_t pos0, std::span<const uint32_t> accepted_node_indices) override {
        pos = pos0 + static_cast<uint32_t>(accepted_node_indices.size());
    }
    void rollback_kv(uint32_t, uint32_t new_pos) override { pos = new_pos; }
};

void test_mtp_gpu_load_and_mock_host(const std::filesystem::path& mtp_path) {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        std::cout << "[SKIP] test_mtp_gpu_load_and_mock_host (no HIP device visible)\n";
        return;
    }
    g4::GgufReader mtp_r(mtp_path);
    MockMtpHost host;

    // Invalid MtpOptions must be rejected before GPU allocation.
    {
        g4::MtpOptions bad{};
        bad.draft_tokens = 0;
        require_throws([&] { (void)g4::make_mtp_assistant_31b(host, mtp_r, bad); }, "draft_tokens=0");
        bad.draft_tokens = 16;
        require_throws([&] { (void)g4::make_mtp_assistant_31b(host, mtp_r, bad); }, "draft_tokens=16");
        bad.draft_tokens = 6;
        bad.min_prob = -0.1f;
        require_throws([&] { (void)g4::make_mtp_assistant_31b(host, mtp_r, bad); }, "min_prob<0");
        bad.min_prob = 1.1f;
        require_throws([&] { (void)g4::make_mtp_assistant_31b(host, mtp_r, bad); }, "min_prob>1");
    }

    size_t free_before = 0, total_mem = 0;
    require(hipMemGetInfo(&free_before, &total_mem) == hipSuccess, "hipMemGetInfo before");

    {
        g4::MtpOptions opts{};
        opts.draft_tokens = 6;
        opts.min_prob = 0.0f;
        opts.use_graph = true;
        g4::MtpAssistant31B mtp_direct(host, mtp_r, opts);
        const auto st0 = mtp_direct.stats();
        require(st0.attached, "MTP stats attached");
        require(st0.draft_tokens == 6, "MTP stats draft_tokens == 6");
        require(st0.weight_bytes >= 264169488ull && st0.weight_bytes < (260ull << 20),
                "MTP device weight slab ~252 MiB");
        require(st0.scratch_bytes > 0 && st0.scratch_bytes < (16ull << 20),
                "MTP device scratch slab < 16 MiB");

        // Fallback 1: pending_hidden_device == nullptr -> delegates to step_target_single.
        host.pos = 16;
        host.has_pending = false;
        auto out1 = mtp_direct.speculative_step(0, 42, 10);
        require(out1.size() == 1 && out1[0] == 43, "fallback when pending_h invalid");
        require(host.single_step_calls == 1 && host.pos == 17 && host.has_pending,
                "single step updated host pos and pending_h");

        // Fallback 2: max_remaining == 1 -> delegates to step_target_single (0 tail-round overshoot).
        auto out2 = mtp_direct.speculative_step(0, 43, 1);
        require(out2.size() == 1 && out2[0] == 44, "fallback when max_remaining == 1");
        require(host.single_step_calls == 2 && host.pos == 18, "single step count == 2");

        // Fallback 3: pos0 == 0 -> delegates to step_target_single.
        host.pos = 0;
        auto out3 = mtp_direct.speculative_step(0, 44, 10);
        require(out3.size() == 1 && out3[0] == 45, "fallback when pos0 == 0");
        require(host.single_step_calls == 3 && host.pos == 1, "single step count == 3");

        const auto st1 = mtp_direct.stats();
        require(st1.rounds == 3 && st1.emitted_tokens == 3 && st1.drafted_tokens == 0,
                "fallback stats accounting");
        require(std::abs(st1.avg_tokens_per_round - 1.0) < 1e-9, "avg_tokens_per_round == 1.0");

        mtp_direct.reset_stats();
        const auto st2 = mtp_direct.stats();
        require(st2.attached && st2.rounds == 0 && st2.emitted_tokens == 0 &&
                    st2.weight_bytes == st0.weight_bytes,
                "reset_stats preserves weight_bytes");

        // Sequential reset graph persistence test:
        // Capture graph at pos0=16 (S=1), reset session, and verify ZERO re-capture + bit-exact output!
        const uint32_t d0 = mtp_direct.draft_one_step(0, 0, 16, host.dummy_h, host.dummy_h_out);
        const uint64_t cap1 = mtp_direct.graph_capture_count();
        require(cap1 == 1, "first draft_one_step captured 1 HIP graph");
        mtp_direct.on_session_reset(0);
        const uint32_t d1 = mtp_direct.draft_one_step(0, 0, 16, host.dummy_h, host.dummy_h_out);
        require(d1 == d0, "post-reset draft_one_step matches pre-reset token");
        require(mtp_direct.graph_capture_count() == cap1,
                "on_session_reset MUST preserve valid MTP HIP graphs (0 re-captures)");
        // Switch to a second split bucket (pos0=200 -> S=2), reset again, and confirm both buckets persist!
        const uint32_t d2 = mtp_direct.draft_one_step(0, 0, 200, host.dummy_h, host.dummy_h_out);
        const uint64_t cap2 = mtp_direct.graph_capture_count();
        require(cap2 == 2, "second split bucket captured 2nd HIP graph");
        mtp_direct.on_session_reset(0);
        require(mtp_direct.draft_one_step(0, 0, 16, host.dummy_h, host.dummy_h_out) == d0,
                "returning to bucket 1 after reset matches");
        require(mtp_direct.draft_one_step(0, 0, 200, host.dummy_h, host.dummy_h_out) == d2,
                "returning to bucket 2 after reset matches");
        require(mtp_direct.graph_capture_count() == cap2,
                "split-bucketed MTP HIP graphs persist across resets without re-capture");
    }

    size_t free_after = 0;
    require(hipMemGetInfo(&free_after, &total_mem) == hipSuccess, "hipMemGetInfo after");
    std::cout << "[PASS] test_mtp_gpu_load_and_mock_host (real 252 MiB GPU upload + RAII free, "
              << "free_before=" << std::fixed << std::setprecision(1)
              << double(free_before) / double(1ull << 20)
              << " MiB, free_after=" << double(free_after) / double(1ull << 20) << " MiB)\n";
}

void test_31b_admission_checks(const std::filesystem::path& model_path,
                               const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    require(g4::is_gemma4_31b(model_r), "target checkpoint is Gemma 4 31B Dense");
    const auto mtp_insp = g4::inspect_gemma4_31b_mtp(mtp_r);
    const uint64_t mtp_total_est = mtp_insp.weight_bytes + (8ull << 20); // ~252 MiB + ~8 MiB scratch

    constexpr uint64_t k24GiBUsable = uint64_t(23.2 * double(1ull << 30));
    constexpr uint64_t k32GiBUsable = uint64_t(31.2 * double(1ull << 30));

    auto check_plan = [&](const char* label, uint32_t sessions, uint32_t ctx,
                          g4::KvFormat fmt, uint64_t budget_bytes) {
        g4::ModelOptions o{};
        o.sessions = sessions;
        o.context = ctx;
        o.diagnostic_name = "mtp_admission";
        o.kv_format = fmt;
        o.keqv_global_kv = true;
        o.prefill_backend = g4::PrefillBackend::wmma;
        o.prefill_chunk = 512;
        const auto insp = g4::inspect_model(model_r, o);
        const uint64_t combined = insp.total_bytes() + mtp_total_est;
        std::cout << "  [Admission] " << label
                  << ": 31B=" << std::fixed << std::setprecision(2)
                  << double(insp.total_bytes()) / double(1ull << 30) << " GiB"
                  << " (weights=" << double(insp.weight_bytes) / double(1ull << 30)
                  << ", kv=" << double(insp.kv_bytes) / double(1ull << 30)
                  << ", ws=" << double(insp.workspace_bytes) / double(1ull << 30) << ")"
                  << " + MTP~" << double(mtp_total_est) / double(1ull << 20) << " MiB"
                  << " = " << double(combined) / double(1ull << 30) << " GiB"
                  << " (limit " << double(budget_bytes) / double(1ull << 30) << " GiB)\n";
        require(insp.keqv_global_kv, "31B inspection enabled keqv_global_kv");
        require(combined <= budget_bytes, "31B + MTP fits within target GPU VRAM budget");
    };

    check_plan("1x128K FP16 (24 GiB RX 7900 XTX)", 1, 131072, g4::KvFormat::f16, k24GiBUsable);
    check_plan("1x200K Q8_0 (24 GiB RX 7900 XTX)", 1, 200000, g4::KvFormat::q8_0, k24GiBUsable);
    check_plan("4x200K Q4_0 (32 GiB R9700)",       4, 200000, g4::KvFormat::q4_0, k32GiBUsable);
    std::cout << "[PASS] test_31b_admission_checks\n";
}

// ============================================================================
// 3. Real 31B + MTP Integration Tests on GPU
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

void test_real_short_prompt_and_ring_wrap_parity(const std::filesystem::path& model_path,
                                                 const std::filesystem::path& mtp_path,
                                                 bool run_bench) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);

    g4::ModelOptions opts{};
    opts.sessions = 1;
    opts.context = 4096;
    opts.diagnostic_name = "mtp_integration";
    opts.kv_format = g4::KvFormat::f16;
    opts.keqv_global_kv = true;
    opts.prefill_backend = g4::PrefillBackend::wmma;
    opts.prefill_chunk = 1024;
    opts.decode_graph = true;
    opts.fast_attention = true;
    opts.sampling.greedy = true;

    std::cout << "Loading Gemma 4 31B Dense QAT...\n";
    g4::Model model(model_r, opts);
    std::cout << "  [1] Loaded 31B model; running baseline short (64 tok)...\n";
    require(!model.has_mtp(), "MTP initially detached");

    // 1. Short prompt (64-token greedy baseline vs MTP).
    const std::string short_text =
        "Explain the mathematical reason why speculative decoding with "
        "rejection sampling produces the exact target distribution.";
    const auto short_prompt = encode_chat_u32(tok, short_text);
    require(short_prompt.size() >= 16, "short prompt tokenized");

    constexpr uint32_t kGenTokens = 64;
    const auto base_short = model.generate(0, short_prompt, kGenTokens);
    std::cout << "  [2] Baseline short done: prefill=" << base_short.prefill_seconds
              << "s decode=" << base_short.decode_seconds << "s\n";
    require(base_short.tokens.size() == kGenTokens || base_short.stopped_eos,
            "baseline short generation succeeded");
    const double base_tok_s = (base_short.decode_seconds > 0.0 && base_short.tokens.size() > 1)
                                  ? double(base_short.tokens.size() - 1) / base_short.decode_seconds
                                  : 0.0;

    // If benchmarking, measure 5-trial B=1 baseline BEFORE attaching MTP (never hold two 31B models).
    constexpr int kTrials = 5;
    double baseline_median = base_tok_s;
    if (run_bench) {
        std::vector<double> speeds;
        speeds.reserve(kTrials);
        for (int t = 0; t < kTrials; ++t) {
            const auto r = model.generate(0, short_prompt, kGenTokens);
            require(r.tokens == base_short.tokens, "baseline trial parity");
            speeds.push_back(double(r.tokens.size() - 1) / r.decode_seconds);
        }
        baseline_median = median_of(speeds);
    }

    // Also record baseline WITH penalties (32 tokens).
    g4::SamplingOptions pen_sampling{};
    pen_sampling.greedy = true;
    pen_sampling.repeat_penalty = 1.12f;
    pen_sampling.presence_penalty = 0.25f;
    pen_sampling.frequency_penalty = 0.15f;
    pen_sampling.repeat_last_n = 64;
    model.set_sampling(pen_sampling);
    const auto base_pen = model.generate(0, short_prompt, 32);

    // Build >1024-token prompt to force SWA ring wrap-around + rollback across wrap boundary.
    std::string long_text;
    for (int i = 0; i < 120; ++i) {
        long_text += "Section " + std::to_string(i) +
                     ": Sliding window attention wraps modulo ring capacity after 1024 tokens. ";
    }
    long_text += "\nSummarize the key invariant in one clear paragraph.";
    const auto long_prompt = encode_chat_u32(tok, long_text);
    require(long_prompt.size() > 1100 && long_prompt.size() < 3500,
            "long prompt exceeds 1024-token SWA window");

    g4::SamplingOptions pure_greedy{};
    pure_greedy.greedy = true;
    model.set_sampling(pure_greedy);
    std::cout << "  [3] Running baseline long (>1024 ring-wrap, prompt=" << long_prompt.size() << " tok)...\n";
    const auto base_long = model.generate(0, long_prompt, kGenTokens);
    std::cout << "  [4] Baseline long done: prefill=" << base_long.prefill_seconds
              << "s decode=" << base_long.decode_seconds << "s\n";
    require(base_long.tokens.size() == kGenTokens || base_long.stopped_eos,
            "baseline >1024 ring-wrap generation succeeded");

    // Reject invalid MtpOptions before valid attach.
    {
        g4::MtpOptions bad{};
        bad.draft_tokens = 0;
        require_throws([&] { model.attach_mtp(mtp_r, bad); }, "draft_tokens == 0 rejected");
        bad.draft_tokens = 16;
        require_throws([&] { model.attach_mtp(mtp_r, bad); }, "draft_tokens == 16 rejected");
        bad.draft_tokens = 6;
        bad.min_prob = 1.5f;
        require_throws([&] { model.attach_mtp(mtp_r, bad); }, "min_prob > 1 rejected");
    }

    // Attach MTP assistant (K=6, HIP Graph enabled).
    g4::MtpOptions mtp_opts{};
    mtp_opts.draft_tokens = 6;
    mtp_opts.min_prob = 0.0f;
    mtp_opts.use_graph = true;
    model.attach_mtp(mtp_r, mtp_opts);
    require(model.has_mtp(), "MTP attached");

    // 1a. Short prompt 64-tok 100% greedy parity!
    const auto mtp_short = model.generate(0, short_prompt, kGenTokens);
    require(mtp_short.tokens == base_short.tokens,
            "short prompt 64-tok MTP greedy MUST be 100% bit-identical to target-only");
    require(mtp_short.stopped_eos == base_short.stopped_eos, "short prompt stopped_eos matches");
    const auto st_short = model.mtp_stats();
    require(st_short.attached && st_short.rounds > 0 && st_short.drafted_tokens > 0,
            "MTP telemetry recorded");
    const double mtp_tok_s = (mtp_short.decode_seconds > 0.0 && mtp_short.tokens.size() > 1)
                                 ? double(mtp_short.tokens.size() - 1) / mtp_short.decode_seconds
                                 : 0.0;
    std::cout << "[PASS] real_short_prompt_64tok_greedy_parity (" << mtp_short.tokens.size()
              << "/" << base_short.tokens.size() << " exact, base=" << std::fixed << std::setprecision(1)
              << base_tok_s << " tok/s, mtp(K=6)=" << mtp_tok_s << " tok/s, alpha="
              << std::setprecision(3) << st_short.acceptance_rate
              << ", avg_tok/rnd=" << std::setprecision(2) << st_short.avg_tokens_per_round << ")\n";

    // 1b. Greedy WITH repeat/presence/frequency penalties parity!
    model.set_sampling(pen_sampling);
    const auto mtp_pen = model.generate(0, short_prompt, 32);
    require(mtp_pen.tokens == base_pen.tokens,
            "greedy with repeat/presence/frequency penalties MUST be 100% bit-identical to target-only");
    std::cout << "[PASS] real_greedy_penalties_parity (" << mtp_pen.tokens.size() << "/32 exact)\n";

    // 1c. step_burst() max_remaining exact truncation + zero tail-round overshoot + sequential reset parity!
    {
        model.set_sampling(pure_greedy);
        auto run_burst_exact = [&](uint32_t target_len) {
            model.reset(0);
            std::vector<uint32_t> out;
            out.reserve(target_len);
            uint32_t tok = model.prefill(0, short_prompt);
            out.push_back(tok);
            while (out.size() < target_len && !model.is_stop(tok)) {
                const uint32_t rem = target_len - uint32_t(out.size());
                const auto st_before = model.mtp_stats();
                auto burst = model.step_burst(0, tok, rem);
                const auto st_after = model.mtp_stats();
                require(!burst.empty() && burst.size() <= rem,
                        "step_burst must return 1..max_remaining tokens");
                if (rem == 1u) {
                    require(st_after.drafted_tokens == st_before.drafted_tokens,
                            "step_burst(max_remaining=1) must draft 0 tokens (no tail overshoot)");
                }
                for (uint32_t t : burst) {
                    out.push_back(t);
                    tok = t;
                    if (model.is_stop(t) || out.size() >= target_len) break;
                }
            }
            return out;
        };

        // Test exact stop at lengths 1, 2, 3, 17, and 64 (exercising rem==1, rem==2, and sequential resets!).
        for (uint32_t L : {1u, 2u, 3u, 17u, kGenTokens}) {
            const auto burst_toks = run_burst_exact(L);
            const uint32_t expected_len = std::min<uint32_t>(L, uint32_t(base_short.tokens.size()));
            require(burst_toks.size() == expected_len, "step_burst exact length");
            for (uint32_t i = 0; i < expected_len; ++i) {
                require(burst_toks[i] == base_short.tokens[i], "step_burst exact token parity");
            }
        }
        // Verify explicit rem==1 call after a burst also drafts 0 tokens.
        model.reset(0);
        uint32_t t0 = model.prefill(0, short_prompt);
        const auto st_b = model.mtp_stats();
        auto single = model.step_burst(0, t0, 1u);
        const auto st_a = model.mtp_stats();
        require(single.size() == 1 && single[0] == base_short.tokens[1], "step_burst(rem=1) exact token");
        require(st_a.drafted_tokens == st_b.drafted_tokens, "step_burst(rem=1) drafted 0 tokens");
        require(model.step_burst(0, single[0], 0u).empty(), "step_burst(rem=0) returns empty");
        std::cout << "[PASS] real_step_burst_max_remaining_and_reset_parity\n";
    }

    // 2. >1024-token SWA ring-wrap rollback + N=1024 prefill + L59 tail skip parity!
    model.set_sampling(pure_greedy);
    const auto mtp_long = model.generate(0, long_prompt, kGenTokens);
    require(mtp_long.tokens == base_long.tokens,
            ">1024-token SWA ring-wrap MTP greedy MUST be 100% bit-identical to target-only");
    require(mtp_long.stopped_eos == base_long.stopped_eos, "ring-wrap stopped_eos matches");
    std::cout << "[PASS] real_swa_ring_wrap_rollback_parity (prompt=" << long_prompt.size()
              << " tok, " << mtp_long.tokens.size() << "/" << base_long.tokens.size() << " exact)\n";

    // 2b. Lossless 0-Sync SpineTree16 (B_verify = 16, step_verify_tree_device + compact_tree_kv) parity!
    {
        g4::MtpOptions tree_opts{};
        tree_opts.draft_tokens = 7;
        tree_opts.min_prob = 0.0f;
        tree_opts.use_graph = true;
        tree_opts.use_tree = true;
        model.attach_mtp(mtp_r, tree_opts);

        model.set_sampling(pure_greedy);
        const auto tree_short = model.generate(0, short_prompt, kGenTokens);
        require(tree_short.tokens == base_short.tokens,
                "short prompt 64-tok SpineTree16 greedy MUST be 100% bit-identical to target-only");
        require(tree_short.stopped_eos == base_short.stopped_eos, "tree short stopped_eos matches");
        const auto st_tree = model.mtp_stats();
        const double tree_tok_s = (tree_short.decode_seconds > 0.0 && tree_short.tokens.size() > 1)
                                      ? double(tree_short.tokens.size() - 1) / tree_short.decode_seconds
                                      : 0.0;
        std::cout << "[PASS] real_spinetree16_short_64tok_greedy_parity (" << tree_short.tokens.size()
                  << "/" << base_short.tokens.size() << " exact, SpineTree16(B=16)=" << std::fixed
                  << std::setprecision(1) << tree_tok_s << " tok/s, avg_tok/rnd=" << std::setprecision(2)
                  << st_tree.avg_tokens_per_round << ")\n";

        // Sequential reset graph reuse parity for SpineTree16 + step_burst edge cases (rem=1,2,3,17,64).
        const auto tree_short_r2 = model.generate(0, short_prompt, kGenTokens);
        require(tree_short_r2.tokens == base_short.tokens,
                "SpineTree16 sequential reset graph reuse MUST be 100% bit-identical");
        for (uint32_t L : {1u, 2u, 3u, 17u, kGenTokens}) {
            model.reset(0);
            std::vector<uint32_t> out;
            out.reserve(L);
            uint32_t t = model.prefill(0, short_prompt);
            out.push_back(t);
            while (out.size() < L && !model.is_stop(t)) {
                const uint32_t rem = L - uint32_t(out.size());
                auto burst = model.step_burst(0, t, rem);
                require(!burst.empty() && burst.size() <= rem, "SpineTree16 step_burst valid length");
                for (uint32_t tok_i : burst) {
                    out.push_back(tok_i);
                    t = tok_i;
                    if (model.is_stop(tok_i) || out.size() >= L) break;
                }
            }
            const uint32_t exp_len = std::min<uint32_t>(L, uint32_t(base_short.tokens.size()));
            require(out.size() == exp_len, "SpineTree16 step_burst exact length");
            for (uint32_t i = 0; i < exp_len; ++i) {
                require(out[i] == base_short.tokens[i], "SpineTree16 step_burst exact parity");
            }
        }
        std::cout << "[PASS] real_spinetree16_reset_reuse_and_step_burst_parity\n";

        model.set_sampling(pen_sampling);
        const auto tree_pen = model.generate(0, short_prompt, 32);
        require(tree_pen.tokens == base_pen.tokens,
                "SpineTree16 greedy with repeat/presence/frequency penalties MUST be 100% bit-identical");
        std::cout << "[PASS] real_spinetree16_greedy_penalties_parity (" << tree_pen.tokens.size() << "/32 exact)\n";

        model.set_sampling(pure_greedy);
        const auto tree_long = model.generate(0, long_prompt, kGenTokens);
        require(tree_long.tokens == base_long.tokens,
                ">1024-token SWA ring-wrap SpineTree16 + compact_tree_kv MUST be 100% bit-identical");
        require(tree_long.stopped_eos == base_long.stopped_eos, "tree ring-wrap stopped_eos matches");
        std::cout << "[PASS] real_spinetree16_swa_ring_wrap_compaction_parity (prompt=" << long_prompt.size()
                  << " tok, " << tree_long.tokens.size() << "/" << base_long.tokens.size() << " exact)\n";

        // 2c. Linear K=11 & K=15 (B=12 & B=16 single-tile verify) exact parity!
        for (uint32_t K : {11u, 15u}) {
            g4::MtpOptions lin_wide{};
            lin_wide.draft_tokens = K;
            lin_wide.min_prob = 0.0f;
            lin_wide.use_graph = true;
            lin_wide.use_tree = false;
            model.attach_mtp(mtp_r, lin_wide);
            const auto wide_res = model.generate(0, short_prompt, kGenTokens);
            require(wide_res.tokens == base_short.tokens,
                    "Linear K=11/15 (B<=16) MUST be 100% bit-identical to target-only");
        }
        std::cout << "[PASS] real_linear_k11_k15_b16_parity\n";
    }

    // 3. Optional 5-trial decode tok/s & acceptance rate alpha sweep over Linear K=1..15 + SpineTree16.
    if (run_bench) {
        std::cout << "\n=== 5-Trial Decode Benchmark & K-Sweep (64 output tokens, greedy) ===\n";
        std::cout << "| Config | Median Decode tok/s | Speedup | Alpha | Avg tok/round |\n";
        std::cout << "|---|---:|---:|---:|---:|\n";
        std::cout << "| Target B=1 (no MTP) | " << std::fixed << std::setprecision(2)
                  << baseline_median << " | 1.00x | - | 1.00 |\n";

        auto bench_cfg = [&](const std::string& label, const g4::MtpOptions& ko) {
            model.attach_mtp(mtp_r, ko);
            (void)model.generate(0, short_prompt, kGenTokens); // 1 warmup (captures HIP graph)

            std::vector<double> speeds;
            double last_alpha = 0.0;
            double last_avg = 0.0;
            for (int t = 0; t < kTrials; ++t) {
                const auto before = model.mtp_stats();
                const auto r = model.generate(0, short_prompt, kGenTokens);
                const auto after = model.mtp_stats();
                require(r.tokens == base_short.tokens, "K-sweep 100% greedy parity");
                speeds.push_back(double(r.tokens.size() - 1) / r.decode_seconds);
                const uint64_t d_draft = after.drafted_tokens - before.drafted_tokens;
                const uint64_t d_acc = after.accepted_tokens - before.accepted_tokens;
                const uint64_t d_rnd = after.rounds - before.rounds;
                const uint64_t d_emit = after.emitted_tokens - before.emitted_tokens;
                last_alpha = d_draft ? double(d_acc) / double(d_draft) : 0.0;
                last_avg = d_rnd ? double(d_emit) / double(d_rnd) : 0.0;
            }
            const double med = median_of(speeds);
            std::cout << "| " << label << " | " << std::fixed << std::setprecision(2)
                      << med << " | " << std::setprecision(2) << (med / baseline_median) << "x | "
                      << std::setprecision(3) << last_alpha << " | "
                      << std::setprecision(2) << last_avg << " |\n";
        };

        for (uint32_t K : {1u, 3u, 5u, 6u, 7u, 11u, 15u}) {
            g4::MtpOptions ko{};
            ko.draft_tokens = K;
            ko.min_prob = 0.0f;
            ko.use_graph = true;
            ko.use_tree = false;
            bench_cfg("MTP Linear K=" + std::to_string(K) + " (K-Step Graph)", ko);
        }
        {
            g4::MtpOptions ko{};
            ko.draft_tokens = 7;
            ko.min_prob = 0.0f;
            ko.use_graph = true;
            ko.use_tree = true;
            bench_cfg("MTP SpineTree16 (0-Sync B=16)", ko);
        }
    }
}

void test_spinetree16_paged_kv_boundary(const std::filesystem::path& model_path,
                                        const std::filesystem::path& mtp_path) {
    g4::GgufReader model_r(model_path);
    g4::GgufReader mtp_r(mtp_path);
    g4::Tokenizer tok(model_r);
    const auto short_prompt = encode_chat_u32(
        tok, "Explain in two concise paragraphs how sliding window attention reduces KV cache memory.");
    // Context size crosses a 64-token page boundary AND leaves ctx - pos0 < 16 on the tail rounds!
    const uint32_t gen_n = 48u;
    const uint32_t ctx_len = uint32_t(short_prompt.size()) + gen_n;

    g4::ModelOptions paged_opts{};
    paged_opts.sessions = 1;
    paged_opts.context = ctx_len;
    paged_opts.diagnostic_name = "mtp_31b_paged_tree16";
    paged_opts.kv_format = g4::KvFormat::f16;
    paged_opts.keqv_global_kv = true;
    paged_opts.paged_kv = true;
    paged_opts.kv_pool_tokens = ctx_len;
    paged_opts.prefill_backend = g4::PrefillBackend::wmma;
    paged_opts.prefill_chunk = 512;
    paged_opts.decode_graph = true;
    paged_opts.sampling.greedy = true;

    g4::Model pmodel(model_r, paged_opts);
    const auto ref = pmodel.generate(0, short_prompt, gen_n);

    g4::MtpOptions tree_opts{};
    tree_opts.draft_tokens = 7;
    tree_opts.min_prob = 0.0f;
    tree_opts.use_graph = true;
    tree_opts.use_tree = true;
    pmodel.attach_mtp(mtp_r, tree_opts);

    const auto pres = pmodel.generate(0, short_prompt, gen_n);
    require(pres.tokens == ref.tokens,
            "paged SpineTree16 across 64-tok page boundary & ctx-pos0<16 MUST be 100% exact");
    require(pres.stopped_eos == ref.stopped_eos, "paged SpineTree16 stopped_eos matches");
    std::cout << "[PASS] real_spinetree16_paged_kv_boundary_and_short_ctx_parity (prompt="
              << short_prompt.size() << ", ctx=" << ctx_len << ", "
              << pres.tokens.size() << "/" << ref.tokens.size() << " exact)\n";
}

void test_prefill_chunk1024_and_l59_skip_parity(const std::filesystem::path& model_path) {
    g4::GgufReader model_r(model_path);
    g4::Tokenizer tok(model_r);
    std::string long_text;
    for (int i = 0; i < 120; ++i) {
        long_text += "Section " + std::to_string(i) +
                     ": Sliding window attention wraps modulo ring capacity after 1024 tokens. ";
    }
    long_text += "\nSummarize the key invariant in one clear paragraph.";
    const auto long_prompt = encode_chat_u32(tok, long_text);
    require(long_prompt.size() > 1100, "long prompt spans > 1024 tokens");

    const auto tmp_dump = std::filesystem::temp_directory_path() / "g4_31b_l59_ref_dump";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dump, ec);

    std::vector<float> ref_full_l59_logits(262144, 0.0f);
    std::vector<uint32_t> ref_full_l59_toks;
    {
        g4::ModelOptions ref_opts{};
        ref_opts.sessions = 1;
        ref_opts.context = 4096;
        ref_opts.diagnostic_name = "l59_ref";
        ref_opts.dump_dir = tmp_dump.string(); // Disables L59 tail skip -> full N-row L59 reference.
        ref_opts.kv_format = g4::KvFormat::f16;
        ref_opts.keqv_global_kv = true;
        ref_opts.prefill_backend = g4::PrefillBackend::wmma;
        ref_opts.prefill_chunk = 512;
        ref_opts.decode_graph = false;
        ref_opts.sampling.greedy = true;

        g4::Model ref_model(model_r, ref_opts);
        uint32_t t = ref_model.prefill(0, long_prompt, ref_full_l59_logits);
        ref_full_l59_toks.push_back(t);
        for (int i = 0; i < 8 && !ref_model.is_stop(t); ++i) {
            t = ref_model.step(0, t);
            ref_full_l59_toks.push_back(t);
        }
    }
    std::filesystem::remove_all(tmp_dump, ec);

    std::vector<float> chunk512_logits(262144, 0.0f);
    std::vector<uint32_t> chunk512_toks;
    {
        g4::ModelOptions opts512{};
        opts512.sessions = 1;
        opts512.context = 4096;
        opts512.diagnostic_name = "l59_fast512";
        opts512.kv_format = g4::KvFormat::f16;
        opts512.keqv_global_kv = true;
        opts512.prefill_backend = g4::PrefillBackend::wmma;
        opts512.prefill_chunk = 512;
        opts512.decode_graph = true;
        opts512.sampling.greedy = true;

        g4::Model m512(model_r, opts512);
        uint32_t t = m512.prefill(0, long_prompt, chunk512_logits);
        chunk512_toks.push_back(t);
        for (int i = 0; i < 8 && !m512.is_stop(t); ++i) {
            t = m512.step(0, t);
            chunk512_toks.push_back(t);
        }
    }

    std::vector<float> fast_logits(262144, 0.0f);
    std::vector<uint32_t> fast_toks;
    {
        g4::ModelOptions fast_opts{};
        fast_opts.sessions = 1;
        fast_opts.context = 4096;
        fast_opts.diagnostic_name = "l59_fast1024";
        fast_opts.kv_format = g4::KvFormat::f16;
        fast_opts.keqv_global_kv = true;
        fast_opts.prefill_backend = g4::PrefillBackend::wmma;
        fast_opts.prefill_chunk = 1024;
        fast_opts.decode_graph = true;
        fast_opts.sampling.greedy = true;

        g4::Model fast_model(model_r, fast_opts);
        uint32_t t = fast_model.prefill(0, long_prompt, fast_logits);
        fast_toks.push_back(t);
        for (int i = 0; i < 8 && !fast_model.is_stop(t); ++i) {
            t = fast_model.step(0, t);
            fast_toks.push_back(t);
        }
    }

    float max_diff_1024_vs_512 = 0.0f;
    float max_diff_l59_skip = 0.0f;
    for (size_t i = 0; i < fast_logits.size(); ++i) {
        max_diff_1024_vs_512 = std::max(max_diff_1024_vs_512, std::abs(fast_logits[i] - chunk512_logits[i]));
        max_diff_l59_skip = std::max(max_diff_l59_skip, std::abs(fast_logits[i] - ref_full_l59_logits[i]));
    }
    std::cout << "  [N1024 vs N512] prompt=" << long_prompt.size()
              << " tok, max_raw_logit_diff=" << std::scientific << std::setprecision(3) << max_diff_1024_vs_512
              << ", tokens=" << fast_toks.size() << "/" << chunk512_toks.size() << "\n";
    std::cout << "  [L59 tail-skip vs full-L59 FP16-BLAS] max_raw_logit_diff="
              << std::scientific << std::setprecision(3) << max_diff_l59_skip
              << ", tokens=" << fast_toks.size() << "/" << ref_full_l59_toks.size() << "\n";
    require(fast_toks == chunk512_toks,
            "N=1024 prefill must match N=512 prefill greedy tokens 100%");
    require(max_diff_1024_vs_512 < 1e-3f,
            "N=1024 prefill max raw logit diff vs N=512 must be < 1e-3");
    require(fast_toks == ref_full_l59_toks,
            "N=1024 + L59 tail skip must match N=512 full-L59 greedy tokens 100%");
    require(max_diff_l59_skip < 1e-2f,
            "N=1024 + L59 tail skip max raw logit diff vs FP16-BLAS full-L59 must be < 1e-2");
    std::cout << "[PASS] test_prefill_chunk1024_and_l59_skip_parity\n";
}

} // namespace

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    try {
        // Always run CPU synthetic unit tests (greedy parity, incremental penalties, stochastic rejection).
        test_draft_greedy_min_prob();
        test_greedy_exact_parity_no_penalties();
        test_greedy_incremental_penalties_parity();
        test_stochastic_rejection_sampling_unbiased();
        test_tree_greedy_and_penalties_parity();

        std::filesystem::path model_path;
        std::filesystem::path mtp_path;
        bool run_bench = false;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--bench") {
                run_bench = true;
            } else if (model_path.empty()) {
                model_path = arg;
            } else if (mtp_path.empty()) {
                mtp_path = arg;
            }
        }

        // Support single-arg MTP GGUF validation + GPU load mode (`gemma4_31b_mtp_test <mtp.gguf>`).
        if (!model_path.empty() && mtp_path.empty()) {
            g4::GgufReader probe(model_path);
            if (g4::is_gemma4_31b_mtp(probe)) {
                test_mtp_gguf_validation(model_path);
                test_mtp_gpu_load_and_mock_host(model_path);
                std::cout << "ALL MTP UNIT + GGUF + GPU LOAD TESTS PASSED\n";
                return 0;
            }
        }

        if (!model_path.empty() && !mtp_path.empty()) {
            test_mtp_gguf_validation(mtp_path);
            test_31b_admission_checks(model_path, mtp_path);
            test_real_short_prompt_and_ring_wrap_parity(model_path, mtp_path, run_bench);
            test_spinetree16_paged_kv_boundary(model_path, mtp_path);
            test_prefill_chunk1024_and_l59_skip_parity(model_path);
            std::cout << "ALL MTP UNIT + REAL 31B INTEGRATION TESTS PASSED\n";
        } else {
            std::cout << "ALL MTP SYNTHETIC UNIT TESTS PASSED "
                      << "(pass <31b.gguf> <mtp.gguf> [--bench] for live GPU integration tests)\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
