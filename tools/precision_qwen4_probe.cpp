// Gate 3 end-to-end precision verification & 5-trial bottleneck profiler for Qwen4-35B-A3B.
// Compares native Qwen4_35B_Engine against Gate 0 vendor/llama.cpp reference oracle artifacts
// (Cases 1..4) and measures RX 7900 XTX B=1 decode & chunked prefill speed.

#include "g4/chat.hpp"
#include "g4/gguf.hpp"
#include "g4/json.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include "qwen4_35b_kernels.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#if defined(__linux__)
#include <malloc.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr size_t kVocab = 248320;
constexpr size_t kFreshPrefillTokens = 256;
constexpr double kMinLogitCosine = 0.97;
constexpr double kParityMaxKld = 0.10;

struct TeacherForcedLimits {
    double mean_kld = kParityMaxKld;
    double p99_kld = kParityMaxKld;
    double max_kld = kParityMaxKld;
    double abs_ppl_delta_pct = 10.0;
};

struct ProbeArgs {
    std::string model_path = "qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
    std::string dflash2_model_path;
    std::string lora_path;
    std::optional<float> lora_scale;
    std::optional<bool> dflash2_tree;
    std::optional<std::string> dflash2_p_min;
    std::optional<std::string> dflash2_tree_nodes;
    bool batch_reference_b1 = false;
    std::string ref_dir = "/home/user/.gemini/antigravity/brain/3d641f7c-153d-40c6-be94-27b6e5f71528/scratch/qwen4_gate0";
    std::string mode = "parity"; // parity | bench | audit | determinism | teacher-forced | dflash2-parity | dflash2-bench | batch-bench | dflash2-batch-parity | dflash2-batch-bench | all
    int dflash2_steps = 256;
    uint32_t sessions = 1;
    size_t dflash2_long_ctx = 5120;
    std::string dflash2_workload = "all"; // all | code | enko | longctx
    std::string effort = "off";           // off | low | high | xhigh (official Qwen4 chat template)
    std::string prefill_backend = "wmma"; // wmma | sequential | rocblas
    uint32_t prefill_chunk = 1024;
    int prefill_passes = 1;
    bool decode_graph = true;
    std::string kv_format = "f16";
    std::string kv_k_format;
    std::string kv_v_format;
    std::string kv_transform = "none";
    uint64_t ple_cache_mib = 0;
    bool paged_kv = true;
    uint32_t context = 8192;
    std::set<int> cases = {1, 2, 3, 4};
    std::string tf_tokens_path;
    std::string tf_ref_logits_path;
    bool tf_native_diagnostic = false;
    TeacherForcedLimits tf_limits;
    int bench_trials = 5;
    int bench_decode_steps = 64;
    int bench_decode_warmup = 8;
    bool bench_skip_decode = false;
    bool bench_skip_prefill = false;
    int bench_long_ctx = 0; // if > 0, also benchmark decode after prefilling this many tokens
    std::vector<int> bench_prefill_lens = {2052, 4096};
};

g4::KvFormat parse_kv_format_arg(std::string_view s) {
    g4::KvFormat fmt{};
    if (!g4::parse_kv_format(s, fmt)) {
        throw std::invalid_argument("unsupported kv format: " + std::string(s));
    }
    return fmt;
}

g4::KvTransform parse_kv_transform_arg(std::string_view s) {
    g4::KvTransform t{};
    if (!g4::parse_kv_transform(s, t)) {
        throw std::invalid_argument("unsupported kv transform: " + std::string(s));
    }
    return t;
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

double parse_limit(std::string_view flag, const std::string& input) {
    double value = 0.0;
    const auto end = input.data() + input.size();
    const auto [ptr, ec] = std::from_chars(input.data(), end, value);
    if (ec != std::errc{} || ptr != end || !std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string(flag) + " must be finite and nonnegative");
    }
    return value;
}

ProbeArgs parse_args(int argc, char** argv) {
    ProbeArgs a;
    if (const char* env_xform = std::getenv("G4_KV_TRANSFORM"); env_xform && *env_xform) {
        (void)parse_kv_transform_arg(env_xform);
        a.kv_transform = env_xform;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string_view k = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(k));
            return argv[++i];
        };
        if (k == "--model") a.model_path = need();
        else if (k == "--dflash2-model") a.dflash2_model_path = need();
        else if (k == "--lora") a.lora_path = need();
        else if (k == "--lora-scale") {
            const std::string input = need();
            float scale = 0.0f;
            const auto end = input.data() + input.size();
            const auto [ptr, ec] = std::from_chars(input.data(), end, scale);
            if (ec != std::errc{} || ptr != end || !std::isfinite(scale)) {
                throw std::invalid_argument("--lora-scale must be finite");
            }
            a.lora_scale = scale;
        } else if (k == "--dflash2-tree") {
            const std::string input = need();
            if (input != "0" && input != "1") throw std::invalid_argument("--dflash2-tree must be 0 or 1");
            a.dflash2_tree = (input == "1");
        } else if (k == "--dflash2-p-min") {
            const std::string input = need();
            if (parse_limit(k, input) > 1.0) throw std::invalid_argument("--dflash2-p-min must be in [0,1]");
            a.dflash2_p_min = input;
        } else if (k == "--dflash2-tree-nodes") {
            const std::string input = need();
            unsigned nodes = 0;
            const auto end = input.data() + input.size();
            const auto [ptr, ec] = std::from_chars(input.data(), end, nodes);
            if (ec != std::errc{} || ptr != end || nodes < 2 || nodes > 16) {
                throw std::invalid_argument("--dflash2-tree-nodes must be in 2..16");
            }
            a.dflash2_tree_nodes = input;
        } else if (k == "--batch-reference-b1") a.batch_reference_b1 = true;
        else if (k == "--dflash2-steps") a.dflash2_steps = std::stoi(need());
        else if (k == "--sessions") a.sessions = static_cast<uint32_t>(std::stoul(need()));
        else if (k == "--dflash2-long-ctx") a.dflash2_long_ctx = static_cast<size_t>(std::stoull(need()));
        else if (k == "--dflash2-workload") a.dflash2_workload = need();
        else if (k == "--effort") a.effort = need();
        else if (k == "--ref-dir") a.ref_dir = need();
        else if (k == "--mode") a.mode = need();
        else if (k == "--prefill-backend") a.prefill_backend = need();
        else if (k == "--prefill-chunk") a.prefill_chunk = static_cast<uint32_t>(std::stoul(need()));
        else if (k == "--prefill-passes") a.prefill_passes = std::stoi(need());
        else if (k == "--decode-graph") a.decode_graph = (std::stoi(need()) != 0);
        else if (k == "--kv-format") a.kv_format = need();
        else if (k == "--kv-k-format") a.kv_k_format = need();
        else if (k == "--kv-v-format") a.kv_v_format = need();
        else if (k == "--kv-transform") a.kv_transform = need();
        else if (k == "--ple-cache-mib") a.ple_cache_mib = std::stoull(need());
        else if (k == "--paged-kv") a.paged_kv = (std::stoi(need()) != 0);
        else if (k == "--context") a.context = static_cast<uint32_t>(std::stoul(need()));
        else if (k == "--cases") {
            a.cases.clear();
            const auto parsed = parse_csv_ints(need());
            if (parsed.empty()) {
                throw std::invalid_argument("--cases must specify at least one valid case ID (1..4)");
            }
            for (int c : parsed) {
                if (c < 1 || c > 4) {
                    throw std::invalid_argument("invalid parity case ID: " + std::to_string(c) + " (expected 1..4)");
                }
                a.cases.insert(c);
            }
        } else if (k == "--tf-tokens") a.tf_tokens_path = need();
        else if (k == "--tf-ref-logits") a.tf_ref_logits_path = need();
        else if (k == "--tf-native-diagnostic") a.tf_native_diagnostic = true;
        else if (k == "--tf-max-mean-kld") a.tf_limits.mean_kld = parse_limit(k, need());
        else if (k == "--tf-max-p99-kld") a.tf_limits.p99_kld = parse_limit(k, need());
        else if (k == "--tf-max-kld") a.tf_limits.max_kld = parse_limit(k, need());
        else if (k == "--tf-max-abs-ppl-delta-pct") a.tf_limits.abs_ppl_delta_pct = parse_limit(k, need());
        else if (k == "--bench-trials") a.bench_trials = std::stoi(need());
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
                << "  --dflash2-model <path>      Optional DFlash 2 draft GGUF path\n"
                << "  --dflash2-tree 0|1          Enable greedy selector mini-tree\n"
                << "  --dflash2-p-min <0..1>      Per-round selector pruning threshold\n"
                << "  --dflash2-tree-nodes <2..16> Maximum tree nodes including the anchor\n"
                << "  --batch-reference-b1       Compare batch draft output against per-session native B=1\n"
                << "  --lora <path>               Optional native Qwen4 GGUF LoRA adapter\n"
                << "  --lora-scale <float>        Adapter scale (default: 1)\n"
                << "  --dflash2-steps <N>         Tokens to generate per session in dflash2/batch modes (default: 256)\n"
                << "  --sessions <1..4>           Concurrent sessions for batch-bench / dflash2-batch-* (default: 1)\n"
                << "  --dflash2-long-ctx <N>      Target prompt length for LongCtx workload (default: 5120; e.g. 16384)\n"
                << "  --dflash2-workload <name>   Filter workload: all|code|enko|longctx (default: all)\n"
                << "  --effort <level>            Official Qwen4 chat template effort: off|low|high|xhigh (default: off)\n"
                << "  --ref-dir <dir>             Gate 0 reference oracle directory\n"
                << "  --mode parity|bench|audit|determinism|determinism-digest|teacher-forced|dflash2-parity|dflash2-bench|batch-bench|dflash2-batch-parity|dflash2-batch-bench|all (default: parity)\n"
                << "       determinism compares 3 fresh processes (Linux), then runs same-instance checks\n"
                << "       determinism-digest emits a single digest over 256 batched prefill logit rows\n"
                << "  --prefill-backend wmma|sequential|rocblas (default: wmma)\n"
                << "  --prefill-chunk <N>         Prefill chunk size (default: 1024, max 2048)\n"
                << "  --prefill-passes <1..3>     Prefill GEMM passes (1=fast FP16, 2..3=hi+lo, default: 1)\n"
                << "  --decode-graph 0|1          Enable HIP decode graph (default: 1)\n"
                << "  --kv-format f16|q8_0|q4_0   KV format (default: f16)\n"
                << "  --kv-k-format f16|q8_0|q4_0 Independent Key KV format (overrides --kv-format)\n"
                << "  --kv-v-format f16|q8_0|q4_0 Independent Value KV format (overrides --kv-format)\n"
                << "  --kv-transform none|hadamard|bms|hadamard_bms  Opt-in KV transform (default: none; env: G4_KV_TRANSFORM)\n"
                << "  --ple-cache-mib <N>         PLE hot-row cache MiB (default: 0 = pure NVMe)\n"
                << "  --paged-kv 0|1              Enable paged KV (default: 1)\n"
                << "  --context <N>               Context size (default: 8192)\n"
                << "  --cases 1,2,3,4             Parity cases to run (default: 1,2,3,4; must be subset of 1..4)\n"
                << "  --tf-tokens <path>          Oracle input token IDs, binary int32 [T], 2 <= T <= context\n"
                << "  --tf-ref-logits <path>      Oracle FP32 [T,248320] logits in token order; required with --tf-tokens\n"
                << "                              for teacher-forced and all modes\n"
                << "  --tf-native-diagnostic     In teacher-forced mode, report native sequential comparison only\n"
                << "                              (default tokens: first 256 from --ref-dir/case3_tokens.bin)\n"
                << "  --tf-max-mean-kld <N>       Maximum mean oracle-to-candidate KLD in nats (default: 0.10)\n"
                << "  --tf-max-p99-kld <N>        Maximum linear p99 KLD in nats (default: 0.10)\n"
                << "  --tf-max-kld <N>            Maximum single-row KLD in nats (default: 0.10)\n"
                << "  --tf-max-abs-ppl-delta-pct <N> Maximum absolute relative PPL change in percent (default: 10)\n"
                << "                              The oracle gate also requires mean logit cosine >= 0.97\n"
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
    if (a.mode != "parity" && a.mode != "bench" && a.mode != "audit" &&
        a.mode != "determinism" && a.mode != "determinism-digest" && a.mode != "teacher-forced" &&
        a.mode != "dflash2-parity" && a.mode != "dflash2-bench" &&
        a.mode != "batch-bench" && a.mode != "dflash2-batch-parity" && a.mode != "dflash2-batch-bench" &&
        a.mode != "all") {
        throw std::invalid_argument("unsupported --mode: " + a.mode);
    }
    if (!a.lora_path.empty() && a.mode == "audit") {
        throw std::invalid_argument("--lora is not supported by the audit baseline");
    }
    if (a.lora_scale && a.lora_path.empty()) {
        throw std::invalid_argument("--lora-scale requires --lora");
    }
    if ((a.dflash2_tree || a.dflash2_p_min || a.dflash2_tree_nodes) && a.dflash2_model_path.empty()) {
        throw std::invalid_argument("DFlash 2 selector options require --dflash2-model");
    }
    if (a.batch_reference_b1 && a.mode != "dflash2-batch-parity") {
        throw std::invalid_argument("--batch-reference-b1 requires --mode dflash2-batch-parity");
    }
    if (a.dflash2_steps <= 0 || a.bench_trials <= 0) {
        throw std::invalid_argument("--dflash2-steps and --bench-trials must be positive");
    }
    if (a.dflash2_workload != "all" && a.dflash2_workload != "code" &&
        a.dflash2_workload != "enko" && a.dflash2_workload != "longctx") {
        throw std::invalid_argument("unsupported --dflash2-workload: " + a.dflash2_workload);
    }
    if (a.sessions < 1u || a.sessions > 4u) {
        throw std::invalid_argument("--sessions must be in 1..4");
    }
    if (a.prefill_passes < 1 || a.prefill_passes > 3) {
        throw std::invalid_argument("--prefill-passes must be in 1..3");
    }
    if (a.cases.empty()) {
        throw std::invalid_argument("--cases must not be empty");
    }
    if (a.tf_native_diagnostic && (a.mode != "teacher-forced" || !a.tf_ref_logits_path.empty())) {
        throw std::invalid_argument("--tf-native-diagnostic requires --mode teacher-forced without --tf-ref-logits");
    }
    const bool teacher_forced = a.mode == "teacher-forced" || a.mode == "all";
    const bool determinism = a.mode == "determinism" || a.mode == "determinism-digest" || a.mode == "all";
    if (teacher_forced && !a.tf_native_diagnostic &&
        (a.tf_tokens_path.empty() || a.tf_ref_logits_path.empty())) {
        throw std::invalid_argument(a.mode + " requires both --tf-tokens and --tf-ref-logits");
    }
    if (determinism && (a.context < kFreshPrefillTokens || a.prefill_chunk < 64 ||
                        a.prefill_backend == "sequential")) {
        throw std::invalid_argument("the determinism gate requires context >= 256, prefill chunk >= 64, and batched prefill");
    }
    if (!std::filesystem::exists(a.model_path)) {
        const std::string fallback =
            "/home/user/바탕화면/gemma4-optimize/qwen4/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf";
        if (std::filesystem::exists(fallback)) a.model_path = fallback;
    }
    return a;
}

bool configure_probe_dflash2(const ProbeArgs& args) {
    const auto set = [](const char* name, const char* value) {
        if (::setenv(name, value, 1) != 0) {
            throw std::runtime_error(std::string("cannot set ") + name);
        }
    };
    if (args.dflash2_tree) set("G4_DFLASH2_TREE", *args.dflash2_tree ? "1" : "0");
    if (args.dflash2_p_min) set("G4_DFLASH2_P_MIN", args.dflash2_p_min->c_str());
    if (args.dflash2_tree_nodes) set("G4_DFLASH2_TREE_NODES", args.dflash2_tree_nodes->c_str());

    const char* tree = std::getenv("G4_DFLASH2_TREE");
    const char* p_min = std::getenv("G4_DFLASH2_P_MIN");
    const char* nodes = std::getenv("G4_DFLASH2_TREE_NODES");
    if (!args.dflash2_model_path.empty()) {
        std::printf("[DFlash2-Selector] tree=%s p_min=%s max_nodes=%s\n",
                    tree ? tree : "default", p_min ? p_min : "default",
                    nodes ? nodes : "default");
    }
    const std::string_view enabled = tree ? tree : "";
    return (!enabled.empty() && enabled != "0" && enabled != "false" && enabled != "off") ||
           (p_min && *p_min && parse_limit("G4_DFLASH2_P_MIN", p_min) > 0.0);
}

template <typename T>
std::vector<T> read_bin(const std::filesystem::path& p, std::optional<size_t> expected_items = {}) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open binary file: " + p.string());
    const std::streamsize sz = in.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0) {
        throw std::runtime_error("invalid binary file size: " + p.string());
    }
    const size_t items = static_cast<size_t>(sz) / sizeof(T);
    if (expected_items && items != *expected_items) {
        throw std::runtime_error("wrong element count in " + p.string() + ": expected " +
                                 std::to_string(*expected_items) + ", got " + std::to_string(items));
    }
    in.seekg(0, std::ios::beg);
    std::vector<T> v(items);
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
        if (!std::isfinite(r) || !std::isfinite(t)) {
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
    if (m.non_finite != 0) return m;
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
    const double log_z_r = std::log(z_r);
    const double log_z_t = std::log(z_t);
    double kl_rt = 0.0, kl_tr = 0.0;
    for (size_t i = 0; i < kVocab; ++i) {
        const double lr = (static_cast<double>(ref[i]) - max_r) - log_z_r;
        const double lt = (static_cast<double>(test[i]) - max_t) - log_z_t;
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

bool check_logit_thresholds(const char* label,
                            const LogitMetrics& m,
                            bool require_top1,
                            std::vector<std::string>& failures) {
    bool ok = true;
    if (m.non_finite > 0) {
        failures.push_back(std::string(label) + ": non_finite=" + std::to_string(m.non_finite));
        ok = false;
    }
    if (!std::isfinite(m.cosine) || m.cosine < kMinLogitCosine) {
        failures.push_back(std::string(label) + ": cosine=" + std::to_string(m.cosine) + " < 0.97");
        ok = false;
    }
    if (!std::isfinite(m.kld_ref_to_test) || m.kld_ref_to_test > kParityMaxKld ||
        !std::isfinite(m.kld_test_to_ref) || m.kld_test_to_ref > kParityMaxKld) {
        failures.push_back(std::string(label) + ": KLD exceeded 0.10 (rt=" +
                           std::to_string(m.kld_ref_to_test) + ", tr=" +
                           std::to_string(m.kld_test_to_ref) + ")");
        ok = false;
    }
    if (require_top1 && !m.top1_match) {
        failures.push_back(std::string(label) + ": top1 MISMATCH (ref=" +
                           std::to_string(m.ref_top1_id) + " test=" +
                           std::to_string(m.test_top1_id) + ")");
        ok = false;
    }
    return ok;
}

bool run_parity(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a) {
    const std::filesystem::path ref_dir(a.ref_dir);
    std::vector<float> logits(kVocab);
    std::vector<std::string> failures;
    int cases_executed = 0;

    if (a.cases.count(1)) {
        ++cases_executed;
        const auto tokens = read_tokens_bin(ref_dir / "case1_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case1_logits.bin");
        const auto ref_greedy16 = read_greedy_json_ids(ref_dir / "case1_greedy16.json");

        model.reset(0);
        const uint32_t tok0 = model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case1_short_enko", m);
        check_logit_thresholds("Case1_short_enko", m, /*require_top1=*/true, failures);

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
            failures.push_back("Case1_greedy16: match=" + std::to_string(exact) + "/" +
                               std::to_string(ref_greedy16.size()));
        }
    }

    if (a.cases.count(2)) {
        ++cases_executed;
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
        if (ref_ple_rows.size() != got_rows.size() || row_match != ref_ple_rows.size()) {
            failures.push_back("Case2_ple_rows: match=" + std::to_string(row_match) + "/" +
                               std::to_string(ref_ple_rows.size()));
        }

        model.reset(0);
        (void)model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case2_ple_eos_boundary", m);
        check_logit_thresholds("Case2_ple_eos_boundary", m, /*require_top1=*/true, failures);
    }

    if (a.cases.count(3)) {
        ++cases_executed;
        const auto tokens = read_tokens_bin(ref_dir / "case3_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case3_2052_logits.bin");
        const auto ref_greedy4 = read_greedy_json_ids(ref_dir / "case3_greedy4.json");

        model.reset(0);
        const uint32_t tok0 = model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case3_qsa_2052_evict", m);
        check_logit_thresholds("Case3_qsa_2052_evict", m, /*require_top1=*/true, failures);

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
            failures.push_back("Case3_greedy4: match=" + std::to_string(exact) + "/" +
                               std::to_string(ref_greedy4.size()));
        }
    }

    if (a.cases.count(4)) {
        ++cases_executed;
        const auto tokens = read_tokens_bin(ref_dir / "case4_tokens.bin");
        const auto ref_logits = read_bin<float>(ref_dir / "case4_2055_logits.bin");

        model.reset(0);
        (void)model.prefill(0, tokens, logits);
        const auto m = compare_logits(ref_logits, logits);
        print_metrics("Case4_qsa_2055_tail", m);
        check_logit_thresholds("Case4_qsa_2055_tail", m, /*require_top1=*/true, failures);
    }

    if (cases_executed == 0) {
        failures.push_back("no parity cases executed");
    }

    if (failures.empty()) {
        std::printf("[Gate3-Parity] PASS (cases_executed=%d)\n", cases_executed);
        return true;
    }
    std::fprintf(stderr, "[Gate3-Parity] FAIL (%zu check(s)):\n", failures.size());
    for (const auto& f : failures) {
        std::fprintf(stderr, "  - %s\n", f.c_str());
    }
    return false;
}

double quantile_linear(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    if (v.size() == 1u) return v[0];
    const double pos = q * static_cast<double>(v.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

double token_nll_fp64(std::span<const float> logits, uint32_t target) {
    double mx = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < logits.size(); ++i) {
        const double v = static_cast<double>(logits[i]);
        if (v > mx) mx = v;
    }
    double z = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        z += std::exp(static_cast<double>(logits[i]) - mx);
    }
    return (mx - static_cast<double>(logits[target])) + std::log(z);
}

void validate_token_fixture(std::span<const uint32_t> tokens, size_t min_tokens,
                            uint32_t context, std::string_view label) {
    if (tokens.size() < min_tokens || tokens.size() > context) {
        throw std::runtime_error(std::string(label) + ": expected " + std::to_string(min_tokens) +
                                 ".." + std::to_string(context) + " tokens, got " + std::to_string(tokens.size()));
    }
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= kVocab) {
            throw std::runtime_error(std::string(label) + ": out-of-vocabulary ID " +
                                     std::to_string(tokens[i]) + " at token " + std::to_string(i));
        }
    }
}

void validate_logits_row(std::span<const float> row, size_t position, std::string_view label) {
    const auto fail = [&](const std::string& reason) {
        throw std::runtime_error(std::string(label) + " row " + std::to_string(position) + ": " + reason);
    };
    if (row.size() != kVocab) fail("expected " + std::to_string(kVocab) + " logits");
    const auto bad = std::find_if(row.begin(), row.end(), [](float x) { return !std::isfinite(x); });
    if (bad != row.end()) fail("non-finite logit at ID " + std::to_string(bad - row.begin()));
}

template <typename Visitor>
uint32_t visit_prefill_logits(g4::Model& model, std::span<const uint32_t> tokens,
                              std::string_view label, Visitor&& visit) {
    model.reset(0);
    size_t rows = 0;
    const uint32_t next = model.prefill_with_logits(0, tokens, [&](std::span<const float> row) {
        if (rows >= tokens.size()) {
            throw std::runtime_error(std::string(label) + ": unexpected extra logit row " + std::to_string(rows));
        }
        validate_logits_row(row, rows, label);
        visit(rows++, row);
    });
    if (rows != tokens.size()) {
        throw std::runtime_error(std::string(label) + ": expected " + std::to_string(tokens.size()) +
                                 " logit rows, got " + std::to_string(rows));
    }
    return next;
}

std::vector<uint32_t> read_fresh_prefill_tokens(const ProbeArgs& a) {
    auto tokens = read_tokens_bin(std::filesystem::path(a.ref_dir) / "case3_tokens.bin");
    if (tokens.size() > kFreshPrefillTokens) tokens.resize(kFreshPrefillTokens);
    validate_token_fixture(tokens, kFreshPrefillTokens, a.context, "Case 3 determinism fixture");
    return tokens;
}

constexpr char kDigestPrefix[] = "[Fresh-Prefill-Digest] ";

void print_fresh_prefill_digest(g4::Model& model, std::span<const uint32_t> tokens) {
    uint64_t hash = 14695981039346656037ULL;
    const auto next = visit_prefill_logits(model, tokens, "Fresh prefill", [&](size_t, std::span<const float> row) {
        for (const std::byte b : std::as_bytes(row)) {
            hash ^= std::to_integer<uint64_t>(b);
            hash *= 1099511628211ULL;
        }
    });
    std::printf("%srows=%zu next=%u fnv1a64=%016" PRIx64 "\n", kDigestPrefix, tokens.size(), next, hash);
}

#if defined(__linux__)
std::string run_digest_process(int argc, char** argv) {
    // Each child execs before touching HIP, so it builds its own BLAS plans.
    std::vector<char*> child_args(argv, argv + argc);
    char mode[] = "--mode";
    char digest_mode[] = "determinism-digest";
    child_args.insert(child_args.end(), {mode, digest_mode, nullptr});
    const auto close_file = [](std::FILE* file) { std::fclose(file); };
    const std::unique_ptr<std::FILE, decltype(close_file)> output(std::tmpfile(), close_file);
    if (!output) throw std::runtime_error("could not create temporary file for fresh prefill digest");
    const int fd = fileno(output.get());
    char* const* const args = child_args.data();
    const pid_t child = fork();
    if (child == -1) throw std::runtime_error("could not fork fresh prefill process");
    if (child == 0) {
        if (dup2(fd, STDOUT_FILENO) == -1) _exit(126);
        if (fd != STDOUT_FILENO) close(fd);
        execv("/proc/self/exe", args);
        _exit(127);
    }

    int status = 0;
    pid_t got;
    do {
        got = waitpid(child, &status, 0);
    } while (got == -1 && errno == EINTR);
    if (got != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("fresh prefill subprocess failed (wait status " + std::to_string(status) + ")");
    }
    std::rewind(output.get());
    std::string result;
    char line[512];
    while (std::fgets(line, sizeof(line), output.get())) {
        const std::string_view record(line);
        if (!record.starts_with(kDigestPrefix)) continue;
        if (!result.empty() || !record.ends_with('\n')) {
            throw std::runtime_error("bad fresh prefill digest record");
        }
        result.assign(record);
    }
    if (result.empty() || std::ferror(output.get())) {
        throw std::runtime_error("fresh prefill subprocess did not return a digest");
    }
    return result;
}
#endif

bool run_fresh_determinism(int argc, char** argv) {
#if defined(__linux__)
    constexpr int kProcesses = 3;
    std::string first;
    int matches = 0;
    for (int i = 0; i < kProcesses; ++i) {
        std::string record;
        try {
            record = run_digest_process(argc, argv);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[Fresh-Prefill-Gate] FAIL: run %d: %s\n", i + 1, e.what());
            return false;
        }
        std::printf("[Fresh-Prefill run=%d] %s", i + 1, record.c_str());
        if (i == 0) first = record;
        if (record == first) ++matches;
    }
    std::printf("[Fresh-Prefill-Gate] matching=%d/%d %s\n", matches, kProcesses,
                matches == kProcesses ? "PASS" : "FAIL");
    return matches == kProcesses;
#else
    (void)argc;
    (void)argv;
    std::fprintf(stderr, "[Fresh-Prefill-Gate] NOT_RUN: automatic process relaunch requires Linux\n");
    return false;
#endif
}

bool compare_logit_bits(std::span<const float> expected, std::span<const float> actual,
                        double& worst_abs) {
    if (std::memcmp(expected.data(), actual.data(), expected.size_bytes()) == 0) return true;
    for (size_t i = 0; i < expected.size(); ++i) {
        worst_abs = std::max(worst_abs, std::abs(static_cast<double>(expected[i]) - actual[i]));
    }
    return false;
}

bool run_determinism(g4::Model& model, const ProbeArgs& a) {
    const auto case1_tokens = read_tokens_bin(std::filesystem::path(a.ref_dir) / "case1_tokens.bin");
    const auto case3_tokens = read_fresh_prefill_tokens(a);
    constexpr int kRepeats = 12;
    constexpr uint32_t kDecodeSteps = 16;
    validate_token_fixture(case1_tokens, 1u, a.context - kDecodeSteps, "Case 1 determinism fixture");
    std::vector<float> ref_pf_logits(kVocab);
    std::vector<float> cur_pf_logits(kVocab);
    uint32_t ref_next = 0;
    std::array<std::vector<float>, kDecodeSteps> ref_dec_logits;
    std::array<uint32_t, kDecodeSteps> ref_ids{};
    int exact_pf = 0;
    int exact_dec = 0;
    double worst_pf_abs = 0.0;
    double worst_dec_abs = 0.0;

    for (int rep = 0; rep < kRepeats; ++rep) {
        model.reset(0);
        uint32_t cur = model.prefill(0, case1_tokens, cur_pf_logits);
        validate_logits_row(cur_pf_logits, case1_tokens.size() - 1, "Case 1 prefill");
        if (rep == 0) {
            ref_pf_logits = cur_pf_logits;
            ref_next = cur;
        }
        const bool pf_bit = compare_logit_bits(ref_pf_logits, cur_pf_logits, worst_pf_abs);
        if (pf_bit && cur == ref_next) ++exact_pf;

        bool dec_bit = true;
        for (size_t s = 0; s < kDecodeSteps; ++s) {
            cur = model.step(0, cur);
            auto row = model.logits();
            validate_logits_row(row, s, "Case 1 decode");
            if (rep == 0) {
                ref_dec_logits[s] = std::move(row);
                ref_ids[s] = cur;
            } else {
                const bool row_bit = compare_logit_bits(ref_dec_logits[s], row, worst_dec_abs);
                dec_bit = dec_bit && row_bit && cur == ref_ids[s];
            }
        }
        if (dec_bit) ++exact_dec;
    }
    bool all_ok = (exact_pf == kRepeats && exact_dec == kRepeats);
    std::printf("[Determinism-12x] prefill_bitexact=%d/%d (worst_max_abs=%.6g) decode%u_bitexact=%d/%d (worst_max_abs=%.6g) %s\n",
                exact_pf, kRepeats, worst_pf_abs, kDecodeSteps, exact_dec, kRepeats, worst_dec_abs,
                all_ok ? "PASS" : "FAIL");

    // Match the last row and sampled ID of both prefill APIs.
    for (const size_t plen : {size_t(64), kFreshPrefillTokens}) {
        const auto prompt = std::span<const uint32_t>(case3_tokens).first(plen);
        std::vector<float> pf_logits(kVocab);
        std::vector<float> sink_last(kVocab);

        model.reset(0);
        const uint32_t tok_pf = model.prefill(0, prompt, pf_logits);
        validate_logits_row(pf_logits, plen - 1, "Prefill API parity");

        const uint32_t tok_pwl = visit_prefill_logits(model, prompt, "Prefill sink API parity",
            [&](size_t pos, std::span<const float> row) {
                if (pos + 1 == plen) std::copy(row.begin(), row.end(), sink_last.begin());
            });
        const auto sink_raw = model.logits();
        validate_logits_row(sink_raw, plen - 1, "Post-prefill logits API parity");

        double worst_abs = 0.0;
        const bool bit_sink = compare_logit_bits(pf_logits, sink_last, worst_abs);
        const bool bit_raw = compare_logit_bits(pf_logits, sink_raw, worst_abs);
        const bool ok = (tok_pf == tok_pwl && bit_sink && bit_raw);
        std::printf("[API-Parity P=%zu] rows=%zu/%zu tok=%u/%u bit_exact=%d max_abs=%.6g %s\n",
                    plen, plen, plen, tok_pf, tok_pwl, bit_sink && bit_raw, worst_abs, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    std::printf("[Same-Instance-Determinism] %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

struct TeacherForcedFixture {
    std::vector<uint32_t> tokens;
    std::vector<float> oracle_rows;
};

TeacherForcedFixture load_teacher_forced_fixture(const ProbeArgs& a) {
    TeacherForcedFixture fixture;
    if (!a.tf_tokens_path.empty()) {
        fixture.tokens = read_tokens_bin(a.tf_tokens_path);
    } else {
        fixture.tokens = read_tokens_bin(std::filesystem::path(a.ref_dir) / "case3_tokens.bin");
        if (fixture.tokens.size() > kFreshPrefillTokens) fixture.tokens.resize(kFreshPrefillTokens);
    }
    validate_token_fixture(fixture.tokens, 2, a.context, "Teacher-forced fixture");
    if (fixture.tokens.size() > std::vector<float>().max_size() / kVocab) {
        throw std::runtime_error("teacher-forced fixture is too large");
    }
    if (!a.tf_native_diagnostic) {
        fixture.oracle_rows = read_bin<float>(a.tf_ref_logits_path, fixture.tokens.size() * kVocab);
        const auto logits = std::span<const float>(fixture.oracle_rows);
        for (size_t t = 0; t < fixture.tokens.size(); ++t) {
            validate_logits_row(logits.subspan(t * kVocab, kVocab), t, "External oracle");
        }
    }
    return fixture;
}

bool report_teacher_forced_gate(const TeacherForcedLimits& limits, double kld_mean, double kld_p99,
                                double kld_max, double cos_mean, double delta_ppl_pct) {
    bool ok = true;
    const auto check_max = [&](const char* name, double actual, double limit) {
        const bool pass = std::isfinite(actual) && actual <= limit;
        std::printf("[Teacher-Forced %s] %s=%.9g limit<=%.9g\n", pass ? "PASS" : "FAIL", name, actual, limit);
        ok = ok && pass;
    };
    check_max("kld_mean", kld_mean, limits.mean_kld);
    check_max("kld_p99", kld_p99, limits.p99_kld);
    check_max("kld_max", kld_max, limits.max_kld);
    check_max("abs_delta_ppl_pct", std::abs(delta_ppl_pct), limits.abs_ppl_delta_pct);
    const bool cos_ok = std::isfinite(cos_mean) && cos_mean >= kMinLogitCosine;
    std::printf("[Teacher-Forced %s] cosine_mean=%.9g limit>=%.9g\n",
                cos_ok ? "PASS" : "FAIL", cos_mean, kMinLogitCosine);
    return ok && cos_ok;
}

bool run_teacher_forced(const g4::GgufReader& reader, const g4::ModelOptions& base_opt,
                        const ProbeArgs& a, TeacherForcedFixture fixture) {
    const auto& tokens = fixture.tokens;
    const size_t T = tokens.size();
    if (a.tf_native_diagnostic) {
        fixture.oracle_rows.resize(T * kVocab);
        g4::ModelOptions seq_opt = base_opt;
        seq_opt.diagnostic_name = "qwen4_tf_seq_ref";
        seq_opt.prefill_backend = g4::PrefillBackend::sequential;
        seq_opt.prefill_chunk = 128;

        g4::Model seq_model(reader, seq_opt);
        visit_prefill_logits(seq_model, tokens, "Native sequential", [&](size_t t, std::span<const float> row) {
            std::copy(row.begin(), row.end(), fixture.oracle_rows.data() + t * kVocab);
        });
    }

    const auto ref_rows = std::span<const float>(fixture.oracle_rows);
    std::vector<double> klds;
    klds.reserve(T);
    double sum_kld = 0.0, max_kld = 0.0, sum_cos = 0.0, max_abs = 0.0;
    double sum_top5 = 0.0, sum_nll_ref = 0.0, sum_nll_test = 0.0;
    size_t top1_ok = 0;

    g4::Model model(reader, base_opt);
    visit_prefill_logits(model, tokens, "Candidate", [&](size_t t, std::span<const float> c) {
        const auto r = ref_rows.subspan(t * kVocab, kVocab);
        const auto m = compare_logits(r, c);
        if (!std::isfinite(m.kld_ref_to_test) || !std::isfinite(m.cosine)) {
            throw std::runtime_error("non-finite teacher-forced metric at row " + std::to_string(t));
        }
        const double kld = std::max(0.0, m.kld_ref_to_test);
        klds.push_back(kld);
        sum_kld += kld;
        max_kld = std::max(max_kld, kld);
        sum_cos += m.cosine;
        max_abs = std::max(max_abs, m.max_abs);
        top1_ok += m.top1_match;
        sum_top5 += static_cast<double>(m.top5_overlap) / 5.0;
        if (t + 1 < T) {
            sum_nll_ref += token_nll_fp64(r, tokens[t + 1]);
            sum_nll_test += token_nll_fp64(c, tokens[t + 1]);
        }
    });

    const double kld_mean = sum_kld / static_cast<double>(T);
    const double kld_p99 = quantile_linear(std::move(klds), 0.99);
    const double top1_pct = 100.0 * static_cast<double>(top1_ok) / static_cast<double>(T);
    const double top5_pct = 100.0 * sum_top5 / static_cast<double>(T);
    const double cos_mean = sum_cos / static_cast<double>(T);
    const double mean_nll_ref = sum_nll_ref / static_cast<double>(T - 1);
    const double mean_nll_test = sum_nll_test / static_cast<double>(T - 1);
    const double ppl_ref = std::exp(mean_nll_ref);
    const double ppl_test = std::exp(mean_nll_test);
    const double delta_ppl_pct = 100.0 * std::expm1(mean_nll_test - mean_nll_ref);
    if (!std::isfinite(ppl_ref) || !std::isfinite(ppl_test) || !std::isfinite(delta_ppl_pct)) {
        throw std::runtime_error("non-finite teacher-forced perplexity");
    }

    std::printf(
        "[Teacher-Forced vs %s] T=%zu targets=%zu kld_mean=%.6f kld_p99=%.6f kld_max=%.6f "
        "top1_pct=%.2f%% top5_pct=%.2f%% cosine_mean=%.6f max_abs=%.4f "
        "ppl_ref=%.4f ppl_test=%.4f delta_ppl_pct=%+.3f%%\n",
        a.tf_native_diagnostic ? "native_sequential" : "external_ref", T, T - 1,
        kld_mean, kld_p99, max_kld, top1_pct, top5_pct, cos_mean, max_abs,
        ppl_ref, ppl_test, delta_ppl_pct);

    if (a.tf_native_diagnostic) {
        std::printf("[Teacher-Forced] DIAGNOSTIC (external oracle gate NOT_RUN)\n");
        return true;
    }
    const bool ok = report_teacher_forced_gate(a.tf_limits, kld_mean, kld_p99, max_kld, cos_mean, delta_ppl_pct);
    std::printf("[Teacher-Forced] %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool run_audit_suite(const g4::GgufReader& reader, const ProbeArgs& a) {
    bool all_ok = true;
    auto check = [&](bool cond, const char* name, const std::string& detail = {}) {
        if (cond) {
            std::printf("[Audit-PASS] %s%s%s\n", name, detail.empty() ? "" : " : ", detail.c_str());
        } else {
            std::fprintf(stderr, "[Audit-FAIL] %s%s%s\n", name, detail.empty() ? "" : " : ", detail.c_str());
            all_ok = false;
        }
    };

    // Audit #1b: Coherent host-mapped mailbox stress (2000 iterations) + abort escape hatch.
    {
        void* h_raw = nullptr;
        void* d_raw = nullptr;
        float* d_out = nullptr;
        hipStream_t st = nullptr;
        if (hipHostMalloc(&h_raw, sizeof(g4::qwen4::PleCoherentMailbox),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
            hipHostGetDevicePointer(&d_raw, h_raw, 0) != hipSuccess ||
            hipMalloc(&d_out, g4::qwen4::kPleEmbDim * sizeof(float)) != hipSuccess ||
            hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
            check(false, "Audit1_coherent_mailbox_alloc");
        } else {
            auto* h_mb = static_cast<g4::qwen4::PleCoherentMailbox*>(h_raw);
            auto* d_mb = static_cast<g4::qwen4::PleCoherentMailbox*>(d_raw);
            std::memset(h_mb, 0, sizeof(*h_mb));
            std::vector<float> h_out(g4::qwen4::kPleEmbDim, 0.0f);
            bool coherent_ok = true;
            constexpr int kIters = 1000;
            for (int iter = 1; iter <= kIters; ++iter) {
                const float expected_f = (iter & 1) ? 1.000123f : -2.345678f; // Non-FP16-exact FP32 values
                h_mb->abort_flag = 0u;
                h_mb->aborted_observed = 0u;
                h_mb->record_stall = 1u;
                h_mb->expected_seq = static_cast<uint32_t>(iter);
                g4::qwen4::ple_wait_and_load_f32(d_mb, d_out, st);
                // Publish from another thread concurrently with GPU spin!
                std::thread pub([&]() {
                    for (int j = 0; j < g4::qwen4::kPleEmbDim; ++j) h_mb->emb_f32[j] = expected_f;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    __atomic_store_n(&h_mb->ready_seq, static_cast<uint32_t>(iter), __ATOMIC_RELEASE);
                });
                pub.join();
                if (hipStreamSynchronize(st) != hipSuccess) { coherent_ok = false; break; }
                if (iter == 1 || iter == kIters || (iter % 250) == 0) {
                    (void)hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), hipMemcpyDeviceToHost);
                    for (float v : h_out) {
                        if (v != expected_f) { coherent_ok = false; break; }
                    }
                    if (!coherent_ok) break;
                }
            }
            check(coherent_ok, "Audit1_coherent_mailbox_f32_1000iters");

            // Abort escape hatch test: ready_seq never reaches expected_seq, abort_flag=1 unblocks GPU!
            h_mb->abort_flag = 0u;
            h_mb->aborted_observed = 0u;
            h_mb->expected_seq = static_cast<uint32_t>(kIters + 100);
            g4::qwen4::ple_wait_and_load_f32(d_mb, d_out, st);
            std::thread aborter([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::atomic_thread_fence(std::memory_order_seq_cst);
                __atomic_store_n(&h_mb->abort_flag, 1u, __ATOMIC_RELEASE);
            });
            aborter.join();
            const bool abort_sync_ok = (hipStreamSynchronize(st) == hipSuccess);
            const bool abort_obs = (__atomic_load_n(&h_mb->aborted_observed, __ATOMIC_ACQUIRE) == 1u);
            check(abort_sync_ok && abort_obs, "Audit1_coherent_abort_escape_hatch");

            (void)hipStreamDestroy(st);
            (void)hipFree(d_out);
            (void)hipHostFree(h_raw);
        }
    }

    // Audit #5: VRAM inspection vs actual allocation (4x200k F16 & Q4_0 + real hipMemGetInfo delta).
    {
        g4::ModelOptions o200k{};
        o200k.context = 200000;
        o200k.sessions = 4;
        o200k.paged_kv = true;
        o200k.kv_format = g4::KvFormat::f16;
        o200k.prefill_backend = g4::PrefillBackend::wmma;
        o200k.prefill_chunk = 1024;
        const auto ins_f16 = g4::inspect_model(reader, o200k);
        const double f16_gib = static_cast<double>(ins_f16.total_bytes()) / (1024.0 * 1024.0 * 1024.0);
        const double f16_kv_gib = static_cast<double>(ins_f16.kv_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double f16_ws_mib = static_cast<double>(ins_f16.workspace_bytes) / (1024.0 * 1024.0);
        // Compact indexer removes 1.91 GiB phantom raw idx cache -> total should be ~32.2-32.7 GiB (well below old 33.72 GiB!)
        check(ins_f16.global_kv_pages == 12500u && f16_gib < 33.0 && f16_ws_mib > 250.0,
              "Audit5_inspect_4x200k_F16",
              "total=" + std::to_string(f16_gib) + " GiB kv=" + std::to_string(f16_kv_gib) +
              " GiB ws=" + std::to_string(f16_ws_mib) + " MiB pages=" + std::to_string(ins_f16.global_kv_pages));

        o200k.kv_format = g4::KvFormat::q4_0;
        const auto ins_q4 = g4::inspect_model(reader, o200k);
        const double q4_gib = static_cast<double>(ins_q4.total_bytes()) / (1024.0 * 1024.0 * 1024.0);
        check(ins_q4.global_kv_pages == 12500u && q4_gib < 22.5,
              "Audit5_inspect_4x200k_Q4_0",
              "total=" + std::to_string(q4_gib) + " GiB");

        // Verify recommend_paged_kv_pool_tokens agreement with inspect_model across budgets.
        g4::ModelOptions o65{};
        o65.context = 65;
        o65.sessions = 4;
        o65.diagnostic_name = "audit_4x65";
        o65.paged_kv = true;
        o65.kv_format = g4::KvFormat::f16;
        o65.prefill_backend = g4::PrefillBackend::wmma;
        o65.prefill_chunk = 64;
        const auto ins65 = g4::inspect_model(reader, o65);
        check(ins65.global_kv_pages == 8u, "Audit2_inspect_4x65_pages",
              "pages=" + std::to_string(ins65.global_kv_pages));
        const uint32_t rec_full = g4::recommend_paged_kv_pool_tokens(reader, o65, ins65.total_bytes());
        o65.kv_pool_tokens = rec_full;
        const auto ins65_rec = g4::inspect_model(reader, o65);
        check(rec_full == 260u && ins65_rec.global_kv_pages == 8u && ins65_rec.total_bytes() <= ins65.total_bytes(),
              "Audit2_recommend_4x65_agreement",
              "rec_tokens=" + std::to_string(rec_full) + " pages=" + std::to_string(ins65_rec.global_kv_pages));
    }

    // Audit #2 + #5 + #6 live GPU test: 4 sessions x 65 tokens batch decode + exact VRAM delta + 0-byte steady-state profile OFF.
    {
        size_t free_before = 0, total_vram = 0;
        (void)hipDeviceSynchronize();
        (void)hipMemGetInfo(&free_before, &total_vram);

        g4::ModelOptions opt{};
        opt.context = 65;
        opt.sessions = 4;
        opt.diagnostic_name = "audit_4x65_live";
        opt.paged_kv = true;
        opt.kv_format = g4::KvFormat::f16;
        opt.prefill_backend = g4::PrefillBackend::wmma;
        opt.prefill_chunk = 64;
        opt.prefill_passes = a.prefill_passes;
        opt.decode_graph = true;
        opt.ple_cache_mib = a.ple_cache_mib;
        opt.sampling.greedy = true;

        g4::Model model(reader, opt);
        size_t free_after = 0;
        (void)hipDeviceSynchronize();
        (void)hipMemGetInfo(&free_after, &total_vram);
        const uint64_t actual_delta = (free_before > free_after) ? (free_before - free_after) : 0ull;
        const uint64_t inspect_tot = model.inspection().total_bytes();
        const double delta_mib = static_cast<double>(actual_delta) / (1024.0 * 1024.0);
        const double inspect_mib = static_cast<double>(inspect_tot) / (1024.0 * 1024.0);
        const double diff_mib = std::abs(delta_mib - inspect_mib);
        // Allow small driver/HIP context overhead (< 256 MiB) while verifying no multi-GiB mismatch!
        check(diff_mib < 256.0, "Audit5_live_vram_vs_inspect",
              "inspect=" + std::to_string(inspect_mib) + " MiB actual_hipMemGetInfo_delta=" +
              std::to_string(delta_mib) + " MiB diff=" + std::to_string(diff_mib) + " MiB");

        const auto st0 = model.paged_kv_stats();
        check(st0.enabled && st0.total_pages == 8u && st0.free_pages == 8u,
              "Audit2_live_initial_pages",
              "total=" + std::to_string(st0.total_pages) + " free=" + std::to_string(st0.free_pages));

        // Prefill all 4 sessions to 60 tokens each (4 pages used), then batch-decode 5 steps to 65 tokens (8 pages used)!
        std::vector<uint32_t> prompt(60, 100u);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>(1000 + i * 7);
        std::array<uint32_t, 4> cur{};
        for (uint32_t s = 0; s < 4; ++s) {
            prompt[0] = 500u + s;
            cur[s] = model.prefill(s, prompt);
        }
        bool batch_ok = true;
        for (int step = 0; step < 5; ++step) {
            std::array<g4::DecodeInput, 4> batch = {{
                {0u, cur[0]}, {1u, cur[1]}, {2u, cur[2]}, {3u, cur[3]}
            }};
            auto out = model.step_batch(batch);
            if (out.size() != 4u) { batch_ok = false; break; }
            for (uint32_t s = 0; s < 4; ++s) cur[s] = out[s];
        }
        const auto st1 = model.paged_kv_stats();
        check(batch_ok && st1.free_pages == 0u &&
              model.position(0) == 65u && model.position(1) == 65u &&
              model.position(2) == 65u && model.position(3) == 65u,
              "Audit2_live_4x65_batch_decode",
              "pos=(" + std::to_string(model.position(0)) + "," + std::to_string(model.position(1)) + "," +
              std::to_string(model.position(2)) + "," + std::to_string(model.position(3)) +
              ") free_pages=" + std::to_string(st1.free_pages));

        // Audit #6: Net process heap growth across warmed B=1 decode steps.
#if defined(__linux__)
        model.reset(0);
        std::vector<uint32_t> p1 = {1000u, 1001u, 1002u};
        uint32_t t = model.prefill(0, p1);
        for (int w = 0; w < 16; ++w) t = model.step(0, t); // capture graph & warm ROCm runtime pool
        (void)hipDeviceSynchronize();
        const size_t heap_before = mallinfo2().uordblks;
        for (int s = 0; s < 40; ++s) t = model.step(0, t);
        (void)hipDeviceSynchronize();
        const size_t heap_after = mallinfo2().uordblks;
        const int64_t heap_delta = static_cast<int64_t>(heap_after) - static_cast<int64_t>(heap_before);
        check(heap_delta <= 0, "Audit6_profile_off_steady_heap",
              "uordblks_delta=" + std::to_string(heap_delta) + " bytes over 40 steps");
#endif

        // Audit #7: repeat_last_n=0 applies full-window penalty (Gemma 4 parity, src/model.cpp:4028).
        {
            const std::vector<uint32_t> rep_prompt = {
                1000u, 1001u, 1002u, 1000u, 1001u, 1002u,
                1000u, 1001u, 1002u, 1000u, 1001u
            };
            g4::SamplingOptions no_pen{};
            no_pen.greedy = true;
            no_pen.repeat_penalty = 1.0f;
            no_pen.repeat_last_n = 0u;
            model.set_session_sampling(0, no_pen);
            model.reset(0);
            const uint32_t t_base = model.prefill(0, rep_prompt);

            // Put t_base at position 0 of history (outside any tiny window, tested via repeat_last_n=0 full window).
            std::vector<uint32_t> pen_prompt = rep_prompt;
            pen_prompt.front() = t_base;
            model.set_session_sampling(0, no_pen);
            model.reset(0);
            const uint32_t t_nopen = model.prefill(0, pen_prompt);

            g4::SamplingOptions full_pen{};
            full_pen.greedy = true;
            full_pen.repeat_penalty = 100.0f;
            full_pen.presence_penalty = 2.0f;
            full_pen.frequency_penalty = 2.0f;
            full_pen.repeat_last_n = 0u;
            model.set_session_sampling(0, full_pen);
            model.reset(0);
            const uint32_t t_pen = model.prefill(0, pen_prompt);
            // Restore greedy default.
            model.set_session_sampling(0, no_pen);
            const bool pen_applied = (t_nopen != t_pen);
            check(pen_applied, "Audit7_repeat_last_n_zero_full_window",
                  "no_pen_tok=" + std::to_string(t_nopen) + " full_window_pen_tok=" + std::to_string(t_pen));
        }

        // Audit #8: B=2 vs B=4 batch decode bit-exactness (no cross-session corruption).
        {
            const std::vector<uint32_t> p_a = {1000u, 1001u, 1002u, 1003u, 1004u};
            const std::vector<uint32_t> p_b = {2000u, 2001u, 2002u, 2003u, 2004u};
            for (uint32_t s = 0; s < 4; ++s) model.reset(s);
            uint32_t a0 = model.prefill(0, p_a);
            uint32_t b0 = model.prefill(1, p_b);
            std::array<g4::DecodeInput, 2> b2 = {{{0u, a0}, {1u, b0}}};
            auto out2 = model.step_batch(b2);
            const std::vector<float> l2 = model.batch_logits();

            for (uint32_t s = 0; s < 4; ++s) model.reset(s);
            a0 = model.prefill(0, p_a);
            b0 = model.prefill(1, p_b);
            uint32_t c0 = model.prefill(2, p_a);
            uint32_t d0 = model.prefill(3, p_b);
            std::array<g4::DecodeInput, 4> b4 = {{{0u, a0}, {1u, b0}, {2u, c0}, {3u, d0}}};
            auto out4 = model.step_batch(b4);
            const std::vector<float> l4 = model.batch_logits();

            const bool bit0 = (out2[0] == out4[0]) &&
                              (std::memcmp(l2.data(), l4.data(), kVocab * sizeof(float)) == 0);
            const bool bit1 = (out2[1] == out4[1]) &&
                              (std::memcmp(l2.data() + kVocab, l4.data() + kVocab, kVocab * sizeof(float)) == 0);
            check(bit0 && bit1, "Audit8_batch_B2_vs_B4_bitexact",
                  "s0=" + std::to_string(bit0 ? 1 : 0) + " s1=" + std::to_string(bit1 ? 1 : 0));
        }
    }

    std::printf("[Audit-Suite] %s\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok;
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

struct DFlash2Workload {
    std::string name;
    std::vector<uint32_t> prompt;
};

g4::ChatTemplateOptions make_qwen4_chat_opts(const std::string& effort) {
    g4::ChatTemplateOptions opts;
    opts.add_generation_prompt = true;
    opts.preserve_thinking = true;
    opts.reasoning_effort = effort;
    opts.enable_thinking = (effort != "off");
    return opts;
}

std::vector<uint32_t> encode_qwen_chat_prompt(const g4::Tokenizer& tok,
                                              const std::string& user_text,
                                              const std::string& effort = "off") {
    const std::vector<g4::ChatMessage> msgs{
        g4::ChatMessage{"user", user_text, "", {}, "", ""}
    };
    const auto ids = g4::encode_qwen_chat(tok, msgs, make_qwen4_chat_opts(effort));
    std::vector<uint32_t> out;
    out.reserve(ids.size());
    for (auto id : ids) {
        if (id < 0) throw std::runtime_error("negative token id from tokenizer");
        out.push_back(static_cast<uint32_t>(id));
    }
    return out;
}

std::vector<uint32_t> encode_qwen_chat_prompt_exact(const g4::Tokenizer& tok,
                                                    const std::string& header,
                                                    const std::string& para,
                                                    size_t target_tokens,
                                                    const std::string& effort = "off") {
    auto to_u32 = [](const std::vector<g4::TokenId>& ids) {
        std::vector<uint32_t> out;
        out.reserve(ids.size());
        for (auto id : ids) {
            if (id < 0) throw std::runtime_error("negative token id from tokenizer");
            out.push_back(static_cast<uint32_t>(id));
        }
        return out;
    };
    // Build exact prefix/suffix matching g4::encode_qwen_chat() token-for-token:
    //   empty = prefix (up to "user\n") + suffix (<|im_end|>\n<|im_start|>assistant\n<think>[</think>])
    const auto opts = make_qwen4_chat_opts(effort);
    const auto empty_toks = to_u32(g4::encode_qwen_chat(tok, {g4::ChatMessage{"user", "", "", {}, "", ""}}, opts));
    const uint32_t id_im_end = static_cast<uint32_t>(tok.special_token("<|im_end|>"));
    // The second <|im_end|> in empty_toks marks the end of the user turn (first ends the mandatory system turn).
    size_t suffix_pos = empty_toks.size();
    int im_end_seen = 0;
    for (size_t i = 0; i < empty_toks.size(); ++i) {
        if (empty_toks[i] == id_im_end) {
            ++im_end_seen;
            if (im_end_seen == 2) {
                suffix_pos = i;
                break;
            }
        }
    }
    if (suffix_pos >= empty_toks.size()) {
        throw std::runtime_error("encode_qwen_chat_prompt_exact: failed to locate user turn boundary");
    }
    std::vector<uint32_t> prefix_toks(empty_toks.begin(), empty_toks.begin() + static_cast<ptrdiff_t>(suffix_pos));
    std::vector<uint32_t> suffix_toks(empty_toks.begin() + static_cast<ptrdiff_t>(suffix_pos), empty_toks.end());

    const auto base_toks = to_u32(tok.encode(header, /*add_bos=*/false, /*parse_special=*/false));
    const auto one_toks = to_u32(tok.encode(header + para, /*add_bos=*/false, /*parse_special=*/false));
    const size_t per_para = std::max<size_t>(1u, one_toks.size() - base_toks.size());
    const size_t overhead = prefix_toks.size() + suffix_toks.size();
    const size_t content_target = (target_tokens > overhead + base_toks.size())
        ? (target_tokens - overhead)
        : (base_toks.size() + per_para);
    const size_t need = (content_target > base_toks.size())
        ? ((content_target - base_toks.size() + per_para - 1u) / per_para + 2u)
        : 1u;
    std::string full_user;
    full_user.reserve(header.size() + need * para.size());
    full_user += header;
    for (size_t i = 0; i < need; ++i) full_user += para;
    auto content_toks = to_u32(tok.encode(full_user, /*add_bos=*/false, /*parse_special=*/false));
    while (content_toks.size() < content_target) {
        full_user += para;
        content_toks = to_u32(tok.encode(full_user, /*add_bos=*/false, /*parse_special=*/false));
    }
    if (content_toks.size() > content_target) {
        content_toks.resize(content_target);
    }
    prefix_toks.insert(prefix_toks.end(), content_toks.begin(), content_toks.end());
    prefix_toks.insert(prefix_toks.end(), suffix_toks.begin(), suffix_toks.end());
    return prefix_toks;
}

std::vector<DFlash2Workload> build_dflash2_workloads(const g4::Tokenizer& tok,
                                                     size_t long_ctx_target,
                                                     const std::string& effort = "off") {
    const std::string code_prompt =
        "Output ONLY raw C++20 code (no markdown fences, no introductory prose) implementing a complete, "
        "self-contained thread-safe LRU cache class LRUCache<K, V> with TTL expiration, O(1) get/put/erase "
        "operations using std::unordered_map, std::list, and std::mutex, lazy expiration eviction, and a unit test main().";

    const std::string en_ko_prompt =
        "Translate the following technical passage accurately and naturally into Korean. Preserve all technical "
        "meaning and structure, and output only the Korean translation.\n\n"
        "Modern GPU inference engines for large sparse Mixture-of-Experts language models face a fundamental "
        "bandwidth bottleneck during autoregressive decoding. Although only a small fraction of total parameters "
        "is activated for each token, reading quantized weights from high-bandwidth memory dominates single-token "
        "latency. Speculative decoding mitigates this limitation by proposing a short block of candidate tokens "
        "with a lightweight draft model and verifying all candidates in parallel with a single forward pass of the "
        "target model. When target projections read each weight matrix once across the entire candidate block and "
        "routed experts are bucketed by unique expert index, the incremental verification cost remains modest "
        "relative to single-token decoding. Furthermore, hybrid architectures combining recurrent state-space layers "
        "with periodic sparse attention require careful zero-copy state rollback so rejected candidate suffixes never "
        "corrupt recurrent memories or rolling indexer buffers, ensuring exact lossless token parity with standard "
        "autoregressive generation across both short prompts and multi-thousand-token contexts.";

    const std::string long_body =
        "You are reviewing an engineering design document for a distributed storage cluster. "
        "Read the following telemetry and architecture logs carefully, then write a structured summary "
        "identifying the root cause of tail-latency spikes, the exact consensus protocol parameters, and "
        "three concrete remediation steps.\n\n";
    const std::string para =
        "Section log entry: Node cluster-west-04 reported p99 write amplification of 3.42x during compaction "
        "cycles under mixed NVMe random read workloads. The Raft replication group uses a 150ms heartbeat interval, "
        "1200ms election timeout, 64 MiB write-ahead log segments, and batched fsync windows of 4 milliseconds. "
        "When snapshot streaming overlaps with level-2 SSTable merges, read queues saturate the PCIe Gen4 lane "
        "and cause follower append-entries RPC timeouts unless I/O bandwidth is rate-limited to 850 MB/s.\n";
    std::vector<uint32_t> long_prompt = encode_qwen_chat_prompt_exact(tok, long_body, para, long_ctx_target, effort);

    return {
        {"Code", encode_qwen_chat_prompt(tok, code_prompt, effort)},
        {"EN->KO", encode_qwen_chat_prompt(tok, en_ko_prompt, effort)},
        {"LongCtx", std::move(long_prompt)},
    };
}

std::vector<DFlash2Workload> select_dflash2_workloads(const g4::Tokenizer& tokenizer, const ProbeArgs& args) {
    auto workloads = build_dflash2_workloads(tokenizer, args.dflash2_long_ctx, args.effort);
    if (args.dflash2_workload != "all") {
        std::erase_if(workloads, [&](const DFlash2Workload& workload) {
            return !((args.dflash2_workload == "code" && workload.name == "Code") ||
                     (args.dflash2_workload == "enko" && workload.name == "EN->KO") ||
                     (args.dflash2_workload == "longctx" && workload.name == "LongCtx"));
        });
    }
    return workloads;
}

std::vector<uint32_t> generate_exact_n_burst(g4::Model& model, std::span<const uint32_t> prompt, int n_tokens,
                                             double& out_decode_sec,
                                             uint64_t& out_rounds,
                                             uint64_t& out_drafted,
                                             uint64_t& out_accepted,
                                             uint64_t& out_emitted) {
    model.reset(0);
    uint32_t tok = model.prefill(0, prompt);
    std::vector<uint32_t> out;
    out.reserve(static_cast<size_t>(n_tokens));
    out.push_back(tok);
    const auto st0 = model.mtp_stats();
    const auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(out.size()) < n_tokens && !model.is_stop(tok)) {
        const uint32_t max_rem = static_cast<uint32_t>(n_tokens - static_cast<int>(out.size()));
        const auto burst = model.step_burst(0, tok, max_rem);
        if (burst.empty()) break;
        for (uint32_t bt : burst) {
            out.push_back(bt);
            tok = bt;
            if (static_cast<int>(out.size()) >= n_tokens) break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto st1 = model.mtp_stats();
    out_decode_sec = std::chrono::duration<double>(t1 - t0).count();
    out_rounds = st1.rounds - st0.rounds;
    out_drafted = st1.drafted_tokens - st0.drafted_tokens;
    out_accepted = st1.accepted_tokens - st0.accepted_tokens;
    out_emitted = st1.emitted_tokens - st0.emitted_tokens;
    return out;
}

bool run_dflash2_parity(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a, bool greedy_only) {
    if (a.dflash2_model_path.empty()) {
        throw std::invalid_argument("--mode dflash2-parity requires --dflash2-model <path>");
    }
    const auto workloads = select_dflash2_workloads(tok, a);
    std::vector<std::vector<uint32_t>> ref_outputs;
    std::vector<double> ref_secs;
    ref_outputs.reserve(workloads.size());
    ref_secs.reserve(workloads.size());

    // 1. Collect exact B=1 reference outputs BEFORE attaching DFlash 2 (also proves 0 interference).
    for (const auto& w : workloads) {
        model.reset(0);
        uint32_t next_tok = model.prefill(0, w.prompt);
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(a.dflash2_steps));
        out.push_back(next_tok);
        const auto t0 = std::chrono::steady_clock::now();
        while (static_cast<int>(out.size()) < a.dflash2_steps && !model.is_stop(next_tok)) {
            next_tok = model.step(0, next_tok);
            out.push_back(next_tok);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double tps = (out.size() > 1u && sec > 0.0) ? (static_cast<double>(out.size() - 1u) / sec) : 0.0;
        std::vector<g4::TokenId> preview_ids;
        for (size_t i = 0; i < std::min<size_t>(out.size(), 32u); ++i) preview_ids.push_back(static_cast<g4::TokenId>(out[i]));
        std::string preview = tok.decode(preview_ids);
        for (char& c : preview) if (c == '\n' || c == '\r') c = ' ';
        std::printf("[DFlash2-Parity B=1 Ref] workload=%-7s prompt=%zu generated=%zu decode=%.2f tok/s text=\"%.80s\"\n",
                    w.name.c_str(), w.prompt.size(), out.size(), tps, preview.c_str());
        ref_outputs.push_back(std::move(out));
        ref_secs.push_back(sec);
    }

    // 2. Attach DFlash 2 checkpoint and verify 100% bit-exact greedy parity on all 3 workloads!
    g4::GgufReader df_reader(a.dflash2_model_path);
    model.attach_mtp(df_reader);
    bool all_pass = true;
    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& w = workloads[wi];
        const auto& ref = ref_outputs[wi];
        double sec = 0.0;
        uint64_t rounds = 0, drafted = 0, accepted = 0, emitted = 0;
        const auto got = generate_exact_n_burst(model, w.prompt, a.dflash2_steps, sec,
                                                rounds, drafted, accepted, emitted);
        size_t exact = 0;
        int first_diff = -1;
        const size_t min_len = std::min(ref.size(), got.size());
        for (size_t i = 0; i < min_len; ++i) {
            if (ref[i] == got[i]) {
                ++exact;
            } else if (first_diff < 0) {
                first_diff = static_cast<int>(i);
            }
        }
        const bool stopped = !ref.empty() && model.is_stop(ref.back());
        const bool complete = stopped || ref.size() == static_cast<size_t>(a.dflash2_steps);
        const bool pass = complete && ref.size() == got.size() && exact == ref.size();
        const double tau = (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
        const double acc_pct = (drafted > 0) ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
        const double tps = (got.size() > 1u && sec > 0.0) ? (static_cast<double>(got.size() - 1u) / sec) : 0.0;
        std::printf("[%s] DFlash2-Parity workload=%-7s prompt=%zu match=%zu/%zu (got=%zu) "
                    "tau=%.3f acc=%.1f%% rounds=%llu speed=%.2f tok/s",
                    pass ? "PASS" : "FAIL",
                    w.name.c_str(), w.prompt.size(), exact, ref.size(), got.size(),
                    tau, acc_pct, static_cast<unsigned long long>(rounds), tps);
        if (stopped) std::printf(" stop=EOS");
        if (first_diff >= 0) {
            std::printf(" first_diff@%d(ref=%u,got=%u)", first_diff, ref[first_diff], got[first_diff]);
            // Diagnostic: inspect B=1 target logit margin between ref and got at first_diff.
            model.reset(0);
            uint32_t tcur = model.prefill(0, w.prompt);
            for (int si = 1; si <= first_diff; ++si) {
                tcur = model.step(0, tcur);
            }
            const auto b1_logits = model.batch_logits();
            if (b1_logits.size() >= kVocab) {
                const float l_ref = b1_logits[ref[first_diff]];
                const float l_got = b1_logits[got[first_diff]];
                std::printf(" [b1_logits: ref=%.6f got=%.6f margin=%.6f]", l_ref, l_got, l_ref - l_got);
            }
        }
        std::printf("\n");
        all_pass = all_pass && pass;
    }

    // The pruned and tree selectors are verified with greedy sampling.
    if (!greedy_only) {
        g4::SamplingOptions ng{};
        ng.greedy = false;
        ng.temperature = 0.6f;
        ng.top_k = 64;
        ng.top_p = 0.95f;
        ng.min_p = 0.05f;
        ng.seed = 12345;
        model.set_sampling(ng);
        double sec = 0.0;
        uint64_t rounds = 0, drafted = 0, accepted = 0, emitted = 0;
        const auto got = generate_exact_n_burst(model, workloads[0].prompt, 64, sec,
                                                rounds, drafted, accepted, emitted);
        const bool ok = got.size() >= 2u && rounds > 0u;
        const double tau = (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
        std::printf("[%s] DFlash2-NonGreedySmoke (temp=0.6, top_p=0.95) generated=%zu rounds=%llu tau=%.3f\n",
                    ok ? "PASS" : "FAIL", got.size(), static_cast<unsigned long long>(rounds), tau);
        all_pass = all_pass && ok;
        g4::SamplingOptions gr{};
        gr.greedy = true;
        model.set_sampling(gr);
    }
    return all_pass;
}

void run_dflash2_bench(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a) {
    if (a.dflash2_model_path.empty()) {
        throw std::invalid_argument("--mode dflash2-bench requires --dflash2-model <path>");
    }
    if (!model.has_mtp()) {
        g4::GgufReader df_reader(a.dflash2_model_path);
        model.attach_mtp(df_reader);
    }
    const auto workloads = select_dflash2_workloads(tok, a);
    for (const auto& w : workloads) {
        // Warmup (also captures verify + commit HIP Graphs)
        {
            double warm_sec = 0.0;
            uint64_t r = 0, d = 0, ac = 0, em = 0;
            (void)generate_exact_n_burst(model, w.prompt, std::min(64, a.dflash2_steps), warm_sec, r, d, ac, em);
        }
        std::vector<double> tps_list;
        std::vector<double> tau_list;
        std::vector<double> t_round_list;
        for (int trial = 0; trial < a.bench_trials; ++trial) {
            double sec = 0.0;
            uint64_t rounds = 0, drafted = 0, accepted = 0, emitted = 0;
            const auto got = generate_exact_n_burst(model, w.prompt, a.dflash2_steps, sec,
                                                    rounds, drafted, accepted, emitted);
            const size_t dec_toks = (got.size() > 1u) ? (got.size() - 1u) : 0u;
            const double tps = (sec > 0.0) ? (static_cast<double>(dec_toks) / sec) : 0.0;
            const double tau = (rounds > 0) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
            const double t_round_ms = (rounds > 0) ? (sec * 1000.0 / static_cast<double>(rounds)) : 0.0;
            const double acc_pct = (drafted > 0) ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
            tps_list.push_back(tps);
            tau_list.push_back(tau);
            t_round_list.push_back(t_round_ms);
            std::printf("[Bench-DFlash2 %-7s P=%zu] trial=%d/%d toks=%zu rounds=%llu tau=%.3f acc=%.1f%% "
                        "T_round=%.3fms elapsed=%.4fs speed=%.2f tok/s\n",
                        w.name.c_str(), w.prompt.size(), trial + 1, a.bench_trials, dec_toks,
                        static_cast<unsigned long long>(rounds), tau, acc_pct, t_round_ms, sec, tps);
        }
        const double med_tps = median_of(tps_list);
        const auto [mn_tps, mx_tps] = std::minmax_element(tps_list.begin(), tps_list.end());
        const double med_tau = median_of(tau_list);
        const double med_tr = median_of(t_round_list);
        std::printf("[Bench-DFlash2-Summary %-7s P=%zu] trials=%d median=%.2f tok/s min=%.2f max=%.2f "
                    "tau=%.3f T_round=%.3fms\n",
                    w.name.c_str(), w.prompt.size(), a.bench_trials,
                    med_tps, *mn_tps, *mx_tps, med_tau, med_tr);
    }
}

struct MultiBatchWorkload {
    std::string name;
    std::vector<std::vector<uint32_t>> prompts; // 4 genuinely distinct prompts (zero artificial expert dedup!)
};

std::vector<MultiBatchWorkload> build_multibatch_workloads(const g4::Tokenizer& tok,
                                                           size_t long_ctx_target,
                                                           const std::string& filter,
                                                           const std::string& effort = "off") {
    const std::array<std::string, 4> code_prompts = {
        "Output ONLY raw C++20 code (no markdown fences, no introductory prose) implementing a complete, "
        "self-contained thread-safe LRU cache class LRUCache<K, V> with TTL expiration, O(1) get/put/erase "
        "operations using std::unordered_map, std::list, and std::mutex, lazy expiration eviction, and a unit test main().",
        "Output ONLY raw C++20 code (no markdown fences, no introductory prose) implementing a complete, "
        "lock-free single-producer single-consumer ring buffer SpscRingBuffer<T, Capacity> using std::atomic "
        "acquire/release semantics, cache-line padding, try_push/try_pop/bulk_pop, and a multi-threaded unit test main().",
        "Output ONLY raw C++20 code (no markdown fences, no introductory prose) implementing a complete, "
        "in-memory B+Tree map BPlusTree<K, V, Order> supporting insert, find, range_scan, leaf node splitting, "
        "linked leaf traversal, and a verification unit test main().",
        "Output ONLY raw C++20 code (no markdown fences, no introductory prose) implementing a complete, "
        "work-stealing thread pool ThreadPool with std::future task submission, graceful shutdown, per-worker "
        "deques, exception propagation, and a parallel merge-sort unit test main()."
    };
    const std::array<std::string, 4> enko_prompts = {
        "Translate the following technical passage accurately and naturally into Korean. Output only the Korean translation.\n\n"
        "Modern GPU inference engines for large sparse Mixture-of-Experts language models face a fundamental "
        "bandwidth bottleneck during autoregressive decoding. Reading quantized weights from high-bandwidth memory "
        "dominates single-token latency, whereas speculative decoding verifies multiple candidate tokens in one forward pass.",
        "Translate the following technical passage accurately and naturally into Korean. Output only the Korean translation.\n\n"
        "Distributed consensus protocols such as Raft separate leader election, log replication, and safety invariants "
        "to simplify fault-tolerant state machine design. Under high NVMe compaction loads, network jitter can trigger "
        "spurious election timeouts unless heartbeat intervals and disk bandwidth quotas are carefully tuned together.",
        "Translate the following technical passage accurately and naturally into Korean. Output only the Korean translation.\n\n"
        "Hardware-aware sparse attention combines coarse block-level indexing with exact dense inner products over "
        "only the highest-scoring context windows. By retaining sliding recurrent memories alongside periodic full "
        "attention layers, hybrid transformers maintain linear memory scaling while preserving long-range recall.",
        "Translate the following technical passage accurately and naturally into Korean. Output only the Korean translation.\n\n"
        "Compiler register allocation directly governs occupancy on wide SIMD graphics processors. When an inner "
        "dequantization loop exceeds available vector registers, spilling temporary values to scratch memory causes "
        "severe bandwidth amplification and collapses sustained arithmetic throughput."
    };
    const std::array<std::string, 4> log_clusters = {
        "cluster-west-04", "cluster-east-11", "cluster-eu-07", "cluster-ap-19"
    };

    std::vector<MultiBatchWorkload> out;
    if (filter == "all" || filter == "code") {
        MultiBatchWorkload w;
        w.name = "Code";
        for (const auto& p : code_prompts) w.prompts.push_back(encode_qwen_chat_prompt(tok, p, effort));
        out.push_back(std::move(w));
    }
    if (filter == "all" || filter == "enko") {
        MultiBatchWorkload w;
        w.name = "EN->KO";
        for (const auto& p : enko_prompts) w.prompts.push_back(encode_qwen_chat_prompt(tok, p, effort));
        out.push_back(std::move(w));
    }
    if (filter == "all" || filter == "longctx") {
        MultiBatchWorkload w;
        w.name = "LongCtx";
        for (size_t s = 0; s < 4; ++s) {
            const std::string body =
                "You are reviewing an engineering design document for distributed storage cluster " +
                log_clusters[s] + ". Summarize the root cause of tail-latency spikes and list three concrete remediations.\n\n";
            const std::string para =
                "Section log entry (" + log_clusters[s] + "): Node shard-" + std::to_string(s + 1) +
                " reported p99 write amplification of 3." + std::to_string(40 + s * 3) +
                "x during level-2 SSTable compaction under mixed NVMe random reads. The Raft group uses a " +
                std::to_string(150 + s * 10) + "ms heartbeat interval, " + std::to_string(1200 + s * 50) +
                "ms election timeout, 64 MiB WAL segments, and 4ms batched fsync windows.\n";
            w.prompts.push_back(encode_qwen_chat_prompt_exact(tok, body, para, long_ctx_target, effort));
        }
        out.push_back(std::move(w));
    }
    return out;
}

void run_batch_bench(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a, bool with_dflash2) {
    if (with_dflash2) {
        if (a.dflash2_model_path.empty()) {
            throw std::invalid_argument("--mode dflash2-batch-bench requires --dflash2-model <path>");
        }
        if (!model.has_mtp()) {
            g4::GgufReader df_reader(a.dflash2_model_path);
            model.attach_mtp(df_reader);
        }
    }
    const uint32_t S = a.sessions;
    const auto workloads = build_multibatch_workloads(tok, a.dflash2_long_ctx, a.dflash2_workload, a.effort);
    const char* tag = with_dflash2 ? "Bench-DFlash2-Batch" : "Bench-Batch";

    for (const auto& w : workloads) {
        std::vector<g4::GenerationRequest> reqs;
        reqs.reserve(S);
        for (uint32_t s = 0; s < S; ++s) {
            reqs.push_back(g4::GenerationRequest{s, w.prompts[s], static_cast<uint32_t>(a.dflash2_steps)});
        }
        // Warmup (captures HIP graphs for B=S)
        {
            std::vector<g4::GenerationRequest> wreqs = reqs;
            for (auto& r : wreqs) r.max_output = static_cast<uint32_t>(std::min(32, a.dflash2_steps));
            (void)model.generate_batch(wreqs);
        }

        std::vector<double> agg_tps_list;
        std::vector<double> tau_list;
        std::vector<double> tr_list;
        for (int trial = 0; trial < a.bench_trials; ++trial) {
            const auto st0 = model.mtp_stats();
            const auto results = model.generate_batch(reqs);
            const auto st1 = model.mtp_stats();
            size_t total_dec_toks = 0;
            double max_dec_sec = 0.0;
            double total_pf_sec = 0.0;
            size_t total_pf_toks = 0;
            for (uint32_t s = 0; s < S; ++s) {
                if (results[s].tokens.size() > 1u) total_dec_toks += results[s].tokens.size() - 1u;
                max_dec_sec = std::max(max_dec_sec, results[s].decode_seconds);
                total_pf_sec += results[s].prefill_seconds;
                total_pf_toks += w.prompts[s].size();
            }
            const double agg_tps = (max_dec_sec > 0.0) ? (static_cast<double>(total_dec_toks) / max_dec_sec) : 0.0;
            const double per_sess_tps = agg_tps / static_cast<double>(S);
            const double pf_tps = (total_pf_sec > 0.0) ? (static_cast<double>(total_pf_toks) / total_pf_sec) : 0.0;
            const uint64_t rounds = st1.rounds - st0.rounds;
            const uint64_t drafted = st1.drafted_tokens - st0.drafted_tokens;
            const uint64_t accepted = st1.accepted_tokens - st0.accepted_tokens;
            const uint64_t emitted = st1.emitted_tokens - st0.emitted_tokens;
            const double tau_per_sess = (rounds > 0) ? (static_cast<double>(emitted) / (static_cast<double>(rounds) * S)) : 1.0;
            const double acc_pct = (drafted > 0) ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
            const double t_round_ms = (rounds > 0) ? (max_dec_sec * 1000.0 / static_cast<double>(rounds)) : 0.0;
            agg_tps_list.push_back(agg_tps);
            tau_list.push_back(tau_per_sess);
            tr_list.push_back(t_round_ms);
            std::printf("[%s B=%u %-7s P=%zu] trial=%d/%d dec_toks=%zu elapsed=%.4fs "
                        "agg=%.2f tok/s (%.2f/sess) pp=%.1f tok/s",
                        tag, S, w.name.c_str(), w.prompts[0].size(),
                        trial + 1, a.bench_trials, total_dec_toks, max_dec_sec,
                        agg_tps, per_sess_tps, pf_tps);
            if (with_dflash2) {
                std::printf(" rounds=%llu tau/sess=%.3f acc=%.1f%% T_round=%.3fms",
                            static_cast<unsigned long long>(rounds), tau_per_sess, acc_pct, t_round_ms);
            }
            std::printf("\n");
        }
        const double med_tps = median_of(agg_tps_list);
        const auto [mn_tps, mx_tps] = std::minmax_element(agg_tps_list.begin(), agg_tps_list.end());
        std::printf("[%s-Summary B=%u %-7s P=%zu] trials=%d median=%.2f tok/s (%.2f/sess) min=%.2f max=%.2f",
                    tag, S, w.name.c_str(), w.prompts[0].size(), a.bench_trials,
                    med_tps, med_tps / static_cast<double>(S), *mn_tps, *mx_tps);
        if (with_dflash2) {
            std::printf(" tau/sess=%.3f T_round=%.3fms", median_of(tau_list), median_of(tr_list));
        }
        std::printf("\n");
    }
}

bool run_dflash2_batch_parity(g4::Model& model, const g4::Tokenizer& tok, const ProbeArgs& a, bool greedy_only) {
    if (a.dflash2_model_path.empty()) {
        throw std::invalid_argument("--mode dflash2-batch-parity requires --dflash2-model <path>");
    }
    const uint32_t S = a.sessions;
    const auto workloads = build_multibatch_workloads(tok, a.dflash2_long_ctx, a.dflash2_workload, a.effort);

    // Collect non-drafter reference outputs before attaching the draft.'
    std::vector<std::vector<g4::GenerationResult>> ref_all;
    ref_all.reserve(workloads.size());
    for (const auto& w : workloads) {
        std::vector<g4::GenerationRequest> reqs;
        for (uint32_t s = 0; s < S; ++s) {
            reqs.push_back(g4::GenerationRequest{s, w.prompts[s], static_cast<uint32_t>(a.dflash2_steps)});
        }
        std::vector<g4::GenerationResult> res;
        if (a.batch_reference_b1) {
            res.reserve(S);
            for (const auto& req : reqs) {
                res.push_back(model.generate(req.session, req.prompt, req.max_output));
            }
        } else {
            res = model.generate_batch(reqs);
        }
        size_t total_toks = 0;
        double max_sec = 0.0;
        for (uint32_t s = 0; s < S; ++s) {
            if (res[s].tokens.size() > 1u) total_toks += res[s].tokens.size() - 1u;
            max_sec = std::max(max_sec, res[s].decode_seconds);
        }
        const double tps = (max_sec > 0.0) ? (static_cast<double>(total_toks) / max_sec) : 0.0;
        std::printf("[DFlash2-Batch-Ref B=%u reference=%s %-7s P=%zu] dec_toks=%zu",
                    S, a.batch_reference_b1 ? "native-b1" : "native-batch",
                    w.name.c_str(), w.prompts[0].size(), total_toks);
        if (!a.batch_reference_b1) std::printf(" agg=%.2f tok/s", tps);
        std::printf("\n");
        ref_all.push_back(res);
    }

    // 2. Attach DFlash 2 and verify 100% lossless per-session parity!
    g4::GgufReader df_reader(a.dflash2_model_path);
    model.attach_mtp(df_reader);
    bool all_pass = true;
    for (size_t wi = 0; wi < workloads.size(); ++wi) {
        const auto& w = workloads[wi];
        const auto& refs = ref_all[wi];
        std::vector<g4::GenerationRequest> reqs;
        for (uint32_t s = 0; s < S; ++s) {
            reqs.push_back(g4::GenerationRequest{s, w.prompts[s], static_cast<uint32_t>(a.dflash2_steps)});
        }
        const auto st0 = model.mtp_stats();
        const auto got = model.generate_batch(reqs);
        const auto st1 = model.mtp_stats();
        const uint64_t rounds = st1.rounds - st0.rounds;
        const uint64_t emitted = st1.emitted_tokens - st0.emitted_tokens;
        const uint64_t drafted = st1.drafted_tokens - st0.drafted_tokens;
        const uint64_t accepted = st1.accepted_tokens - st0.accepted_tokens;
        size_t total_dec = 0;
        double max_sec = 0.0;
        bool w_pass = true;
        for (uint32_t s = 0; s < S; ++s) {
            if (got[s].tokens.size() > 1u) total_dec += got[s].tokens.size() - 1u;
            max_sec = std::max(max_sec, got[s].decode_seconds);
            const auto& rtok = refs[s].tokens;
            const auto& gtok = got[s].tokens;
            size_t exact = 0;
            int first_diff = -1;
            const size_t ml = std::min(rtok.size(), gtok.size());
            for (size_t i = 0; i < ml; ++i) {
                if (rtok[i] == gtok[i]) ++exact;
                else if (first_diff < 0) first_diff = static_cast<int>(i);
            }
            const bool complete = refs[s].stopped_eos || rtok.size() == static_cast<size_t>(a.dflash2_steps);
            const bool spass = complete && rtok.size() == gtok.size() && exact == rtok.size() &&
                refs[s].stopped_eos == got[s].stopped_eos;
            w_pass = w_pass && spass;
            std::printf("  [%s] sess=%u match=%zu/%zu (got=%zu)",
                        spass ? "PASS" : "FAIL", s, exact, rtok.size(), gtok.size());
            if (refs[s].stopped_eos) std::printf(" stop=EOS");
            if (first_diff >= 0) {
                std::printf(" first_diff@%d(ref=%u,got=%u)", first_diff, rtok[first_diff], gtok[first_diff]);
            }
            std::printf("\n");
        }
        const double tps = (max_sec > 0.0) ? (static_cast<double>(total_dec) / max_sec) : 0.0;
        const double tau_s = (rounds > 0) ? (static_cast<double>(emitted) / (static_cast<double>(rounds) * S)) : 0.0;
        const double acc_pct = (drafted > 0) ? (100.0 * static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
        std::printf("[%s] DFlash2-Batch-Parity B=%u workload=%-7s tau/sess=%.3f acc=%.1f%% rounds=%llu agg=%.2f tok/s\n",
                    w_pass ? "PASS" : "FAIL", S, w.name.c_str(), tau_s, acc_pct,
                    static_cast<unsigned long long>(rounds), tps);
        all_pass = all_pass && w_pass;
    }

    // The pruned and tree selectors are verified with greedy sampling.
    if (!greedy_only && !workloads.empty()) {
        g4::SamplingOptions ng{};
        ng.greedy = false;
        ng.temperature = 0.6f;
        ng.top_k = 64;
        ng.top_p = 0.95f;
        ng.min_p = 0.05f;
        ng.seed = 54321;
        model.set_sampling(ng);
        std::vector<g4::GenerationRequest> reqs;
        for (uint32_t s = 0; s < S; ++s) {
            reqs.push_back(g4::GenerationRequest{s, workloads[0].prompts[s], 64u});
        }
        const auto st0 = model.mtp_stats();
        const auto got = model.generate_batch(reqs);
        const auto st1 = model.mtp_stats();
        bool ok = (st1.rounds > st0.rounds);
        for (uint32_t s = 0; s < S; ++s) ok = ok && (got[s].tokens.size() >= 2u);
        std::printf("[%s] DFlash2-Batch-NonGreedySmoke B=%u rounds=%llu emitted=%llu\n",
                    ok ? "PASS" : "FAIL", S,
                    static_cast<unsigned long long>(st1.rounds - st0.rounds),
                    static_cast<unsigned long long>(st1.emitted_tokens - st0.emitted_tokens));
        all_pass = all_pass && ok;
        g4::SamplingOptions gr{};
        gr.greedy = true;
        model.set_sampling(gr);
    }
    return all_pass;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const ProbeArgs a = parse_args(argc, argv);
        const bool greedy_only = configure_probe_dflash2(a);
        const bool teacher_forced = a.mode == "teacher-forced" || a.mode == "all";
        auto fixture = teacher_forced ? load_teacher_forced_fixture(a) : TeacherForcedFixture{};
        const bool check_determinism = a.mode == "all" || a.mode == "determinism";
        const bool fresh_ok = !check_determinism || run_fresh_determinism(argc, argv);
        bool all_ok = fresh_ok;
        const auto digest_tokens = a.mode == "determinism-digest"
            ? read_fresh_prefill_tokens(a) : std::vector<uint32_t>{};

        hipDeviceProp_t gpu{};
        if (hipGetDeviceProperties(&gpu, 0) != hipSuccess) {
            throw std::runtime_error("failed to query HIP device 0");
        }
        const char* act_env = std::getenv("G4_QWEN4_ACT_MODE");
        const char* graph_env = std::getenv("G4_QWEN4_GRAPH");
        const char* unified_env = std::getenv("G4_QWEN4_UNIFIED_GRAPH");
        const char* fast_env = std::getenv("G4_QWEN4_BLAS_FAST");
        const char* deterministic_env = std::getenv("G4_QWEN4_BLAS_DETERMINISTIC");
        const char* gdn_fast_env = std::getenv("G4_QWEN4_GDN_FAST_WMMA");
        const char* moe_f16_env = std::getenv("G4_QWEN4_MOE_PF_F16");
        const char* scat_env = std::getenv("G4_QWEN4_MOE_SCATTER");
        const char* preq_env = std::getenv("G4_QWEN4_MOE_DOWN_PREQUANT");
        const char* qsa_env = std::getenv("G4_QWEN4_QSA_FUSED");
        const char* out_soa_env = std::getenv("G4_QWEN4_OUTPUT_SOA");
        const char* dense_soa_env = std::getenv("G4_QWEN4_DENSE_SOA");
        const char* mall_nt_env = std::getenv("G4_QWEN4_MALL_NT");
        const g4::KvFormat eff_k = a.kv_k_format.empty() ? parse_kv_format_arg(a.kv_format) : parse_kv_format_arg(a.kv_k_format);
        const g4::KvFormat eff_v = a.kv_v_format.empty() ? parse_kv_format_arg(a.kv_format) : parse_kv_format_arg(a.kv_v_format);
        const g4::KvTransform eff_xform = parse_kv_transform_arg(a.kv_transform);
        const std::string kv_label = (eff_k == eff_v)
            ? std::string(g4::kv_format_name(eff_k))
            : (std::string(g4::kv_format_name(eff_k)) + "/" + g4::kv_format_name(eff_v));
        std::printf("Device: %s (%s)\n", gpu.name, gpu.gcnArchName);
        std::printf("Config: mode=%s prefill=%s chunk=%u passes=%d kv=%s kv_transform=%s paged=%d ple_cache_mib=%llu act=%s graph=%s unified=%s blas_fast=%s blas_deterministic=%s gdn_fast=%s moe_f16=%s moe_scatter=%s moe_preq=%s qsa_fused=%s out_soa=%s dense_soa=%s mall_nt=%s ctx=%u\n",
                    a.mode.c_str(), a.prefill_backend.c_str(), a.prefill_chunk, a.prefill_passes, kv_label.c_str(),
                    g4::kv_transform_name(eff_xform),
                    a.paged_kv ? 1 : 0, static_cast<unsigned long long>(a.ple_cache_mib),
                    (act_env && *act_env) ? act_env : "q8_1(default)",
                    (graph_env && *graph_env) ? graph_env : (a.decode_graph ? "1(opt)" : "0(opt)"),
                    (unified_env && *unified_env) ? unified_env : "1(default)",
                    (fast_env && *fast_env) ? fast_env : (a.prefill_passes == 1 ? "1(opt)" : "0(opt)"),
                    (deterministic_env && *deterministic_env) ? deterministic_env : "0(default)",
                    (gdn_fast_env && *gdn_fast_env) ? gdn_fast_env : "1(default)",
                    (moe_f16_env && *moe_f16_env) ? moe_f16_env : "1(default)",
                    (scat_env && *scat_env) ? scat_env : "0(default)",
                    (preq_env && *preq_env) ? preq_env : "0(default)",
                    (qsa_env && *qsa_env) ? qsa_env : "1(default)",
                    (out_soa_env && *out_soa_env) ? out_soa_env : "1(default)",
                    (dense_soa_env && *dense_soa_env) ? dense_soa_env : "1(default)",
                    (mall_nt_env && *mall_nt_env) ? mall_nt_env : "1(default)",
                    a.context);

        g4::GgufReader reader(a.model_path);
        if (a.mode == "audit") {
            return run_audit_suite(reader, a) ? 0 : 1;
        }

        const auto load_t0 = std::chrono::steady_clock::now();
        g4::Tokenizer tok(reader);

        size_t free_before = 0, total_vram = 0;
        (void)hipMemGetInfo(&free_before, &total_vram);

        g4::ModelOptions opt{};
        opt.context = a.context;
        opt.sessions = a.sessions;
        opt.diagnostic_name = "qwen4_gate3_probe";
        opt.kv_format = parse_kv_format_arg(a.kv_format);
        if (!a.kv_k_format.empty()) opt.kv_k_format = parse_kv_format_arg(a.kv_k_format);
        if (!a.kv_v_format.empty()) opt.kv_v_format = parse_kv_format_arg(a.kv_v_format);
        opt.kv_transform = eff_xform;
        opt.paged_kv = a.paged_kv;
        opt.prefill_backend = parse_prefill_backend(a.prefill_backend);
        opt.prefill_chunk = a.prefill_chunk;
        opt.prefill_passes = a.prefill_passes;
        opt.decode_graph = a.decode_graph;
        opt.ple_cache_mib = a.ple_cache_mib;
        opt.auto_offload = false;
        opt.sampling.greedy = true;
        opt.lora_path = a.lora_path;
        opt.lora_scale = a.lora_scale.value_or(1.0f);
        if (!a.dflash2_model_path.empty() && a.mode != "dflash2-parity" && a.mode != "dflash2-batch-parity") {
            opt.dflash2_model_path = a.dflash2_model_path;
        }

        if (a.mode == "teacher-forced") {
            return run_teacher_forced(reader, opt, a, std::move(fixture)) ? 0 : 1;
        }
        if (a.mode == "all") {
            all_ok = run_teacher_forced(reader, opt, a, std::move(fixture)) && all_ok;
        }

        g4::Model model(reader, opt);
        if (a.mode == "determinism-digest") {
            print_fresh_prefill_digest(model, digest_tokens);
            return 0;
        }
        size_t free_after = 0;
        (void)hipMemGetInfo(&free_after, &total_vram);
        const uint64_t vram_delta = (free_before > free_after) ? (free_before - free_after) : 0ull;
        const auto load_t1 = std::chrono::steady_clock::now();
        const double load_s = std::chrono::duration<double>(load_t1 - load_t0).count();
        std::printf("Loaded Qwen4-35B-A3B in %.2fs (weights=%.2f GiB, kv=%.2f MiB, ws=%.2f MiB, inspect_total=%.2f GiB, vram_delta=%.2f GiB)\n",
                    load_s,
                    static_cast<double>(model.inspection().weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(model.inspection().kv_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(model.inspection().workspace_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(model.inspection().total_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(vram_delta) / (1024.0 * 1024.0 * 1024.0));

        if (a.mode == "parity" || a.mode == "all") {
            all_ok = run_parity(model, tok, a) && all_ok;
        }
        if (check_determinism) {
            const bool same_instance_ok = run_determinism(model, a);
            std::printf("[Determinism-Gate] %s\n", same_instance_ok && fresh_ok ? "PASS" : "FAIL");
            all_ok = same_instance_ok && all_ok;
        }
        if (a.mode == "bench" || a.mode == "all") {
            run_bench(model, a);
        }
        if (a.mode == "dflash2-parity") {
            all_ok = run_dflash2_parity(model, tok, a, greedy_only) && all_ok;
        }
        if (a.mode == "dflash2-bench") {
            run_dflash2_bench(model, tok, a);
        }
        if (a.mode == "batch-bench") {
            run_batch_bench(model, tok, a, /*with_dflash2=*/false);
        }
        if (a.mode == "dflash2-batch-parity") {
            all_ok = run_dflash2_batch_parity(model, tok, a, greedy_only) && all_ok;
        }
        if (a.mode == "dflash2-batch-bench") {
            run_batch_bench(model, tok, a, /*with_dflash2=*/true);
        }
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "precision_qwen4_probe ERROR: %s\n", e.what());
        return 1;
    }
}
