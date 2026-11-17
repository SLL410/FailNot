// Standalone upstream comparison only; never linked into the native runtime.
#include "g4/gguf.hpp"
#include "g4/tokenizer.hpp"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifndef G4_LLAMA_LIBRARY_SHA256
#error Build with tools/build_llama_comparison.sh
#endif

namespace {
constexpr char pin[] = "054a1babf3f57074b0f63f415fc34bdf13435a64";
constexpr char model_pin[] = "2f18525262c8c914cefffa79a0418188167daf9e841a5a315af4361e9e81f7fd";
constexpr int prompt_size = 10000, steps = 10000, concurrency = 2;
constexpr double native_tps = 223.318268996111;
using Clock = std::chrono::steady_clock;
void require(bool ok, const std::string & message) {
    if (!ok) throw std::runtime_error(message);
}
std::string json(const std::string & s) {
    std::ostringstream out; out << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
        else out << c;
    }
    return out.str() + '"';
}
std::string sha256(const std::string & path) {
    int fd[2]; require(pipe(fd) == 0, "hash pipe failed");
    const pid_t pid = fork();
    if (pid < 0) { close(fd[0]); close(fd[1]); throw std::runtime_error("hash fork failed"); }
    if (pid == 0) {
        close(fd[0]);
        if (dup2(fd[1], STDOUT_FILENO) < 0) _exit(126);
        close(fd[1]);
        execlp("sha256sum", "sha256sum", "--", path.c_str(), static_cast<char *>(nullptr));
        _exit(127);
    }
    close(fd[1]); std::string result; char buf[4096];
    for (;;) {
        const auto n = read(fd[0], buf, sizeof(buf));
        if (n > 0) result.append(buf, size_t(n));
        else if (n < 0 && errno == EINTR) continue;
        else break;
    }
    close(fd[0]); int status = 0;
    while (waitpid(pid, &status, 0) < 0) if (errno != EINTR) throw std::runtime_error("hash wait failed");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0 && result.size() >= 64, "sha256sum failed");
    result.resize(64); return result;
}
unsigned number(const std::string & s) {
    unsigned n = 0; auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    require(ec == std::errc{} && p == s.data() + s.size(), "invalid integer: " + s); return n;
}
struct Options { std::string model, output, diagnostic; unsigned repetitions = 5, warmup = 1; };
Options parse(int argc, char ** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help") {
            std::cout << "--model PATH [--output JSONL] [--repetitions 5 --warmup 1]\n"
                         "Initial diagnostic only: --repetitions 1 --warmup 0 --diagnostic NAME\n"
                         "Fixed: P10000/G10000 C2, GPU greedy, ignore EOS, F16 KV, FA ON.\n"
                         "Run GPU work under flock /tmp/g4-gpu-sprint.lock.\n";
            std::exit(0);
        }
        require(i + 1 < argc, "missing value for " + a); const std::string v = argv[++i];
        if (a == "--model") o.model = v;
        else if (a == "--output") o.output = v;
        else if (a == "--repetitions") o.repetitions = number(v);
        else if (a == "--warmup") o.warmup = number(v);
        else if (a == "--diagnostic") o.diagnostic = v;
        else throw std::runtime_error("unknown option: " + a);
    }
    require(!o.model.empty(), "--model is required");
    const bool full = o.repetitions == 5 && o.warmup == 1 && o.diagnostic.empty();
    const bool diagnostic = o.repetitions == 1 && o.warmup == 0 && !o.diagnostic.empty();
    require(full || diagnostic, "use full protocol or a named initial diagnostic (1 trial, 0 warmup)");
    return o;
}

// The pinned backend names an initialized, supported greedy sampler '+greedy'.
// Additionally reject CPU buffer initialization and any host sampler application.
llama_sampler_i greedy_iface{};
decltype(llama_sampler_i::backend_init) original_backend_init = nullptr;
unsigned gpu_sampler_inits = 0;
bool gpu_greedy_init(llama_sampler * s, ggml_backend_buffer_type_t buft, uint32_t outputs) {
    auto dev = ggml_backend_buft_get_device(buft);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) return false;
    const bool ok = original_backend_init(s, buft, outputs);
    if (ok) ++gpu_sampler_inits;
    return ok;
}
void reject_cpu_sampler(llama_sampler *, llama_token_data_array *) {
    throw std::runtime_error("CPU sampling is forbidden in this comparison");
}
struct LoadEvidence { int offloaded = 0, total = 0; bool flash_disabled = false; } evidence;
void log_callback(ggml_log_level, const char * text, void *) {
    std::fputs(text, stderr);
    if (auto p = std::strstr(text, "offloaded "))
        std::sscanf(p, "offloaded %d/%d layers to GPU", &evidence.offloaded, &evidence.total);
    if (std::strstr(text, "flash_attn") && std::strstr(text, "disabled")) evidence.flash_disabled = true;
}
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};
struct Batch {
    std::vector<llama_token> tokens;
    std::vector<llama_pos> positions;
    std::vector<int32_t> n_seq;
    std::vector<llama_seq_id> ids;
    std::vector<llama_seq_id *> seq;
    std::vector<int8_t> logits;
    explicit Batch(size_t n) : tokens(n), positions(n), n_seq(n, 1), ids(n), seq(n), logits(n) {
        for (size_t i = 0; i < n; ++i) seq[i] = &ids[i];
    }
    llama_batch get() {
        return {int32_t(tokens.size()), tokens.data(), nullptr, positions.data(), n_seq.data(), seq.data(), logits.data()};
    }
};
using Prompts = std::array<std::vector<llama_token>, concurrency>;
Prompts prompts(const g4::Tokenizer & tokenizer) {
    Prompts result;
    for (int s = 0; s < concurrency; ++s) {
        auto & ids = result[s];
        ids = tokenizer.encode("Independent session " + std::to_string(s + 1) + ". ");
        const auto body = tokenizer.encode("The morning light falls across the quiet library. A reader opens a book and considers how rivers connect distant towns. Clear notes preserve observations for another day. ", false);
        require(!body.empty() && ids.size() <= prompt_size, "invalid native fixture");
        while (ids.size() < prompt_size) {
            const size_t n = std::min<size_t>(body.size(), prompt_size - ids.size());
            ids.insert(ids.end(), body.begin(), body.begin() + n);
        }
    }
    require(result[0] != result[1], "session fixtures are not independent"); return result;
}
uint64_t hash_token(uint64_t hash, llama_token token) {
    // Canonical little-endian token bytes; fingerprints never expose prompt text.
    for (int i = 0; i < 4; ++i) { hash ^= (uint32_t(token) >> (8 * i)) & 255; hash *= 1099511628211ULL; }
    return hash;
}
uint64_t fingerprint(const std::vector<llama_token> & tokens) {
    uint64_t hash = 14695981039346656037ULL;
    for (auto token : tokens) hash = hash_token(hash, token);
    return hash;
}
struct Trial {
    std::array<double, concurrency> prefill{};
    std::array<int, concurrency> consumed{}, selected{}, eos{};
    std::array<uint64_t, concurrency> hashes{14695981039346656037ULL, 14695981039346656037ULL};
    double decode_seconds = 0;
};
Trial run(llama_context * ctx, const llama_vocab * vocab, const Prompts & input,
          const std::array<Sampler, concurrency> & samplers) {
    Trial t; const auto mem = llama_get_memory(ctx); require(mem != nullptr, "no KV memory");
    llama_synchronize(ctx); llama_memory_clear(mem, true);
    for (int s = 0; s < concurrency; ++s) {
        llama_sampler_reset(samplers[s].get());
        require(llama_memory_seq_pos_max(mem, s) == -1, "memory clear left a sequence populated");
    }
    llama_synchronize(ctx);
    std::array<llama_token, concurrency> next{};
    const int n_vocab = llama_vocab_n_tokens(vocab);
    auto selected = [&](int index, int s) {
        const auto token = llama_get_sampled_token_ith(ctx, index);
        require(token >= 0 && token < n_vocab, "missing GPU-selected token; CPU fallback forbidden");
        llama_sampler_accept(samplers[s].get(), token); return token;
    };
    Batch prefill(prompt_size);
    for (int s = 0; s < concurrency; ++s) {
        for (int i = 0; i < prompt_size; ++i) {
            prefill.tokens[i] = input[s][i]; prefill.positions[i] = i;
            prefill.ids[i] = s; prefill.logits[i] = i == prompt_size - 1;
        }
        const auto start = Clock::now();
        require(llama_decode(ctx, prefill.get()) == 0, "prefill failed");
        llama_synchronize(ctx); next[s] = selected(prompt_size - 1, s);
        t.prefill[s] = std::chrono::duration<double>(Clock::now() - start).count();
        require(llama_memory_seq_pos_max(mem, s) == prompt_size - 1, "prefill position mismatch");
    }
    // Both sessions are fully prefilled. The two prime successors are uncounted.
    llama_synchronize(ctx); Batch decode(concurrency);
    for (int s = 0; s < concurrency; ++s) { decode.ids[s] = s; decode.logits[s] = 1; }
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i) {
        for (int s = 0; s < concurrency; ++s) {
            decode.tokens[s] = next[s]; decode.positions[s] = prompt_size + i;
        }
        require(llama_decode(ctx, decode.get()) == 0, "autoregressive decode failed");
        llama_synchronize(ctx);
        for (int s = 0; s < concurrency; ++s) {
            next[s] = selected(s, s); ++t.consumed[s]; ++t.selected[s];
            t.eos[s] += llama_vocab_is_eog(vocab, next[s]);
            t.hashes[s] = hash_token(t.hashes[s], next[s]);
        }
    }
    llama_synchronize(ctx); t.decode_seconds = std::chrono::duration<double>(Clock::now() - start).count();
    require(t.decode_seconds > 0, "invalid decode wall time");
    for (int s = 0; s < concurrency; ++s) {
        require(t.consumed[s] == steps && t.selected[s] == steps, "actual token count mismatch");
        require(llama_memory_seq_pos_max(mem, s) == prompt_size + steps - 1, "final position mismatch");
    }
    return t;
}
int main_impl(int argc, char ** argv) {
    const auto o = parse(argc, argv);
    Dl_info library{};
    require(dladdr(reinterpret_cast<void *>(&llama_model_load_from_file), &library) != 0, "cannot locate loaded libllama");
    require(sha256(library.dli_fname) == G4_LLAMA_LIBRARY_SHA256, "loaded libllama differs from build pin");
    const auto model_sha = sha256(o.model); require(model_sha == model_pin, "checkpoint SHA256 mismatch");
    g4::GgufReader reader(o.model); g4::Tokenizer tokenizer(reader); const auto input = prompts(tokenizer);
    std::ofstream file;
    if (!o.output.empty()) {
        require(!std::filesystem::exists(o.output), "refusing to overwrite existing JSONL");
        file.open(o.output); require(bool(file), "cannot open JSONL output");
    }
    auto emit = [&](const std::string & line) {
        std::cout << line << std::endl;
        if (file.is_open()) { file << line << std::endl; require(bool(file), "JSONL write failed"); }
    };
    llama_log_set(log_callback, nullptr); Backend backend;
    auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    require(dev != nullptr && llama_supports_gpu_offload(), "GPU backend required");
    ggml_backend_dev_t devices[] = {dev, nullptr};
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    mp.devices = devices; mp.split_mode = LLAMA_SPLIT_MODE_NONE; mp.load_mtp = false;
    Model model(llama_model_load_from_file(o.model.c_str(), mp), llama_model_free);
    require(bool(model), "model load failed");
    require(evidence.total > 0 && evidence.offloaded == evidence.total &&
            evidence.total >= llama_model_n_layer(model.get()) + 1, "all layers including output must be GPU offloaded");
    const auto vocab = llama_model_get_vocab(model.get());
    require(size_t(llama_vocab_n_tokens(vocab)) == tokenizer.vocab_size(), "vocabulary size mismatch");
    std::array<Sampler, concurrency> samplers{Sampler(nullptr, llama_sampler_free), Sampler(nullptr, llama_sampler_free)};
    std::array<llama_sampler_seq_config, concurrency> configs{};
    for (int s = 0; s < concurrency; ++s) {
        samplers[s].reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
        require(bool(samplers[s]), "sampler allocation failed");
        auto greedy = llama_sampler_init_greedy(); require(greedy != nullptr, "greedy allocation failed");
        if (!original_backend_init) {
            greedy_iface = *greedy->iface; original_backend_init = greedy_iface.backend_init;
            greedy_iface.backend_init = gpu_greedy_init; greedy_iface.apply = reject_cpu_sampler;
        }
        greedy->iface = &greedy_iface; llama_sampler_chain_add(samplers[s].get(), greedy);
        configs[s] = {s, samplers[s].get()};
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 65536; cp.n_seq_max = 2; cp.n_batch = 10000; cp.n_ubatch = 512;
    cp.n_outputs_max = 2; cp.n_outputs_max_per_seq = 1;
    cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = true; cp.op_offload = true; cp.swa_full = false; cp.kv_unified = false;
    cp.moe_cache_size = 0; cp.moe_cache_cpu_share = 0;
    cp.samplers = configs.data(); cp.n_samplers = configs.size();
    Context ctx(llama_init_from_model(model.get(), cp), llama_free);
    require(bool(ctx), "context initialization failed");
    require(llama_n_ctx(ctx.get()) == 65536 && llama_n_ctx_seq(ctx.get()) == 32768 &&
            llama_n_seq_max(ctx.get()) == 2 && llama_n_batch(ctx.get()) == 10000 &&
            llama_n_ubatch(ctx.get()) == 512, "actual context configuration mismatch");
    require(gpu_sampler_inits == 2 && !evidence.flash_disabled, "GPU sampler or flash attention contract failed");
    for (const auto & sampler : samplers)
        require(std::string(llama_sampler_name(llama_sampler_chain_get(sampler.get(), 0))) == "+greedy", "greedy was not GPU offloaded");
    std::ostringstream metadata;
    metadata << "{\"type\":\"configuration\",\"scope\":\"upstream_comparison_only\",\"production_delegation\":false"
             << ",\"upstream_sha\":" << json(pin) << ",\"libllama_sha256\":" << json(G4_LLAMA_LIBRARY_SHA256)
             << ",\"model_sha256\":" << json(model_sha) << ",\"library\":" << json(library.dli_fname)
             << ",\"device\":" << json(ggml_backend_dev_name(dev)) << ",\"device_description\":" << json(ggml_backend_dev_description(dev))
             << ",\"toolchain\":\"ROCm10.2 gfx1100\",\"prompt_tokens_per_session\":10000,\"decode_steps\":10000,\"concurrency\":2"
             << ",\"n_gpu_layers\":99,\"n_ctx\":65536,\"n_ctx_per_session\":32768,\"n_seq_max\":2,\"batch\":10000,\"ubatch\":512"
             << ",\"kv_precision\":\"F16/F16\",\"flash_attention\":\"ON\",\"swa_full\":false,\"kv_unified\":false"
             << ",\"native_attention_windows\":true,\"weight_quantization\":\"checkpoint unchanged (F32/Q4_0)\",\"cpu_weight_offload\":false"
             << ",\"gpu_sampler_inits\":" << gpu_sampler_inits << ",\"sampler\":\"GPU greedy\",\"ignore_eos\":true,\"drafting\":false"
             << ",\"fixture\":\"g4::Tokenizer native engine_bench prompts\",\"prompt_token_fnv1a64\":["
             << json(std::to_string(fingerprint(input[0]))) << ',' << json(std::to_string(fingerprint(input[1]))) << ']'
             << ",\"prefill_prime_counted\":false,\"memory_clear_each_run\":true,\"sampler_reset_each_run\":true"
             << ",\"warmup_runs\":" << o.warmup << ",\"repetitions\":" << o.repetitions << ",\"diagnostic\":" << json(o.diagnostic)
             << ",\"native_baseline_aggregate_tps\":223.318268996111,\"native_baseline_source\":\"reports/sprint-c2-final-p10k-g10k.jsonl\""
             << ",\"precision_differences\":\"Upstream F16 KV and upstream arithmetic/kernels; native precision equivalence unverified\""
             << ",\"numerical_parity\":\"NOT_RUN\",\"native_engine_acceptance\":false}";
    emit(metadata.str()); std::vector<double> rates;
    for (unsigned n = 0; n < o.warmup + o.repetitions; ++n) {
        const bool warmup = n < o.warmup;
        std::cerr << (warmup ? "Full warmup" : "Measured trial") << ' ' << n << " starting\n";
        const auto t = run(ctx.get(), vocab, input, samplers);
        const double rate = (t.selected[0] + t.selected[1]) / t.decode_seconds;
        if (!warmup) rates.push_back(rate);
        std::ostringstream row; row << std::setprecision(17);
        row << "{\"type\":" << json(warmup ? "warmup" : "trial") << ",\"index\":" << (warmup ? n : n - o.warmup)
            << ",\"scope\":\"upstream_comparison_only\",\"acceptance\":false,\"completed\":true"
            << ",\"prefill_seconds\":[" << t.prefill[0] << ',' << t.prefill[1] << "],\"prefill_tokens\":[10000,10000]"
            << ",\"prime_tokens_excluded\":2,\"decode_wall_seconds\":" << t.decode_seconds
            << ",\"consumed_tokens\":[" << t.consumed[0] << ',' << t.consumed[1] << ']'
            << ",\"selected_tokens\":[" << t.selected[0] << ',' << t.selected[1] << ']'
            << ",\"aggregate_tokens\":" << t.selected[0] + t.selected[1] << ",\"aggregate_tps\":" << rate
            << ",\"upstream_over_native\":" << rate / native_tps
            << ",\"eog_selected_and_ignored\":[" << t.eos[0] << ',' << t.eos[1] << ']'
            << ",\"selected_token_fnv1a64\":[" << json(std::to_string(t.hashes[0])) << ',' << json(std::to_string(t.hashes[1]))
            << "],\"final_positions\":[19999,19999]}";
        emit(row.str());
    }
    std::sort(rates.begin(), rates.end()); const double median = rates[rates.size() / 2];
    std::ostringstream summary; summary << std::setprecision(17);
    summary << "{\"type\":\"summary\",\"scope\":\"upstream_comparison_only\",\"acceptance\":false"
            << ",\"full_protocol_complete\":" << (o.diagnostic.empty() ? "true" : "false")
            << ",\"measured_trials\":" << rates.size() << ",\"median_aggregate_tps\":" << median
            << ",\"min_aggregate_tps\":" << rates.front() << ",\"max_aggregate_tps\":" << rates.back()
            << ",\"native_baseline_aggregate_tps\":223.318268996111,\"upstream_over_native\":" << median / native_tps
            << ",\"native_over_upstream\":" << native_tps / median << ",\"numerical_parity\":\"NOT_RUN\"}";
    emit(summary.str()); return 0;
}
} // namespace
int main(int argc, char ** argv) {
    try { return main_impl(argc, argv); }
    catch (const std::exception & e) {
        std::cerr << "llama comparison failed: " << e.what() << '\n';
        std::cout << "{\"type\":\"error\",\"scope\":\"upstream_comparison_only\",\"acceptance\":false,\"error\":" << json(e.what()) << "}\n";
        return 1;
    }
}
