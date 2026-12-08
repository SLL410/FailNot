#include "engine_entrypoints.hpp"
#include "g4/chat.hpp"
#include "g4/gpu_select.hpp"
#include "g4/image.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/model_registry.hpp"
#include "g4/models/qwen4_35b.hpp"
#include "g4/tokenizer.hpp"
#include "g4/vision.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
uint32_t number(const std::string& s) {
    uint32_t n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("invalid integer: " + s);
    return n;
}
uint64_t number64(const std::string& s) {
    uint64_t n = 0;
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (e != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("invalid uint64: " + s);
    return n;
}
float real_number(const std::string& s) {
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (!end || end != s.c_str() + s.size()) throw std::invalid_argument("invalid float: " + s);
    return v;
}
std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}
std::string json_string(const std::string& s) { return g4::escape_json_string(s); }
uint32_t read_model_embedding_length(const g4::GgufReader& r) {
    if (const auto arch = r.get_string("general.architecture"); arch && !arch->empty()) {
        if (const auto v = r.get_uint(std::string(*arch) + ".embedding_length")) {
            return static_cast<uint32_t>(*v);
        }
    }
    if (const auto v = r.get_uint("gemma4.embedding_length")) {
        return static_cast<uint32_t>(*v);
    }
    return 0u;
}
std::size_t read_model_vocab_size(const g4::GgufReader& r) {
    if (const auto* emb = r.find_tensor("token_embd.weight"); emb && emb->dimensions.size() >= 2u && emb->dimensions[1] > 0u) {
        return static_cast<std::size_t>(emb->dimensions[1]);
    }
    return 262144u;
}
g4::TokenId close_thinking_token(const g4::Tokenizer& tok) {
    return tok.family() == g4::TokenizerFamily::qwen_bpe
        ? tok.special_token("</think>")
        : tok.special_token("<channel|>");
}
} // namespace

extern "C" G4_ENGINE_API int failnot_infer_main(int argc, char** argv) {
    try {
        std::string path, mtp_model_path, mmproj_path, model_dir, mmproj_dir, text, system_text, tools_json_path, dump_prefix;
        bool list_models = false;
        bool list_gpus = false;
        g4::GpuSelectOptions gpu_opts{};
        g4::MtpOptions mtp_opts{};
        bool mtp_draft_tokens_set = false;
        bool mtp_tree_set = false;
        bool fast_mode = false;
        bool prefill_passes_set = false;
        auto env_truthy = [](const char* v) {
            return v && *v && std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
        };
        auto set_env_if_unset = [](const char* name, const char* val) {
            if (const char* cur = std::getenv(name); cur && *cur) return;
#ifdef _WIN32
            _putenv_s(name, val);
#else
            ::setenv(name, val, 0);
#endif
        };
        if (const char* v = std::getenv("G4_MTP_TREE"); v && *v) {
            mtp_opts.use_tree = env_truthy(v);
            mtp_tree_set = true;
        }
        if (const char* v = std::getenv("G4_FAST"); v && *v) {
            fast_mode = env_truthy(v);
        }
        std::vector<std::string> image_paths;
        g4::VisionMode vision_mode = g4::VisionMode::resident;
        uint32_t vision_max_tokens = 280;
        bool vision_max_tokens_set = false;
        uint32_t vision_batch_tokens = 0;
        bool vision_batch_auto = true;
        uint32_t cpu_threads = 0;
        g4::ImageLimits image_limits{};
        bool text_given = false, chat = false, kv_pool_auto = false;
        bool enable_thinking = false;
        bool started_in_thinking = false;
        uint32_t thinking_budget = 0; // 0 = unlimited when thinking is enabled.
        std::vector<std::string> stop_strings;
        std::vector<g4::ToolDefinition> parsed_tools;
        g4::ModelOptions options;
        if (const char* v = std::getenv("G4_PLE_CACHE_MIB"); v && *v) {
            options.ple_cache_mib = number64(v);
        }
        if (const char* v = std::getenv("G4_KV_TRANSFORM"); v && *v) {
            if (!g4::parse_kv_transform(v, options.kv_transform)) {
                throw std::invalid_argument(std::string("unsupported G4_KV_TRANSFORM: ") + v);
            }
        }
        std::vector<uint32_t> tokens;
        uint32_t output = 16;
        bool inspect = false, prefill_chunk_given = false, prefill_backend_given = false;
        // CLI defaults to translation-friendly non-greedy GPU sampling; pass --greedy (or --temp 0) for greedy decoding.
        options.sampling.greedy = false;
        options.sampling.temperature = 0.3f;
        options.sampling.top_k = 64;
        options.sampling.top_p = 0.95f;
        options.sampling.min_p = 0.05f;
        options.sampling.seed = 42;
        auto backend = g4::gpu::LinearBackend::reference;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto value = [&]() {
                if (++i >= argc) throw std::invalid_argument("missing value for " + a);
                return std::string(argv[i]);
            };
            if (a == "--model" || a == "-m") path = value();
            else if (a == "--gpu") gpu_opts.cli_gpu = value();
            else if (a == "--devices") gpu_opts.cli_devices = value();
            else if (a == "--list-gpus") list_gpus = true;
            else if (a == "--mtp-model") mtp_model_path = value();
            else if (a == "--dflash2-model")
                throw std::invalid_argument("DFlash 2 is disabled in g4_infer");
            else if (a == "--lora") {
                options.lora_path = value();
                if (options.lora_path.empty()) throw std::invalid_argument("--lora requires a non-empty path");
            } else if (a == "--lora-scale") {
                const auto scale = value();
                if (scale.empty()) throw std::invalid_argument("--lora-scale must be finite");
                options.lora_scale = real_number(scale);
                if (!std::isfinite(options.lora_scale))
                    throw std::invalid_argument("--lora-scale must be finite");
            } else if (a == "--mtp-draft-tokens") {
                const uint32_t k = number(value());
                if (k < 1u || k > 15u) throw std::invalid_argument("--mtp-draft-tokens must be 1..15");
                mtp_opts.draft_tokens = k;
                mtp_draft_tokens_set = true;
            } else if (a == "--mtp-min-prob") {
                const float p = real_number(value());
                if (!std::isfinite(p) || p < 0.0f || p > 1.0f)
                    throw std::invalid_argument("--mtp-min-prob must be in [0, 1]");
                mtp_opts.min_prob = p;
            } else if (a == "--no-mtp-graph") mtp_opts.use_graph = false;
            else if (a == "--mtp-graph") mtp_opts.use_graph = true;
            else if (a == "--mtp-tree") { mtp_opts.use_tree = true; mtp_tree_set = true; }
            else if (a == "--no-mtp-tree") { mtp_opts.use_tree = false; mtp_tree_set = true; }
            else if (a == "--fast") fast_mode = true;
            else if (a == "--no-fast") fast_mode = false;
            else if (a == "--no-keqv-kv") options.keqv_global_kv = false;
            else if (a == "--keqv-kv") options.keqv_global_kv = true;
            else if (a == "--model-dir") model_dir = value();
            else if (a == "--mmproj") mmproj_path = value();
            else if (a == "--mmproj-dir") mmproj_dir = value();
            else if (a == "--list-models") list_models = true;
            else if (a == "--image") { image_paths.push_back(value()); chat = true; }
            else if (a == "--audio" || a == "--audio-mmproj") {
                throw std::invalid_argument(a + " is not supported in this build (still images only in PR #1)");
            }
            else if (a == "--vision") {
                const auto m = value();
                if (m == "resident") vision_mode = g4::VisionMode::resident;
                else if (m == "dynamic") vision_mode = g4::VisionMode::dynamic;
                else throw std::invalid_argument("--vision must be resident or dynamic (got: " + m + ")");
            } else if (a == "--vision-max-tokens") {
                vision_max_tokens = number(value());
                vision_max_tokens_set = true;
            } else if (a == "--vision-batch-tokens") {
                auto v = value();
                if (v == "auto") { vision_batch_auto = true; vision_batch_tokens = 0; }
                else { vision_batch_auto = false; vision_batch_tokens = number(v); }
            } else if (a == "--cpu-threads") {
                cpu_threads = number(value());
                options.cpu_threads = cpu_threads;
            } else if (a == "--auto-offload") options.auto_offload = true;
            else if (a == "--no-auto-offload") options.auto_offload = false;
            else if (a == "--elastic-offload") options.elastic_offload = true;
            else if (a == "--no-elastic-offload") options.elastic_offload = false;
            else if (a == "--offload-experts-per-layer") {
                const uint32_t k = number(value());
                if (k > 512u) throw std::invalid_argument("--offload-experts-per-layer must be 0..512");
                options.offload_experts_per_layer = k;
            } else if (a == "--ple-cache-mib") {
                options.ple_cache_mib = number64(value());
            } else if (a == "--vram-budget-mib") {
                const uint64_t mib = number64(value());
                if (mib > (std::numeric_limits<uint64_t>::max() >> 20))
                    throw std::invalid_argument("--vram-budget-mib value out of range");
                options.vram_budget_bytes = mib << 20;
            } else if (a == "--vram-reserve-mib") {
                const uint64_t mib = number64(value());
                if (mib > (std::numeric_limits<uint64_t>::max() >> 20))
                    throw std::invalid_argument("--vram-reserve-mib value out of range");
                options.reserve_bytes = mib << 20;
            }
            else if (a == "--context") options.context = number(value());
            else if (a == "--sessions") options.sessions = number(value());
            else if (a == "--diagnostic") options.diagnostic_name = value();
            else if (a == "--text") { text = value(); text_given = true; }
            else if (a == "--system") { system_text = value(); chat = true; }
            else if (a == "--chat" || a == "--chat-user") { chat = true; }
            else if (a == "--thinking") { enable_thinking = true; chat = true; }
            else if (a == "--no-thinking") { enable_thinking = false; }
            else if (a == "--thinking-budget") { thinking_budget = number(value()); enable_thinking = (thinking_budget > 0); chat = true; }
            else if (a == "--tools-json") { tools_json_path = value(); chat = true; }
            else if (a == "--stop") { stop_strings.push_back(value()); }
            else if (a == "--kv-format") {
                auto format = value();
                if (!g4::parse_kv_format(format, options.kv_format))
                    throw std::invalid_argument("unsupported KV format: " + format);
            } else if (a == "--kv-k-format") {
                auto format = value();
                g4::KvFormat fmt{};
                if (!g4::parse_kv_format(format, fmt))
                    throw std::invalid_argument("unsupported K KV format: " + format);
                options.kv_k_format = fmt;
            } else if (a == "--kv-v-format") {
                auto format = value();
                g4::KvFormat fmt{};
                if (!g4::parse_kv_format(format, fmt))
                    throw std::invalid_argument("unsupported V KV format: " + format);
                options.kv_v_format = fmt;
            } else if (a == "--kv-transform") {
                auto xform = value();
                if (!g4::parse_kv_transform(xform, options.kv_transform))
                    throw std::invalid_argument("unsupported KV transform: " + xform);
            } else if (a == "--paged-kv") {
                options.paged_kv = true;
            } else if (a == "--kv-pool-tokens") {
                auto v = value();
                options.paged_kv = true;
                if (v == "auto") { kv_pool_auto = true; options.kv_pool_tokens = 0; }
                else { kv_pool_auto = false; options.kv_pool_tokens = number(v); }
            } else if (a == "--prefill-backend") {
                auto b = value();
                prefill_backend_given = true;
                if (b == "sequential") options.prefill_backend = g4::PrefillBackend::sequential;
                else if (b == "rocblas") options.prefill_backend = g4::PrefillBackend::rocblas;
                else if (b == "wmma") options.prefill_backend = g4::PrefillBackend::wmma;
                else if (b == "ggml") options.prefill_backend = g4::PrefillBackend::ggml;
                else throw std::invalid_argument("unsupported prefill backend: " + b);
            } else if (a == "--decode-graph") options.decode_graph = true;
            else if (a == "--tiled-prefill-attention") options.tiled_prefill_attention = true;
            else if (a == "--fast-attention") options.fast_attention = true;
            else if (a == "--parallel-ffn") options.parallel_ffn = true;
            else if (a == "--fused-ffn-dag") options.fused_ffn_dag = true;
            else if (a == "--repack-global-output") options.repack_global_output = true;
            else if (a == "--local-attention-splits") options.local_attention_splits = number(value());
            else if (a == "--global-attention-splits") options.global_attention_splits = number(value());
            else if (a == "--prefill-chunk") { options.prefill_chunk = number(value()); prefill_chunk_given = true; }
            else if (a == "--prefill-passes") { options.prefill_passes = number(value()); prefill_passes_set = true; }
            else if (a == "--dump-dir") { options.dump_dir = value(); }
            else if (a == "--dump-prefix") { dump_prefix = value(); }
            else if (a == "--backend") {
                auto b = value();
                if (b == "reference") backend = g4::gpu::LinearBackend::reference;
                else if (b == "wave32") backend = g4::gpu::LinearBackend::wave32;
                else if (b == "packed4") backend = g4::gpu::LinearBackend::packed4;
                else throw std::invalid_argument("unsupported backend: " + b);
            } else if (a == "--max-output") output = number(value());
            else if (a == "--inspect") inspect = true;
            else if (a == "--greedy") { options.sampling.greedy = true; options.sampling.temperature = 0.f; }
            else if (a == "--temp" || a == "--temperature") {
                options.sampling.temperature = real_number(value());
                options.sampling.greedy = (options.sampling.temperature <= 0.f);
            } else if (a == "--top-k") { options.sampling.top_k = int(number(value())); }
            else if (a == "--top-p") { options.sampling.top_p = real_number(value()); }
            else if (a == "--min-p") { options.sampling.min_p = real_number(value()); }
            else if (a == "--repeat-penalty") { options.sampling.repeat_penalty = real_number(value()); }
            else if (a == "--presence-penalty") { options.sampling.presence_penalty = real_number(value()); }
            else if (a == "--frequency-penalty") { options.sampling.frequency_penalty = real_number(value()); }
            else if (a == "--repeat-last-n") { options.sampling.repeat_last_n = number(value()); }
            else if (a == "--seed") { options.sampling.seed = number64(value()); }
            else if (a == "--tokens") {
                auto s = value();
                for (char& c : s) if (c == ',') c = ' ';
                std::istringstream in(s);
                std::string v;
                while (in >> v) tokens.push_back(number(v));
            } else if (a == "--help" || a == "-h") {
                std::cout << "[--model PATH|NAME|auto] [--model-dir DIR] [--mmproj PATH|NAME|auto] [--mmproj-dir DIR] [--list-models]\n"
                          << "[--gpu auto|N] [--devices 0,1,...] [--list-gpus]\n"
                          << "[--mtp-model PATH|NAME|auto] [--lora PATH] [--lora-scale F] [--mtp-draft-tokens 1..15] [--mtp-min-prob F] [--no-mtp-graph] [--mtp-tree | --no-mtp-tree] [--fast | --no-fast] [--no-keqv-kv]\n"
                          << "[--image PATH ...] [--vision resident|dynamic] [--vision-max-tokens N (Gemma4: 70|140|280|560|1120 default 280; Qwen4: 16..4096 default 576)] [--vision-batch-tokens auto|N]\n"
                          << "[--cpu-threads N] [--auto-offload | --no-auto-offload] [--elastic-offload | --no-elastic-offload] [--offload-experts-per-layer 0..512] [--ple-cache-mib N] [--vram-budget-mib N] [--vram-reserve-mib N]\n"
                          << "[--inspect] [--tokens 2,123 | --text TEXT [--chat] [--system TEXT]] [--max-output 16]\n"
                          << "[--thinking | --no-thinking] [--thinking-budget N] [--tools-json PATH] [--stop STR]\n"
                          << "[--temp 0.3] [--top-k 64] [--top-p 0.95] [--min-p 0.05] [--repeat-penalty 1.0] [--presence-penalty 0.0] [--frequency-penalty 0.0] [--repeat-last-n 64] [--seed 42] [--greedy]\n"
                          << "[--context N --diagnostic NAME] [--sessions 1..4] [--dump-dir DIR | --dump-prefix PATH]\n"
                          << "[--kv-format f16|q8_0|q4_0|f32] [--kv-k-format FMT] [--kv-v-format FMT] [--kv-transform none|hadamard|bms|hadamard_bms] [--paged-kv] [--kv-pool-tokens N|auto] [--backend reference|wave32|packed4]\n"
                          << "[--prefill-backend sequential|rocblas|wmma|ggml] [--prefill-chunk N] [--prefill-passes 1..3]\n"
                          << "[--decode-graph] [--fast-attention] [--tiled-prefill-attention] [--local-attention-splits 2..128] [--global-attention-splits 2..128]\n";
                return 0;
            } else throw std::invalid_argument("unsupported feature or option: " + a);
        }
        if (list_gpus) {
            g4::format_gpu_list(std::cout, g4::discover_gpus());
            std::cout << std::flush;
            return 0;
        }
        g4::ModelRegistryConfig registry_cfg;
        registry_cfg.model_dir = model_dir;
        registry_cfg.mmproj_dir = mmproj_dir;
        registry_cfg.exe_dir = g4::detect_executable_dir(argc > 0 ? argv[0] : nullptr);
        g4::ModelRegistry registry(registry_cfg);
        if (list_models) {
            g4::print_discovered_inventory(std::cout, registry);
            return 0;
        }
        // Apply sysfs-first GPU selection BEFORE any HIP/ROCm runtime call so unsupported
        // APU iGPUs (e.g. gfx1035/gfx1036) are filtered out before HSA initialization.
        const g4::GpuSelectionResult gpu_sel = g4::apply_pre_hip_gpu_selection(gpu_opts);
        options.parallel.device_ids = gpu_sel.parallel_device_ids;
        std::cerr << g4::format_startup_gpu_summary(gpu_sel) << std::endl;
        if (gpu_sel.requires_multi_gpu()) {
            throw std::invalid_argument(g4::format_multi_gpu_unsupported_error(gpu_sel));
        }
        if (options.prefill_backend == g4::PrefillBackend::ggml && !prefill_chunk_given) options.prefill_chunk = 512;
        path = registry.resolve_model(path).string();
        if (!image_paths.empty() && mmproj_path.empty()) {
            throw std::invalid_argument("--image requires --mmproj PATH|NAME|auto");
        }
        if (vision_mode == g4::VisionMode::dynamic && mmproj_path.empty()) {
            throw std::invalid_argument("--vision dynamic requires --mmproj PATH|NAME|auto");
        }
        if (image_paths.size() > image_limits.max_images_per_request) {
            throw std::invalid_argument("too many --image inputs (max " +
                                        std::to_string(image_limits.max_images_per_request) + ")");
        }
        if (!image_paths.empty() && !tokens.empty()) {
            throw std::invalid_argument("--image cannot be combined with raw --tokens");
        }
        if (!image_paths.empty() && !text_given) {
            text_given = true;
        }
        if (!dump_prefix.empty()) {
            if (!options.dump_dir.empty()) throw std::invalid_argument("choose --dump-dir or --dump-prefix");
            if (!image_paths.empty())
                throw std::invalid_argument("--dump-prefix is text-only and does not support --image; use --dump-dir for multimodal diagnostics");
            if (options.prefill_backend != g4::PrefillBackend::sequential)
                throw std::invalid_argument("--dump-prefix uses per-token decode; requires --prefill-backend sequential");
            if (options.diagnostic_name.empty()) throw std::invalid_argument("--dump-prefix requires --diagnostic");
            if (options.sessions != 1) throw std::invalid_argument("reference dump requires one session");
        }
        const std::string kv_k_fmt = g4::kv_format_name(options.effective_kv_k_format());
        const std::string kv_v_fmt = g4::kv_format_name(options.effective_kv_v_format());
        const std::string kv_format = (kv_k_fmt == kv_v_fmt) ? kv_k_fmt : (kv_k_fmt + "/" + kv_v_fmt);
        std::unique_ptr<g4::VisionEncoder> vision;
        std::optional<g4::VisionInspection> vision_plan;
        std::cerr << "[startup] opening GGUF " << path << "..." << std::endl;
        auto reader = std::make_unique<g4::GgufReader>(path);
        const bool is_qwen4 = g4::is_qwen4_35b(*reader);
        if (is_qwen4 && !prefill_passes_set) {
            options.prefill_passes = 1;
        }
        if (fast_mode && !prefill_passes_set && !is_qwen4) {
            set_env_if_unset("G4_ULTRA_FAST", "1");
        }
        if (!options.lora_path.empty() && !is_qwen4)
            throw std::invalid_argument("--lora is only supported on Qwen4-35B-A3B");
        const uint32_t target_hidden_dim = read_model_embedding_length(*reader);
        if (!vision_max_tokens_set) {
            vision_max_tokens = is_qwen4 ? 576u : 280u;
        }
        if (vision_max_tokens_set || !mmproj_path.empty()) {
            if (is_qwen4) {
                if (!g4::is_valid_qwen4_vision_max_tokens(vision_max_tokens)) {
                    throw std::invalid_argument("--vision-max-tokens must be in 16..4096 for Qwen4");
                }
            } else if (!g4::is_valid_vision_max_tokens(vision_max_tokens)) {
                throw std::invalid_argument("--vision-max-tokens must be one of 70, 140, 280, 560, 1120");
            }
        }
        if (auto resolved_mmproj = registry.resolve_mmproj(mmproj_path, target_hidden_dim)) {
            mmproj_path = resolved_mmproj->string();
        }
        if (!mmproj_path.empty()) {
            options.vision_max_tokens = vision_max_tokens;
            if (is_qwen4 && !prefill_backend_given && dump_prefix.empty()) {
                options.prefill_backend = g4::PrefillBackend::wmma;
                if (!prefill_chunk_given) options.prefill_chunk = 512u;
            }
        }
        const std::string prefill_backend = options.prefill_backend == g4::PrefillBackend::ggml ? "ggml" :
                                            options.prefill_backend == g4::PrefillBackend::wmma ? "wmma" :
                                            options.prefill_backend == g4::PrefillBackend::rocblas ? "rocblas" : "sequential";
        g4::VisionOptions vision_options;
        vision_options.max_soft_tokens = vision_max_tokens;
        vision_options.mode = vision_mode;
        std::unique_ptr<g4::GgufReader> mtp_reader;
        std::optional<g4::MtpInspection> mtp_plan;
        if (!mtp_model_path.empty()) {
            if (auto resolved_mtp = registry.resolve_mtp(mtp_model_path, target_hidden_dim)) {
                mtp_model_path = resolved_mtp->string();
            }
            mtp_reader = std::make_unique<g4::GgufReader>(mtp_model_path);
            mtp_plan = g4::inspect_mtp(*mtp_reader);
            if (target_hidden_dim != 0u && mtp_plan->backbone_hidden_dim != target_hidden_dim) {
                throw std::invalid_argument(
                    "MTP checkpoint backbone_hidden_dim (" + std::to_string(mtp_plan->backbone_hidden_dim) +
                    ") does not match target model embedding_length (" + std::to_string(target_hidden_dim) + ")");
            }
            if (fast_mode) {
                if (mtp_plan->backbone_hidden_dim == 5376u) {
                    set_env_if_unset("G4_31B_VERIFY_FAST", "1");
                    if (!mtp_tree_set) mtp_opts.use_tree = true;
                } else if (mtp_plan->backbone_hidden_dim == 2816u) {
                    set_env_if_unset("G4_26B_VERIFY_FAST", "1");
                }
            }
            if (!mtp_draft_tokens_set && mtp_plan->backbone_hidden_dim == 2816u) {
                mtp_opts.draft_tokens = 4u;
            }
        }
        const uint64_t mtp_reserve_bytes = mtp_plan
            ? g4::estimate_mtp_reserve_bytes(*mtp_plan, options)
            : 0;
        const auto device_free_bytes = [&] {
            if (options.parallel.device_ids.size() == 1u) {
                const auto serr = hipSetDevice(options.parallel.device_ids[0]);
                if (serr != hipSuccess) {
                    throw std::runtime_error(
                        "hipSetDevice(" + std::to_string(options.parallel.device_ids[0]) +
                        ") failed: " + hipGetErrorString(serr));
                }
            }
            size_t free_bytes = 0, total_bytes = 0;
            const auto err = hipMemGetInfo(&free_bytes, &total_bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("hipMemGetInfo failed: ") + hipGetErrorString(err));
            return static_cast<uint64_t>(free_bytes);
        };
        if (!mmproj_path.empty()) {
            if (!vision_batch_auto) {
                if (vision_batch_tokens < vision_max_tokens || vision_batch_tokens > 4096u)
                    throw std::invalid_argument("--vision-batch-tokens must be >= --vision-max-tokens and <= 4096");
                vision_options.max_batch_soft_tokens = vision_batch_tokens;
            } else {
                vision_options.max_batch_soft_tokens = vision_max_tokens;
                const uint32_t target_batch = std::max<uint32_t>(vision_max_tokens, 1120u);
                if (vision_mode == g4::VisionMode::resident && target_batch > vision_max_tokens && image_paths.size() > 1) {
                    g4::VisionOptions cand_vopts = vision_options;
                    cand_vopts.max_batch_soft_tokens = target_batch;
                    const auto vplan_cand = g4::inspect_vision(std::filesystem::path(mmproj_path), cand_vopts);
                    g4::ModelOptions probe_opts = options;
                    if (kv_pool_auto) probe_opts.kv_pool_tokens = g4::kKvPageTokens;
                    const auto llm_plan = g4::inspect_model(*reader, probe_opts);
                    uint64_t free_b = device_free_bytes();
                    if (options.vram_budget_bytes > 0) free_b = std::min(free_b, options.vram_budget_bytes);
                    if (free_b > llm_plan.total_bytes() + vplan_cand.total_bytes() + (512ull << 20)) {
                        vision_options.max_batch_soft_tokens = target_batch;
                    }
                }
            }
            vision_plan = g4::inspect_vision(std::filesystem::path(mmproj_path), vision_options);
        }
        if (vision_plan) {
            if (target_hidden_dim != 0u && target_hidden_dim != vision_plan->projection_dim) {
                throw std::invalid_argument(
                    "mmproj projection_dim (" + std::to_string(vision_plan->projection_dim) +
                    ") does not match model embedding_length (" + std::to_string(target_hidden_dim) + ")");
            }
        }
        const bool vision_dynamic = (vision_mode == g4::VisionMode::dynamic);
        const uint64_t vision_bytes = vision_plan ? vision_plan->total_bytes() : 0;
        const uint64_t vision_vram_bytes = (vision_plan && !vision_dynamic) ? vision_bytes : 0;
        const auto size_kv_pool = [&](bool estimate_vision_memory) {
            if (!kv_pool_auto) return;
            uint64_t free_bytes = device_free_bytes();
            if (options.vram_budget_bytes > 0) free_bytes = std::min(free_bytes, options.vram_budget_bytes);
            const uint64_t extra_bytes = (estimate_vision_memory ? vision_vram_bytes : 0) + mtp_reserve_bytes;
            const uint64_t avail_for_llm = free_bytes - std::min(free_bytes, extra_bytes);
            options.kv_pool_tokens = g4::recommend_paged_kv_pool_tokens(*reader, options, avail_for_llm);
        };
        const auto report_inspection = [&](bool estimated_vision_memory, const g4::ModelInspection* actual_plan = nullptr) {
            const auto computed_plan = actual_plan ? g4::ModelInspection{} : g4::inspect_model(*reader, options);
            const auto& plan = actual_plan ? *actual_plan : computed_plan;
            const uint64_t llm_required = plan.total_bytes();
            const uint64_t mtp_total = (actual_plan && plan.mtp_weight_bytes > 0)
                ? (plan.mtp_weight_bytes + plan.mtp_scratch_bytes)
                : mtp_reserve_bytes;
            const uint64_t extra_required = vision_vram_bytes + mtp_total;
            const uint64_t combined_required =
                (extra_required > std::numeric_limits<uint64_t>::max() - llm_required)
                    ? std::numeric_limits<uint64_t>::max()
                    : (llm_required + extra_required);
            std::cout << "{\"kind\":\"inspection\",\"architecture\":" << json_string(plan.architecture)
                      << ",\"size_label\":" << json_string(plan.size_label)
                      << ",\"hidden_dim\":" << plan.hidden_dim
                      << ",\"keqv_global_kv\":" << (plan.keqv_global_kv ? "true" : "false")
                      << ",\"weight_bytes\":" << plan.weight_bytes
                      << ",\"kv_bytes\":" << plan.kv_bytes << ",\"workspace_bytes\":" << plan.workspace_bytes
                      << ",\"second_lane_bytes\":" << plan.second_lane_bytes
                      << ",\"required_bytes\":" << combined_required
                      << ",\"offload_experts_per_layer\":" << plan.offload_experts_per_layer
                      << ",\"auto_offload_triggered\":" << (plan.auto_offload_triggered ? "true" : "false")
                      << ",\"offload_host_bytes\":" << plan.offload_host_bytes
                      << ",\"offload_dma_workspace_bytes\":" << plan.offload_dma_workspace_bytes
                      << ",\"cpu_isa\":" << json_string(plan.cpu_isa)
                      << ",\"cpu_threads\":" << plan.cpu_threads;
            if (mtp_plan || plan.mtp_weight_bytes > 0) {
                const uint64_t mw = plan.mtp_weight_bytes ? plan.mtp_weight_bytes : (mtp_plan ? mtp_plan->weight_bytes : 0);
                std::cout << ",\"mtp_weight_bytes\":" << mw
                          << ",\"mtp_scratch_bytes\":" << plan.mtp_scratch_bytes;
            }
            if (vision_plan) {
                std::cout << ",\"vision_mode\":" << json_string(vision_dynamic ? "dynamic" : "resident")
                          << ",\"vision_weight_bytes\":" << vision_plan->weight_bytes
                          << ",\"vision_scratch_bytes\":" << vision_plan->scratch_bytes
                          << ",\"vision_bytes\":" << vision_vram_bytes
                          << ",\"vision_max_tokens\":" << vision_max_tokens
                          << ",\"vision_batch_tokens\":" << vision_plan->max_batch_soft_tokens;
                if (vision_dynamic) {
                    std::cout << ",\"vision_host_bytes\":" << vision_plan->weight_bytes
                              << ",\"vision_dynamic_arena_bytes\":" << vision_plan->dynamic_arena_bytes();
                }
            }
            if (estimated_vision_memory) std::cout << ",\"kv_pool_auto_estimated\":true";
            if (plan.architecture == "qwen4exp" || options.ple_cache_mib > 0) {
                std::cout << ",\"ple_cache_mib\":" << options.ple_cache_mib;
            }
            std::cout << ",\"context\":" << options.context
                      << ",\"sessions\":" << options.sessions << ",\"kv_format\":" << json_string(kv_format)
                      << ",\"kv_k_format\":" << json_string(kv_k_fmt) << ",\"kv_v_format\":" << json_string(kv_v_fmt)
                      << ",\"kv_transform\":" << json_string(g4::kv_transform_name(options.kv_transform))
                      << ",\"paged_kv\":" << (options.effective_paged_kv() ? "true" : "false")
                      << ",\"global_kv_pages\":" << plan.global_kv_pages
                      << ",\"diagnostic\":" << json_string(options.diagnostic_name) << "}\n";
        };
        if (inspect) {
            const bool estimated_vision_memory = kv_pool_auto && vision_plan.has_value() && !vision_dynamic;
            size_kv_pool(estimated_vision_memory);
            report_inspection(estimated_vision_memory);
            return 0;
        }
        if (chat && !text_given) throw std::invalid_argument("--chat requires --text");
        if (text_given && !tokens.empty()) throw std::invalid_argument("choose --tokens or --text");
        if (vision_plan) {
            if (!kv_pool_auto && (!options.auto_offload || options.offload_experts_per_layer > 0)) {
                auto combined = g4::inspect_model(*reader, options);
                combined.workspace_bytes += vision_vram_bytes + mtp_reserve_bytes;
                uint64_t avail = device_free_bytes();
                if (options.vram_budget_bytes > 0) avail = std::min(avail, options.vram_budget_bytes);
                g4::require_memory(combined, avail);
            }
            if (options.parallel.device_ids.size() == 1u) {
                const auto serr = hipSetDevice(options.parallel.device_ids[0]);
                if (serr != hipSuccess) {
                    throw std::runtime_error(
                        "hipSetDevice(" + std::to_string(options.parallel.device_ids[0]) +
                        ") failed: " + hipGetErrorString(serr));
                }
            }
            vision = std::make_unique<g4::VisionEncoder>(std::filesystem::path(mmproj_path), vision_options);
            if (vision->is_dynamic()) {
                options.vision_dynamic_borrow_bytes = vision->dynamic_arena_bytes();
            } else if (options.vram_budget_bytes > 0) {
                options.vram_budget_bytes = (options.vram_budget_bytes > vision_bytes)
                    ? (options.vram_budget_bytes - vision_bytes) : 1ull;
            }
        }
        struct PendingCliImage {
            g4::ChatImageSpan span{};
            std::vector<uint8_t> encoded_bytes;
        };
        std::unique_ptr<g4::Tokenizer> tokenizer;
        std::vector<PendingCliImage> pending_images;
        std::vector<std::vector<float>> vision_embeddings_storage;
        std::vector<g4::ImageEmbeddingSpan> vision_embedding_spans;
        if (text_given) {
            tokenizer = std::make_unique<g4::Tokenizer>(*reader);
            std::vector<g4::TokenId> encoded;
            if (!tools_json_path.empty()) {
                parsed_tools = g4::parse_openai_tools(g4::parse_json(read_text_file(tools_json_path)));
            }
            if (!image_paths.empty()) {
                std::vector<g4::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text, "", {}, "", ""});
                g4::ChatMessage user_msg;
                user_msg.role = "user";
                user_msg.content = text;
                const bool qwen_vision = (vision->config().arch == g4::VisionArch::qwen3vl_merger);
                for (const auto& img_path : image_paths) {
                    auto bytes = g4::load_image_file_bytes(img_path, image_limits);
                    g4::ChatImagePart part;
                    part.info = g4::probe_image_bytes(bytes, image_limits);
                    part.geometry = qwen_vision
                        ? g4::compute_qwen4_image_geometry(
                            part.info.width, part.info.height, vision_max_tokens,
                            vision->config().patch_size, vision->config().pooling_kernel_size)
                        : g4::compute_gemma4_image_geometry(
                            part.info.width, part.info.height, vision_max_tokens,
                            vision->config().patch_size, vision->config().pooling_kernel_size);
                    part.encoded_bytes = std::move(bytes);
                    user_msg.images.push_back(std::move(part));
                }
                msgs.push_back(std::move(user_msg));
                g4::ChatTemplateOptions copts;
                copts.enable_thinking = enable_thinking;
                copts.tools = parsed_tools;
                auto mm_enc = g4::encode_chat_multimodal(*tokenizer, msgs, copts);
                started_in_thinking = g4::chat_starts_in_thinking(*tokenizer, copts);
                encoded = std::move(mm_enc.tokens);
                pending_images.reserve(mm_enc.image_spans.size());
                for (const auto& sp : mm_enc.image_spans) {
                    PendingCliImage pi;
                    pi.span = sp;
                    pi.encoded_bytes = std::move(msgs[sp.message_index].images[sp.image_index].encoded_bytes);
                    pending_images.push_back(std::move(pi));
                }
            } else if (chat) {
                if (!enable_thinking && system_text.empty() && tools_json_path.empty()) {
                    encoded = tokenizer->encode_chat_user(text);
                    started_in_thinking = false;
                } else {
                    std::vector<g4::ChatMessage> msgs;
                    if (!system_text.empty()) msgs.push_back({"system", system_text, "", {}, "", ""});
                    msgs.push_back({"user", text, "", {}, "", ""});
                    g4::ChatTemplateOptions copts;
                    copts.enable_thinking = enable_thinking;
                    copts.tools = parsed_tools;
                    encoded = g4::encode_chat(*tokenizer, msgs, copts);
                    started_in_thinking = g4::chat_starts_in_thinking(*tokenizer, copts);
                }
            } else {
                encoded = tokenizer->encode(text);
            }
            for (auto id : encoded) {
                if (id < 0) throw std::runtime_error("negative tokenizer ID");
                tokens.push_back(uint32_t(id));
            }
        }
        const std::size_t vocab_size = tokenizer ? tokenizer->vocab_size() : read_model_vocab_size(*reader);
        g4::validate_request(options.context, tokens, (!options.dump_dir.empty() || !dump_prefix.empty()) ? 0 : output, vocab_size);
        // Include vision initialization and image encoding in the measured device memory use.
        std::cerr << "[startup] sizing KV pool / loading model weights to GPU..." << std::endl;
        size_kv_pool(false);
        if (mtp_reserve_bytes > 0) {
            uint64_t avail = device_free_bytes();
            if (options.vram_budget_bytes > 0) avail = std::min(avail, options.vram_budget_bytes);
            options.vram_budget_bytes = (avail > mtp_reserve_bytes) ? (avail - mtp_reserve_bytes) : 1ull;
        }
        g4::gpu::set_linear_backend(backend);
        g4::Model model(*reader, options);
        // Release the GGUF file mapping immediately after Tokenizer and Model
        // construction so mapped pages do not remain pinned in host RAM.
        reader.reset();
        if (mtp_reader) {
            model.attach_mtp(*mtp_reader, mtp_opts);
            mtp_reader.reset();
        }
        const auto resolved_plan = model.inspection();
        report_inspection(false, &resolved_plan);
        if (vision && vision->inspection().projection_dim != model.hidden_dim()) {
            throw std::invalid_argument(
                "mmproj projection_dim (" + std::to_string(vision->inspection().projection_dim) +
                ") does not match model hidden_dim (" + std::to_string(model.hidden_dim()) + ")");
        }
        g4::PackedImageBatch packed_batch;
        bool device_encode_pending = false;
        struct AsyncEncodeGuard {
            hipStream_t stream = nullptr;
            bool* pending = nullptr;
            ~AsyncEncodeGuard() {
                if (pending && *pending) {
                    (void)hipStreamSynchronize(stream);
                    *pending = false;
                }
            }
        } async_encode_guard{model.execution_stream(), &device_encode_pending};
        if (!pending_images.empty()) {
            g4::ImagePreprocessOptions popts;
            popts.max_soft_tokens = vision_max_tokens;
            popts.patch_size = vision->config().patch_size;
            popts.pooling_kernel = vision->config().pooling_kernel_size;
            popts.mean = vision->config().image_mean;
            popts.std_dev = vision->config().image_std;
            popts.max_threads = cpu_threads;
            const hipStream_t exec_stream = model.execution_stream();
            const auto& vinsp = vision->inspection();
            const uint32_t pool_area = popts.pooling_kernel * popts.pooling_kernel;
            const uint32_t patch_dim = 3u * popts.patch_size * popts.patch_size;

            std::vector<std::pair<size_t, size_t>> batches;
            for (size_t start = 0; start < pending_images.size(); ) {
                uint64_t sum_patches = 0;
                uint64_t sum_soft = 0;
                size_t end = start;
                while (end < pending_images.size()) {
                    const uint32_t soft_i = pending_images[end].span.soft_token_count;
                    const uint64_t patches_i = uint64_t(soft_i) * pool_area;
                    if (end > start &&
                        (sum_patches + patches_i > vinsp.max_patches ||
                         sum_soft + soft_i > vinsp.max_batch_soft_tokens)) {
                        break;
                    }
                    sum_patches += patches_i;
                    sum_soft += soft_i;
                    ++end;
                }
                batches.emplace_back(start, end);
                start = end;
            }

            const bool dyn_vision = vision->is_dynamic();
            vision_embedding_spans.reserve(pending_images.size());
            if (dyn_vision) {
                vision_embeddings_storage.reserve(batches.size());
            } else if (batches.size() > 1) {
                vision_embeddings_storage.reserve(batches.size() - 1);
            }

            // Destruction order is critical: v_mount MUST unmount (syncing exec_stream)
            // BEFORE v_lease unmaps vision_va_ and restores borrowed MoE experts.
            g4::Model::ScopedVisionArena v_lease;
            g4::ScopedVisionMount v_mount;

            for (size_t bi = 0; bi < batches.size(); ++bi) {
                const size_t b_start = batches[bi].first;
                const size_t b_end = batches[bi].second;
                const size_t b_cnt = b_end - b_start;
                const bool is_last_batch = (bi + 1 == batches.size());

                std::vector<std::span<const uint8_t>> batch_encoded;
                batch_encoded.reserve(b_cnt);
                for (size_t i = b_start; i < b_end; ++i) {
                    batch_encoded.emplace_back(pending_images[i].encoded_bytes);
                }

                if (vision->config().arch == g4::VisionArch::qwen3vl_merger) {
                    g4::preprocess_qwen4_images_parallel(batch_encoded, popts, image_limits, packed_batch);
                } else {
                    g4::preprocess_gemma4_images_parallel(batch_encoded, popts, image_limits, packed_batch);
                }
                for (size_t i = b_start; i < b_end; ++i) {
                    std::vector<uint8_t>().swap(pending_images[i].encoded_bytes);
                }

                std::vector<g4::PatchInput> patch_inputs(b_cnt);
                for (size_t k = 0; k < b_cnt; ++k) {
                    const auto& pimg = pending_images[b_start + k];
                    const auto& geom = packed_batch.geometries[k];
                    if (geom.soft_token_count != pimg.span.soft_token_count) {
                        throw std::runtime_error("vision preprocess soft token count mismatch");
                    }
                    const uint32_t poff = packed_batch.patch_offsets[k];
                    patch_inputs[k].patches = packed_batch.patches.data() + size_t(poff) * patch_dim;
                    patch_inputs[k].pos_x = packed_batch.pos_x.data() + poff;
                    patch_inputs[k].pos_y = packed_batch.pos_y.data() + poff;
                    patch_inputs[k].grid_w = geom.grid_w;
                    patch_inputs[k].grid_h = geom.grid_h;
                    patch_inputs[k].patch_count = geom.patch_count;
                }

                if (dyn_vision && !v_lease.active()) {
                    v_lease = model.acquire_vision_arena(vision->dynamic_arena_bytes(), exec_stream);
                    v_mount = g4::ScopedVisionMount(*vision, v_lease.device_ptr(), v_lease.bytes(), exec_stream);
                }

                std::vector<uint32_t> soft_offs, soft_cnts;
                if (is_last_batch && !dyn_vision) {
                    const float* dev_base = vision->encode_images_device(
                        patch_inputs, exec_stream, soft_offs, soft_cnts);
                    device_encode_pending = true;
                    for (size_t k = 0; k < b_cnt; ++k) {
                        const auto& pimg = pending_images[b_start + k];
                        const auto& geom = packed_batch.geometries[k];
                        if (soft_cnts[k] != pimg.span.soft_token_count) {
                            throw std::runtime_error("vision encode soft token count mismatch");
                        }
                        g4::ImageEmbeddingSpan espan;
                        espan.token_offset = pimg.span.soft_token_offset;
                        espan.token_count = pimg.span.soft_token_count;
                        espan.embedding_dim = vinsp.projection_dim;
                        espan.host_embeddings = nullptr;
                        espan.device_embeddings = dev_base + size_t(soft_offs[k]) * vinsp.projection_dim;
                        espan.kind = pimg.span.kind;
                        espan.grid_t = 1u;
                        espan.grid_h = geom.grid_h / popts.pooling_kernel;
                        espan.grid_w = geom.grid_w / popts.pooling_kernel;
                        vision_embedding_spans.push_back(espan);
                    }
                } else {
                    vision_embeddings_storage.push_back(vision->encode_images_host(
                        patch_inputs, exec_stream, &soft_offs, &soft_cnts));
                    const float* host_base = vision_embeddings_storage.back().data();
                    for (size_t k = 0; k < b_cnt; ++k) {
                        const auto& pimg = pending_images[b_start + k];
                        const auto& geom = packed_batch.geometries[k];
                        if (soft_cnts[k] != pimg.span.soft_token_count) {
                            throw std::runtime_error("vision encode soft token count mismatch");
                        }
                        g4::ImageEmbeddingSpan espan;
                        espan.token_offset = pimg.span.soft_token_offset;
                        espan.token_count = pimg.span.soft_token_count;
                        espan.embedding_dim = vinsp.projection_dim;
                        espan.host_embeddings = host_base + size_t(soft_offs[k]) * vinsp.projection_dim;
                        espan.kind = pimg.span.kind;
                        espan.grid_t = 1u;
                        espan.grid_h = geom.grid_h / popts.pooling_kernel;
                        espan.grid_w = geom.grid_w / popts.pooling_kernel;
                        vision_embedding_spans.push_back(espan);
                    }
                }
            }
            v_mount.reset();
            v_lease.reset();
            std::vector<PendingCliImage>().swap(pending_images);
        }
        std::cout << "{\"kind\":\"backend_dispatch\",\"backend\":" << json_string(g4::gpu::linear_backend_name())
                  << ",\"kv_format\":" << json_string(kv_format)
                  << ",\"prefill_backend\":" << json_string(prefill_backend)
                  << ",\"prefill_chunk\":" << options.prefill_chunk
                  << ",\"prefill_passes\":" << options.prefill_passes
                  << ",\"decode_graph\":" << (options.decode_graph ? "true" : "false")
                  << ",\"fast_attention\":" << (options.fast_attention ? "true" : "false")
                  << ",\"tiled_prefill_attention\":" << (options.tiled_prefill_attention ? "true" : "false")
                  << ",\"local_attention_splits\":" << options.local_attention_splits
                  << ",\"global_attention_splits\":" << options.global_attention_splits
                  << ",\"parallel_ffn\":" << (options.parallel_ffn ? "true" : "false")
                  << ",\"fused_ffn_dag\":" << (options.fused_ffn_dag ? "true" : "false")
                  << ",\"repack_global_output\":" << (options.repack_global_output ? "true" : "false")
                  << ",\"keqv_global_kv\":" << (resolved_plan.keqv_global_kv ? "true" : "false")
                  << ",\"mtp_attached\":" << (model.has_mtp() ? "true" : "false")
                  << ",\"thinking\":" << (enable_thinking ? "true" : "false")
                  << ",\"thinking_budget\":" << thinking_budget
                  << ",\"diagnostic\":" << json_string(options.diagnostic_name) << "}\n";
        if (!options.dump_dir.empty()) {
            model.reset(0);
            const bool multimodal = !vision_embedding_spans.empty();
            const bool fp16_cache = options.effective_kv_k_format() == g4::KvFormat::f16 &&
                                    options.effective_kv_v_format() == g4::KvFormat::f16;
            if (multimodal) {
                model.prefill_multimodal(0, tokens, vision_embedding_spans);
                device_encode_pending = false;
                packed_batch.release();
                std::vector<std::vector<float>>().swap(vision_embeddings_storage);
            } else if (options.prefill_backend != g4::PrefillBackend::sequential) model.prefill(0, tokens);
            else for (auto token : tokens) model.step(0, token);
            std::cout << "{\"kind\":\"diagnostic_layer_dump\",\"steps\":" << tokens.size()
                      << ",\"format\":\"little_endian_f32\",\"cache_readback_format\":"
                      << (fp16_cache ? "\"little_endian_f16\"" : "null")
                      << ",\"logits\":\"after_softcap\",\"intermediate_logits_computed\":"
                      << (!multimodal && options.prefill_backend == g4::PrefillBackend::sequential ? "true" : "false")
                      << ",\"reference_gate\":\"NOT_RUN\"}\n";
            return 0;
        }
        if (!dump_prefix.empty()) {
            model.reset(0);
            for (size_t i = 0; i < tokens.size(); ++i) {
                auto logits = model.forward_logits(0, tokens[i]);
                auto hidden = model.final_hidden();
                auto write = [&](const std::string& suffix, const std::vector<float>& values) {
                    std::ofstream out(dump_prefix + ".step" + std::to_string(i) + suffix, std::ios::binary);
                    if (!out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * 4)))
                        throw std::runtime_error("failed reference dump write");
                };
                write(".logits.f32", logits);
                write(".hidden.f32", hidden);
            }
            std::cout << "{\"kind\":\"diagnostic_reference_dump\",\"steps\":" << tokens.size()
                      << ",\"logits_format\":\"raw_f32_native_endian_" << model.inspection().vocab_size
                      << "\",\"hidden_format\":\"post_output_norm_f32_"
                      << model.hidden_dim() << "\",\"reference_gate\":\"NOT_RUN\"}\n";
            return 0;
        }

        const bool use_custom_loop =
            !vision_embedding_spans.empty() ||
            (tokenizer && ((enable_thinking && thinking_budget > 0) || !stop_strings.empty()));
        std::vector<g4::GenerationResult> results;
        if (!use_custom_loop) {
            std::vector<g4::GenerationRequest> requests;
            for (uint32_t s = 0; s < options.sessions; ++s) requests.push_back({s, tokens, output});
            results = model.generate_batch(requests);
        } else {
            // Run each session to completion before advancing to the next.
            const g4::TokenId id_close_channel = tokenizer ? close_thinking_token(*tokenizer) : -1;
            results.resize(options.sessions);
            for (uint32_t s = 0; s < options.sessions; ++s) model.reset(s);
            if (device_encode_pending) {
                if (hipStreamSynchronize(model.execution_stream()) != hipSuccess)
                    throw std::runtime_error("vision encode stream synchronize failed");
                device_encode_pending = false;
                packed_batch.release();
            }
            for (uint32_t s = 0; s < options.sessions; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                uint32_t next_tok = !vision_embedding_spans.empty()
                    ? model.prefill_multimodal(s, tokens, vision_embedding_spans)
                    : model.prefill(s, tokens);
                auto t1 = std::chrono::steady_clock::now();
                results[s].prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
                if (output == 0) continue;
                std::unique_ptr<g4::ChatOutputParser> parser =
                    tokenizer ? std::make_unique<g4::ChatOutputParser>(*tokenizer, started_in_thinking, parsed_tools) : nullptr;
                bool budget_closed = false;
                auto d0 = std::chrono::steady_clock::now();
                auto process_token = [&](uint32_t tok, bool& hit_stop, bool& need_force_close) -> bool {
                    if (model.is_stop(tok)) { results[s].stopped_eos = true; return true; }
                    results[s].tokens.push_back(tok);
                    if (parser) parser->push(g4::TokenId(tok));
                    if (parser) {
                        for (const auto& st : stop_strings) {
                            if (!st.empty() && parser->full_content().find(st) != std::string::npos) {
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                    if (hit_stop || results[s].tokens.size() >= output) return true;
                    if (parser && enable_thinking && thinking_budget > 0 && !budget_closed &&
                        parser->in_thinking() && parser->thinking_tokens() >= thinking_budget) {
                        budget_closed = true;
                        need_force_close = true;
                    }
                    return false;
                };
                bool done = false;
                while (!done && results[s].tokens.size() < output) {
                    bool hit_stop = false;
                    bool need_force_close = false;
                    if (process_token(next_tok, hit_stop, need_force_close)) break;
                    if (need_force_close) {
                        // Commit the last generated token, then force-close the thinking channel.
                        if (model.position(s) + 2 >= options.context) break;
                        (void)(model.has_mtp() ? model.step_burst(s, next_tok, 1u)[0] : model.step(s, next_tok));
                        next_tok = model.has_mtp()
                            ? model.step_burst(s, uint32_t(id_close_channel), 1u)[0]
                            : model.step(s, uint32_t(id_close_channel));
                        results[s].tokens.push_back(uint32_t(id_close_channel));
                        parser->push(id_close_channel);
                        continue;
                    }
                    if (model.has_mtp()) {
                        const uint32_t pos0 = model.position(s);
                        if (pos0 >= options.context) break;
                        uint32_t max_rem = std::min<uint32_t>(
                            output - uint32_t(results[s].tokens.size()),
                            options.context - pos0);
                        if (parser && enable_thinking && thinking_budget > 0 && !budget_closed &&
                            parser->in_thinking()) {
                            const uint32_t think_rem = (thinking_budget > parser->thinking_tokens())
                                ? (thinking_budget - parser->thinking_tokens()) : 1u;
                            max_rem = std::min(max_rem, think_rem);
                        }
                        const auto burst = model.step_burst(s, next_tok, max_rem);
                        if (burst.empty()) break;
                        uint32_t consumed = 0;
                        bool force_close_mid = false;
                        for (size_t k = 0; k < burst.size(); ++k) {
                            consumed = uint32_t(k + 1);
                            if (k + 1 == burst.size()) {
                                next_tok = burst[k];
                                break;
                            }
                            bool hstop = false;
                            bool fc = false;
                            if (process_token(burst[k], hstop, fc)) {
                                done = true;
                                break;
                            }
                            if (fc) {
                                next_tok = burst[k];
                                force_close_mid = true;
                                break;
                            }
                        }
                        if (consumed < burst.size()) {
                            const uint32_t target_pos = pos0 + consumed;
                            if (model.position(s) > target_pos && model.can_truncate(s, target_pos)) {
                                model.truncate(s, target_pos);
                            }
                        }
                        if (force_close_mid) {
                            if (model.position(s) + 2 >= options.context) break;
                            (void)model.step_burst(s, next_tok, 1u);
                            next_tok = model.step_burst(s, uint32_t(id_close_channel), 1u)[0];
                            results[s].tokens.push_back(uint32_t(id_close_channel));
                            parser->push(id_close_channel);
                        }
                    } else {
                        next_tok = model.step(s, next_tok);
                    }
                }
                auto d1 = std::chrono::steady_clock::now();
                results[s].decode_seconds = std::chrono::duration<double>(d1 - d0).count();
            }
            std::vector<std::vector<float>>().swap(vision_embeddings_storage);
            packed_batch.release();
        }

        const char* execution = options.sessions == 1 ? "single_session"
            : use_custom_loop ? "sequential_sessions" : "batched_decode";
        for (uint32_t s = 0; s < options.sessions; ++s) {
            const auto& r = results[s];
            std::cout << "{\"kind\":\"prototype_generation\",\"session\":" << s
                      << ",\"execution\":" << json_string(execution)
                      << ",\"prefill\":" << json_string(prefill_backend == "ggml" ? "layerwise_ggml_mmq_chunked" :
                                                        prefill_backend == "wmma" ? "layerwise_hipblaslt_wmma_chunked" :
                                                        prefill_backend == "rocblas" ? "layerwise_rocblas_chunked" :
                                                        "chunked_sequential_last_head")
                      << ",\"draft_enabled\":" << (model.has_mtp() ? "true" : "false")
                      << ",\"tokenizer_reference\":\"NOT_RUN\",\"numerical_reference\":\"NOT_RUN\",\"capacity_target\":\"NOT_RUN\""
                      << ",\"prefill_seconds\":" << r.prefill_seconds
                      << ",\"decode_seconds\":" << r.decode_seconds
                      << ",\"decode_timed_steps\":" << (r.tokens.empty() ? 0 : r.tokens.size() - 1);
            if (model.has_mtp()) {
                const auto ms = model.mtp_stats();
                std::cout << ",\"mtp_attached\":true"
                          << ",\"mtp_draft_tokens\":" << ms.draft_tokens
                          << ",\"mtp_rounds\":" << ms.rounds
                          << ",\"mtp_drafted_tokens\":" << ms.drafted_tokens
                          << ",\"mtp_accepted_tokens\":" << ms.accepted_tokens
                          << ",\"mtp_emitted_tokens\":" << ms.emitted_tokens
                          << ",\"acceptance_rate\":" << ms.acceptance_rate
                          << ",\"avg_tokens_per_round\":" << ms.avg_tokens_per_round;
            }
            std::cout << ",\"tokens\":[";
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << r.tokens[i];
            }
            std::cout << "]";
            if (tokenizer) {
                std::vector<g4::TokenId> ids(r.tokens.begin(), r.tokens.end());
                std::cout << ",\"text\":" << json_string(tokenizer->decode(ids, g4::DecodePolicy::tool_calls));
                if (chat) {
                    g4::ChatOutputParser parser(*tokenizer, started_in_thinking, parsed_tools);
                    for (auto id : ids) parser.push(id);
                    parser.finish();
                    std::string content = parser.full_content();
                    for (const auto& st : stop_strings) {
                        if (!st.empty()) {
                            auto p = content.find(st);
                            if (p != std::string::npos) content.resize(p);
                        }
                    }
                    std::cout << ",\"reasoning_content\":" << json_string(parser.full_reasoning())
                              << ",\"content\":" << json_string(content);
                    if (!parser.tool_calls().empty()) {
                        g4::JsonValue::Array tca;
                        for (const auto& tc : parser.tool_calls()) {
                            g4::JsonValue::Object fn;
                            fn["name"] = tc.name;
                            fn["arguments"] = tc.arguments_json;
                            g4::JsonValue::Object item;
                            item["id"] = tc.id;
                            item["type"] = "function";
                            item["function"] = std::move(fn);
                            tca.push_back(std::move(item));
                        }
                        std::cout << ",\"tool_calls\":" << g4::dump_json(g4::JsonValue(std::move(tca)));
                    }
                }
            }
            std::cout << "}\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "g4_infer: " << e.what() << '\n';
        return 1;
    }
}
