#include "g4/chat.hpp"
#include "g4/image.hpp"
#include "g4/json.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include "g4/vision.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdlib>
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
} // namespace

int main(int argc, char** argv) {
    try {
        std::string path, mmproj_path, text, system_text, tools_json_path, dump_prefix;
        std::vector<std::string> image_paths;
        uint32_t vision_max_tokens = 280;
        g4::ImageLimits image_limits{};
        bool text_given = false, chat = false, kv_pool_auto = false;
        bool enable_thinking = false;
        uint32_t thinking_budget = 0; // 0 = unlimited when thinking is enabled.
        std::vector<std::string> stop_strings;
        g4::ModelOptions options;
        std::vector<uint32_t> tokens;
        uint32_t output = 16;
        bool inspect = false, prefill_chunk_given = false;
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
            if (a == "--model") path = value();
            else if (a == "--mmproj") mmproj_path = value();
            else if (a == "--image") { image_paths.push_back(value()); chat = true; }
            else if (a == "--vision-max-tokens") {
                vision_max_tokens = number(value());
                if (!g4::is_valid_vision_max_tokens(vision_max_tokens))
                    throw std::invalid_argument("--vision-max-tokens must be one of 70, 140, 280, 560, 1120");
            } else if (a == "--context") options.context = number(value());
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
            } else if (a == "--paged-kv") {
                options.paged_kv = true;
            } else if (a == "--kv-pool-tokens") {
                auto v = value();
                options.paged_kv = true;
                if (v == "auto") { kv_pool_auto = true; options.kv_pool_tokens = 0; }
                else { kv_pool_auto = false; options.kv_pool_tokens = number(v); }
            } else if (a == "--prefill-backend") {
                auto b = value();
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
            else if (a == "--prefill-passes") options.prefill_passes = number(value());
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
            } else if (a == "--help") {
                std::cout << "--model PATH [--mmproj PATH] [--image PATH ...] [--vision-max-tokens 70|140|280|560|1120]\n"
                          << "[--inspect] [--tokens 2,123 | --text TEXT [--chat] [--system TEXT]] [--max-output 16]\n"
                          << "[--thinking | --no-thinking] [--thinking-budget N] [--tools-json PATH] [--stop STR]\n"
                          << "[--temp 0.3] [--top-k 64] [--top-p 0.95] [--min-p 0.05] [--repeat-penalty 1.0] [--presence-penalty 0.0] [--frequency-penalty 0.0] [--repeat-last-n 64] [--seed 42] [--greedy]\n"
                          << "[--context N --diagnostic NAME] [--sessions 1..4] [--dump-dir DIR | --dump-prefix PATH]\n"
                          << "[--kv-format f16|q8_0|q4_0|f32] [--kv-k-format FMT] [--kv-v-format FMT] [--paged-kv] [--kv-pool-tokens N|auto] [--backend reference|wave32|packed4]\n"
                          << "[--prefill-backend sequential|rocblas|wmma|ggml] [--prefill-chunk N] [--prefill-passes 1..3]\n"
                          << "[--decode-graph] [--fast-attention] [--tiled-prefill-attention] [--local-attention-splits 2..128] [--global-attention-splits 2..128]\n";
                return 0;
            } else throw std::invalid_argument("unsupported feature or option: " + a);
        }
        if (options.prefill_backend == g4::PrefillBackend::ggml && !prefill_chunk_given) options.prefill_chunk = 512;
        if (path.empty()) throw std::invalid_argument("--model is required");
        if (!image_paths.empty() && mmproj_path.empty()) {
            throw std::invalid_argument("--image requires --mmproj PATH");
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
        if (!mmproj_path.empty()) {
            options.vision_max_tokens = vision_max_tokens;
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
        const std::string prefill_backend = options.prefill_backend == g4::PrefillBackend::ggml ? "ggml" :
                                            options.prefill_backend == g4::PrefillBackend::wmma ? "wmma" :
                                            options.prefill_backend == g4::PrefillBackend::rocblas ? "rocblas" : "sequential";
        std::unique_ptr<g4::VisionEncoder> vision;
        std::optional<g4::VisionInspection> vision_plan;
        g4::VisionOptions vision_options;
        vision_options.max_soft_tokens = vision_max_tokens;
        if (!mmproj_path.empty()) {
            vision_plan = g4::inspect_vision(std::filesystem::path(mmproj_path), vision_options);
        }
        auto reader = std::make_unique<g4::GgufReader>(path);
        if (vision_plan) {
            if (const auto emb_len = reader->get_uint("gemma4.embedding_length");
                emb_len && *emb_len != vision_plan->projection_dim) {
                throw std::invalid_argument(
                    "mmproj projection_dim (" + std::to_string(vision_plan->projection_dim) +
                    ") does not match model embedding_length (" + std::to_string(*emb_len) + ")");
            }
        }
        const uint64_t vision_bytes = vision_plan ? vision_plan->total_bytes() : 0;
        const auto device_free_bytes = [] {
            size_t free_bytes = 0, total_bytes = 0;
            const auto err = hipMemGetInfo(&free_bytes, &total_bytes);
            if (err != hipSuccess) throw std::runtime_error(std::string("hipMemGetInfo failed: ") + hipGetErrorString(err));
            return static_cast<uint64_t>(free_bytes);
        };
        const auto size_kv_pool = [&](bool estimate_vision_memory) {
            if (!kv_pool_auto) return;
            const uint64_t free_bytes = device_free_bytes();
            const uint64_t avail_for_llm = estimate_vision_memory
                ? free_bytes - std::min(free_bytes, vision_bytes) : free_bytes;
            options.kv_pool_tokens = g4::recommend_paged_kv_pool_tokens(*reader, options, avail_for_llm);
        };
        const auto report_inspection = [&](bool estimated_vision_memory) {
            const auto plan = g4::inspect_model(*reader, options);
            const uint64_t llm_required = plan.total_bytes();
            const uint64_t combined_required =
                (vision_bytes > std::numeric_limits<uint64_t>::max() - llm_required)
                    ? std::numeric_limits<uint64_t>::max()
                    : (llm_required + vision_bytes);
            std::cout << "{\"kind\":\"inspection\",\"weight_bytes\":" << plan.weight_bytes
                      << ",\"kv_bytes\":" << plan.kv_bytes << ",\"workspace_bytes\":" << plan.workspace_bytes
                      << ",\"second_lane_bytes\":" << plan.second_lane_bytes
                      << ",\"required_bytes\":" << combined_required;
            if (vision_plan) {
                std::cout << ",\"vision_weight_bytes\":" << vision_plan->weight_bytes
                          << ",\"vision_scratch_bytes\":" << vision_plan->scratch_bytes
                          << ",\"vision_bytes\":" << vision_bytes
                          << ",\"vision_max_tokens\":" << vision_max_tokens;
            }
            if (estimated_vision_memory) std::cout << ",\"kv_pool_auto_estimated\":true";
            std::cout << ",\"context\":" << options.context
                      << ",\"sessions\":" << options.sessions << ",\"kv_format\":" << json_string(kv_format)
                      << ",\"kv_k_format\":" << json_string(kv_k_fmt) << ",\"kv_v_format\":" << json_string(kv_v_fmt)
                      << ",\"paged_kv\":" << (options.effective_paged_kv() ? "true" : "false")
                      << ",\"global_kv_pages\":" << plan.global_kv_pages
                      << ",\"diagnostic\":" << json_string(options.diagnostic_name) << "}\n";
        };
        if (inspect) {
            const bool estimated_vision_memory = kv_pool_auto && vision_plan.has_value();
            size_kv_pool(estimated_vision_memory);
            report_inspection(estimated_vision_memory);
            return 0;
        }
        if (chat && !text_given) throw std::invalid_argument("--chat requires --text");
        if (text_given && !tokens.empty()) throw std::invalid_argument("choose --tokens or --text");
        if (vision_plan) {
            if (!kv_pool_auto) {
                auto combined = g4::inspect_model(*reader, options);
                combined.workspace_bytes += vision_bytes;
                g4::require_memory(combined, device_free_bytes());
            }
            vision = std::make_unique<g4::VisionEncoder>(std::filesystem::path(mmproj_path), vision_options);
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
            if (!image_paths.empty()) {
                std::vector<g4::ChatMessage> msgs;
                if (!system_text.empty()) msgs.push_back({"system", system_text, "", {}, "", ""});
                g4::ChatMessage user_msg;
                user_msg.role = "user";
                user_msg.content = text;
                for (const auto& img_path : image_paths) {
                    auto bytes = g4::load_image_file_bytes(img_path, image_limits);
                    g4::ChatImagePart part;
                    part.info = g4::probe_image_bytes(bytes, image_limits);
                    part.geometry = g4::compute_gemma4_image_geometry(
                        part.info.width, part.info.height, vision_max_tokens,
                        vision->config().patch_size, vision->config().pooling_kernel_size);
                    part.encoded_bytes = std::move(bytes);
                    user_msg.images.push_back(std::move(part));
                }
                msgs.push_back(std::move(user_msg));
                g4::ChatTemplateOptions copts;
                copts.enable_thinking = enable_thinking;
                if (!tools_json_path.empty()) {
                    copts.tools = g4::parse_openai_tools(g4::parse_json(read_text_file(tools_json_path)));
                }
                auto mm_enc = g4::encode_gemma4_chat_multimodal(*tokenizer, msgs, copts);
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
                } else {
                    std::vector<g4::ChatMessage> msgs;
                    if (!system_text.empty()) msgs.push_back({"system", system_text, "", {}, "", ""});
                    msgs.push_back({"user", text, "", {}, "", ""});
                    g4::ChatTemplateOptions copts;
                    copts.enable_thinking = enable_thinking;
                    if (!tools_json_path.empty()) {
                        copts.tools = g4::parse_openai_tools(g4::parse_json(read_text_file(tools_json_path)));
                    }
                    encoded = g4::encode_gemma4_chat(*tokenizer, msgs, copts);
                }
            } else {
                encoded = tokenizer->encode(text);
            }
            for (auto id : encoded) {
                if (id < 0) throw std::runtime_error("negative tokenizer ID");
                tokens.push_back(uint32_t(id));
            }
        }
        g4::validate_request(options.context, tokens, (!options.dump_dir.empty() || !dump_prefix.empty()) ? 0 : output);
        // Include vision initialization and image encoding in the measured device memory use.
        size_kv_pool(false);
        report_inspection(false);
        g4::gpu::set_linear_backend(backend);
        g4::Model model(*reader, options);
        // Release the GGUF file mapping immediately after Tokenizer and Model
        // construction so mapped pages do not remain pinned in host RAM.
        reader.reset();
        if (vision && vision->inspection().projection_dim != model.hidden_dim()) {
            throw std::invalid_argument(
                "mmproj projection_dim (" + std::to_string(vision->inspection().projection_dim) +
                ") does not match model hidden_dim (" + std::to_string(model.hidden_dim()) + ")");
        }
        std::array<g4::ImagePreprocessScratch, 2> prep_scratch;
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
            const hipStream_t exec_stream = model.execution_stream();

            auto preprocess_into = [&](size_t idx, g4::ImagePreprocessScratch& sc) {
                auto& pimg = pending_images[idx];
                g4::preprocess_gemma4_image(pimg.encoded_bytes, popts, image_limits, &sc);
                std::vector<uint8_t>().swap(pimg.encoded_bytes);
                if (sc.geometry.soft_token_count != pimg.span.soft_token_count) {
                    throw std::runtime_error("vision preprocess soft token count mismatch");
                }
            };

            vision_embedding_spans.reserve(pending_images.size());
            if (pending_images.size() == 1) {
                auto& sc = prep_scratch[0];
                preprocess_into(0, sc);
                const auto& pimg = pending_images[0];
                g4::PatchInput pin;
                pin.patches = sc.patches.data();
                pin.pos_x = sc.pos_x.data();
                pin.pos_y = sc.pos_y.data();
                pin.grid_w = sc.geometry.grid_w;
                pin.grid_h = sc.geometry.grid_h;
                pin.patch_count = sc.geometry.patch_count;
                uint32_t encoded_soft = 0;
                const float* dev_ptr = vision->encode_image_device(pin, exec_stream, encoded_soft);
                device_encode_pending = true;
                if (encoded_soft != pimg.span.soft_token_count) {
                    throw std::runtime_error("vision encode soft token count mismatch");
                }
                g4::ImageEmbeddingSpan espan;
                espan.token_offset = pimg.span.soft_token_offset;
                espan.token_count = pimg.span.soft_token_count;
                espan.embedding_dim = vision->inspection().projection_dim;
                espan.host_embeddings = nullptr;
                espan.device_embeddings = dev_ptr;
                vision_embedding_spans.push_back(espan);
            } else {
                vision_embeddings_storage.reserve(pending_images.size());
                preprocess_into(0, prep_scratch[0]);
                for (size_t i = 0; i < pending_images.size(); ++i) {
                    const auto& cur_sc = prep_scratch[i & 1u];
                    const auto& cur_pimg = pending_images[i];

                    std::exception_ptr next_err;
                    std::thread next_worker;
                    if (i + 1 < pending_images.size()) {
                        auto& next_sc = prep_scratch[(i + 1) & 1u];
                        next_worker = std::thread([&, next_i = i + 1]() {
                            try {
                                preprocess_into(next_i, next_sc);
                            } catch (...) {
                                next_err = std::current_exception();
                            }
                        });
                    }
                    struct ThreadJoiner {
                        std::thread& t;
                        ~ThreadJoiner() {
                            if (t.joinable()) t.join();
                        }
                    } joiner{next_worker};

                    g4::PatchInput pin;
                    pin.patches = cur_sc.patches.data();
                    pin.pos_x = cur_sc.pos_x.data();
                    pin.pos_y = cur_sc.pos_y.data();
                    pin.grid_w = cur_sc.geometry.grid_w;
                    pin.grid_h = cur_sc.geometry.grid_h;
                    pin.patch_count = cur_sc.geometry.patch_count;
                    vision_embeddings_storage.push_back(vision->encode_image_host(pin, exec_stream));

                    g4::ImageEmbeddingSpan espan;
                    espan.token_offset = cur_pimg.span.soft_token_offset;
                    espan.token_count = cur_pimg.span.soft_token_count;
                    espan.embedding_dim = vision->inspection().projection_dim;
                    espan.host_embeddings = vision_embeddings_storage.back().data();
                    vision_embedding_spans.push_back(espan);

                    if (next_worker.joinable()) next_worker.join();
                    if (next_err) std::rethrow_exception(next_err);
                }
                prep_scratch[0].release();
                prep_scratch[1].release();
            }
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
                prep_scratch[0].release();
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
                      << ",\"logits_format\":\"raw_f32_native_endian_262144\",\"hidden_format\":\"post_output_norm_f32_2816\",\"reference_gate\":\"NOT_RUN\"}\n";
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
            const g4::TokenId id_close_channel = tokenizer ? tokenizer->special_token("<channel|>") : -1;
            results.resize(options.sessions);
            for (uint32_t s = 0; s < options.sessions; ++s) model.reset(s);
            if (device_encode_pending) {
                if (hipStreamSynchronize(model.execution_stream()) != hipSuccess)
                    throw std::runtime_error("vision encode stream synchronize failed");
                device_encode_pending = false;
                prep_scratch[0].release();
            }
            for (uint32_t s = 0; s < options.sessions; ++s) {
                auto t0 = std::chrono::steady_clock::now();
                uint32_t next_tok = !vision_embedding_spans.empty()
                    ? model.prefill_multimodal(s, tokens, vision_embedding_spans)
                    : model.prefill(s, tokens);
                auto t1 = std::chrono::steady_clock::now();
                results[s].prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
                if (output == 0) continue;
                std::unique_ptr<g4::Gemma4OutputParser> parser =
                    tokenizer ? std::make_unique<g4::Gemma4OutputParser>(*tokenizer, false) : nullptr;
                bool budget_closed = false;
                auto d0 = std::chrono::steady_clock::now();
                while (results[s].tokens.size() < output) {
                    if (model.is_stop(next_tok)) { results[s].stopped_eos = true; break; }
                    results[s].tokens.push_back(next_tok);
                    if (parser) parser->push(g4::TokenId(next_tok));
                    bool hit_stop = false;
                    if (parser) {
                        for (const auto& st : stop_strings) {
                            if (!st.empty() && parser->full_content().find(st) != std::string::npos) {
                                hit_stop = true;
                                break;
                            }
                        }
                    }
                    if (hit_stop || results[s].tokens.size() >= output) break;
                    if (parser && enable_thinking && thinking_budget > 0 && !budget_closed &&
                        parser->in_thinking() && parser->thinking_tokens() >= thinking_budget) {
                        budget_closed = true;
                        // Commit the last generated token, then force-close the thinking channel.
                        if (model.position(s) + 2 >= options.context) break;
                        (void)model.step(s, next_tok);
                        next_tok = model.step(s, uint32_t(id_close_channel));
                        results[s].tokens.push_back(uint32_t(id_close_channel));
                        parser->push(id_close_channel);
                        continue;
                    }
                    next_tok = model.step(s, next_tok);
                }
                auto d1 = std::chrono::steady_clock::now();
                results[s].decode_seconds = std::chrono::duration<double>(d1 - d0).count();
            }
            std::vector<std::vector<float>>().swap(vision_embeddings_storage);
            prep_scratch[0].release();
            prep_scratch[1].release();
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
                      << ",\"draft_enabled\":false,\"tokenizer_reference\":\"NOT_RUN\",\"numerical_reference\":\"NOT_RUN\",\"capacity_target\":\"NOT_RUN\""
                      << ",\"prefill_seconds\":" << r.prefill_seconds
                      << ",\"decode_seconds\":" << r.decode_seconds
                      << ",\"decode_timed_steps\":" << (r.tokens.empty() ? 0 : r.tokens.size() - 1)
                      << ",\"tokens\":[";
            for (size_t i = 0; i < r.tokens.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << r.tokens[i];
            }
            std::cout << "]";
            if (tokenizer) {
                std::vector<g4::TokenId> ids(r.tokens.begin(), r.tokens.end());
                std::cout << ",\"text\":" << json_string(tokenizer->decode(ids, g4::DecodePolicy::tool_calls));
                if (chat) {
                    g4::Gemma4OutputParser parser(*tokenizer, false);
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
