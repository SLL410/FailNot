#include "precision_probe.hpp"
#include "g4/kernels.hpp"
#include "g4/model.hpp"
#include "g4/tokenizer.hpp"
#include <cmath>
#include <iostream>
#include <iterator>
#include <string_view>

namespace {
using namespace precision;

void tokenize(const char* model_path, int length, std::span<char*> files) {
    if (length < 2 || length > context || files.empty())
        throw std::invalid_argument("expected 2..1024 tokens and at least one fixture");
    g4::GgufReader reader(model_path);
    g4::Tokenizer tokenizer(reader);
    if (tokenizer.vocab_size() != vocab) throw std::runtime_error("wrong tokenizer vocabulary size");
    const auto bos = tokenizer.bos_id();
    for (const char* path : files) {
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error(std::string("cannot open fixture: ") + path);
        const std::string text{std::istreambuf_iterator<char>(file), {}};
        // Pin one BOS even if the checkpoint disables automatic insertion.
        const auto ids = tokenizer.encode(text, false);
        if (ids.size() < size_t(length - 1))
            throw std::runtime_error(std::string("fixture is too short: ") + path);
        std::cout << bos;
        for (int i = 0; i < length - 1; ++i) std::cout << ' ' << ids[i];
        std::cout << '\n';
    }
}

g4::KvFormat kv_format(std::string_view value) {
    if (value == "f16") return g4::KvFormat::f16;
    if (value == "q8_0") return g4::KvFormat::q8_0;
    if (value == "q4_0") return g4::KvFormat::q4_0;
    throw std::invalid_argument("unsupported KV format");
}

void run(const char* model_path, const char* tokens, const char* stream,
         std::string_view backend, g4::KvFormat key, g4::KvFormat value,
         const char* decode_prefix, bool decode_graph) {
    const auto prompts = read_corpus(tokens);
    const auto prefix = decode_prefix ? read_decode_prefix(decode_prefix, prompts) : 0;
    const bool sequential = backend == "sequential";
    if (!sequential && backend != "wmma") throw std::invalid_argument("unsupported prefill backend");
    hipDeviceProp_t gpu{};
    if (hipGetDeviceProperties(&gpu, 0) != hipSuccess ||
        std::string_view(gpu.name).find("RX 7900 XTX") == std::string_view::npos ||
        !std::string_view(gpu.gcnArchName).starts_with("gfx1100"))
        throw std::runtime_error("expected RX 7900 XTX (gfx1100) as HIP device 0");
    std::cerr << "FailNot device: " << gpu.name << " (" << gpu.gcnArchName << ")\n";

    g4::GgufReader reader(model_path);
    const auto layers = reader.get_uint("gemma4.block_count");
    if (layers != 30 && layers != 60)
        throw std::invalid_argument("expected a Gemma 4 26B-A4B or 31B checkpoint");
    g4::ModelOptions options;
    options.context = context;
    options.sessions = 1;
    options.diagnostic_name = "precision";
    options.auto_offload = false;
    options.kv_k_format = key;
    options.kv_v_format = value;
    options.prefill_backend = sequential ? g4::PrefillBackend::sequential : g4::PrefillBackend::wmma;
    options.prefill_chunk = sequential ? 128 : context;
    options.fast_attention = !sequential;
    options.tiled_prefill_attention = !sequential;
    options.decode_graph = decode_graph;
    g4::gpu::set_linear_backend(sequential ? g4::gpu::LinearBackend::reference : g4::gpu::LinearBackend::packed4);
    g4::Model model(reader, options);
    if (model.inspection().offload_experts_per_layer != 0 || model.has_mtp())
        throw std::runtime_error("precision probe requires all experts on GPU and MTP detached");

    std::ofstream output(stream, std::ios::binary);
    if (!output) throw std::runtime_error("cannot open logit stream");
    std::vector<float> capped(vocab);
    auto emit = [&](std::span<const float> row) {
        if (row.size() != vocab) throw std::runtime_error("wrong FailNot vocabulary size");
        for (size_t i = 0; i < row.size(); ++i) {
            if (!std::isfinite(row[i])) throw std::runtime_error("nonfinite FailNot logit");
            capped[i] = 30.f * std::tanh(row[i] / 30.f);
        }
        write_logits(output, capped);
    };
    for (const auto& ids : prompts) {
        model.reset(0);
        size_t expected_position = ids.size();
        if (prefix) {
            model.prefill(0, std::span(ids).first(prefix));
            if (model.position(0) != prefix) throw std::runtime_error("wrong FailNot prefix position");
            // The final corpus token serves as the target for the last decode row.
            for (uint32_t id : std::span(ids).subspan(prefix, ids.size() - prefix - 1))
                emit(model.forward_logits(0, id));
            --expected_position;
        } else if (sequential) {
            for (uint32_t id : ids) emit(model.forward_logits(0, id));
        } else {
            model.prefill_with_logits(0, ids, emit);
        }
        if (model.position(0) != expected_position) throw std::runtime_error("wrong FailNot position");
    }
    output.close();
    if (!output) throw std::runtime_error("logit stream close failed");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 5 && std::string_view(argv[1]) == "tokenize")
            tokenize(argv[2], std::stoi(argv[3]), std::span(argv + 4, size_t(argc - 4)));
        else if ((argc == 8 || argc == 10) && std::string_view(argv[1]) == "run") {
            const std::string_view schedule = argc == 10 ? argv[9] : "eager";
            if (schedule != "graph" && schedule != "eager")
                throw std::invalid_argument("expected graph or eager decode");
            run(argv[2], argv[3], argv[4], argv[5], kv_format(argv[6]), kv_format(argv[7]),
                argc == 10 ? argv[8] : nullptr, schedule == "graph");
        } else
            throw std::invalid_argument(
                "usage: g4_precision_probe tokenize MODEL LENGTH FIXTURE...\n"
                "       g4_precision_probe run MODEL CORPUS STREAM sequential|wmma KV_K KV_V [PREFIX graph|eager]");
    } catch (const std::exception& error) {
        std::cerr << "FailNot precision probe: " << error.what() << '\n';
        return 1;
    }
}
