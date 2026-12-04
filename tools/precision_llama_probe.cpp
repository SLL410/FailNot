#include "precision_probe.hpp"
#include "ggml-backend.h"
#include "llama.h"
#include <iostream>
#include <memory>
#include <string_view>

int main(int argc, char** argv) {
    using namespace precision;
    try {
        if (argc != 4) throw std::invalid_argument("usage: precision_llama_probe MODEL CORPUS STREAM");
        const auto prompts = read_corpus(argv[2]);
        llama_backend_init();
        struct BackendCleanup {
            ~BackendCleanup() { llama_backend_free(); }
        } backend;
        auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu || !llama_supports_gpu_offload() ||
            !std::string_view(ggml_backend_dev_name(gpu)).starts_with("ROCm") ||
            std::string_view(ggml_backend_dev_description(gpu)).find("RX 7900 XTX") == std::string_view::npos)
            throw std::runtime_error("expected RX 7900 XTX on the ROCm backend");
        ggml_backend_dev_t devices[] = {gpu, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 99;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.load_mtp = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) throw std::runtime_error("llama model loading failed");
        const auto layers = llama_model_n_layer(model.get());
        if ((layers != 30 && layers != 60) ||
            llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != vocab)
            throw std::runtime_error("expected a 30- or 60-layer model with 262144 tokens");

        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = context;
        cp.n_ubatch = context;
        cp.n_seq_max = 1;
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.offload_kqv = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) throw std::runtime_error("llama context creation failed");
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        if (!batch) throw std::runtime_error("llama batch creation failed");
        std::ofstream output(argv[3], std::ios::binary);
        if (!output) throw std::runtime_error("cannot open logit stream");
        for (const auto& ids : prompts) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_batch_ext_clear(batch.get());
            for (llama_pos i = 0; i < llama_pos(ids.size()); ++i) {
                const int32_t index = llama_batch_ext_add_token(batch.get(), 0, llama_token(ids[i]));
                if (index != i) throw std::runtime_error("failed to add token to llama batch");
                llama_batch_ext_set_pos(batch.get(), index, &i);
                llama_batch_ext_set_output_logits(batch.get(), index, true);
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
                throw std::runtime_error("llama_process failed");
            llama_synchronize(ctx.get());
            for (int32_t i = 0; i < int32_t(ids.size()); ++i) {
                const float* logits = llama_get_logits_ith(ctx.get(), i);
                if (!logits) throw std::runtime_error("missing llama logit row");
                write_logits(output, std::span(logits, vocab));
            }
        }
        output.close();
        if (!output) throw std::runtime_error("logit stream close failed");
    } catch (const std::exception& error) {
        std::cerr << "llama.cpp precision probe: " << error.what() << '\n';
        return 1;
    }
}
