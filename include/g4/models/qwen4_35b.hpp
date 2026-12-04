#pragma once

#include "g4/gguf.hpp"
#include "g4/kv_format.hpp"
#include "g4/model.hpp"
#include "g4/model_engine.hpp"
#include <cstdint>
#include <memory>

namespace g4 {

// Fast architecture detector for Qwen4-35B-A3B MoE checkpoints
// (general.architecture == "qwen4exp").
inline bool is_qwen4_35b(const GgufReader& r) {
    return r.get_string("general.architecture") == "qwen4exp";
}

// Host-only GGUF validation and exact VRAM inspection for Qwen4-35B-A3B MoE.
// Excludes Shard 2 PLE N-gram table (per_layer_token_embd.weight) and optional
// L40 MTP drafting block from core VRAM weights; budgets compact QSA indexer
// (3.125 KiB/tok), full-attention KV (20 KiB/tok FP16), and O(1) recurrent GDN
// + Layer-1 PLE conv state (63.1 MiB/session).
ModelInspection inspect_qwen4_35b(const GgufReader& r, const ModelOptions& o = {});

// Computes the largest shared paged full-attention KV + QSA indexer pool
// (multiple of 64 tokens, capped at sessions*context) that fits within
// available_bytes including reserve_bytes.
uint32_t recommend_paged_kv_pool_tokens_qwen4(const GgufReader& r,
                                              const ModelOptions& o,
                                              uint64_t available_bytes);

// Constructs the dedicated Qwen4-35B-A3B MoE engine behind IModelEngine.
std::unique_ptr<IModelEngine> make_qwen4_35b_engine(const GgufReader& r,
                                                    ModelOptions o = {});

} // namespace g4
