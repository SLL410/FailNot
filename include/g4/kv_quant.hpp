#pragma once
#include "g4/kv_format.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace g4::gpu {

// Store `tokens` consecutive FP32 K and V rows into KV caches starting at `start_pos`.
// Supports independent K and V formats (f16, q8_0, q4_0, f32), ring wrap, and
// optional paged global KV (`page_table` maps logical page `pos >> 6` -> physical page).
void kv_store_prefill_quant(const float* k, const float* v,
                            void* cache_k, void* cache_v,
                            KvFormat k_fmt, KvFormat v_fmt,
                            int kv_heads, int head_dim,
                            uint32_t start_pos, int tokens,
                            uint32_t capacity, bool ring,
                            hipStream_t stream = nullptr,
                            const int32_t* page_table = nullptr);

// Store `batch` decode tokens into per-session KV caches at device_positions[row].
// HIP-Graph capture-safe (reads positions from device memory).
// `cache_k_byte_offsets[row]` and `cache_v_byte_offsets[row]` are byte offsets
// from `cache_k` / `cache_v` for each session row in [0, batch).
// When `page_table != nullptr` (global layers only), `cache_k`/`cache_v` are the
// shared physical page pool bases and `page_table[sessions[row] * page_table_stride + (pos >> 6)]`
// selects the 64-token physical page.
struct KvStoreDecodeParams {
    int batch = 1;
    int kv_heads = 0;
    int head_dim = 0;
    uint32_t capacity = 0;
    bool ring = false;
    KvFormat k_fmt = KvFormat::f16;
    KvFormat v_fmt = KvFormat::f16;
    int64_t cache_k_byte_offsets[4] = {0, 0, 0, 0};
    int64_t cache_v_byte_offsets[4] = {0, 0, 0, 0};
    const int32_t* page_table = nullptr;
    uint32_t page_table_stride = 0;
    uint32_t sessions[4] = {0, 1, 2, 3};
};

void kv_store_decode_quant(const float* k, const float* v,
                           void* cache_k, void* cache_v,
                           const uint32_t* device_positions,
                           const KvStoreDecodeParams& p,
                           hipStream_t stream = nullptr);

// Split-K wave32 GQA decode attention for arbitrary independent (K, V) formats
// in {f16, q8_0, q4_0, f32}. 100% HIP-Graph capture-safe; reuses the existing
// decode attention workspace (`batch * query_heads * splits * (head_dim + 2) * 4`).
struct DecodeAttnQuantParams {
    int batch = 1;
    int query_heads = 16;
    int kv_heads = 0;
    int head_dim = 0;
    uint32_t capacity = 0;
    uint32_t position_upper_bound = 0;
    uint32_t window = 0;
    bool ring = false;
    int splits = 32;
    KvFormat k_fmt = KvFormat::f16;
    KvFormat v_fmt = KvFormat::f16;
    int64_t cache_k_byte_offsets[4] = {0, 0, 0, 0};
    int64_t cache_v_byte_offsets[4] = {0, 0, 0, 0};
    const int32_t* page_table = nullptr;
    uint32_t page_table_stride = 0;
    uint32_t sessions[4] = {0, 1, 2, 3};
};

void decode_attention_quant(const float* q,
                            const void* cache_k, const void* cache_v,
                            const uint32_t* device_positions,
                            float* out,
                            void* workspace, size_t workspace_bytes,
                            const DecodeAttnQuantParams& p,
                            hipStream_t stream = nullptr);

} // namespace g4::gpu
