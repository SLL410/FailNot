#pragma once
#include "g4/kv_format.hpp"
#include "g4/models/gemma4_31b_kernels.hpp"
#include "g4/prefill_kernels.hpp"
#include <cstddef>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <memory>

namespace g4::gpu {

// ============================================================================
// 1. Q4Blas31B: K/M-Tiled hipBLASLt FP16 Prefill GEMM inside 64 MiB Arena
// ============================================================================
// Handles all Gemma 4 31B Dense shapes cleanly inside a 64 MiB scratch arena:
//   K = 5376, 8192, 16384, 21504; M = 2048, 4096, 5376, 8192, 16384, 21504, 262144;
//   N = any positive token count (chunked in <=512-token slices internally).
// Supports:
//   - Lossless 2-pass FP32 input split (skip_lo = false, default): X = X_hi + X_lo/256
//   - Fast 1-pass FP16 WMMA mode (skip_lo = true)
class Q4Blas31B {
public:
    static constexpr size_t tile_bytes = 48ull << 20;
    static constexpr size_t blas_bytes = 16ull << 20;
    static constexpr size_t workspace_bytes = tile_bytes + blas_bytes; // 64 MiB total

    explicit Q4Blas31B(void* external_workspace = nullptr,
                       size_t external_workspace_bytes = 0,
                       void* shared_lt_handle = nullptr,
                       bool skip_warmup = false);
    ~Q4Blas31B() noexcept;

    Q4Blas31B(const Q4Blas31B&) = delete;
    Q4Blas31B& operator=(const Q4Blas31B&) = delete;
    Q4Blas31B(Q4Blas31B&&) = delete;
    Q4Blas31B& operator=(Q4Blas31B&&) = delete;

    void* lt_handle() const noexcept;
    void set_fast_mode(bool skip_lo) noexcept;
    bool skip_lo() const noexcept;

    // Computes y[N, M] = x[N, K] @ w[M, K]^T (FP32 x/y, Q4_0 w[M, K]).
    // K must be a positive multiple of 32. All buffers are disjoint device pointers.
    // device_status (optional): sticky uint32_t error bitmask (bit 2: nonfinite, bit 4: half overflow, bit 8: inexact weight).
    void enqueue(const void* w, const float* x, float* y,
                 size_t N, size_t M, size_t K,
                 uint32_t* device_status = nullptr,
                 hipStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 2. Tiled Local SWA & Global k_eq_v Prefill Attention (hipBLASLt FP16->FP32)
// ============================================================================

struct PrefillAttn31BParams {
    int query_heads = kGemma4_31B_QueryHeads;     // 32
    int kv_heads = kGemma4_31B_LocalKvHeads;      // 16 (local) or 4 (global)
    int head_dim = kGemma4_31B_LocalHeadDim;      // 256 (local) or 512 (global)
    uint32_t start_position = 0;                  // absolute position of query 0
    int N = 0;                                    // query count (>= 1; chunks in <= max_queries)
    uint32_t kv_begin = 0;
    uint32_t kv_end = 0;                          // exclusive resident KV end (>= start_position + N)
    uint32_t capacity = 0;                        // ring capacity (local) or linear capacity (global)
    uint32_t window = kGemma4_31B_Window;         // 1024 (local SWA) or 0 (global full)
    bool ring = true;                             // true (local) or false (global)
    bool keqv = true;                             // global only: true = single-tensor S + on-the-fly w_K & 64-pair RoPE
    double rope_base = 1000000.0;                 // global k_eq_v RoPE base
    KvFormat k_fmt = KvFormat::f16;
    KvFormat v_fmt = KvFormat::f16;
    // Optional intra-image bidirectional spans (local SWA multimodal prefill).
    uint32_t bidir_span_count = 0;
    BidirSpan bidir_spans[kMaxBidirSpans]{};
    // Optional split history + staged K/V for local layers (ring-safe multimodal prefill).
    const void* stage_k = nullptr;
    const void* stage_v = nullptr;
    uint32_t stage_begin = 0;
    uint32_t stage_count = 0;
    // Optional paged global KV table (64 tokens/page; ring==false only).
    const int32_t* page_table = nullptr;
};

// Tiled Local SWA Prefill Attention (QH=32, KVH=16, D=256, G=2, W=1024).
// Supports FP16/F32/Q8_0/Q4_0 KV, ring wrap, staged K/V, and intra-image bidirectional spans.
// Uses online-softmax tiled hipBLASLt FP16->FP32 WMMA GEMMs (zero tile_out buffer via beta=1).
class BlasLocalAttn31B {
public:
    static size_t workspace_bytes(int max_queries = 512,
                                  int tile_tokens = 1024,
                                  size_t blas_ws_bytes = 8ull << 20);

    explicit BlasLocalAttn31B(int max_queries = 512,
                              int tile_tokens = 1024,
                              void* external_workspace = nullptr,
                              size_t external_workspace_bytes = 0,
                              void* shared_lt_handle = nullptr,
                              size_t blas_ws_bytes = 8ull << 20);
    ~BlasLocalAttn31B() noexcept;

    BlasLocalAttn31B(const BlasLocalAttn31B&) = delete;
    BlasLocalAttn31B& operator=(const BlasLocalAttn31B&) = delete;

    void enqueue(const float* q, const void* cache_k, const void* cache_v,
                 float* out, const PrefillAttn31BParams& p,
                 hipStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Tiled Global Full Prefill Attention (QH=32, KVH=4, D=512, G=8) with native k_eq_v!
// - When p.keqv == true: unpacks each tile of unit-RMS S (FP16/F32/Q8_0/Q4_0, linear or paged)
//   into temporary FP16 tiles K_tile = RoPE_prop(S * w_k_norm) and V_tile = S, then runs
//   online-softmax hipBLASLt FP16->FP32 WMMA GEMMs (beta=1 accumulation into acc).
// - When p.keqv == false: unpacks pre-rotated K from cache_s and V from cache_v_dual.
class BlasGlobalAttn31B {
public:
    static size_t workspace_bytes(int max_queries = 512,
                                  int tile_tokens = 1024,
                                  size_t blas_ws_bytes = 8ull << 20);

    explicit BlasGlobalAttn31B(int max_queries = 512,
                               int tile_tokens = 1024,
                               void* external_workspace = nullptr,
                               size_t external_workspace_bytes = 0,
                               void* shared_lt_handle = nullptr,
                               size_t blas_ws_bytes = 8ull << 20);
    ~BlasGlobalAttn31B() noexcept;

    BlasGlobalAttn31B(const BlasGlobalAttn31B&) = delete;
    BlasGlobalAttn31B& operator=(const BlasGlobalAttn31B&) = delete;

    void enqueue(const float* q, const void* cache_s,
                 const float* w_k_norm, const float* rope_freqs,
                 float* out, const PrefillAttn31BParams& p,
                 hipStream_t stream = nullptr,
                 const void* cache_v_dual = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Internal Prefill-Attention Helper Kernels (implemented in gemma4_31b_attn.hip,
// invoked by gemma4_31b_blas.cpp)
// ============================================================================
namespace detail31b {

// Strided K-slice FP32 -> FP16 activation conversion for K-tiled Q4Blas31B.
void split_fp32_to_half_strided_31b(const float* src, __half* dst_hi, __half* dst_lo,
                                    int n_rows, int k_tile, int k_total, int k_offset,
                                    uint32_t* status, hipStream_t stream);
void cast_fp32_to_half_strided_31b(const float* src, __half* dst,
                                   int n_rows, int k_tile, int k_total, int k_offset,
                                   uint32_t* status, hipStream_t stream);

// Pack Q[N, QH, D] FP32 -> Q_h[KVH, G*N, D] FP16 (row-major within each KVH batch).
void pack_prefill_q_half_31b(const float* q, __half* q_h,
                             int N, int kv_heads, int group_size, int head_dim,
                             hipStream_t stream);

// Unpack local K/V tile [t0, t0+T) from ring/linear + optional stage into K_h, V_h [KVH, T, D] FP16.
void unpack_prefill_local_kv_tile_31b(const void* cache_k, const void* cache_v,
                                      const void* stage_k, const void* stage_v,
                                      uint32_t stage_begin, uint32_t stage_count,
                                      __half* k_h, __half* v_h,
                                      uint32_t t0, int T, uint32_t capacity, bool ring,
                                      KvFormat k_fmt, KvFormat v_fmt,
                                      int kv_heads, int head_dim,
                                      hipStream_t stream);

// Unpack global S (or dual K/V) tile [t0, t0+T) (linear or paged) into K_h, V_h [KVH, T, D] FP16.
// When keqv==true: V_h = half(S), K_h = half(RoPE_prop(S * w_k_norm, pos_k, rope_base, rope_freqs)).
// When keqv==false: K_h = half(cache_s), V_h = half(cache_v_dual).
void unpack_prefill_global_kv_tile_31b(const void* cache_s, const void* cache_v_dual,
                                       const float* w_k_norm, const float* rope_freqs,
                                       const int32_t* page_table,
                                       __half* k_h, __half* v_h,
                                       uint32_t t0, int T,
                                       KvFormat k_fmt, KvFormat v_fmt,
                                       bool keqv, double rope_base,
                                       int kv_heads, int head_dim,
                                       hipStream_t stream);

// Online softmax update over scores_f32[KVH, G*N, T]:
// Applies causal (+ optional window + optional bidir spans) mask, updates running (m, l) in stats,
// writes probabilities P_h[KVH, G*N, T] FP16, and rescales acc_f32[KVH, G*N, D] in-place when !first_tile!
void prefill_online_softmax_rescale_31b(const float* scores_f32, __half* p_h,
                                        float* acc_f32, float* stats_ml,
                                        int N, int kv_heads, int group_size, int head_dim,
                                        uint32_t start_position, uint32_t t0, int T,
                                        uint32_t window,
                                        uint32_t bidir_span_count, const BidirSpan* bidir_spans_host,
                                        bool first_tile, hipStream_t stream);

// Final normalize & unpack acc_f32[KVH, G*N, D] / l -> out[N, QH, D] FP32.
void prefill_finalize_out_31b(const float* acc_f32, const float* stats_ml,
                              float* out, int N, int kv_heads, int group_size, int head_dim,
                              hipStream_t stream);

// Fused RDNA3 (gfx11) / RDNA4 (gfx12) FlashAttention-2 WMMA prefill fastpaths
// (dispatched transparently inside BlasLocalAttn31B / BlasGlobalAttn31B when
// bidir_span_count == 0 && k_fmt != f32). Returns true if handled via fused FA2.
bool fa2_prefill_local_31b(const float* q, const void* cache_k, const void* cache_v,
                           float* out, __half* q_h_scratch,
                           const PrefillAttn31BParams& p, hipStream_t stream);

bool fa2_prefill_global_31b(const float* q, const void* cache_s, const void* cache_v_dual,
                            const float* w_k_norm, const float* rope_freqs,
                            float* out, __half* q_eff_scratch,
                            const PrefillAttn31BParams& p, hipStream_t stream);

} // namespace detail31b
} // namespace g4::gpu
