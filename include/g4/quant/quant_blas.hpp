#pragma once

// Tier 1 reusable K/M-tiled hipBLASLt FP16->FP32 GEMM across all 21 GGML types.
// Modeled on Q4Blas31B (64 MiB arena: 48 MiB tile buffer + 16 MiB hipBLASLt workspace)
// with one-shot heuristic timing to avoid slow ROCm 10.2 rank-0 fallbacks.

#include "g4/quant/types.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <memory>

namespace g4::quant {

// Fast vectorized FP32 -> FP16 conversion (float4 -> half2x2) for shared FP16-X prefill GEMMs.
void convert_f32_to_f16_vec(const float* src,
                            __half* dst,
                            int n,
                            hipStream_t stream = nullptr);

class QuantBlas {
public:
    static constexpr size_t tile_bytes = 48ull << 20;
    static constexpr size_t blas_bytes = 16ull << 20;
    static constexpr size_t workspace_bytes = tile_bytes + blas_bytes; // 64 MiB total

    explicit QuantBlas(void* external_workspace = nullptr,
                       size_t external_workspace_bytes = 0,
                       void* shared_lt_handle = nullptr);
    ~QuantBlas() noexcept;

    QuantBlas(const QuantBlas&) = delete;
    QuantBlas& operator=(const QuantBlas&) = delete;
    QuantBlas(QuantBlas&&) = delete;
    QuantBlas& operator=(QuantBlas&&) = delete;

    void* lt_handle() const noexcept;

    // skip_lo = false (default): 2-pass FP32 activation split (X = X_hi + X_lo/256)
    // skip_lo = true:            1-pass fast FP16 WMMA mode
    void set_fast_mode(bool skip_lo) noexcept;
    bool skip_lo() const noexcept;

    // deterministic = true: skip live hipEventElapsedTime candidate races and always pick
    // the first valid hipBLASLt heuristic algorithm for 100% cross-process bit-exactness.
    // Defaults to env G4_QWEN4_BLAS_DETERMINISTIC (default false).
    void set_deterministic(bool deterministic) noexcept;
    bool deterministic() const noexcept;

    // Computes y[batch_tokens, M] = x[batch_tokens, K] @ w[M, K]^T (+ beta * y if beta != 0).
    // Supports all 21 GGML types via K/M-tiled dequant_tile_to_fp16 into the 48 MiB tile arena.
    void enqueue(const TensorRef& w,
                 const float* x,
                 float* y,
                 int batch_tokens,
                 hipStream_t stream = nullptr,
                 int expert_idx = 0,
                 float beta = 0.0f);

    // Pre-converted FP16-X prefill GEMM:
    //   y_f32[batch_tokens, M] = x_f16[batch_tokens, K] @ w[M, K]^T (+ beta * y_f32 if beta != 0).
    // Skips FP32->FP16 X conversion and X arena copy (full 48 MiB tile arena available for weights),
    // ideal when multiple GEMMs share the same FP16 input (HC, GDN_lin, QSA_lin, SharedExp).
    void gemm_f16_in(const TensorRef& w,
                     const __half* x_f16,
                     float* y_f32,
                     int batch_tokens,
                     hipStream_t stream = nullptr,
                     int expert_idx = 0,
                     float beta = 0.0f);

    // Pre-converted FP16-X -> FP16-Y prefill GEMM with FP32 internal accumulation (HIPBLAS_COMPUTE_32F):
    //   y_f16[batch_tokens, M] = x_f16[batch_tokens, K] @ w[M, K]^T (+ beta * y_f16 if beta != 0).
    void gemm_f16_in_f16_out(const TensorRef& w,
                             const __half* x_f16,
                             __half* y_f16,
                             int batch_tokens,
                             hipStream_t stream = nullptr,
                             int expert_idx = 0,
                             float beta = 0.0f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace g4::quant
