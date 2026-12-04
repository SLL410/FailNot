#pragma once

// Tier 1 reusable K/M-tiled hipBLASLt FP16->FP32 GEMM across all 21 GGML types.
// Modeled on Q4Blas31B (64 MiB arena: 48 MiB tile buffer + 16 MiB hipBLASLt workspace)
// with one-shot heuristic timing to avoid slow ROCm 10.2 rank-0 fallbacks.

#include "g4/quant/types.hpp"
#include <hip/hip_runtime.h>
#include <cstddef>
#include <memory>

namespace g4::quant {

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

    // Computes y[batch_tokens, M] = x[batch_tokens, K] @ w[M, K]^T (+ beta * y if beta != 0).
    // Supports all 21 GGML types via K/M-tiled dequant_tile_to_fp16 into the 48 MiB tile arena.
    void enqueue(const TensorRef& w,
                 const float* x,
                 float* y,
                 int batch_tokens,
                 hipStream_t stream = nullptr,
                 int expert_idx = 0,
                 float beta = 0.0f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace g4::quant
