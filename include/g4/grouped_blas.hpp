#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#ifdef G4_GROUPED_BLAS_LT
#include <vector>
#endif

namespace g4::gpu {
enum Q4GroupedBlasStatus : uint32_t {
    q4_grouped_blas_ok = 0,
    q4_grouped_blas_invalid_id = 1,
    q4_grouped_blas_nonfinite = 2,
    q4_grouped_blas_half_overflow = 4,
    q4_grouped_blas_weight_reconstruction = 8
};

struct Q4GroupedBlasConfig {
    int max_tokens = 512;
    int experts = 128;
    int top_k = 8;
    int tile_tokens = 32; // 32 or 64; all assignments survive partial tiles.
    int max_rows = 2816;
    int max_cols = 2816;
    // Maximum E*M*K, rather than E*max_rows*max_cols, permits gate/up and
    // down to share the same expanded-weight buffer without over-reservation.
    size_t max_weight_values = 128ull * 1408 * 2816;
    size_t blas_workspace_bytes = 16ull << 20;
};

// Original native adapter to installed rocBLAS 5.8.0, revision
// d8756483d66d58e7eac956decdc3abbfeb4b05fd (MIT); no external model engine.
// Q4_0 stays checkpoint-exact: every dequantized value must round-trip through
// FP16. X is split into hi + lo/256, then two FP32-accumulating native GEMMs
// are submitted. This activation decomposition is approximate and requires
// numerical/model validation; compiling this candidate does not establish it.
class Q4GroupedBlas {
public:
    // Exact allocation admission, including device pointer arrays, padded
    // task inputs/outputs, expanded weights, routes, status, and BLAS workspace.
    static size_t workspace_bytes(const Q4GroupedBlasConfig& config = {});
    static int max_tasks(int tokens, int experts, int top_k, int tile_tokens);
    explicit Q4GroupedBlas(const Q4GroupedBlasConfig& config = {});
    ~Q4GroupedBlas() noexcept;
    Q4GroupedBlas(const Q4GroupedBlas&) = delete;
    Q4GroupedBlas& operator=(const Q4GroupedBlas&) = delete;
    Q4GroupedBlas(Q4GroupedBlas&&) = delete;
    Q4GroupedBlas& operator=(Q4GroupedBlas&&) = delete;

    // Status is sticky across route rebuilds and GEMMs. Clear explicitly before
    // a sequence and read after completion; any nonzero word invalidates output.
    uint32_t* status() const noexcept;
    size_t allocated_bytes() const noexcept;
#ifdef G4_GROUPED_BLAS_LT
    // Explicit experiment setup only: query support before enqueue, outside capture.
    // Both high-term beta=0 and low-term beta=1 must support the same index.
    std::vector<int> lt_algorithms(int rows, int cols, int tokens);
    void select_lt_algorithm(int rows, int cols, int tokens, int index);
#endif
    void clear_status(hipStream_t stream = nullptr);
    // GPU ids[tokens,top_k], including duplicate IDs. Histogram, prefix and
    // assignment grouping run on GPU, without reading counts back to the host.
    void build_routes(const int32_t* ids, int tokens, hipStream_t stream = nullptr);
    // w[experts,rows,cols]: GGUF Q4_0, 18 bytes/32 values, byte-unaligned
    // addresses supported. x is FP32 [tokens,cols], or [tokens,top_k,cols]
    // for routed_input. y is FP32 [tokens,top_k,rows] in original route order.
    // No routing probability or reduction is applied. Invalid IDs are flagged
    // and skipped; their output slots are unspecified. All experts and all
    // valid assignments are retained. cols is positive and divisible by 32.
    void enqueue(const void* w, const float* x, float* y, int rows, int cols,
                 bool routed_input, hipStream_t stream = nullptr);
    // Calls are serialized on the construction device and permanently bind to
    // the first stream. No stream capture, per-call allocation, host readback,
    // or host synchronization. Disjoint live device arrays are required.
    // Keep input/output buffers and this object alive until the stream finishes.
    // Submission errors can follow partial work; do not accept partial output.
private:
    struct Impl;
    Impl* impl_ = nullptr;
};

namespace detail {
// Shared launch ABI only; the owning workspace and routing contents are opaque.
struct GroupedBlasDeviceView {
    uint32_t* status;
    int32_t *counts, *cursors, *offsets, *task_offsets;
    int32_t *assignments, *task_expert, *task_first;
    void *weights, *hi, *lo;
    float* output;
    const void **a, **b_hi, **b_lo;
    void** c;
};
void grouped_blas_build(const int32_t*, GroupedBlasDeviceView, int, int, int,
                        int, int, hipStream_t);
void grouped_blas_prepare(const void*, const float*, GroupedBlasDeviceView,
                          int, int, int, int, int, int, bool, hipStream_t);
void grouped_blas_scatter(float*, GroupedBlasDeviceView, int, int, int, hipStream_t);
} // namespace detail
} // namespace g4::gpu
