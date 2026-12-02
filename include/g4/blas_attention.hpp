#pragma once
#include "g4/kv_format.hpp"
#include "g4/prefill_kernels.hpp"
#include <memory>

namespace g4::gpu {
struct BlasAttentionConfig {
    bool enabled = false; // Explicit opt-in; never selected by the model automatically.
    int max_queries = 512;
    bool include_local = false;
    int tile_tokens = 2048; // 256..8192, multiple of 256.
    size_t blas_workspace_bytes = 8ull << 20; // Positive, multiple of 256.
    // Opt-in 1-pass FlashAttention online-softmax for multi-tile global attention
    // (eliminates Pass-2 QK SGEMM; default false preserves 0-bit-exact 2-pass).
    bool online_softmax = false;
};

// Causal prefill, N=1..512. Global QH=16/KVH=2/D=512. Optional local
// QH=16/KVH=8/D=256 uses the native 1024-position sliding window.
// Q/out[N,16,512], K/V[capacity,2,512], prefix and chunk already resident.
// Global attention uses the entire prefix; local attention accepts ring storage.
// FP16 cache values are converted to FP32 before GEMM; softmax, accumulation
// and numerator remain FP32 with no atomics. Results need not be bitwise
// identical to scalar reduction order. Finite inputs and finite FP32 dot
// products/numerators are required.
class BlasAttention {
public:
    // Host-only sizing/validation: no HIP/rocBLAS calls; enabled may be false.
    static size_t workspace_bytes(const BlasAttentionConfig& config = {});
    static void validate(const PrefillAttention& a, const BlasAttentionConfig& config);

    // Borrow one 256-byte-aligned device workspace and one stream on gfx1100.
    // Construct outside capture on the execution device; enabled must be true.
    // Includes BLAS workspace in workspace_bytes(), but not library handle
    // bookkeeping/code objects. Full model configs (include_local, max_queries==512)
    // may eagerly warm up BLAS code objects on stream using workspace.
    BlasAttention(const BlasAttentionConfig& config, void* workspace, size_t bytes,
                  hipStream_t stream = nullptr, void* shared_lt_handle = nullptr,
                  bool skip_warmup = false);
    ~BlasAttention();
    BlasAttention(const BlasAttention&) = delete;
    BlasAttention& operator=(const BlasAttention&) = delete;

    // Enqueue only: no allocations or synchronization by this implementation.
    // No capture or concurrent host calls. Keep the construction device current.
    // All buffers (including workspace) must be disjoint; never alias K and V.
    // Keep stream, workspace, inputs and output alive through completion. The
    // caller MUST synchronize the borrowed stream before destroying this object
    // or releasing workspace, including after a partially enqueued failure.
    void enqueue(const float* q, const __half* k, const __half* v, float* out,
                 const PrefillAttention& a, const int32_t* page_table = nullptr);
    void enqueue(const float* q, const float* k, const float* v, float* out,
                 const PrefillAttention& a, const int32_t* page_table = nullptr);
    void enqueue_quant(const float* q, const void* k, const void* v,
                       KvFormat k_fmt, KvFormat v_fmt, float* out,
                       const PrefillAttention& a, const int32_t* page_table = nullptr);
    bool local_wmma_ready() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace detail {
// Internal layout shared by the host-only sizing code and HIP implementation.
struct BlasAttentionLayout {
    size_t q, acc, k, v, scores, stats, blas, total;
    bool compact_wmma = false;
    explicit BlasAttentionLayout(const BlasAttentionConfig& config);
};
} // namespace detail
} // namespace g4::gpu
