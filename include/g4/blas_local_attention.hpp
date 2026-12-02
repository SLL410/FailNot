#pragma once
#include "g4/kv_format.hpp"
#include "g4/prefill_kernels.hpp"
#include <rocblas/rocblas.h>
#include <memory>

namespace g4::gpu {
struct BlasLocalAttentionConfig {
    bool enabled = false;
    int max_queries = 512;
    size_t blas_workspace_bytes = 8ull << 20;
    bool native_pv = true;
    bool native_qk = true;
    bool online_softmax = false;
};

// Opt-in local prefill: Q/out[N,16,256], K/V[capacity,8,256], N=1..512.
// All prefix/chunk KV must already be resident. Unscaled QK, causal window 1024.
// Gathers only [max(0,start+1-1024),kv_end), once, including ring wrap.
// Exactly two FP32 strided batched GEMMs (8 groups, N*2 query rows), FP32
// softmax/probabilities/numerator, exact FP16 expansion, default math, no atomics.
// Finite inputs and finite FP32 dot products/numerators required. No fast math.
class BlasLocalAttention {
public:
    // Host-only sizing and validation; enabled may be false.
    static size_t workspace_bytes(const BlasLocalAttentionConfig& config = {});
    static void validate(const PrefillAttention& a, const BlasLocalAttentionConfig& config = {});
    // Borrow 256-byte-aligned device workspace and stream on gfx1100. Construct
    // outside capture with enabled=true. No allocation/synchronization in enqueue.
    // Buffers must be disjoint. No concurrent calls/capture/device changes.
    // Caller must synchronize stream before destruction/releasing any buffer,
    // including after a partially enqueued failure. No warmup/autotuning here.
    BlasLocalAttention(const BlasLocalAttentionConfig& config, void* workspace,
                       size_t bytes, hipStream_t stream = nullptr);
    ~BlasLocalAttention();
    BlasLocalAttention(const BlasLocalAttention&) = delete;
    BlasLocalAttention& operator=(const BlasLocalAttention&) = delete;
    void enqueue(const float* q, const __half* k, const __half* v, float* out, const PrefillAttention& a);
    void enqueue(const float* q, const float* k, const float* v, float* out, const PrefillAttention& a);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

namespace detail {
struct LocalLtState;
struct LocalLtDeleter { void operator()(LocalLtState*) const noexcept; };
using LocalLtPtr = std::unique_ptr<LocalLtState, LocalLtDeleter>;
LocalLtPtr create_local_lt(size_t blas_workspace_bytes, void* shared_lt_handle = nullptr);
bool local_lt_ready(const LocalLtState* lt) noexcept;
void warmup_local_lt(LocalLtState* lt, void* scratch, size_t scratch_bytes,
                     void* blas_ws, size_t blas_ws_bytes, hipStream_t stream);
bool local_wmma_layout_enabled();

struct BlasLocalAttentionLayout {
    size_t q, k, v, scores, acc, blas, total;
    explicit BlasLocalAttentionLayout(const BlasLocalAttentionConfig& config);
};
// Integration into BlasAttention::Impl can reuse its handle and borrowed stream.
// Reserve max(global scratch, local layout.blas) followed by one shared rocBLAS
// workspace. Set that workspace once on the handle; pass only the scratch prefix
// here (>= layout.blas). Existing handle must be on the current gfx1100 device,
// host pointer mode, default math, no atomics, and the supplied stream. Calls
// validate these modes/stream but do not mutate handle state or allocate memory.
// Same buffer lifetime/disjointness/capture rules as the standalone wrapper.
void blas_local_attention(rocblas_handle handle, const BlasLocalAttentionConfig& config,
    void* scratch, size_t bytes, hipStream_t stream, const float* q,
    const __half* k, const __half* v, float* out, const PrefillAttention& a,
    hipFunction_t native_pv = nullptr, hipFunction_t native_qk = nullptr,
    LocalLtState* lt = nullptr, void* lt_ws = nullptr, size_t lt_ws_bytes = 0);
void blas_local_attention(rocblas_handle handle, const BlasLocalAttentionConfig& config,
    void* scratch, size_t bytes, hipStream_t stream, const float* q,
    const float* k, const float* v, float* out, const PrefillAttention& a,
    hipFunction_t native_pv = nullptr, hipFunction_t native_qk = nullptr,
    LocalLtState* lt = nullptr, void* lt_ws = nullptr, size_t lt_ws_bytes = 0);
void blas_local_attention_quant(rocblas_handle handle, const BlasLocalAttentionConfig& config,
    void* scratch, size_t bytes, hipStream_t stream, const float* q,
    const void* k, const void* v, KvFormat k_fmt, KvFormat v_fmt, float* out,
    const PrefillAttention& a, LocalLtState* lt = nullptr, void* lt_ws = nullptr,
    size_t lt_ws_bytes = 0);
} // namespace detail
} // namespace g4::gpu
