#pragma once
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstddef>
#include <memory>

namespace g4::gpu {
// Explicit Model prefill adapters: native FP32 rocBLAS SGEMM and hipBLASLt.
// Q4_0: 32 values / 18 bytes, little-endian FP16 scale.
// Original adapter; uses installed rocBLAS/hipBLASLt (MIT), no vendored code.
class Q4Blas {
public:
    static constexpr size_t tile_bytes = 48ull << 20;
    static constexpr size_t blas_bytes = 16ull << 20;
    static constexpr size_t workspace_bytes = tile_bytes + blas_bytes;
    // Device-side overhead for the auxiliary queue on the supported SDK/device.
    static constexpr size_t pair_queue_reserve_bytes = 2ull << 20;
    explicit Q4Blas(size_t target_tile_rows = 256,
                    void* external_workspace = nullptr,
                    size_t external_workspace_bytes = 0,
                    void* shared_lt_handle = nullptr,
                    bool skip_warmup = false);
    ~Q4Blas() noexcept;
    void* lt_handle() const noexcept;
    Q4Blas(const Q4Blas&) = delete;
    Q4Blas& operator=(const Q4Blas&) = delete;
    Q4Blas(Q4Blas&&) = delete;
    Q4Blas& operator=(Q4Blas&&) = delete;
    // Device buffers: w[M,K] packed, x[N,K] FP32, y[N,M] FP32, disjoint.
    // Positive dimensions; K multiple of 32. Byte-unaligned packed w supported.
    // Checked extents cannot establish allocation size: caller supplies full buffers.
    // First valid enqueue binds stream permanently. Serialize host calls; keep the
    // construction device current. No capture; no per-call allocation or host sync.
    // Caller must finish all queued work before destruction and buffer release.
    // Errors may follow partial submission: synchronize/reset before reusing y.
    void enqueue(const void* w, const float* x, float* y,
                 size_t N, size_t M, size_t K, hipStream_t stream = nullptr);
    // Checkpoint FP16-KV ordered Q4_0 FP32 schedule (any token count, any rows,
    // cols multiple of 32 including 8192). Bitwise identical to reference_fp16.
    void enqueue_ordered(const void* w, const float* x, float* y,
                         int tokens, int rows, int cols, hipStream_t stream,
                         uint32_t* device_status = nullptr);
    // Exact FP16-representable checkpoint weights; FP32 input is decomposed
    // into high/low halves with bounded-K FP32 accumulation on the high half
    // to prevent chained WMMA RTZ drift, plus the scaled low residual.
    // Supported dense shapes reuse full-width tiles in the same workspace.
    // Any non-exact weight or nonfinite input ORs an error into device_status.
    // Caller clears and checks device_status; it is a disjoint aligned uint32.
    // Same buffer/stream/device lifetime rules as enqueue; N<=512, K<=8192.
    // First use of an untuned shape benchmarks native algorithms and synchronizes;
    // subsequent uses reuse the selected algorithm. Capture is unsupported.
    void enqueue_half(const void* w,const float* x,float* y,size_t N,size_t M,size_t K,
                      uint32_t* device_status,hipStream_t stream = nullptr);
    // Two consecutive 512-token projections share one weight expansion.
    // Uses the already-selected plans. False queues no work. On success
    // x[1024,K] and y[1024,M] use the same layout and lifetime as enqueue_half.
    bool try_enqueue_half_1024(const void* w,const float* x,float* y,size_t M,size_t K,
                               uint32_t* device_status,hipStream_t stream = nullptr);
    // Generalized single-dequant batched half projection for N in [128, 1280]:
    // runs single-shot when inputs+weights fit in workspace, otherwise shares one
    // weight dequant across <=512-token sub-batches. False queues no work.
    bool try_enqueue_half_batch(const void* w,const float* x,float* y,size_t N,size_t M,size_t K,
                                uint32_t* device_status,hipStream_t stream = nullptr);
    // The two outputs occupy one device arena at y and y+output_stride.
    // Both are ready on stream when the queued group completes. A false
    // result queues no work. Shared input and matrices use enqueue_half's
    // layout. This entry point accepts 512 or 1024 tokens per group.
    bool try_enqueue_half_pair(const void* first,const void* second,const float* x,float* y,
                               size_t output_stride,size_t N,size_t M,size_t K,
                               uint32_t* device_status,hipStream_t stream = nullptr);
    // Opt-in fast WMMA configuration (default: K_SLICE=1408, skip_lo=false).
    // single_k raises default K slice cap to 8192 (respecting explicit G4_BLAS_K_SLICE);
    // skip_lo skips the 1/256 low-residual activation split and GEMM pass.
    void set_fast_mode(bool single_k, bool skip_lo);
private:
    void bind_half_stream(hipStream_t stream);
    void ensure_dense_algo(hipStream_t stream);
    void ensure_rocblas();
    struct LtState;
    std::unique_ptr<LtState> lt_;
    rocblas_handle handle_ = nullptr;
    void* scratch_ = nullptr;
    bool owns_scratch_ = true;
    bool skip_warmup_ = false;
    size_t target_rows_;
    hipStream_t stream_ = nullptr;
    bool bound_ = false;
    int device_ = -1;
};
}
