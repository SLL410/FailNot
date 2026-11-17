#pragma once
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstddef>
#include <memory>

namespace g4::gpu {
// Explicit Model prefill adapters: native FP32 rocBLAS SGEMM and hipBLASLt.
// Q4_0: 32 values / 18 bytes, little-endian FP16 scale.
// Original adapter; installed rocBLAS 5.8.0.d8756483 (MIT), no vendored code.
// Header revision: d8756483d66d58e7eac956decdc3abbfeb4b05fd.
class Q4Blas {
public:
    static constexpr size_t tile_bytes = 48ull << 20;
    static constexpr size_t blas_bytes = 16ull << 20;
    static constexpr size_t workspace_bytes = tile_bytes + blas_bytes;
    explicit Q4Blas(size_t target_tile_rows = 256);
    ~Q4Blas() noexcept;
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
    // Exact FP16-representable checkpoint weights; FP32 input is decomposed
    // into high/low halves and accumulated through two native GEMMs.
    // Any non-exact weight or nonfinite input ORs an error into device_status.
    // Caller clears and checks device_status; it is a disjoint aligned uint32.
    // Same buffer/stream/device lifetime rules as enqueue; N<=512, K<=8192.
    // First use of a shape benchmarks native algorithms and synchronizes;
    // subsequent uses reuse the selected algorithm. Capture is unsupported.
    void enqueue_half(const void* w,const float* x,float* y,size_t N,size_t M,size_t K,
                      uint32_t* device_status,hipStream_t stream = nullptr);
private:
    struct LtState;
    std::unique_ptr<LtState> lt_;
    rocblas_handle handle_ = nullptr;
    void* scratch_ = nullptr;
    size_t target_rows_;
    hipStream_t stream_ = nullptr;
    bool bound_ = false;
    int device_ = -1;
};
}
