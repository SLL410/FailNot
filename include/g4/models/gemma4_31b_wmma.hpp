#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

// Dedicated Gemma 4 31B Fused Register-Dequant Q4_0 -> FP16 WMMA & High-BW GEMV API.
// Strictly isolated from 26B and cleanly split by GPU architecture (gfx11 vs gfx12)
// under src/models/gemma4_31b/arch/{gfx11,gfx12}/ for portable per-(model x GPU) builds.
namespace g4::gpu::m31b {

// Canonical Gemma 4 31B Dense QAT and 31B MTP dimensions.
constexpr int kLayers = 60;
constexpr int kHidden = 5376;
constexpr int kFfn = 21504;
constexpr int kQkvLocal = 16384;   // Q(8192) + K(4096) + V(4096)
constexpr int kQkvGlobal = 10240;  // Q(8192) + K(2048) (k_eq_v)
constexpr int kOutLocal = 8192;    // 32 heads * 256
constexpr int kOutGlobal = 16384;  // 32 heads * 512
constexpr int kVocab = 262144;
constexpr int kMtpHidden = 1024;
constexpr int kMtpFfn = 8192;

// Sticky device status flags (matches g4::gpu Q4 WMMA convention).
constexpr uint32_t kStatusInvalid = 1u;
constexpr uint32_t kStatusNonFinite = 2u;
constexpr uint32_t kStatusHalfOverflow = 4u;

// Precision mode for fused register-dequant Q4_0 -> FP16 WMMA kernels:
//   - two_pass : Lossless dual-half FP32 input split (hi + lo/256) with exact
//                scale-factored Q4_0 integer WMMA (matches skip0, FP32-grade ~1e-6).
//   - fast_fp16: Single-pass FP16 input (matches G4_ULTRA_FAST=1 skip_lo) for peak TFLOPS.
enum class WmmaPrecision31B : uint8_t {
    two_pass = 0,
    fast_fp16 = 1,
};

struct Prefill31BOptions {
    WmmaPrecision31B precision = WmmaPrecision31B::two_pass;
    uint32_t* status = nullptr; // optional device uint32_t sticky status bitmask
};

struct Verify31BOptions {
    WmmaPrecision31B precision = WmmaPrecision31B::two_pass;
    uint32_t* status = nullptr; // optional device uint32_t sticky status bitmask
};

// Descriptor for fused QKV (3-projection local layer) or QK (2-projection global k_eq_v layer).
// Set w_v = nullptr, y_v = nullptr, rows_v = 0 for 2-projection global layers.
struct QkvProj31B {
    const void* w_q = nullptr; // device Q4_0 [rows_q, K]
    const void* w_k = nullptr; // device Q4_0 [rows_k, K]
    const void* w_v = nullptr; // optional device Q4_0 [rows_v, K]
    float* y_q = nullptr;      // device FP32 [B, rows_q]
    float* y_k = nullptr;      // device FP32 [B, rows_k]
    float* y_v = nullptr;      // optional device FP32 [B, rows_v]
    int rows_q = 0;
    int rows_k = 0;
    int rows_v = 0;
};

// Runtime architecture detection helpers (cached per thread for active HIP device).
bool is_gfx11_device() noexcept;
bool is_gfx12_device() noexcept;

// ============================================================================
// 1. 31B Prefill Fused Register-Dequant Q4_0 -> FP16 WMMA (N = 16..1024+)
// ============================================================================

// Computes Y[N, M] = X[N, K] * W[M, K]^T directly from Q4_0 weights in registers,
// eliminating the dequant_q4 -> FP16 VRAM -> hipBLASLt round-trip.
// Requirements: M > 0, N >= 1, K > 0, K % 32 == 0. Best throughput when M, K % 32 == 0.
// Supports both two_pass (hi + lo/256) and fast_fp16 (1-pass) with zero external workspace.
void q4_prefill_gemm_31b(const void* w, const float* x, float* y,
                         int M, int N, int K,
                         const Prefill31BOptions& opts = {},
                         hipStream_t stream = nullptr);

// Fused Prefill Gate + Up + exact tanh-GeGLU in registers:
//   Y[n, m] = gelu_tanh((X[n] . W_gate[m])) * (X[n] . W_up[m])
// Eliminates intermediate [N, M] gate/up VRAM writes and reads.
// Requirements: M > 0, N >= 1, K > 0, K % 32 == 0.
void q4_prefill_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                                 const float* x, float* y,
                                 int M, int N, int K,
                                 const Prefill31BOptions& opts = {},
                                 hipStream_t stream = nullptr);

// ============================================================================
// 2. 31B MTP Verify Fused Register-Dequant Q4_0 -> FP16 WMMA (B = 2..8)
// ============================================================================

// Single-weight-read fused WMMA verify GEMM for B = 2..8 tokens.
// Automatically dispatches to high-BW q4_gemv_b1_31b for B == 1 and chunks if B > 8.
// Requirements: M > 0, K > 0, K % 32 == 0, B >= 1. HIP-Graph capture safe.
void q4_verify_gemm_31b(const void* w, const float* x, float* y,
                        int M, int K, int B,
                        const Verify31BOptions& opts = {},
                        hipStream_t stream = nullptr);

// Fused QKV (or QK for global k_eq_v) verify WMMA sharing input x across projections.
// Dispatches to q4_qkv_b1_31b for B == 1 and chunks if B > 8. HIP-Graph capture safe.
void q4_verify_qkv_31b(const QkvProj31B& qkv, const float* x,
                       int K, int B,
                       const Verify31BOptions& opts = {},
                       hipStream_t stream = nullptr);

// Fused Gate + Up + exact tanh-GeGLU verify WMMA in registers (zero [B, M] intermediate traffic).
// Dispatches to q4_gate_up_gelu_b1_31b for B == 1 and chunks if B > 8. HIP-Graph capture safe.
void q4_verify_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                                const float* x, float* y,
                                int M, int K, int B,
                                const Verify31BOptions& opts = {},
                                hipStream_t stream = nullptr);

// ============================================================================
// 3. High-BW Vectorized B = 1 GEMV, Fused QKV, Fused Gate+Up+GeGLU & LM Head
// ============================================================================

// 4-block unrolled uint4 high-BW B=1 Q4_0 GEMV: Y[M] = W[M, K] * X[K].
// Requirements: M > 0, K > 0, K % 32 == 0. HIP-Graph capture safe.
void q4_gemv_b1_31b(const void* w, const float* x, float* y,
                    int M, int K, hipStream_t stream = nullptr);

// High-BW B=1 fused QKV (or QK) GEMV sharing X[K] across projections.
void q4_qkv_b1_31b(const QkvProj31B& qkv, const float* x,
                   int K, hipStream_t stream = nullptr);

// High-BW B=1 fused Gate + Up + exact tanh-GeGLU GEMV in registers.
void q4_gate_up_gelu_b1_31b(const void* w_gate, const void* w_up,
                            const float* x, float* y,
                            int M, int K, hipStream_t stream = nullptr);

// Workspace bytes required for q4_lm_head_argmax_31b (partial block reductions).
size_t q4_lm_head_argmax_31b_workspace_bytes(int vocab);

// Fused Q4_0 LM Head + warp/block argmax + optional exact softmax max_prob (online log-sum-exp).
// Designed for MTP's 144 MiB [262144 x 1024] token_embd AND 31B's 756 MiB [262144 x 5376] LM head.
//   - w_embd         : device Q4_0 [vocab, K]
//   - x              : device FP32 [K]
//   - out_id         : device int32_t[1] (-1 if any non-finite logit encountered)
//   - out_max_logit  : optional device float[1] (post-softcap max logit, NaN if non-finite)
//   - out_max_prob   : optional device float[1] (exact softmax max probability via online LSE)
//   - workspace      : device workspace of >= q4_lm_head_argmax_31b_workspace_bytes(vocab) bytes
//   - softcap        : if > 0, applies softcap * tanhf(logit / softcap) before argmax & LSE
//   - nontemporal    : if true, uses non-temporal streaming loads for weights (avoids IC thrash)
//   - out_logits     : optional device float[vocab] to also materialize raw/softcapped logits
// HIP-Graph capture safe.
void q4_lm_head_argmax_31b(const void* w_embd, const float* x,
                           int vocab, int K,
                           int32_t* out_id,
                           float* out_max_logit,
                           float* out_max_prob,
                           void* workspace, size_t workspace_bytes,
                           float softcap = 0.0f,
                           bool nontemporal = true,
                           float* out_logits = nullptr,
                           hipStream_t stream = nullptr);

} // namespace g4::gpu::m31b
