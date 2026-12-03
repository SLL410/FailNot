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

// Fused Prefill QKV (3-projection local) or QK (2-projection global k_eq_v when w_v==nullptr).
// Shares input X in L2/LDS across projections and eliminates small-M K/V wave quantization.
// Requirements: N >= 1, K > 0, K % 32 == 0, rows_q > 0, rows_k > 0.
void q4_prefill_qkv_31b(const QkvProj31B& proj, const float* x,
                        int N, int K,
                        const Prefill31BOptions& opt = {},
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
// 2. 31B MTP Verify Fused Register-Dequant Q4_0 -> FP16 WMMA (B = 1..16+)
// ============================================================================

// Single-weight-read fused WMMA verify GEMM for B = 1..16 (single 16x16x16 WMMA tile;
// automatically dispatches to high-BW q4_gemv_b1_31b for B == 1, register-resident
// q4_gemv_bn_31b for small B when faster, and chunks by 16 if B > 16).
// Optional x_fp16 ([B, K] row-major _Float16): when non-null in fast_fp16 mode, reads
// pre-packed FP16 activations directly from L2/L0 without FP32->FP16 conversion.
// Requirements: M > 0, K > 0, K % 32 == 0, B >= 1. HIP-Graph capture safe.
void q4_verify_gemm_31b(const void* w, const float* x, float* y,
                        int M, int K, int B,
                        const Verify31BOptions& opts = {},
                        hipStream_t stream = nullptr,
                        const _Float16* x_fp16 = nullptr);

// Fused QKV (or QK for global k_eq_v) verify WMMA sharing input x across projections.
// Handles B <= 16 in one WMMA tile (chunks by 16 if B > 16). HIP-Graph capture safe.
void q4_verify_qkv_31b(const QkvProj31B& qkv, const float* x,
                       int K, int B,
                       const Verify31BOptions& opts = {},
                       hipStream_t stream = nullptr,
                       const _Float16* x_fp16 = nullptr);

// Fused Gate + Up + exact tanh-GeGLU verify WMMA in registers (zero [B, M] intermediate traffic).
// Handles B <= 16 in one WMMA tile (chunks by 16 if B > 16).
// Optional out_fp16 ([B, M] row-major _Float16): when non-null, also writes FP16 activations
// so the subsequent Down projection can consume x_fp16 directly with 0 extra launches.
// HIP-Graph capture safe.
void q4_verify_gate_up_gelu_31b(const void* w_gate, const void* w_up,
                                const float* x, float* y,
                                int M, int K, int B,
                                const Verify31BOptions& opts = {},
                                hipStream_t stream = nullptr,
                                const _Float16* x_fp16 = nullptr,
                                _Float16* out_fp16 = nullptr);

// ============================================================================
// 3. High-BW Vectorized B = 1..4 GEMV, Fused QKV, Fused Gate+Up+GeGLU & LM Head
// ============================================================================

// Register-resident SubWidth=16 0-LDS Q4_0 GEMV for small batches B = 2..4 (chunks if B > 4,
// dispatches to q4_gemv_b1_31b for B == 1). Exact FP32 FMA accumulation (~1e-7 accuracy).
// Requirements: M > 0, K > 0, K % 32 == 0, B >= 1. HIP-Graph capture safe.
void q4_gemv_bn_31b(const void* w, const float* x, float* y,
                    int M, int K, int B,
                    hipStream_t stream = nullptr,
                    const _Float16* x_fp16 = nullptr);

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

// Workspace bytes required for q4_verify_lm_head_argmax_31b.
size_t q4_verify_lm_head_ws_bytes_31b(int vocab, int B);

// Fused Batched Q4_0 LM Head + Softcap + Tie-Safe Greedy Argmax for B = 1..16 (chunks if B > 16).
// Streams w_embd with non-temporal loads when nontemporal=true (preserving Infinity Cache),
// applies exact softcap * tanhf(v / softcap) when softcap > 0, resolves ties to the lowest token id,
// and writes -1 for any batch row containing a non-finite logit. Zero [B, vocab] logit materialization.
// HIP-Graph capture safe (0 host syncs).
void q4_verify_lm_head_argmax_31b(const void* w_embd, const float* x,
                                  int vocab, int K, int B,
                                  int32_t* out_ids,
                                  void* ws, size_t ws_bytes,
                                  float softcap = 0.0f,
                                  bool nontemporal = true,
                                  hipStream_t stream = nullptr,
                                  WmmaPrecision31B precision = WmmaPrecision31B::two_pass,
                                  const _Float16* x_fp16 = nullptr);

// Workspace bytes required for q4_lm_head_top2_batch_31b.
size_t q4_lm_head_top2_batch_ws_bytes_31b(int vocab, int B);

// Fused Batched Q4_0 LM Head + Exact Top-2 Softmax Probabilities (online max + sum_exp over vocab).
// Writes B x 32-byte records matching Top2Prob31B layout:
//   { int32_t id0; float prob0; int32_t id1; float prob1; uint32_t bad; uint32_t pad[3]; }
// Sets bad=1 (and id0=id1=-1, prob0=prob1=NaN) if any logit in that batch row is NaN/Inf.
// Optimized single-weight-read streaming for B = 1..4 (chunks automatically for general B > 4).
// HIP-Graph capture safe (0 host syncs).
void q4_lm_head_top2_batch_31b(const void* w_embd, const float* x,
                               int vocab, int K, int B,
                               void* out_top2_prob31b,
                               void* ws, size_t ws_bytes,
                               bool nontemporal = true,
                               hipStream_t stream = nullptr);

} // namespace g4::gpu::m31b
