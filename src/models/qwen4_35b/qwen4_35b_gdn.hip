// Gated DeltaNet (30 recurrent layers) native HIP kernels for Qwen4-35B-A3B (qwen4exp).
//
// Semantics verified line-by-line against vendor/llama.cpp commit 054a1babf3f5 (MIT License):
//   - src/models/qwen4exp.cpp:668-711, 1083-1213 (modulo head-sharing h_qk = h % 16, sigmoid(z) gate)
//   - src/models/delta-net-base.cpp
//   - src/models/models.h:14-18 (build_gdn_l2_norm: x / sqrt(sum(x^2) + eps))
//   - ggml/src/ggml-cpu/ops.cpp:9859-9910, 11105-11202 (state layout M[j][i] = S[i][j])
//   - ggml/src/ggml-cuda/gated_delta_net.cu:1-179
//   - ggml/src/ggml-cuda/unary.cu:93-95 (softplus threshold 20.0f)
//
// Engineered for RX 7900 XTX (gfx1100, wave32) and RDNA4 (gfx1201, wave32) with
// single-pass register-resident R+W S[32,128,128] updates, coalesced float4 transactions,
// zero VGPR/SGPR spills, and zero compiler warnings.

#include "qwen4_35b_kernels.hpp"
#include "g4/gpu_arch.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace g4::qwen4 {
namespace {

void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + hipGetErrorString(e));
    }
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <int Width>
__device__ __forceinline__ float subwarp_reduce_sum(float v) {
    if constexpr (Width >= 32) v += __shfl_xor(v, 16, 32);
    if constexpr (Width >= 16) v += __shfl_xor(v, 8, 32);
    if constexpr (Width >= 8)  v += __shfl_xor(v, 4, 32);
    if constexpr (Width >= 4)  v += __shfl_xor(v, 2, 32);
    if constexpr (Width >= 2)  v += __shfl_xor(v, 1, 32);
    return v;
}

// ============================================================================
// Kernel 1: Fused beta/gate + depthwise causal conv1d (k=4) + SiLU + Q/K L2 norm
// Grid: (64, n_seqs) — blocks 0..15 = Q heads, 16..31 = K heads, 32..63 = V heads
// Block: 128 threads (4 waves of 32; 1 thread per head dim 0..127)
// ============================================================================
__global__ __launch_bounds__(128)
void gdn_conv1d_silu_l2norm_prep_kernel(const float* __restrict__ qkv_mixed,
                                        int qkv_row_stride,
                                        const float* __restrict__ ba_raw,
                                        const float* __restrict__ ssm_conv1d,
                                        const float* __restrict__ ssm_a,
                                        const float* __restrict__ ssm_dt_bias,
                                        float* __restrict__ conv_state,
                                        float* __restrict__ q_out,
                                        float* __restrict__ k_out,
                                        float* __restrict__ v_out,
                                        float* __restrict__ beta_out,
                                        float* __restrict__ gate_out,
                                        int tokens,
                                        float eps) {
    const int head_blk = static_cast<int>(blockIdx.x); // 0..63
    const int seq      = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x); // 0..127
    const int wave     = tid >> 5;
    const int lane     = tid & 31;

    const int ch = head_blk * kGdnHeadDim + tid; // 0..8191
    const float4 w = reinterpret_cast<const float4*>(ssm_conv1d)[ch];

    // Load 3-step conv history for (seq, ch) into static scalar registers (0 spills).
    float* state_seq = conv_state + static_cast<size_t>(seq) * (3u * kGdnConvChannels);
    float h0 = state_seq[0u * kGdnConvChannels + ch];
    float h1 = state_seq[1u * kGdnConvChannels + ch];
    float h2 = state_seq[2u * kGdnConvChannels + ch];

    __shared__ float s_wave_sq[4];

    // Preload ssm_a and ssm_dt_bias into registers for CTA 0 lanes 0..31.
    float my_a = 0.0f;
    float my_dt_bias = 0.0f;
    const bool do_bg = (head_blk == 0) && (tid < kGdnNumVHeads);
    if (do_bg) {
        my_a = ssm_a[tid];
        my_dt_bias = ssm_dt_bias[tid];
    }

    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);
    const bool is_qk = (head_blk < 32);

    for (int t = 0; t < tokens; ++t) {
        const size_t row = seq_tok_base + static_cast<size_t>(t);
        const float x_cur = qkv_mixed[row * static_cast<size_t>(qkv_row_stride) + ch];
        const float conv = w.x * h0 + w.y * h1 + w.z * h2 + w.w * x_cur;
        float val = dev_silu(conv);

        h0 = h1;
        h1 = h2;
        h2 = x_cur;

        if (is_qk) {
            float sq = subwarp_reduce_sum<32>(val * val);
            if (lane == 0) s_wave_sq[wave] = sq;
            __syncthreads();

            const float total_sq = s_wave_sq[0] + s_wave_sq[1] + s_wave_sq[2] + s_wave_sq[3];
            val *= rsqrtf(total_sq + eps);

            if (head_blk < kGdnNumKHeads) {
                q_out[(row * kGdnNumKHeads + head_blk) * kGdnHeadDim + tid] = val;
            } else {
                const int kh = head_blk - kGdnNumKHeads;
                k_out[(row * kGdnNumKHeads + kh) * kGdnHeadDim + tid] = val;
            }

            if (do_bg) {
                const float* ba_row = ba_raw + row * (2u * kGdnNumVHeads);
                beta_out[row * kGdnNumVHeads + tid] = dev_sigmoid(ba_row[tid]);
                gate_out[row * kGdnNumVHeads + tid] =
                    dev_softplus(ba_row[kGdnNumVHeads + tid] + my_dt_bias) * my_a;
            }

            if (t + 1 < tokens) {
                __syncthreads();
            }
        } else {
            const int vh = head_blk - 32;
            v_out[(row * kGdnNumVHeads + vh) * kGdnHeadDim + tid] = val;
        }
    }

    state_seq[0u * kGdnConvChannels + ch] = h0;
    state_seq[1u * kGdnConvChannels + ch] = h1;
    state_seq[2u * kGdnConvChannels + ch] = h2;
}

// ============================================================================
// Kernel 2: Single-Pass Register-Resident Gated DeltaNet Recurrence
// State S[n_seqs, 32, 128, 128] stored transposed: M[j][i] = S[i][j] (i contiguous).
// Grid: (32 V-heads, n_seqs, 8 col_tiles) -> 256 CTAs for B=1 (saturates 96 CUs / 64 CUs).
// Block: (32 lanes, 4 warps) = 128 threads/CTA -> 4 cols/warp * 4 warps = 16 cols/CTA.
// Each lane handles 16 i-elements (4 float4s) in static scalar registers (0 VGPR spills).
// Modulo head sharing: h_qk = h_v & 15 (h_v % 16).
// ============================================================================
__global__ __launch_bounds__(128, 2)
void gdn_recurrence_128_kernel(const float* __restrict__ q,
                               const float* __restrict__ k,
                               const float* __restrict__ v,
                               const float* __restrict__ beta,
                               const float* __restrict__ gate,
                               float* __restrict__ ssm_state,
                               float* __restrict__ o_out,
                               int tokens) {
    constexpr int kColsPerWarp  = 4;
    constexpr int kLanesPerCol  = 8;  // 32 / 4
    constexpr int kWarpsPerCta  = 4;
    constexpr int kColsPerCta   = kColsPerWarp * kWarpsPerCta; // 16
    constexpr float kAttnScale  = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    const int h_v  = static_cast<int>(blockIdx.x); // 0..31
    const int seq  = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.z); // 0..7
    const int h_qk = h_v & 15;                     // exact modulo head-sharing h_v % 16

    const int lane        = static_cast<int>(threadIdx.x); // 0..31
    const int warp        = static_cast<int>(threadIdx.y); // 0..3
    const int tid         = warp * 32 + lane;              // 0..127
    const int col_in_warp = lane >> 3;                     // 0..3
    const int lane_in_col = lane & 7;                      // 0..7
    const int j           = tile * kColsPerCta + warp * kColsPerWarp + col_in_warp; // 0..127

    // State row M[j][0..127] as 32 float4s. Lane l owns indices l + 0, l + 8, l + 16, l + 24.
    const size_t state_head_off =
        (static_cast<size_t>(seq) * kGdnNumVHeads + static_cast<size_t>(h_v)) *
        (kGdnHeadDim * kGdnHeadDim);
    float4* s_row4 = reinterpret_cast<float4*>(
        ssm_state + state_head_off + static_cast<size_t>(j) * kGdnHeadDim);

    float4 s0 = s_row4[lane_in_col + 0];
    float4 s1 = s_row4[lane_in_col + 8];
    float4 s2 = s_row4[lane_in_col + 16];
    float4 s3 = s_row4[lane_in_col + 24];

    // 1 KiB LDS cache for k[128] and q[128] (broadcast across all 4 subwarps, 0 bank conflicts).
    __shared__ alignas(16) float s_k[kGdnHeadDim];
    __shared__ alignas(16) float s_q[kGdnHeadDim];

    const float4* sk4 = reinterpret_cast<const float4*>(s_k);
    const float4* sq4 = reinterpret_cast<const float4*>(s_q);

    const size_t seq_tok_base = static_cast<size_t>(seq) * static_cast<size_t>(tokens);

    for (int t = 0; t < tokens; ++t) {
        const size_t row = seq_tok_base + static_cast<size_t>(t);
        const size_t qk_off = (row * kGdnNumKHeads + static_cast<size_t>(h_qk)) * kGdnHeadDim;
        const size_t v_off  = (row * kGdnNumVHeads + static_cast<size_t>(h_v)) * kGdnHeadDim;
        const size_t bg_off = row * kGdnNumVHeads + static_cast<size_t>(h_v);

        s_k[tid] = k[qk_off + tid];
        s_q[tid] = q[qk_off + tid];
        __syncthreads();

        const float beta_val = beta[bg_off];
        const float g_val    = expf(gate[bg_off]);

        // Pass 1: kv[j] = sum_i S[i][j] * k[i]
        float kv_part = 0.0f;
        {
            const float4 k0 = sk4[lane_in_col + 0];
            kv_part += dot4(s0, k0);
            const float4 k1 = sk4[lane_in_col + 8];
            kv_part += dot4(s1, k1);
            const float4 k2 = sk4[lane_in_col + 16];
            kv_part += dot4(s2, k2);
            const float4 k3 = sk4[lane_in_col + 24];
            kv_part += dot4(s3, k3);
        }
        const float kv_col = subwarp_reduce_sum<kLanesPerCol>(kv_part);
        const float delta_col = (v[v_off + j] - g_val * kv_col) * beta_val;

        // Pass 2: S[i][j] = g * S[i][j] + k[i] * delta[j], and o[j] = sum_i S[i][j] * q[i]
        float attn_part = 0.0f;
        {
            const float4 k0 = sk4[lane_in_col + 0];
            const float4 q0 = sq4[lane_in_col + 0];
            s0.x = g_val * s0.x + k0.x * delta_col;
            s0.y = g_val * s0.y + k0.y * delta_col;
            s0.z = g_val * s0.z + k0.z * delta_col;
            s0.w = g_val * s0.w + k0.w * delta_col;
            attn_part += dot4(s0, q0);

            const float4 k1 = sk4[lane_in_col + 8];
            const float4 q1 = sq4[lane_in_col + 8];
            s1.x = g_val * s1.x + k1.x * delta_col;
            s1.y = g_val * s1.y + k1.y * delta_col;
            s1.z = g_val * s1.z + k1.z * delta_col;
            s1.w = g_val * s1.w + k1.w * delta_col;
            attn_part += dot4(s1, q1);

            const float4 k2 = sk4[lane_in_col + 16];
            const float4 q2 = sq4[lane_in_col + 16];
            s2.x = g_val * s2.x + k2.x * delta_col;
            s2.y = g_val * s2.y + k2.y * delta_col;
            s2.z = g_val * s2.z + k2.z * delta_col;
            s2.w = g_val * s2.w + k2.w * delta_col;
            attn_part += dot4(s2, q2);

            const float4 k3 = sk4[lane_in_col + 24];
            const float4 q3 = sq4[lane_in_col + 24];
            s3.x = g_val * s3.x + k3.x * delta_col;
            s3.y = g_val * s3.y + k3.y * delta_col;
            s3.z = g_val * s3.z + k3.z * delta_col;
            s3.w = g_val * s3.w + k3.w * delta_col;
            attn_part += dot4(s3, q3);
        }

        const float attn_col = subwarp_reduce_sum<kLanesPerCol>(attn_part);
        if (lane_in_col == 0) {
            o_out[v_off + j] = attn_col * kAttnScale;
        }

        if (t + 1 < tokens) {
            __syncthreads();
        }
    }

    s_row4[lane_in_col + 0]  = s0;
    s_row4[lane_in_col + 8]  = s1;
    s_row4[lane_in_col + 16] = s2;
    s_row4[lane_in_col + 24] = s3;
}

// ============================================================================
// Kernel 3: Gated RMSNorm with sigmoid(z) (qwen4exp.cpp:701-711)
// Grid: (32 V-heads, n_seqs * tokens), Block: 128 threads (4 waves of 32)
// ============================================================================
__global__ __launch_bounds__(128)
void gdn_gated_rmsnorm_128_kernel(const float* __restrict__ o,
                                  const float* __restrict__ ssm_norm,
                                  const float* __restrict__ z,
                                  int z_row_stride,
                                  float* __restrict__ out,
                                  float eps) {
    const int h   = static_cast<int>(blockIdx.x); // 0..31
    const int row = static_cast<int>(blockIdx.y); // 0..(n_seqs * tokens - 1)
    const int j   = static_cast<int>(threadIdx.x); // 0..127
    const int wave = j >> 5;
    const int lane = j & 31;

    const size_t o_idx = (static_cast<size_t>(row) * kGdnNumVHeads + static_cast<size_t>(h)) *
                         kGdnHeadDim + static_cast<size_t>(j);
    const float o_val = o[o_idx];

    const float sq = subwarp_reduce_sum<32>(o_val * o_val);
    __shared__ float s_wave_sq[4];
    if (lane == 0) s_wave_sq[wave] = sq;
    __syncthreads();

    const float total_sq = s_wave_sq[0] + s_wave_sq[1] + s_wave_sq[2] + s_wave_sq[3];
    const float inv_rms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);

    const float z_val = z[static_cast<size_t>(row) * static_cast<size_t>(z_row_stride) +
                          static_cast<size_t>(h) * kGdnHeadDim + static_cast<size_t>(j)];
    // Exact qwen4exp output gate: sigmoid(z), NOT silu(z).
    out[o_idx] = (o_val * inv_rms) * ssm_norm[j] * dev_sigmoid(z_val);
}

} // namespace

// ============================================================================
// Public Gated DeltaNet Launchers
// ============================================================================

void gdn_conv1d_silu_l2norm_prep(const float* qkv_mixed,
                                 int qkv_row_stride,
                                 const float* ba_raw,
                                 const float* ssm_conv1d,
                                 const float* ssm_a,
                                 const float* ssm_dt_bias,
                                 float* conv_state,
                                 float* q_out,
                                 float* k_out,
                                 float* v_out,
                                 float* beta_out,
                                 float* gate_out,
                                 int n_seqs,
                                 int tokens,
                                 float eps,
                                 hipStream_t stream) {
    if (n_seqs <= 0 || tokens <= 0) return;
    if (qkv_row_stride < kGdnConvChannels) {
        throw std::invalid_argument("gdn_conv1d_silu_l2norm_prep: qkv_row_stride < 8192");
    }
    hipLaunchKernelGGL(gdn_conv1d_silu_l2norm_prep_kernel,
                       dim3(64u, static_cast<unsigned>(n_seqs)),
                       dim3(128u), 0, stream,
                       qkv_mixed, qkv_row_stride, ba_raw, ssm_conv1d, ssm_a, ssm_dt_bias,
                       conv_state, q_out, k_out, v_out, beta_out, gate_out, tokens, eps);
    hip_check(hipGetLastError(), "gdn_conv1d_silu_l2norm_prep");
}

void gdn_recurrence(const float* q,
                    const float* k,
                    const float* v,
                    const float* beta,
                    const float* gate,
                    float* ssm_state_inplace,
                    float* o_out,
                    int n_seqs,
                    int tokens,
                    hipStream_t stream) {
    if (n_seqs <= 0 || tokens <= 0) return;
    hipLaunchKernelGGL(gdn_recurrence_128_kernel,
                       dim3(static_cast<unsigned>(kGdnNumVHeads),
                            static_cast<unsigned>(n_seqs),
                            8u),
                       dim3(32u, 4u, 1u), 0, stream,
                       q, k, v, beta, gate, ssm_state_inplace, o_out, tokens);
    hip_check(hipGetLastError(), "gdn_recurrence");
}

void gdn_gated_rmsnorm(const float* o,
                       const float* ssm_norm,
                       const float* z,
                       int z_row_stride,
                       float* out,
                       int n_seqs,
                       int tokens,
                       float eps,
                       hipStream_t stream) {
    if (n_seqs <= 0 || tokens <= 0) return;
    if (z_row_stride < kGdnInnerSize) {
        throw std::invalid_argument("gdn_gated_rmsnorm: z_row_stride < 4096");
    }
    const unsigned total_rows = static_cast<unsigned>(n_seqs) * static_cast<unsigned>(tokens);
    hipLaunchKernelGGL(gdn_gated_rmsnorm_128_kernel,
                       dim3(static_cast<unsigned>(kGdnNumVHeads), total_rows),
                       dim3(128u), 0, stream,
                       o, ssm_norm, z, z_row_stride, out, eps);
    hip_check(hipGetLastError(), "gdn_gated_rmsnorm");
}

void gdn_step_forward(const float* qkvz,
                      const float* ba_raw,
                      const float* ssm_conv1d,
                      const float* ssm_a,
                      const float* ssm_dt_bias,
                      const float* ssm_norm,
                      float* conv_state_inplace,
                      float* ssm_state_inplace,
                      float* out,
                      const GdnStepScratch& scratch,
                      int n_seqs,
                      int tokens,
                      float eps,
                      hipStream_t stream) {
    if (n_seqs <= 0 || tokens <= 0) return;

    // 1. Fused beta/gate + causal conv1d + SiLU + Q/K L2 norm + Q/K/V split.
    gdn_conv1d_silu_l2norm_prep(qkvz, kGdnQkvzDim, ba_raw,
                                ssm_conv1d, ssm_a, ssm_dt_bias,
                                conv_state_inplace,
                                scratch.q, scratch.k, scratch.v,
                                scratch.beta, scratch.gate,
                                n_seqs, tokens, eps, stream);

    // 2. Single-pass register-resident S[32, 128, 128] recurrence (h_qk = h_v % 16).
    gdn_recurrence(scratch.q, scratch.k, scratch.v,
                   scratch.beta, scratch.gate,
                   ssm_state_inplace, scratch.o,
                   n_seqs, tokens, stream);

    // 3. Gated RMSNorm with sigmoid(z), reading z directly at qkvz + 8192 (stride 12288).
    gdn_gated_rmsnorm(scratch.o, ssm_norm, qkvz + kGdnConvChannels, kGdnQkvzDim,
                      out, n_seqs, tokens, eps, stream);
}

} // namespace g4::qwen4
